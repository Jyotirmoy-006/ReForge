"""
ReForge – FastAPI backend for Phase 4 UI & human-in-the-loop approval.

Run (from backend/):
    uvicorn reforge.api:app --reload --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import statistics
import threading
import uuid
from collections import defaultdict
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, ValidationError

from reforge.agents import (
    AgentRunResult,
    compute_coordinator_explanation,
    run_agent_recovery,
    sha256_bytes,
)
from reforge.intake import parse_incident_message
from reforge.llm import redact_configured_secrets
from reforge.checker import check
from reforge.loader import load_event, load_factory
from reforge.metrics import compute_metrics
from reforge.models import (
    DAY_START_OFFSET,
    DisruptionEvent,
    Factory,
    HORIZON_DAYS,
    MINUTES_PER_DAY,
    MachineBreakdown,
    REG_END_OFFSET,
    Schedule,
    day_of,
    validate_event_for_factory,
)
from reforge.scheduler import schedule_factory

BASE_DIR = Path(__file__).resolve().parent.parent
FACTORY_PATH = BASE_DIR / "data" / "factory.json"
EVENTS_DIR = BASE_DIR / "data" / "events"
RUNS_DIR = Path("/tmp/reforge_runs") if os.environ.get("VERCEL") else BASE_DIR / "runs"


class DisruptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    preset: str | None = None
    event: DisruptionEvent | None = None
    mode: Literal["live", "rule"] = "rule"


class ApproveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run_id: str
    plan_id: str


class FactorySession:
    """Thread-safe in-memory session holding factory, schedule, downtime, and state version."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.state_version = 0
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.factory: Factory = load_factory(FACTORY_PATH)
            self.factory_bytes: bytes = FACTORY_PATH.read_bytes()
            self.factory_hash: str = sha256_bytes(self.factory_bytes)
            sched, skips, viols = schedule_factory(self.factory)
            if skips or viols:
                raise RuntimeError(f"Invalid baseline schedule: skips={skips}, viols={viols}")
            self.active_schedule: Schedule = sched
            self.committed_downtime: dict[str, list[tuple[int, int]]] = {}
            self.last_approved_event_time: int | None = None
            self.runs: dict[str, tuple[AgentRunResult, DisruptionEvent, int, bool]] = {}
            self.latest_run_id: str | None = None
            self.approval_history: list[dict[str, Any]] = []
            self.state_version += 1


session = FactorySession()

app = FastAPI(title="ReForge API", version="0.4.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _compute_utilisation(factory: Factory, schedule: Schedule) -> dict[str, Any]:
    reg_window_len = REG_END_OFFSET - DAY_START_OFFSET
    util: dict[str, dict[int, int]] = {m.id: defaultdict(int) for m in factory.machines}
    for asgn in schedule.assignments:
        d = day_of(asgn.start)
        base = (d - 1) * MINUTES_PER_DAY
        reg_start = base + DAY_START_OFFSET
        reg_end_abs = base + REG_END_OFFSET
        busy_in_reg = max(0, min(asgn.end, reg_end_abs) - max(asgn.start, reg_start))
        util[asgn.machine_id][d] += busy_in_reg

    per_machine = []
    for m in factory.machines:
        days = {
            f"day_{d}": {
                "minutes": util[m.id][d],
                "pct": round(util[m.id][d] * 100 / reg_window_len, 1),
            }
            for d in range(1, HORIZON_DAYS + 1)
        }
        per_machine.append({"machine_id": m.id, "name": m.name, "days": days})

    days_1_3_busy = sum(util[m.id][d] for m in factory.machines for d in (1, 2, 3))
    days_1_3_cap = len(factory.machines) * 3 * reg_window_len
    return {
        "per_machine": per_machine,
        "days_1_3_busy_minutes": days_1_3_busy,
        "days_1_3_capacity_minutes": days_1_3_cap,
        "days_1_3_pct": round(days_1_3_busy * 100 / days_1_3_cap, 1) if days_1_3_cap else 0.0,
    }


def _compute_slack(factory: Factory, schedule: Schedule) -> list[dict[str, Any]]:
    end_map = {a.operation_id: a.end for a in schedule.assignments}
    rows = []
    for order in sorted(factory.orders, key=lambda o: o.due_time):
        last_op = order.operations[-1]
        if last_op.id in end_map:
            last_end = end_map[last_op.id]
            slack = order.due_time - last_end
            status = "LATE" if slack < 0 else "ON_TIME"
        else:
            last_end = None
            slack = None
            status = "INCOMPLETE"
        rows.append({
            "order_id": order.id,
            "product": order.product,
            "priority": order.priority,
            "due_time": order.due_time,
            "last_end": last_end,
            "slack": slack,
            "status": status,
        })
    return rows


def _serialize_metrics(factory: Factory, schedule: Schedule) -> dict[str, Any]:
    m = compute_metrics(factory, schedule)
    return {
        "complete_ontime_orders": len(m.complete_ontime_orders),
        "late_order_count": m.late_order_count,
        "incomplete_orders": len(m.incomplete_orders),
        "unscheduled_op_count": m.unscheduled_op_count,
        "total_late_minutes": m.total_late_minutes,
        "total_late_penalty": m.total_late_penalty,
        "total_overtime_minutes": m.total_overtime_minutes,
        "total_overtime_cost": m.total_overtime_cost,
        "overtime_minutes_by_worker": m.overtime_minutes_by_worker,
        "overtime_cost_by_worker": m.overtime_cost_by_worker,
    }


def _list_presets() -> list[dict[str, Any]]:
    presets = []
    if EVENTS_DIR.exists():
        for p in sorted(EVENTS_DIR.glob("*.json")):
            ev = load_event(p)
            if isinstance(ev, MachineBreakdown):
                summary = f"Machine {ev.machine_id} down ({ev.start}..{ev.end})"
            else:
                summary = f"Rush {ev.order.id} ({ev.order.product}) at t={ev.arrival}"
            presets.append({"filename": p.name, "summary": summary, "event": ev.model_dump()})
    return presets


def _serialize_run(
    run_id: str,
    res: AgentRunResult,
    event: DisruptionEvent,
    started_version: int,
    approved: bool,
) -> dict[str, Any]:
    r_new = [m.new_non_grid_schedules for m in res.random_measures]
    r_dom = [m.grid_pareto_dominated for m in res.random_measures]
    r_pts = [m.new_pareto_points for m in res.random_measures]

    def _sum(vals: list[int]) -> dict[str, float]:
        if not vals:
            return {"min": 0, "median": 0.0, "max": 0}
        return {"min": min(vals), "median": float(statistics.median(vals)), "max": max(vals)}

    rec_plan = None
    if res.coordinator_choice:
        rec_plan = next(
            (p for p in res.final_pareto if p.plan_id == res.coordinator_choice.recommended_plan_id),
            None,
        )
    computed_trade_off = None
    if rec_plan is not None:
        computed_trade_off = {
            "unscheduled_ops": rec_plan.unscheduled_ops,
            "late_orders": rec_plan.late_orders,
            "late_minutes": rec_plan.late_minutes,
            "late_penalty": rec_plan.late_penalty,
            "overtime_cost": rec_plan.overtime_cost,
            "changed_assignments": rec_plan.changed_assignments,
        }

    def _ser_turns(turns: list[Any]) -> list[dict[str, Any]]:
        return [
            {
                "round_num": t.round_num,
                "agent_name": t.agent_name,
                "mode_used": t.mode_used,
                "critique_of_plan_id": t.critique_of_plan_id,
                "critique": t.critique,
                "error": t.error,
                "evaluated_plans": [
                    {
                        "plan_id": eo.plan_id,
                        "source": eo.source,
                        "accepted": eo.accepted,
                        "reject_reason": eo.reject_reason,
                        "pareto_tuple": list(eo.pareto_tuple),
                        "status": eo.status,
                        "ref_id": eo.ref_id,
                    }
                    for eo in t.eval_outcomes
                ],
            }
            for t in turns
        ]

    def _ser_group(grp: Any) -> dict[str, Any] | None:
        if grp is None:
            return None
        g_new = [m.new_non_grid_schedules for m in grp.random_measures]
        g_dom = [m.grid_pareto_dominated for m in grp.random_measures]
        g_pts = [m.new_pareto_points for m in grp.random_measures]
        return {
            "unique_evals": grp.unique_evals,
            "new_non_grid_schedules": grp.new_non_grid_schedules,
            "grid_pareto_dominated": grp.grid_pareto_dominated,
            "new_pareto_points": grp.new_pareto_points,
            "survived_in_final_pareto": grp.survived_in_final_pareto,
            "random_summary": {
                "seeds": len(grp.random_measures),
                "new_non_grid_schedules": _sum(g_new),
                "grid_pareto_dominated": _sum(g_dom),
                "new_pareto_points": _sum(g_pts),
            },
        }

    return {
        "run_id": run_id,
        "state_version": started_version,
        "approved": approved,
        "overall_mode": res.overall_mode,
        "is_hybrid": res.is_hybrid,
        "has_failed_or_fallback_turns": res.has_failed_or_fallback_turns,
        "failures": res.failures,
        "http_calls_used": res.http_calls_used,
        "elapsed_seconds": round(res.elapsed_seconds, 3),
        "event": event.model_dump(),
        "context": res.context.model_dump(),
        "aborted_op_ids": res.aborted_op_ids,
        "affected_op_ids": sorted(res.affected_op_ids),
        "agent_turns": _ser_turns(res.agent_turns),
        "rule_turns": _ser_turns(res.rule_turns),
        "pareto_plans": [
            {
                "plan_id": p.plan_id,
                "source": p.source,
                "found_by_both": p.found_by_both,
                "sequencing": p.sequencing,
                "change_mode": p.change_mode,
                "allow_overtime": p.allow_overtime,
                "incomplete": p.incomplete,
                "unscheduled_ops": p.unscheduled_ops,
                "late_orders": p.late_orders,
                "late_minutes": p.late_minutes,
                "late_penalty": p.late_penalty,
                "overtime_cost": p.overtime_cost,
                "changed_assignments": p.changed_assignments,
                "changed_op_ids": p.changed_op_ids,
                "new_rush_op_ids": p.new_rush_op_ids,
                "schedule": p.schedule.model_dump(),
            }
            for p in res.final_pareto
        ],
        "coordinator_choice": (
            {"recommended_plan_id": res.coordinator_choice.recommended_plan_id}
            if res.coordinator_choice
            else None
        ),
        "coordinator_explanation": (
            compute_coordinator_explanation(
                res.coordinator_choice.recommended_plan_id, res.final_pareto
            )
            if res.coordinator_choice
            else None
        ),
        "coordinator_computed_trade_off": computed_trade_off,
        "coordinator_mode_used": res.coordinator_mode_used,
        "unique_agent_evals": res.unique_agent_evals,
        "agent_measures": {
            "new_non_grid_schedules": res.agent_measures.new_non_grid_schedules,
            "grid_pareto_dominated": res.agent_measures.grid_pareto_dominated,
            "new_pareto_points": res.agent_measures.new_pareto_points,
        },
        "random_summary": {
            "seeds": len(res.random_measures),
            "new_non_grid_schedules": _sum(r_new),
            "grid_pareto_dominated": _sum(r_dom),
            "new_pareto_points": _sum(r_pts),
        },
        "rule_report": _ser_group(res.rule_report),
        "llm_report": _ser_group(res.llm_report),
        "combined_report": _ser_group(res.combined_report),
    }


def _build_state_payload_locked() -> dict[str, Any]:
    active_run_payload = None
    if session.latest_run_id and session.latest_run_id in session.runs:
        r_res, r_ev, r_ver, r_app = session.runs[session.latest_run_id]
        active_run_payload = _serialize_run(session.latest_run_id, r_res, r_ev, r_ver, r_app)

    return {
        "state_version": session.state_version,
        "committed_downtime": session.committed_downtime,
        "last_approved_event_time": session.last_approved_event_time,
        "factory": session.factory.model_dump(),
        "active_schedule": session.active_schedule.model_dump(),
        "metrics": _serialize_metrics(session.factory, session.active_schedule),
        "utilisation": _compute_utilisation(session.factory, session.active_schedule),
        "slack": _compute_slack(session.factory, session.active_schedule),
        "scenarios": _list_presets(),
        "active_run": active_run_payload,
        "approval_history": session.approval_history,
    }


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    with session.lock:
        return _build_state_payload_locked()


@app.post("/api/reset")
def reset_state() -> dict[str, Any]:
    session.reset()
    with session.lock:
        return _build_state_payload_locked()


MAX_INCIDENT_MESSAGE_CHARS = 1000
logger = logging.getLogger("reforge.api")


def _safe_log_error(label: str, exc: Exception) -> None:
    msg = redact_configured_secrets(f"{type(exc).__name__}: {exc}")
    logger.error("%s: %s", label, msg)


@app.exception_handler(Exception)
def _unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    _safe_log_error("Unhandled API error", exc)
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


class ParseIncidentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str
    current_day: int = 1


@app.post("/api/parse-incident")
def parse_incident(req: ParseIncidentRequest) -> dict[str, Any]:
    if not req.message or not req.message.strip():
        raise HTTPException(status_code=400, detail="Incident message cannot be empty")
    if len(req.message) > MAX_INCIDENT_MESSAGE_CHARS:
        raise HTTPException(
            status_code=400,
            detail=f"Incident message must be {MAX_INCIDENT_MESSAGE_CHARS} characters or fewer",
        )
    if not (1 <= req.current_day <= HORIZON_DAYS):
        raise HTTPException(status_code=400, detail=f"current_day must be between 1 and {HORIZON_DAYS}")

    with session.lock:
        factory_snap = session.factory.model_copy(deep=True)

    return parse_incident_message(
        message=req.message,
        current_day=req.current_day,
        factory=factory_snap,
    )


@app.post("/api/disrupt")
def run_disruption(req: DisruptRequest) -> dict[str, Any]:
    if req.preset:
        preset_name = Path(req.preset).name
        preset_path = EVENTS_DIR / preset_name
        if not preset_path.exists():
            raise HTTPException(status_code=404, detail=f"Preset '{preset_name}' not found")
        event = load_event(preset_path)
        event_bytes = preset_path.read_bytes()
        scenario_stem = preset_path.stem
    elif req.event is not None:
        event = req.event
        event_bytes = json.dumps(event.model_dump(), sort_keys=True).encode("utf-8")
        scenario_stem = "custom"
    else:
        raise HTTPException(status_code=400, detail="Provide either 'preset' or 'event'")

    event_time = event.start if isinstance(event, MachineBreakdown) else event.arrival

    # Snapshot state under lock, then release lock before LLM/recovery work
    with session.lock:
        if session.last_approved_event_time is not None and event_time < session.last_approved_event_time:
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Event time ({event_time}) is earlier than last approved "
                    f"event time ({session.last_approved_event_time})."
                ),
            )
        factory_snap = session.factory.model_copy(deep=True)
        sched_snap = session.active_schedule.model_copy(deep=True)
        downtime_snap = {k: list(v) for k, v in session.committed_downtime.items()}
        started_version = session.state_version

    try:
        validate_event_for_factory(factory_snap, event)
        f_hash = sha256_bytes(json.dumps(factory_snap.model_dump(), sort_keys=True).encode("utf-8"))
        e_hash = sha256_bytes(event_bytes)
        res = run_agent_recovery(
            factory=factory_snap,
            original_schedule=sched_snap,
            event=event,
            mode=req.mode,
            factory_hash=f_hash,
            event_hash=e_hash,
            runs_dir=RUNS_DIR,
            scenario_name=scenario_stem,
            prior_downtime=downtime_snap,
        )
    except (ValueError, ValidationError) as exc:
        safe_detail = redact_configured_secrets(str(exc))
        raise HTTPException(status_code=400, detail=safe_detail) from None
    except Exception as exc:
        _safe_log_error("Recovery failed", exc)
        raise HTTPException(status_code=500, detail="Recovery failed due to an internal error.") from None

    run_id = uuid.uuid4().hex[:10]
    with session.lock:
        if session.state_version != started_version:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Factory state changed while recovery was running "
                    f"(started at v{started_version}, current v{session.state_version})."
                ),
            )
        session.runs[run_id] = (res, event, started_version, False)
        session.latest_run_id = run_id

    return _serialize_run(run_id, res, event, started_version, False)


@app.post("/api/approve")
def approve_plan(req: ApproveRequest) -> dict[str, Any]:
    with session.lock:
        if req.run_id not in session.runs:
            raise HTTPException(status_code=404, detail=f"Run '{req.run_id}' not found")
        res, event, started_version, already_approved = session.runs[req.run_id]
        if already_approved:
            raise HTTPException(
                status_code=409,
                detail=f"Run '{req.run_id}' has already been approved.",
            )
        if started_version != session.state_version:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Stale run '{req.run_id}' (started at v{started_version}, "
                    f"current state is v{session.state_version})."
                ),
            )
        chosen = next((p for p in res.final_pareto if p.plan_id == req.plan_id), None)
        if chosen is None:
            raise HTTPException(status_code=404, detail=f"Plan '{req.plan_id}' not in Pareto set")

        viols = check(res.factory_used, chosen.schedule, context=res.context)
        hard = [v for v in viols if v.code != "UNSCHEDULED_OPERATION"]
        if hard:
            raise HTTPException(
                status_code=400,
                detail=f"Plan failed checker validation: {[v.model_dump() for v in hard]}",
            )

        session.factory = res.factory_used
        session.active_schedule = chosen.schedule
        session.committed_downtime = {k: list(v) for k, v in res.context.machine_downtime.items()}
        session.last_approved_event_time = res.context.now
        session.state_version += 1
        session.runs[req.run_id] = (res, event, started_version, True)
        session.latest_run_id = None
        session.approval_history.append({
            "run_id": req.run_id,
            "plan_id": chosen.plan_id,
            "source": chosen.source,
            "event_type": event.type,
            "late_orders": chosen.late_orders,
            "late_penalty": chosen.late_penalty,
            "overtime_cost": chosen.overtime_cost,
            "changed_assignments": chosen.changed_assignments,
        })
        return _build_state_payload_locked()
