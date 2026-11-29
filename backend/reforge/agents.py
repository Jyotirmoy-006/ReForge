"""
ReForge – Multi-agent recovery search, coordinator, replay, rule-based & random baselines (Phase 3B).

CLI:
    python -m reforge.agents --scenario data/events/S1.json --mode rule|live|replay [--transcript runs/...]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from reforge import ensure_utf8_stdio
from reforge.llm import (
    LLMAuthOrModelError,
    LLMCallCapError,
    LLMClient,
    LLMError,
    LLMResponseError,
    LLMTransientError,
    load_llm_config,
)
from reforge.loader import load_event, load_factory
from reforge.metrics import compute_metrics
from reforge.models import (
    DisruptionEvent,
    Factory,
    RecoveryContext,
    Schedule,
    validate_event_for_factory,
)
from reforge.repair import (
    RepairDirective,
    StrategyResult,
    compare_repair_strategies,
    evaluate_directive,
    filter_pareto_plans,
    schedule_key,
)
from reforge.scheduler import schedule_factory

RunMode = Literal["HYBRID", "LIVE", "REPLAY", "RULE_BASED", "RULE_BASED_FALLBACK", "MIXED", "FAILED"]
AgentName = Literal["Delivery", "Stability", "Cost"]


# ---------------------------------------------------------------------------
# Strict Pydantic schemas for LLM responses & transcripts
# ---------------------------------------------------------------------------

class AgentEnvelope(BaseModel):
    """Envelope validated separately from individual directives."""
    model_config = ConfigDict(extra="forbid")

    critique_of_plan_id: str
    critique: str = Field(min_length=1)
    directives: list[dict[str, Any]] = Field(default_factory=list, max_length=2)


class AgentProposal(BaseModel):
    model_config = ConfigDict(extra="forbid")

    critique_of_plan_id: str
    critique: str = Field(min_length=1)
    directives: list[RepairDirective] = Field(default_factory=list, max_length=2)


class CoordinatorChoice(BaseModel):
    model_config = ConfigDict(extra="forbid")

    recommended_plan_id: str
    reason: str = Field(min_length=1)
    trade_off: str = Field(min_length=1)

    @model_validator(mode="after")
    def _no_digits_in_reason(self) -> "CoordinatorChoice":
        if any(ch.isdigit() for ch in self.reason):
            raise ValueError("Coordinator reason must not contain digits")
        return self


def compute_coordinator_explanation(
    recommended_plan_id: str,
    final_pareto: list[StrategyResult],
) -> dict[str, Any] | None:
    """Compute a verified, code-only explanation for the coordinator's chosen plan."""
    pick = next((p for p in final_pareto if p.plan_id == recommended_plan_id), None)
    if pick is None:
        return None

    metric_specs = (
        ("unscheduled_ops", "Unscheduled ops", ""),
        ("late_orders", "Late orders", ""),
        ("late_penalty", "Late penalty", "INR "),
        ("overtime_cost", "Overtime cost", "INR "),
        ("changed_assignments", "Changed assignments", ""),
    )
    others = [p for p in final_pareto if p.plan_id != pick.plan_id]
    comparisons: list[dict[str, Any]] = []

    for key, label, unit in metric_specs:
        vals = [int(getattr(p, key)) for p in final_pareto]
        val = int(getattr(pick, key))
        min_v = min(vals)
        max_v = max(vals)
        if len(final_pareto) == 1:
            rank = "best"
        elif val == min_v:
            rank = "tied best" if vals.count(min_v) > 1 else "best"
        elif val == max_v:
            rank = "worst"
        else:
            rank = "middle"

        best_alt_id = ""
        best_alt_val = val
        delta_best = 0
        worst_alt_id = ""
        worst_alt_val = val
        delta_worst = 0
        if others:
            best_alt = min(others, key=lambda o: int(getattr(o, key)))
            worst_alt = max(others, key=lambda o: int(getattr(o, key)))
            best_alt_id = best_alt.plan_id
            best_alt_val = int(getattr(best_alt, key))
            delta_best = val - best_alt_val
            worst_alt_id = worst_alt.plan_id
            worst_alt_val = int(getattr(worst_alt, key))
            delta_worst = val - worst_alt_val

        comparisons.append({
            "metric": key,
            "label": label,
            "unit": unit,
            "value": val,
            "rank": rank,
            "min_final": min_v,
            "max_final": max_v,
            "best_alt_id": best_alt_id,
            "best_alt_value": best_alt_val,
            "delta_vs_best_alt": delta_best,
            "worst_alt_id": worst_alt_id,
            "worst_alt_value": worst_alt_val,
            "delta_vs_worst_alt": delta_worst,
        })

    return {
        "recommended_plan_id": pick.plan_id,
        "alternative_count": len(others),
        "metrics": {
            "unscheduled_ops": pick.unscheduled_ops,
            "late_orders": pick.late_orders,
            "late_minutes": pick.late_minutes,
            "late_penalty": pick.late_penalty,
            "overtime_cost": pick.overtime_cost,
            "changed_assignments": pick.changed_assignments,
        },
        "comparisons": comparisons,
    }


@dataclass
class TurnEvalOutcome:
    plan_id: str
    source: str
    accepted: bool
    reject_reason: str
    pareto_tuple: tuple[int, int, int, int, int]
    status: Literal["NEW", "DUPLICATE", "DOMINATED", "REJECTED"]
    ref_id: str = ""
    submitted_directive: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentTurnRecord:
    round_num: int
    agent_name: str
    mode_used: str
    critique_of_plan_id: str
    critique: str
    directives_raw: list[dict[str, Any]]
    evaluated_plans: list[StrategyResult] = field(default_factory=list)
    eval_outcomes: list[TurnEvalOutcome] = field(default_factory=list)
    error: str = ""


@dataclass
class ComparisonMeasures:
    new_non_grid_schedules: int
    grid_pareto_dominated: int
    new_pareto_points: int


@dataclass
class GroupReport:
    unique_evals: int
    new_non_grid_schedules: int
    grid_pareto_dominated: int
    new_pareto_points: int
    survived_in_final_pareto: int
    random_measures: list[ComparisonMeasures] = field(default_factory=list)


@dataclass
class AgentRunResult:
    overall_mode: RunMode
    factory_hash: str
    event_hash: str
    factory_used: Factory
    context: RecoveryContext
    aborted_op_ids: list[str]
    affected_op_ids: set[str]
    grid_plans: list[StrategyResult]
    grid_pareto: list[StrategyResult]
    agent_turns: list[AgentTurnRecord]
    all_plans: list[StrategyResult]
    final_pareto: list[StrategyResult]
    coordinator_choice: CoordinatorChoice | None
    coordinator_mode_used: str
    unique_agent_evals: int
    agent_measures: ComparisonMeasures
    random_measures: list[ComparisonMeasures]
    http_calls_used: int
    elapsed_seconds: float
    has_failed_or_fallback_turns: bool = False
    failures: list[str] = field(default_factory=list)
    transcript_path: Path | None = None
    is_hybrid: bool = False
    rule_turns: list[AgentTurnRecord] = field(default_factory=list)
    rule_report: GroupReport | None = None
    llm_report: GroupReport | None = None
    combined_report: GroupReport | None = None


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# Order status facts & Agent prompt/view builders
# ---------------------------------------------------------------------------

def compute_order_status_facts(
    factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
    affected_op_ids: set[str],
) -> dict[str, Any]:
    """Compute per-order status flags (frozen, affected, lockable, new) in code."""
    orig_op_ids = {a.operation_id for a in original_schedule.assignments}
    frozen_op_ids = {a.operation_id for a in context.frozen_assignments}

    orders_info: list[dict[str, Any]] = []
    lockable_orders: list[str] = []
    affected_orders: list[str] = []
    frozen_orders: list[str] = []
    new_orders: list[str] = []

    for o in factory.orders:
        op_ids = [op.id for op in o.operations]
        is_new = not any(oid in orig_op_ids for oid in op_ids)
        is_frozen = all(oid in frozen_op_ids for oid in op_ids)
        is_affected = any(oid in affected_op_ids for oid in op_ids)
        is_lockable = (not is_new) and (not is_affected) and all(oid in orig_op_ids for oid in op_ids)

        if is_new:
            new_orders.append(o.id)
        if is_frozen:
            frozen_orders.append(o.id)
        if is_affected:
            affected_orders.append(o.id)
        if is_lockable:
            lockable_orders.append(o.id)

        orders_info.append({
            "id": o.id,
            "product": o.product,
            "due_time": o.due_time,
            "priority": o.priority,
            "late_penalty_per_hour": o.late_penalty_per_hour,
            "operations": [
                {
                    "id": op.id,
                    "required_capability": op.required_capability,
                    "required_skill": op.required_skill,
                    "duration": op.duration,
                }
                for op in o.operations
            ],
            "status": {
                "frozen": is_frozen,
                "affected": is_affected,
                "lockable": is_lockable,
                "new": is_new,
            },
        })

    return {
        "orders": orders_info,
        "lockable_orders": lockable_orders,
        "affected_orders": affected_orders,
        "frozen_orders": frozen_orders,
        "new_orders": new_orders,
    }


def _common_plan_summary(plans: list[StrategyResult]) -> list[dict[str, Any]]:
    return [
        {
            "plan_id": p.plan_id,
            "source": p.source,
            "accepted": p.accepted,
            "reject_reason": p.reject_reason,
            "unscheduled_ops": p.unscheduled_ops,
            "late_orders": p.late_orders,
            "late_minutes": p.late_minutes,
            "late_penalty": p.late_penalty,
            "overtime_cost": p.overtime_cost,
            "changed_assignments": p.changed_assignments,
            "directive": p.directive.model_dump() if p.directive is not None else None,
        }
        for p in plans
    ]


def build_agent_prompts(
    agent_name: AgentName,
    round_num: int,
    factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
    all_plans: list[StrategyResult],
    previous_turns: list[AgentTurnRecord],
    affected_op_ids: set[str] | None = None,
) -> tuple[str, str]:
    """
    Build (system_prompt, user_prompt) tailored to *agent_name*'s objective
    and role-specific data view, plus common order facts computed in code.
    """
    if affected_op_ids is None:
        from reforge.repair import identify_affected_operations
        affected_op_ids = identify_affected_operations(factory, original_schedule, context)

    order_facts = compute_order_status_facts(factory, original_schedule, context, affected_op_ids)
    valid_plan_ids = [p.plan_id for p in all_plans]

    if agent_name == "Delivery":
        objective = "Minimize late orders and late penalty."
        best_plan = min(
            [p for p in all_plans if p.accepted] or all_plans,
            key=lambda p: (p.unscheduled_ops, p.late_orders, p.late_penalty),
        )
        m = compute_metrics(factory, best_plan.schedule)
        asgn_by_op = {a.operation_id: a for a in best_plan.schedule.assignments}
        late_timelines = {}
        for oid in m.complete_late_orders:
            order = next(o for o in factory.orders if o.id == oid)
            late_timelines[oid] = [
                {
                    "op_id": op.id,
                    "assigned": asgn_by_op[op.id].model_dump() if op.id in asgn_by_op else None,
                }
                for op in order.operations
            ]
        role_view = {
            "orders_due_and_penalty": [
                {"id": o.id, "due_time": o.due_time, "priority": o.priority, "late_penalty_per_hour": o.late_penalty_per_hour}
                for o in factory.orders
            ],
            "late_order_timelines_in_best_plan": late_timelines,
            "machine_bookings": [
                {"op": a.operation_id, "machine": a.machine_id, "start": a.start, "end": a.end}
                for a in sorted(best_plan.schedule.assignments, key=lambda x: x.start)
            ],
            "worker_bookings": [
                {"op": a.operation_id, "worker": a.worker_id, "start": a.start, "end": a.end}
                for a in sorted(best_plan.schedule.assignments, key=lambda x: x.start)
            ],
            "material_stock_timeline": [
                {
                    "id": mat.id,
                    "initial_stock": mat.initial_stock,
                    "deliveries": [d.model_dump() for d in mat.deliveries],
                }
                for mat in factory.materials
            ],
        }
    elif agent_name == "Stability":
        objective = "Minimize changed assignments relative to the original schedule."
        role_view = {
            "original_schedule": [a.model_dump() for a in original_schedule.assignments],
            "changes_per_plan": [
                {
                    "plan_id": p.plan_id,
                    "changed_assignments": p.changed_assignments,
                    "changed_op_ids": p.changed_op_ids,
                }
                for p in all_plans
                if p.accepted
            ],
        }
    elif agent_name == "Cost":
        objective = "Minimize overtime cost, then late penalty."
        ot_use_per_plan = []
        for p in all_plans:
            if not p.accepted:
                continue
            pm = compute_metrics(factory, p.schedule)
            ot_use_per_plan.append({
                "plan_id": p.plan_id,
                "overtime_cost": pm.total_overtime_cost,
                "overtime_minutes_by_worker": pm.overtime_minutes_by_worker,
                "overtime_cost_by_worker": pm.overtime_cost_by_worker,
            })
        role_view = {
            "worker_overtime_rates_and_caps": [
                {
                    "id": w.id,
                    "skills": w.skills,
                    "available_days": w.available_days,
                    "overtime_rate": w.overtime_rate,
                    "max_overtime_per_day": w.max_overtime_per_day,
                }
                for w in factory.workers
            ],
            "overtime_use_per_plan": ot_use_per_plan,
        }
    else:
        raise ValueError(f"Unknown agent: {agent_name}")

    recent_turns = [
        {
            "round": t.round_num,
            "agent": t.agent_name,
            "mode_used": t.mode_used,
            "critique_of_plan_id": t.critique_of_plan_id,
            "critique": t.critique,
            "error": t.error,
            "results": [
                {
                    "plan_id": eo.plan_id,
                    "matched_plan_id": eo.ref_id if eo.status == "DUPLICATE" else None,
                    "submitted_directive": eo.submitted_directive,
                    "accepted": eo.accepted,
                    "status": (
                        f"duplicate of {eo.ref_id}" if eo.status == "DUPLICATE"
                        else f"dominated by {eo.ref_id}" if eo.status == "DOMINATED"
                        else "new schedule" if eo.status == "NEW"
                        else f"rejected: {eo.reject_reason}"
                    ),
                    "reject_reason": eo.reject_reason,
                    "metrics": eo.pareto_tuple,
                }
                for eo in t.eval_outcomes
            ],
        }
        for t in previous_turns
    ]

    order_map = {o.id: o for o in factory.orders}
    current_pareto = filter_pareto_plans(all_plans)
    pareto_plan_lockable_changes = []
    for p in current_pareto:
        changed_lockable = [
            oid for oid in order_facts["lockable_orders"]
            if any(op.id in p.changed_op_ids for op in order_map[oid].operations)
        ]
        pareto_plan_lockable_changes.append({
            "plan_id": p.plan_id,
            "changed_lockable_orders": changed_lockable,
        })

    example_json = (
        '{"critique_of_plan_id": "<PLAN_ID>", "critique": "<SHORT_CRITIQUE>", '
        '"directives": [{"sequencing": "EDD", "change_mode": "MINIMAL", "allow_overtime": true, '
        '"front_orders": ["<ORDER_ID>"], "lock_orders": [], "unlock_orders": [], "overtime_orders": ["<ORDER_ID>"]}]}'
    )

    system_prompt = (
        f"You are the {agent_name} Agent in ReForge factory recovery.\n"
        f"Objective: {objective}\n"
        f"Try to improve your own objective without making unscheduled_ops or late_penalty worse than the best current plan, "
        f"and do NOT repeat directives already tried in earlier rounds or by other agents.\n"
        f"Note: different directives can produce the same schedule, and \"duplicate of X\" means that directive changed nothing beyond existing plan X.\n"
        f"Return ONLY a valid JSON object with keys: critique_of_plan_id, critique, directives (list of 0 to 2 RepairDirective objects).\n\n"
        f"RepairDirective fields (strict, extra fields forbidden):\n"
        f"- sequencing: 'EDD' (earliest due_time), 'PRIORITY_FIRST' (lowest priority number first), or 'PENALTY_FIRST' (highest late_penalty_per_hour first).\n"
        f"- change_mode: 'MINIMAL' (keeps unaffected non-frozen original assignments pinned unless in unlock_orders) vs 'FULL' (reschedules all non-frozen assignments except orders in lock_orders).\n"
        f"- allow_overtime: bool (false = 08:00-16:00 regular hours only; true = allows 16:00-20:00 overtime only if an order would otherwise be late or incomplete).\n"
        f"- front_orders: ordered list of order IDs placed first in that exact order before remaining orders.\n"
        f"- lock_orders: list of order IDs whose original non-frozen assignments stay pinned (even in FULL). Note: locking an order that was already unchanged in a plan may have no effect.\n"
        f"- unlock_orders: list of order IDs whose non-frozen assignments become movable (only valid in MINIMAL).\n"
        f"- overtime_orders: null (any order may use overtime when allow_overtime=true) or list of order IDs (only these orders may use overtime).\n\n"
        f"Invalid combinations (will be rejected):\n"
        f"- extra fields, unknown order IDs, or duplicate order IDs in any list\n"
        f"- same order ID in both lock_orders and unlock_orders\n"
        f"- non-empty unlock_orders when change_mode is 'FULL'\n"
        f"- non-null overtime_orders when allow_overtime is false\n"
        f"- locking a new order, or an order with any aborted, affected, or downtime-overlapping operation (use lockable_orders)\n\n"
        f"Valid JSON example (using placeholders):\n{example_json}"
    )

    user_prompt = json.dumps({
        "round": round_num,
        "now": context.now,
        "valid_plan_ids": valid_plan_ids,
        **order_facts,
        "pareto_plan_lockable_changes": pareto_plan_lockable_changes,
        "current_plans": _common_plan_summary(all_plans),
        "other_agents_latest_results": recent_turns,
        "role_view": role_view,
    }, ensure_ascii=False)

    return system_prompt, user_prompt


# ---------------------------------------------------------------------------
# Rule-based deterministic agent proposals (RULE_BASED / fallback)
# ---------------------------------------------------------------------------

def rule_based_propose(
    agent_name: AgentName,
    round_num: int,
    factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
    affected_op_ids: set[str],
    all_plans: list[StrategyResult],
) -> AgentProposal:
    """Deterministic heuristic proposal with zero LLM calls."""
    accepted_plans = [p for p in all_plans if p.accepted]
    target_plan = accepted_plans[0] if accepted_plans else all_plans[0]
    m = compute_metrics(factory, target_plan.schedule)

    orig_op_ids = {a.operation_id for a in original_schedule.assignments}
    lockable_orders = [
        o.id for o in factory.orders
        if all(op.id in orig_op_ids and op.id not in affected_op_ids for op in o.operations)
    ]

    directives: list[RepairDirective] = []

    if agent_name == "Delivery":
        late_ids = list(m.complete_late_orders)
        if not late_ids:
            late_ids = [
                o.id for o in sorted(factory.orders, key=lambda o: (o.due_time, -o.late_penalty_per_hour))[:2]
            ]
        if round_num == 1:
            directives.append(RepairDirective(
                sequencing="EDD",
                change_mode="FULL",
                allow_overtime=True,
                front_orders=late_ids[:2],
                overtime_orders=late_ids[:2],
            ))
            directives.append(RepairDirective(
                sequencing="PENALTY_FIRST",
                change_mode="MINIMAL",
                allow_overtime=True,
                front_orders=late_ids[:2],
                unlock_orders=[oid for oid in lockable_orders[:2] if oid not in late_ids],
                overtime_orders=late_ids[:2],
            ))
        elif round_num == 2:
            directives.append(RepairDirective(
                sequencing="PRIORITY_FIRST",
                change_mode="FULL",
                allow_overtime=True,
                front_orders=late_ids[:3],
            ))
        critique = f"Plan {target_plan.plan_id} leaves {target_plan.late_orders} late orders; prioritizing late/high-penalty orders."

    elif agent_name == "Stability":
        if round_num == 1 and lockable_orders:
            directives.append(RepairDirective(
                sequencing="EDD",
                change_mode="FULL",
                allow_overtime=True,
                lock_orders=lockable_orders[: max(1, len(lockable_orders) // 2)],
            ))
            directives.append(RepairDirective(
                sequencing="PENALTY_FIRST",
                change_mode="MINIMAL",
                allow_overtime=True,
                lock_orders=lockable_orders[:2],
            ))
        elif round_num == 2 and lockable_orders:
            directives.append(RepairDirective(
                sequencing="EDD",
                change_mode="MINIMAL",
                allow_overtime=False,
                lock_orders=lockable_orders,
            ))
        critique = f"Plan {target_plan.plan_id} changes {target_plan.changed_assignments} assignments; locking unaffected orders."

    elif agent_name == "Cost":
        high_pen = [
            o.id for o in sorted(factory.orders, key=lambda o: (-o.late_penalty_per_hour, o.due_time))[:2]
        ]
        if round_num == 1:
            directives.append(RepairDirective(
                sequencing="PENALTY_FIRST",
                change_mode="FULL",
                allow_overtime=True,
                front_orders=high_pen,
                overtime_orders=high_pen,
            ))
            directives.append(RepairDirective(
                sequencing="EDD",
                change_mode="MINIMAL",
                allow_overtime=True,
                overtime_orders=high_pen[:1],
            ))
        elif round_num == 2:
            directives.append(RepairDirective(
                sequencing="EDD",
                change_mode="FULL",
                allow_overtime=True,
                overtime_orders=high_pen,
            ))
        critique = f"Plan {target_plan.plan_id} has OT cost {target_plan.overtime_cost}; scoping overtime to high-penalty orders."

    return AgentProposal(
        critique_of_plan_id=target_plan.plan_id,
        critique=critique,
        directives=directives[:2],
    )


def rule_based_coordinator(final_pareto: list[StrategyResult]) -> CoordinatorChoice:
    """Deterministic fallback coordinator: picks best balanced Pareto option without digits in reason."""
    chosen = min(
        final_pareto,
        key=lambda p: (p.unscheduled_ops, p.late_orders, p.late_penalty + p.overtime_cost, p.changed_assignments),
    )
    return CoordinatorChoice(
        recommended_plan_id=chosen.plan_id,
        reason="Balances on-time delivery, overtime cost, and schedule stability among all valid Pareto options.",
        trade_off=f"unscheduled={chosen.unscheduled_ops}, late_orders={chosen.late_orders}, "
                  f"late_penalty=INR {chosen.late_penalty}, ot_cost=INR {chosen.overtime_cost}, "
                  f"changed={chosen.changed_assignments}",
    )


# ---------------------------------------------------------------------------
# Random baseline (B5)
# ---------------------------------------------------------------------------

def sample_random_directives(
    seed: int,
    n_unique: int,
    factory: Factory,
    original_schedule: Schedule,
    affected_op_ids: set[str],
) -> list[RepairDirective]:
    """
    Sample *n_unique* unique valid RepairDirectives uniformly over the
    documented space using seed *seed*.
    """
    if n_unique <= 0:
        return []
    rng = random.Random(seed)
    order_ids = [o.id for o in factory.orders]
    orig_op_ids = {a.operation_id for a in original_schedule.assignments}
    lockable = [
        o.id for o in factory.orders
        if all(op.id in orig_op_ids and op.id not in affected_op_ids for op in o.operations)
    ]

    sampled: list[RepairDirective] = []
    seen_keys: set[tuple] = set()
    max_attempts = max(200, n_unique * 30)

    for _ in range(max_attempts):
        if len(sampled) >= n_unique:
            break
        seq = rng.choice(["EDD", "PRIORITY_FIRST", "PENALTY_FIRST"])
        mode = rng.choice(["MINIMAL", "FULL"])
        allow_ot = rng.choice([False, True])

        k_front = rng.randint(0, min(3, len(order_ids)))
        front = rng.sample(order_ids, k_front) if k_front > 0 else []

        k_lock = rng.randint(0, min(2, len(lockable))) if lockable else 0
        lock = rng.sample(lockable, k_lock) if k_lock > 0 else []

        unlock: list[str] = []
        if mode == "MINIMAL":
            unlock_pool = [oid for oid in lockable if oid not in lock]
            k_unlock = rng.randint(0, min(2, len(unlock_pool))) if unlock_pool else 0
            unlock = rng.sample(unlock_pool, k_unlock) if k_unlock > 0 else []

        ot_orders: list[str] | None = None
        if allow_ot and rng.choice([False, True]):
            k_ot = rng.randint(1, min(3, len(order_ids)))
            ot_orders = rng.sample(order_ids, k_ot)

        d = RepairDirective(
            sequencing=seq,
            change_mode=mode,
            allow_overtime=allow_ot,
            front_orders=front,
            lock_orders=lock,
            unlock_orders=unlock,
            overtime_orders=ot_orders,
        )
        k = d.canonical_key()
        if k not in seen_keys:
            seen_keys.add(k)
            sampled.append(d)

    return sampled


# ---------------------------------------------------------------------------
# Comparison measures (Item 1 & B6)
# ---------------------------------------------------------------------------

def compute_measures(
    grid_plans: list[StrategyResult],
    grid_pareto: list[StrategyResult],
    extra_plans: list[StrategyResult],
) -> ComparisonMeasures:
    grid_sched_keys = {schedule_key(p.schedule) for p in grid_plans if p.accepted}
    new_sched_keys = {
        schedule_key(p.schedule)
        for p in extra_plans
        if p.accepted and schedule_key(p.schedule) not in grid_sched_keys
    }

    combined_pareto = filter_pareto_plans(grid_plans + extra_plans)
    grid_all_tuples = {p.pareto_tuple for p in grid_plans if p.accepted}
    combined_tuples = {p.pareto_tuple for p in combined_pareto}

    dominated_count = 0
    for gp in grid_pareto:
        gt = gp.pareto_tuple
        if any(
            ct != gt and all(c <= g for c, g in zip(ct, gt)) and any(c < g for c, g in zip(ct, gt))
            for ct in combined_tuples
        ):
            dominated_count += 1

    # An agent point counts as new only if no grid plan reached it
    new_pareto_points = len(combined_tuples - grid_all_tuples)
    return ComparisonMeasures(
        new_non_grid_schedules=len(new_sched_keys),
        grid_pareto_dominated=dominated_count,
        new_pareto_points=new_pareto_points,
    )


# ---------------------------------------------------------------------------
# Directive evaluation helper (per-directive error handling)
# ---------------------------------------------------------------------------

def _evaluate_raw_directives(
    directives_raw: list[dict[str, Any]],
    round_num: int,
    agent_name: str,
    working_factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
    affected_op_ids: set[str],
    directive_cache: dict[tuple, StrategyResult],
    schedule_cache: dict[tuple, StrategyResult],
    submitted_directive_keys: set[tuple],
    all_plans: list[StrategyResult],
    agent_extra_plans: list[StrategyResult],
    source_prefix: str = "",
    id_prefix: str = "AG",
) -> tuple[list[StrategyResult], list[TurnEvalOutcome], int]:
    """Validate and evaluate each directive independently; returns (eval_list, outcomes, new_schedule_count)."""
    eval_list: list[StrategyResult] = []
    outcomes: list[TurnEvalOutcome] = []
    new_schedules = 0

    for d_idx, d_raw in enumerate(directives_raw, start=1):
        plan_id = f"{id_prefix}-R{round_num}-{agent_name[:3].upper()}-{d_idx}"
        source = f"{source_prefix}:{agent_name}" if source_prefix else f"{agent_name} (Round {round_num})"
        submitted_dict: dict[str, Any] = dict(d_raw) if isinstance(d_raw, dict) else {"raw": d_raw}
        try:
            d_obj = RepairDirective.model_validate(d_raw)
            submitted_dict = d_obj.model_dump()
            submitted_directive_keys.add(("valid", d_obj.canonical_key()))
            res, is_new = evaluate_directive(
                working_factory, original_schedule, context, d_obj,
                affected_op_ids=affected_op_ids,
                directive_cache=directive_cache,
                schedule_cache=schedule_cache,
                source=source, plan_id=plan_id,
            )
            if is_new:
                new_schedules += 1
        except ValidationError as exc:
            submitted_directive_keys.add(("invalid", json.dumps(d_raw, sort_keys=True)))
            res = StrategyResult(
                sequencing="EDD", change_mode="MINIMAL", allow_overtime=False,
                rush_first=[], schedule=Schedule(assignments=[]),
                skip_reasons=[], violations=[], accepted=False,
                reject_reason=f"Invalid directive: {exc}", incomplete=True,
                unscheduled_ops=sum(len(o.operations) for o in working_factory.orders),
                late_orders=0, late_minutes=0, late_penalty=0,
                overtime_cost=0, changed_assignments=0,
                plan_id=plan_id, source=source,
            )
            is_new = False

        if not res.accepted:
            status: Literal["NEW", "DUPLICATE", "DOMINATED", "REJECTED"] = "REJECTED"
            ref_id = ""
        elif not is_new:
            status = "DUPLICATE"
            ref_id = res.plan_id
        else:
            dom_by = next(
                (
                    other.plan_id for other in all_plans
                    if other.accepted
                    and other.plan_id != res.plan_id
                    and other.pareto_tuple != res.pareto_tuple
                    and all(o <= c for o, c in zip(other.pareto_tuple, res.pareto_tuple))
                    and any(o < c for o, c in zip(other.pareto_tuple, res.pareto_tuple))
                ),
                None,
            )
            if dom_by is not None:
                status = "DOMINATED"
                ref_id = dom_by
            else:
                status = "NEW"
                ref_id = res.plan_id

        outcomes.append(TurnEvalOutcome(
            plan_id=res.plan_id,
            source=res.source,
            accepted=res.accepted,
            reject_reason=res.reject_reason,
            pareto_tuple=res.pareto_tuple,
            status=status,
            ref_id=ref_id,
            submitted_directive=submitted_dict,
        ))
        eval_list.append(res)
        if res not in all_plans:
            all_plans.append(res)
        if res not in agent_extra_plans:
            agent_extra_plans.append(res)

    return eval_list, outcomes, new_schedules


def _run_random_baseline(
    unique_eval_count: int,
    working_factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
    affected_op_ids: set[str],
    base_directive_cache: dict[tuple, StrategyResult],
    base_schedule_cache: dict[tuple, StrategyResult],
    grid_plans: list[StrategyResult],
    grid_pareto: list[StrategyResult],
) -> list[ComparisonMeasures]:
    """Run 20-seed (0-19) random baseline matching unique_eval_count starting from grid caches."""
    random_measures: list[ComparisonMeasures] = []
    for seed in range(20):
        r_dirs = sample_random_directives(
            seed=seed,
            n_unique=unique_eval_count,
            factory=working_factory,
            original_schedule=original_schedule,
            affected_op_ids=affected_op_ids,
        )
        r_d_cache = dict(base_directive_cache)
        r_s_cache = dict(base_schedule_cache)
        r_extra: list[StrategyResult] = []
        for idx, rd in enumerate(r_dirs, start=1):
            r_res, _ = evaluate_directive(
                working_factory, original_schedule, context, rd,
                affected_op_ids=affected_op_ids,
                directive_cache=r_d_cache,
                schedule_cache=r_s_cache,
                source=f"RANDOM(seed={seed})",
                plan_id=f"RND-S{seed}-{idx:02d}",
            )
            r_extra.append(r_res)
        random_measures.append(compute_measures(grid_plans, grid_pareto, r_extra))
    return random_measures


def _build_group_report(
    unique_evals: int,
    extra_plans: list[StrategyResult],
    final_pareto: list[StrategyResult],
    grid_plans: list[StrategyResult],
    grid_pareto: list[StrategyResult],
    working_factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
    affected_op_ids: set[str],
    base_directive_cache: dict[tuple, StrategyResult],
    base_schedule_cache: dict[tuple, StrategyResult],
) -> GroupReport:
    """Build metrics and 20-seed random baseline for a group (RULE, LLM, or COMBINED)."""
    measures = compute_measures(grid_plans, grid_pareto, extra_plans)
    grid_sched_keys = {schedule_key(p.schedule) for p in grid_plans if p.accepted}
    group_non_grid_keys = {
        schedule_key(p.schedule)
        for p in extra_plans
        if p.accepted and schedule_key(p.schedule) not in grid_sched_keys
    }
    final_non_grid_keys = {
        schedule_key(p.schedule)
        for p in final_pareto
        if p.accepted and schedule_key(p.schedule) not in grid_sched_keys
    }
    survived = len(group_non_grid_keys & final_non_grid_keys)
    rnd = _run_random_baseline(
        unique_evals, working_factory, original_schedule, context,
        affected_op_ids, base_directive_cache, base_schedule_cache,
        grid_plans, grid_pareto,
    )
    return GroupReport(
        unique_evals=unique_evals,
        new_non_grid_schedules=measures.new_non_grid_schedules,
        grid_pareto_dominated=measures.grid_pareto_dominated,
        new_pareto_points=measures.new_pareto_points,
        survived_in_final_pareto=survived,
        random_measures=rnd,
    )


def _run_rule_pass(
    working_factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
    affected_op_ids: set[str],
    grid_plans: list[StrategyResult],
    base_directive_cache: dict[tuple, StrategyResult],
    base_schedule_cache: dict[tuple, StrategyResult],
    mode_label: str = "RULE_BASED",
) -> tuple[list[AgentTurnRecord], list[StrategyResult], set[tuple]]:
    """Run deterministic rule-based agents in an isolated pass starting from the grid."""
    rule_d_cache = dict(base_directive_cache)
    rule_s_cache = dict(base_schedule_cache)
    rule_all_plans: list[StrategyResult] = list(grid_plans)
    rule_extra_plans: list[StrategyResult] = []
    rule_submitted_keys: set[tuple] = set()
    rule_turns: list[AgentTurnRecord] = []

    for round_num in (1, 2, 3):
        new_schedules_this_round = 0
        for agent_name in ("Delivery", "Stability", "Cost"):
            prop = rule_based_propose(
                agent_name, round_num, working_factory,
                original_schedule, context, affected_op_ids, rule_all_plans,
            )
            directives_raw = [d.model_dump() for d in prop.directives]
            eval_list, outcomes, added = _evaluate_raw_directives(
                directives_raw,
                round_num, agent_name, working_factory, original_schedule,
                context, affected_op_ids, rule_d_cache, rule_s_cache,
                rule_submitted_keys, rule_all_plans, rule_extra_plans,
                source_prefix="RULE",
                id_prefix="RULE",
            )
            new_schedules_this_round += added
            rule_turns.append(AgentTurnRecord(
                round_num=round_num,
                agent_name=agent_name,
                mode_used=mode_label,
                critique_of_plan_id=prop.critique_of_plan_id,
                critique=prop.critique,
                directives_raw=directives_raw,
                evaluated_plans=eval_list,
                eval_outcomes=outcomes,
                error="",
            ))
        if new_schedules_this_round == 0:
            break

    return rule_turns, rule_extra_plans, rule_submitted_keys


def _merge_hybrid_plans(
    grid_plans: list[StrategyResult],
    rule_extra_plans: list[StrategyResult],
    llm_extra_plans: list[StrategyResult],
) -> tuple[list[StrategyResult], list[StrategyResult]]:
    """Merge GRID + RULE + LLM keeping priority GRID -> RULE -> LLM; mark found_by_both."""
    combined: list[StrategyResult] = list(grid_plans)
    combined_extra: list[StrategyResult] = []
    sched_to_plan: dict[tuple, StrategyResult] = {}
    for p in grid_plans:
        if p.accepted:
            sk = schedule_key(p.schedule)
            if sk not in sched_to_plan:
                sched_to_plan[sk] = p

    for p in rule_extra_plans:
        if not p.accepted:
            if p not in combined:
                combined.append(p)
                combined_extra.append(p)
            continue
        sk = schedule_key(p.schedule)
        if sk not in sched_to_plan:
            sched_to_plan[sk] = p
            combined.append(p)
            combined_extra.append(p)

    for p in llm_extra_plans:
        if not p.accepted:
            if p not in combined:
                combined.append(p)
                combined_extra.append(p)
            continue
        sk = schedule_key(p.schedule)
        if sk in sched_to_plan:
            existing = sched_to_plan[sk]
            if existing.source.startswith("RULE:"):
                existing.found_by_both = True
        else:
            sched_to_plan[sk] = p
            combined.append(p)
            combined_extra.append(p)

    return combined, combined_extra


# ---------------------------------------------------------------------------
# Main orchestrator: run_agent_recovery
# ---------------------------------------------------------------------------

def run_agent_recovery(
    factory: Factory,
    original_schedule: Schedule,
    event: DisruptionEvent,
    mode: Literal["live", "replay", "rule"],
    factory_hash: str,
    event_hash: str,
    llm_client: LLMClient | None = None,
    transcript_data: dict[str, Any] | None = None,
    runs_dir: Path | None = None,
    scenario_name: str = "scenario",
    prior_downtime: dict[str, list[tuple[int, int]]] | None = None,
) -> AgentRunResult:
    t0 = time.perf_counter()
    validate_event_for_factory(factory, event)

    grid_comp = compare_repair_strategies(
        factory, original_schedule, event, prior_downtime=prior_downtime
    )
    working_factory = grid_comp.factory_used
    context = grid_comp.context
    aborted_op_ids = grid_comp.aborted_op_ids
    affected_op_ids = grid_comp.affected_op_ids

    grid_plans: list[StrategyResult] = []
    directive_cache: dict[tuple, StrategyResult] = {}
    schedule_cache: dict[tuple, StrategyResult] = {}

    for idx, gp in enumerate(grid_comp.all_strategies, start=1):
        gp.plan_id = f"GRID-{idx:02d}"
        gp.source = "GRID"
        d = RepairDirective(
            sequencing=gp.sequencing,
            change_mode=gp.change_mode,
            allow_overtime=gp.allow_overtime,
            front_orders=list(gp.rush_first),
        )
        gp.directive = d
        directive_cache[d.canonical_key()] = gp
        if gp.accepted:
            s_k = schedule_key(gp.schedule)
            if s_k not in schedule_cache:
                schedule_cache[s_k] = gp
        grid_plans.append(gp)

    grid_pareto = filter_pareto_plans(grid_plans)
    base_directive_cache = dict(directive_cache)
    base_schedule_cache = dict(schedule_cache)
    all_plans: list[StrategyResult] = list(grid_plans)
    agent_extra_plans: list[StrategyResult] = []
    agent_turns: list[AgentTurnRecord] = []
    submitted_directive_keys: set[tuple] = set()
    failures: list[str] = []
    has_failed_or_fallback = False
    is_hybrid = False
    rule_turns: list[AgentTurnRecord] = []
    rule_extra_plans: list[StrategyResult] = []
    rule_submitted_keys: set[tuple] = set()
    combined_extra_plans: list[StrategyResult] = []

    if mode == "replay":
        if transcript_data is None:
            raise ValueError("REPLAY mode requires transcript_data")
        if transcript_data.get("factory_hash") != factory_hash:
            raise ValueError("REPLAY refused: factory.json hash differs from transcript")
        if transcript_data.get("event_hash") != event_hash:
            raise ValueError("REPLAY refused: event hash differs from transcript")

        is_hybrid = bool(transcript_data.get("hybrid", False))

        for turn in transcript_data.get("turns", []):
            r_num = int(turn["round_num"])
            a_name = turn["agent_name"]
            t_mode = turn.get("mode_used", "REPLAY")
            t_err = turn.get("error", "")
            if t_mode in ("FAILED_TURN", "RULE_BASED_FALLBACK"):
                has_failed_or_fallback = True
            if t_err:
                failures.append(f"Round {r_num} {a_name}: {t_err}")

            if t_mode == "FAILED_TURN":
                eval_list: list[StrategyResult] = []
                outcomes: list[TurnEvalOutcome] = []
            else:
                src_pref = ("RULE" if t_mode == "RULE_BASED_FALLBACK" else "LLM") if is_hybrid else ""
                id_pref = ("RULE" if t_mode == "RULE_BASED_FALLBACK" else "LLM") if is_hybrid else "AG"
                eval_list, outcomes, _ = _evaluate_raw_directives(
                    turn.get("directives_raw", []),
                    r_num, a_name, working_factory, original_schedule,
                    context, affected_op_ids, directive_cache, schedule_cache,
                    submitted_directive_keys, all_plans, agent_extra_plans,
                    source_prefix=src_pref, id_prefix=id_pref,
                )

            agent_turns.append(AgentTurnRecord(
                round_num=r_num,
                agent_name=a_name,
                mode_used=t_mode,
                critique_of_plan_id=turn.get("critique_of_plan_id", ""),
                critique=turn.get("critique", ""),
                directives_raw=turn.get("directives_raw", []),
                evaluated_plans=eval_list,
                eval_outcomes=outcomes,
                error=t_err,
            ))

        if is_hybrid:
            r_d_cache = dict(base_directive_cache)
            r_s_cache = dict(base_schedule_cache)
            r_all: list[StrategyResult] = list(grid_plans)
            for r_turn in transcript_data.get("rule_turns", []):
                r_num = int(r_turn["round_num"])
                a_name = r_turn["agent_name"]
                t_mode = r_turn.get("mode_used", "RULE_BASED")
                eval_list, outcomes, _ = _evaluate_raw_directives(
                    r_turn.get("directives_raw", []),
                    r_num, a_name, working_factory, original_schedule,
                    context, affected_op_ids, r_d_cache, r_s_cache,
                    rule_submitted_keys, r_all, rule_extra_plans,
                    source_prefix="RULE", id_prefix="RULE",
                )
                rule_turns.append(AgentTurnRecord(
                    round_num=r_num,
                    agent_name=a_name,
                    mode_used=t_mode,
                    critique_of_plan_id=r_turn.get("critique_of_plan_id", ""),
                    critique=r_turn.get("critique", ""),
                    directives_raw=r_turn.get("directives_raw", []),
                    evaluated_plans=eval_list,
                    eval_outcomes=outcomes,
                    error=r_turn.get("error", ""),
                ))
            all_plans, combined_extra_plans = _merge_hybrid_plans(
                grid_plans, rule_extra_plans, agent_extra_plans
            )

        final_pareto = filter_pareto_plans(all_plans)
        coord_raw = transcript_data.get("coordinator_choice")
        coordinator_choice = CoordinatorChoice.model_validate(coord_raw) if coord_raw else None
        coord_mode_used = transcript_data.get("coordinator_mode_used", "REPLAY")
        if coord_mode_used in ("FAILED_TURN", "RULE_BASED_FALLBACK"):
            has_failed_or_fallback = True
        overall_mode: RunMode = "REPLAY"

    elif mode == "rule":
        agent_turns, agent_extra_plans, submitted_directive_keys = _run_rule_pass(
            working_factory, original_schedule, context, affected_op_ids,
            grid_plans, base_directive_cache, base_schedule_cache,
            mode_label="RULE_BASED",
        )
        all_plans = list(grid_plans)
        for ep in agent_extra_plans:
            if ep not in all_plans:
                all_plans.append(ep)
        final_pareto = filter_pareto_plans(all_plans)
        coord_mode_used = "RULE_BASED"
        coordinator_choice = rule_based_coordinator(final_pareto) if final_pareto else None
        overall_mode = "RULE_BASED"

    else:
        live_active = True
        if llm_client is None:
            cfg = load_llm_config()
            if cfg is None:
                raise LLMError("LIVE mode requested but LLM_API_KEY is not configured")
            llm_client = LLMClient(cfg)

        used_live_success = False
        used_fallback = False
        used_failed_turn = False
        consecutive_transient = 0

        for round_num in (1, 2, 3):
            new_schedules_this_round = 0
            for agent_name in ("Delivery", "Stability", "Cost"):
                turn_mode = "RULE_BASED"
                turn_error = ""
                critique_id = ""
                critique_text = ""
                directives_raw: list[dict[str, Any]] = []

                if live_active and llm_client is not None:
                    sys_p, usr_p = build_agent_prompts(
                        agent_name, round_num, working_factory,
                        original_schedule, context, all_plans, agent_turns,
                        affected_op_ids=affected_op_ids,
                    )
                    valid_ids = {p.plan_id for p in all_plans}
                    envelope: AgentEnvelope | None = None

                    for env_attempt in range(2):
                        prompt_to_send = usr_p if env_attempt == 0 else (
                            f"{usr_p}\n\nYour previous envelope was invalid ({turn_error}). "
                            f"Fix the envelope and use a valid plan_id from valid_plan_ids."
                        )
                        try:
                            raw_json = llm_client.call_json(sys_p, prompt_to_send)
                            env_obj = AgentEnvelope.model_validate(raw_json)
                            if env_obj.critique_of_plan_id not in valid_ids:
                                raise ValueError(
                                    f"Unknown critique_of_plan_id '{env_obj.critique_of_plan_id}'"
                                )
                            envelope = env_obj
                            consecutive_transient = 0
                            break
                        except (LLMAuthOrModelError, LLMCallCapError) as exc:
                            turn_error = f"Immediate fallback ({exc})"
                            failures.append(f"Round {round_num} {agent_name}: {turn_error}")
                            live_active = False
                            used_fallback = True
                            has_failed_or_fallback = True
                            turn_mode = "RULE_BASED_FALLBACK"
                            break
                        except LLMTransientError as exc:
                            consecutive_transient += 1
                            turn_error = f"Transient error #{consecutive_transient}: {exc}"
                            failures.append(f"Round {round_num} {agent_name}: {turn_error}")
                            if consecutive_transient >= 2:
                                live_active = False
                                used_fallback = True
                                has_failed_or_fallback = True
                                turn_mode = "RULE_BASED_FALLBACK"
                            else:
                                used_failed_turn = True
                                has_failed_or_fallback = True
                                turn_mode = "FAILED_TURN"
                            break
                        except (LLMResponseError, ValidationError, ValueError) as exc:
                            turn_error = str(exc)
                            if env_attempt == 0:
                                continue
                            failures.append(f"Round {round_num} {agent_name}: FAILED_TURN ({turn_error})")
                            used_failed_turn = True
                            has_failed_or_fallback = True
                            turn_mode = "FAILED_TURN"
                            break

                    if envelope is not None:
                        turn_mode = "LIVE"
                        turn_error = ""
                        used_live_success = True
                        critique_id = envelope.critique_of_plan_id
                        critique_text = envelope.critique
                        directives_raw = envelope.directives
                    elif turn_mode == "RULE_BASED_FALLBACK":
                        prop = rule_based_propose(
                            agent_name, round_num, working_factory,
                            original_schedule, context, affected_op_ids, all_plans,
                        )
                        critique_id = prop.critique_of_plan_id
                        critique_text = prop.critique
                        directives_raw = [d.model_dump() for d in prop.directives]

                else:
                    if mode == "live":
                        turn_mode = "RULE_BASED_FALLBACK"
                        used_fallback = True
                        has_failed_or_fallback = True
                    prop = rule_based_propose(
                        agent_name, round_num, working_factory,
                        original_schedule, context, affected_op_ids, all_plans,
                    )
                    critique_id = prop.critique_of_plan_id
                    critique_text = prop.critique
                    directives_raw = [d.model_dump() for d in prop.directives]

                if turn_mode == "FAILED_TURN":
                    eval_list = []
                    outcomes = []
                else:
                    src_pref = "RULE" if turn_mode == "RULE_BASED_FALLBACK" else "LLM"
                    id_pref = "RULE" if turn_mode == "RULE_BASED_FALLBACK" else "LLM"
                    eval_list, outcomes, added = _evaluate_raw_directives(
                        directives_raw,
                        round_num, agent_name, working_factory, original_schedule,
                        context, affected_op_ids, directive_cache, schedule_cache,
                        submitted_directive_keys, all_plans, agent_extra_plans,
                        source_prefix=src_pref, id_prefix=id_pref,
                    )
                    new_schedules_this_round += added

                agent_turns.append(AgentTurnRecord(
                    round_num=round_num,
                    agent_name=agent_name,
                    mode_used=turn_mode,
                    critique_of_plan_id=critique_id,
                    critique=critique_text,
                    directives_raw=directives_raw,
                    evaluated_plans=eval_list,
                    eval_outcomes=outcomes,
                    error=turn_error,
                ))

            can_continue_live_round2 = (
                live_active
                and round_num < 2
                and llm_client is not None
                and llm_client.calls_used < llm_client.max_calls
            )
            if new_schedules_this_round == 0 and not can_continue_live_round2:
                break

        llm_only_all_plans = list(all_plans)
        if used_live_success or live_active:
            rule_turns, rule_extra_plans, rule_submitted_keys = _run_rule_pass(
                working_factory, original_schedule, context, affected_op_ids,
                grid_plans, base_directive_cache, base_schedule_cache,
                mode_label="RULE_BASED",
            )
            all_plans, combined_extra_plans = _merge_hybrid_plans(
                grid_plans, rule_extra_plans, agent_extra_plans
            )

        final_pareto = filter_pareto_plans(all_plans)

        # Coordinator selection (retry once on invalid reply)
        coordinator_choice = None
        coord_mode_used = "RULE_BASED"
        if live_active and llm_client is not None and final_pareto:
            coord_sys = (
                "You are the Coordinator in ReForge. Pick ONE plan_id from the final Pareto set. "
                "Return ONLY JSON: {\"recommended_plan_id\": \"...\", \"reason\": \"<no digits>\", \"trade_off\": \"...\"}. "
                "The reason field MUST NOT contain any digits (0-9)."
            )
            coord_usr = json.dumps({"pareto_plans": _common_plan_summary(final_pareto)}, ensure_ascii=False)
            pareto_ids = {p.plan_id for p in final_pareto}
            c_err = ""
            for c_attempt in range(2):
                c_prompt = coord_usr if c_attempt == 0 else (
                    f"{coord_usr}\n\nYour previous reply was invalid ({c_err}). "
                    f"Pick a plan_id from pareto_plans and ensure reason has NO digits."
                )
                try:
                    raw_c = llm_client.call_json(coord_sys, c_prompt)
                    c_obj = CoordinatorChoice.model_validate(raw_c)
                    if c_obj.recommended_plan_id not in pareto_ids:
                        raise ValueError(f"Unknown recommended_plan_id '{c_obj.recommended_plan_id}'")
                    coordinator_choice = c_obj
                    coord_mode_used = "LIVE"
                    used_live_success = True
                    break
                except (LLMAuthOrModelError, LLMCallCapError, LLMTransientError) as exc:
                    failures.append(f"Coordinator LIVE failed ({exc}); falling back to RULE_BASED_FALLBACK")
                    used_fallback = True
                    has_failed_or_fallback = True
                    coord_mode_used = "RULE_BASED_FALLBACK"
                    coordinator_choice = rule_based_coordinator(final_pareto)
                    break
                except (LLMResponseError, ValidationError, ValueError) as exc:
                    c_err = str(exc)
                    if c_attempt == 0:
                        continue
                    failures.append(f"Coordinator invalid reply after retry ({c_err}); falling back to RULE_BASED_FALLBACK")
                    used_fallback = True
                    has_failed_or_fallback = True
                    coord_mode_used = "RULE_BASED_FALLBACK"
                    coordinator_choice = rule_based_coordinator(final_pareto)
                    break
        elif final_pareto:
            if mode == "live":
                coord_mode_used = "RULE_BASED_FALLBACK"
                used_fallback = True
                has_failed_or_fallback = True
            else:
                coord_mode_used = "RULE_BASED"
            coordinator_choice = rule_based_coordinator(final_pareto)

        if used_live_success:
            is_hybrid = True
            if used_fallback or used_failed_turn:
                overall_mode = "MIXED"
            else:
                overall_mode = "HYBRID"
        else:
            is_hybrid = False
            if rule_turns:
                all_plans = llm_only_all_plans
                final_pareto = filter_pareto_plans(all_plans)
                rule_turns = []
                rule_extra_plans = []
                rule_submitted_keys = set()
                combined_extra_plans = []
                if final_pareto and coord_mode_used == "RULE_BASED_FALLBACK":
                    coordinator_choice = rule_based_coordinator(final_pareto)
            if used_fallback:
                overall_mode = "RULE_BASED_FALLBACK"
            else:
                overall_mode = "FAILED"

    rule_report: GroupReport | None = None
    llm_report: GroupReport | None = None
    combined_report: GroupReport | None = None

    if is_hybrid:
        llm_only_extra = [p for p in agent_extra_plans if p.source.startswith("LLM:")]
        llm_only_keys: set[tuple] = set()
        for t in agent_turns:
            if t.mode_used in ("LIVE", "REPLAY"):
                for d_raw in t.directives_raw:
                    try:
                        d_obj = RepairDirective.model_validate(d_raw)
                        llm_only_keys.add(("valid", d_obj.canonical_key()))
                    except ValidationError:
                        llm_only_keys.add(("invalid", json.dumps(d_raw, sort_keys=True)))

        rule_report = _build_group_report(
            len(rule_submitted_keys), rule_extra_plans, final_pareto,
            grid_plans, grid_pareto, working_factory, original_schedule,
            context, affected_op_ids, base_directive_cache, base_schedule_cache,
        )
        llm_report = _build_group_report(
            len(llm_only_keys), llm_only_extra, final_pareto,
            grid_plans, grid_pareto, working_factory, original_schedule,
            context, affected_op_ids, base_directive_cache, base_schedule_cache,
        )
        combined_unique_evals = len(rule_submitted_keys | submitted_directive_keys)
        combined_report = _build_group_report(
            combined_unique_evals, combined_extra_plans, final_pareto,
            grid_plans, grid_pareto, working_factory, original_schedule,
            context, affected_op_ids, base_directive_cache, base_schedule_cache,
        )
        unique_eval_count = combined_unique_evals
        agent_measures = ComparisonMeasures(
            new_non_grid_schedules=combined_report.new_non_grid_schedules,
            grid_pareto_dominated=combined_report.grid_pareto_dominated,
            new_pareto_points=combined_report.new_pareto_points,
        )
        random_measures = combined_report.random_measures
    else:
        unique_eval_count = len(submitted_directive_keys)
        agent_measures = compute_measures(grid_plans, grid_pareto, agent_extra_plans)
        random_measures = _run_random_baseline(
            unique_eval_count, working_factory, original_schedule, context,
            affected_op_ids, base_directive_cache, base_schedule_cache,
            grid_plans, grid_pareto,
        )

    elapsed = time.perf_counter() - t0
    calls_used = llm_client.calls_used if llm_client is not None else 0

    def _serialize_turns(turns_list: list[AgentTurnRecord]) -> list[dict[str, Any]]:
        return [
            {
                "round_num": t.round_num,
                "agent_name": t.agent_name,
                "mode_used": t.mode_used,
                "critique_of_plan_id": t.critique_of_plan_id,
                "critique": t.critique,
                "directives_raw": t.directives_raw,
                "error": t.error,
            }
            for t in turns_list
        ]

    transcript_path: Path | None = None
    if runs_dir is not None and mode != "replay":
        runs_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        transcript_path = runs_dir / f"{scenario_name}_{overall_mode.lower()}_{ts}.json"
        payload: dict[str, Any] = {
            "overall_mode": overall_mode,
            "hybrid": is_hybrid,
            "has_failed_or_fallback_turns": has_failed_or_fallback,
            "factory_hash": factory_hash,
            "event_hash": event_hash,
            "turns": _serialize_turns(agent_turns),
            "coordinator_choice": coordinator_choice.model_dump() if coordinator_choice else None,
            "coordinator_mode_used": coord_mode_used,
            "http_calls_used": calls_used,
        }
        if is_hybrid:
            payload["rule_turns"] = _serialize_turns(rule_turns)
        transcript_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    return AgentRunResult(
        overall_mode=overall_mode,
        factory_hash=factory_hash,
        event_hash=event_hash,
        factory_used=working_factory,
        context=context,
        aborted_op_ids=aborted_op_ids,
        affected_op_ids=affected_op_ids,
        grid_plans=grid_plans,
        grid_pareto=grid_pareto,
        agent_turns=agent_turns,
        all_plans=all_plans,
        final_pareto=final_pareto,
        coordinator_choice=coordinator_choice,
        coordinator_mode_used=coord_mode_used,
        unique_agent_evals=unique_eval_count,
        agent_measures=agent_measures,
        random_measures=random_measures,
        http_calls_used=calls_used,
        elapsed_seconds=elapsed,
        has_failed_or_fallback_turns=has_failed_or_fallback,
        failures=failures,
        transcript_path=transcript_path,
        is_hybrid=is_hybrid,
        rule_turns=rule_turns,
        rule_report=rule_report,
        llm_report=llm_report,
        combined_report=combined_report,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def select_latest_transcript(runs_dir: Path, scenario_stem: str) -> Path:
    """Pick the newest transcript for *scenario_stem* by filename timestamp, regardless of mode."""
    import re

    candidates = list(runs_dir.glob(f"{scenario_stem}_*.json"))
    if not candidates:
        raise FileNotFoundError(f"No transcript found for {scenario_stem}")

    ts_re = re.compile(r"_(\d{8}T\d{6}Z)\.json$")

    def _sort_key(p: Path) -> tuple[str, float, str]:
        m = ts_re.search(p.name)
        ts_str = m.group(1) if m else ""
        return (ts_str, p.stat().st_mtime, p.name)

    return max(candidates, key=_sort_key)


def main() -> None:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser(description="ReForge multi-agent recovery CLI")
    parser.add_argument("--scenario", required=True, help="Path to event JSON file")
    parser.add_argument("--mode", required=True, choices=["live", "replay", "rule"])
    parser.add_argument("--transcript", default=None, help="Transcript JSON path for --mode replay")
    parser.add_argument("--factory", default=None, help="Optional factory.json path")
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    factory_path = Path(args.factory) if args.factory else base_dir / "data" / "factory.json"
    scenario_path = Path(args.scenario)
    if not scenario_path.is_absolute() and not scenario_path.exists():
        scenario_path = base_dir / args.scenario

    factory = load_factory(factory_path)
    event = load_event(scenario_path)
    factory_hash = sha256_bytes(factory_path.read_bytes())
    event_hash = sha256_bytes(scenario_path.read_bytes())

    base_sched, skips, viols = schedule_factory(factory)
    if skips or viols:
        print("ERROR: baseline schedule invalid", file=sys.stderr)
        sys.exit(1)

    runs_dir = base_dir / "runs"
    transcript_data = None
    replayed_filename: str | None = None
    if args.mode == "replay":
        if args.transcript:
            t_path = Path(args.transcript)
        else:
            try:
                t_path = select_latest_transcript(runs_dir, scenario_path.stem)
            except FileNotFoundError:
                print(f"ERROR: no transcript found in {runs_dir} for {scenario_path.stem}", file=sys.stderr)
                sys.exit(1)
        replayed_filename = t_path.name
        transcript_data = json.loads(t_path.read_text(encoding="utf-8"))

    try:
        res = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode=args.mode,
            factory_hash=factory_hash,
            event_hash=event_hash,
            transcript_data=transcript_data,
            runs_dir=runs_dir,
            scenario_name=scenario_path.stem,
        )
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    stamp = res.overall_mode
    if res.has_failed_or_fallback_turns:
        stamp += " [CONTAINS FAILED/FALLBACK TURNS]"

    print("=" * 80)
    print(f"  REFORGE - MULTI-AGENT RECOVERY ({stamp})")
    print("=" * 80)
    print(f"  Scenario: {scenario_path.name} | HTTP calls: {res.http_calls_used} | Elapsed: {res.elapsed_seconds:.3f}s")
    if replayed_filename:
        print(f"  Transcript: {replayed_filename}")
    if res.failures:
        print("  Failures / Fallbacks:")
        for f in res.failures:
            print(f"    - {f}")

    print("\n[AGENT ROUNDS]")
    for t in res.agent_turns:
        print(f"  Round {t.round_num} | {t.agent_name:<9} [{t.mode_used}] | Critiques {t.critique_of_plan_id}: {t.critique}")
        if t.error:
            print(f"    Error: {t.error}")
        for eo in t.eval_outcomes:
            if eo.status == "DUPLICATE":
                st = f"DUPLICATE (matched {eo.ref_id})"
            elif eo.status == "DOMINATED":
                st = f"DOMINATED (by {eo.ref_id})"
            elif eo.status == "NEW":
                st = "NEW"
            else:
                st = f"REJECTED ({eo.reject_reason})"
            print(
                f"    -> {eo.plan_id}: {st} | metrics={eo.pareto_tuple} "
                f"| directive={json.dumps(eo.submitted_directive, ensure_ascii=False)}"
            )

    print("\n[FINAL PARETO SET]")
    for p in res.final_pareto:
        both_tag = " [BOTH]" if p.found_by_both else ""
        print(
            f"  {p.plan_id:<16} source={p.source + both_tag:<28} unsched={p.unscheduled_ops} "
            f"late_ord={p.late_orders} late_pen=INR {p.late_penalty:,} "
            f"ot_cost=INR {p.overtime_cost:,} changed={p.changed_assignments}"
        )

    print("\n[COORDINATOR RECOMMENDATION]")
    if res.coordinator_choice:
        print(f"  Mode     : {res.coordinator_mode_used}")
        print(f"  Pick     : {res.coordinator_choice.recommended_plan_id}")
        expl = compute_coordinator_explanation(
            res.coordinator_choice.recommended_plan_id, res.final_pareto
        )
        if expl:
            for c in expl["comparisons"]:
                u = c["unit"]
                val_s = f"{u}{c['value']:,}" if u else str(c["value"])
                if expl["alternative_count"] > 0:
                    d_best = c["delta_vs_best_alt"]
                    sign = "+" if d_best > 0 else ""
                    alt_s = f" | vs best alt ({c['best_alt_id']}={u}{c['best_alt_value']:,}): {sign}{d_best:,}"
                else:
                    alt_s = " | only final plan"
                print(f"  - {c['label']:<20}: {val_s:<12} [{c['rank']}]{alt_s}")

    def _stats(vals: list[int]) -> str:
        if not vals:
            return "0 / 0 / 0"
        return f"{min(vals)} / {statistics.median(vals):.1f} / {max(vals)}"

    if res.is_hybrid and res.rule_report and res.llm_report and res.combined_report:
        print("\n[HYBRID GROUP COMPARISON vs RANDOM BASELINE (seeds 0-19)]")
        for g_name, grp in (("RULE", res.rule_report), ("LLM", res.llm_report), ("COMBINED", res.combined_report)):
            r_pts = [m.new_pareto_points for m in grp.random_measures]
            r_new = [m.new_non_grid_schedules for m in grp.random_measures]
            print(
                f"  {g_name:<8} | evals={grp.unique_evals:<2} | new_sched={grp.new_non_grid_schedules:<2} "
                f"| new_pareto={grp.new_pareto_points:<2} | survived={grp.survived_in_final_pareto:<2} "
                f"| rnd_new_sched={_stats(r_new)} | rnd_new_pareto={_stats(r_pts)}"
            )
    else:
        print("\n[AGENT vs RANDOM BASELINE (seeds 0-19)]")
        am = res.agent_measures
        print(f"  Unique directive evaluations submitted by agents: {res.unique_agent_evals}")
        print(
            f"  Agents: new_non_grid_schedules={am.new_non_grid_schedules}, "
            f"grid_pareto_dominated={am.grid_pareto_dominated}, "
            f"new_pareto_points={am.new_pareto_points}"
        )

        r_new = [m.new_non_grid_schedules for m in res.random_measures]
        r_dom = [m.grid_pareto_dominated for m in res.random_measures]
        r_pts = [m.new_pareto_points for m in res.random_measures]
        print("  Random (min/median/max over 20 seeds):")
        print(f"    new_non_grid_schedules : {_stats(r_new)}")
        print(f"    grid_pareto_dominated  : {_stats(r_dom)}")
        print(f"    new_pareto_points      : {_stats(r_pts)}")

        if am.new_pareto_points == 0 and am.grid_pareto_dominated == 0:
            print("  Note: Agents added no Pareto improvement over the grid.")
        elif r_pts and statistics.median(r_pts) >= am.new_pareto_points and statistics.median(r_dom) >= am.grid_pareto_dominated:
            print("  Note: Random baseline did as well or better on median Pareto measures.")

    print("=" * 80)


if __name__ == "__main__":
    main()
