"""
ReForge – Disruption recovery CLI.

Usage (from backend/):
    python -m reforge.recover --scenario data/events/S1.json

Shows:
  1. The disruption event and recovery timestamp (now)
  2. Aborted and affected operations
  3. Every strategy's metrics and accept/reject status
  4. Pareto-optimal recovery plans with their changed assignments (and rush ops separately)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from reforge import ensure_utf8_stdio
from reforge.loader import load_event, load_factory
from reforge.models import (
    MINUTES_PER_DAY,
    MachineBreakdown,
    RushOrder,
)
from reforge.repair import compare_repair_strategies
from reforge.scheduler import schedule_factory


def _fmt_time(t: int) -> str:
    d = t // MINUTES_PER_DAY + 1
    m = t % MINUTES_PER_DAY
    return f"Day {d} {m // 60:02d}:{m % 60:02d}"


def main() -> None:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser(description="ReForge disruption recovery CLI")
    parser.add_argument(
        "--scenario",
        required=True,
        help="Path to event JSON file (e.g. data/events/S1.json)",
    )
    parser.add_argument(
        "--factory",
        default=None,
        help="Optional path to factory.json (defaults to backend/data/factory.json)",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    factory_path = Path(args.factory) if args.factory else base_dir / "data" / "factory.json"
    scenario_path = Path(args.scenario)
    if not scenario_path.is_absolute() and not scenario_path.exists():
        scenario_path = base_dir / args.scenario

    factory = load_factory(factory_path)
    event = load_event(scenario_path)

    baseline_schedule, skips, viols = schedule_factory(factory)
    if skips or viols:
        print("ERROR: baseline schedule is invalid or incomplete", file=sys.stderr)
        sys.exit(1)

    result = compare_repair_strategies(factory, baseline_schedule, event)

    print("=" * 80)
    print("  REFORGE - DISRUPTION RECOVERY REPORT")
    print("=" * 80)

    print("\n[EVENT]")
    if isinstance(event, MachineBreakdown):
        print(
            f"  MachineBreakdown: machine={event.machine_id}, "
            f"downtime=[{_fmt_time(event.start)} -> {_fmt_time(event.end)}] "
            f"({event.start}..{event.end}), now={_fmt_time(result.context.now)} ({result.context.now})"
        )
    elif isinstance(event, RushOrder):
        print(
            f"  RushOrder: order={event.order.id} ({event.order.product}), "
            f"arrival={_fmt_time(event.arrival)} ({event.arrival}), "
            f"due={_fmt_time(event.order.due_time)} ({event.order.due_time}), "
            f"priority={event.order.priority}, penalty=INR {event.order.late_penalty_per_hour}/hr"
        )

    print("\n[CONTEXT]")
    print(f"  Frozen assignments : {len(result.context.frozen_assignments)}")
    print(f"  Aborted operations : {result.aborted_op_ids if result.aborted_op_ids else 'None'}")
    print(f"  Affected operations: {sorted(result.affected_op_ids) if result.affected_op_ids else 'None'}")

    print("\n[ALL STRATEGIES]")
    print(
        f"  {'Strategy':<34} {'Status':<10} {'Unsched':>7} {'LateOrd':>7} "
        f"{'LateMin':>7} {'LatePen':>9} {'OTCost':>7} {'Changed':>7}  Note"
    )
    print("  " + "-" * 106)
    for r in result.all_strategies:
        status = "ACCEPT" if r.accepted else "REJECT"
        if r.accepted and r.incomplete:
            status = "INCOMPLETE"
        note = r.reject_reason if r.reject_reason else ("INCOMPLETE" if r.incomplete else "OK")
        print(
            f"  {r.label:<34} {status:<10} {r.unscheduled_ops:>7} {r.late_orders:>7} "
            f"{r.late_minutes:>7} {r.late_penalty:>9} {r.overtime_cost:>7} {r.changed_assignments:>7}  {note}"
        )

    print("\n[PARETO-OPTIMAL PLANS]")
    if not result.pareto_plans:
        print("  No valid recovery plan found.")
    else:
        if len(result.pareto_plans) == 1:
            print("  Only 1 Pareto-optimal plan remains.")
        orig_map = {a.operation_id: a for a in baseline_schedule.assignments}
        for idx, p in enumerate(result.pareto_plans, start=1):
            print(
                f"\n  Option {idx}: {p.label}"
                f"  | unsched={p.unscheduled_ops}, late_orders={p.late_orders}, "
                f"late_min={p.late_minutes}, late_penalty=INR {p.late_penalty:,}, "
                f"ot_cost=INR {p.overtime_cost:,}, changed={p.changed_assignments}"
                + (" [INCOMPLETE]" if p.incomplete else "")
            )
            new_map = {a.operation_id: a for a in p.schedule.assignments}
            if p.changed_op_ids:
                print("    Changed assignments:")
                for oid in p.changed_op_ids:
                    oa = orig_map[oid]
                    na = new_map.get(oid)
                    if na is None:
                        print(f"      {oid}: {oa.machine_id}/{oa.worker_id} [{_fmt_time(oa.start)}->{_fmt_time(oa.end)}] -> UNSCHEDULED")
                    else:
                        print(
                            f"      {oid}: {oa.machine_id}/{oa.worker_id} [{_fmt_time(oa.start)}->{_fmt_time(oa.end)}] "
                            f"-> {na.machine_id}/{na.worker_id} [{_fmt_time(na.start)}->{_fmt_time(na.end)}]"
                        )
            else:
                print("    Changed assignments: None")
            if p.new_rush_op_ids:
                print("    New rush operations:")
                for oid in p.new_rush_op_ids:
                    na = new_map[oid]
                    print(
                        f"      {oid}: {na.machine_id}/{na.worker_id} "
                        f"[{_fmt_time(na.start)}->{_fmt_time(na.end)}]"
                    )

    print("\n" + "=" * 80)


if __name__ == "__main__":
    main()
