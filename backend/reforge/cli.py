"""
ReForge – CLI entry point.

Usage (from the backend/ directory):
    python -m reforge.cli

Outputs:
  1. Schedule by machine (sorted by start time)
  2. Violations (from independent checker)
  3. Metrics summary
  4. Machine utilisation per day
  5. Minimum slack per order (due_time - last_op_end)
"""

from __future__ import annotations

import sys
from collections import defaultdict
from pathlib import Path

from reforge import ensure_utf8_stdio
from reforge.loader import load_factory
from reforge.scheduler import schedule_factory
from reforge.metrics import compute_metrics
from reforge.models import (
    DAY_START_OFFSET,
    REG_END_OFFSET,
    OT_END_OFFSET,
    MINUTES_PER_DAY,
    HORIZON_DAYS,
    day_of,
)


def _fmt_time(t: int) -> str:
    """Format absolute minutes as 'Day D HH:MM'."""
    d = (t // MINUTES_PER_DAY) + 1
    mins = t % MINUTES_PER_DAY
    return f"Day {d} {mins // 60:02d}:{mins % 60:02d}"


def _sep(char: str = "─", width: int = 72) -> str:
    return char * width


def main() -> None:
    ensure_utf8_stdio()
    data_path = Path(__file__).parent.parent / "data" / "factory.json"
    if not data_path.exists():
        print(f"ERROR: factory.json not found at {data_path}", file=sys.stderr)
        sys.exit(1)

    factory = load_factory(data_path)
    schedule, skip_reasons, violations = schedule_factory(factory)
    metrics = compute_metrics(factory, schedule)

    # ---- Build lookup maps ----
    machine_map = {m.id: m for m in factory.machines}
    worker_map = {w.id: w for w in factory.workers}
    op_map = {}
    order_map = {}
    for order in factory.orders:
        order_map[order.id] = order
        for op in order.operations:
            op_map[op.id] = (order, op)

    print(_sep("═"))
    print("  REFORGE – BASELINE SCHEDULE REPORT")
    print(_sep("═"))

    # =========================================================
    # 1. Schedule by machine
    # =========================================================
    print("\n📋  SCHEDULE BY MACHINE\n" + _sep())

    by_machine: dict[str, list] = defaultdict(list)
    for asgn in schedule.assignments:
        by_machine[asgn.machine_id].append(asgn)

    for mid in sorted(by_machine.keys()):
        mname = machine_map[mid].name
        print(f"\n  🔧 {mid} – {mname}")
        for asgn in sorted(by_machine[mid], key=lambda a: a.start):
            order, op = op_map[asgn.operation_id]
            wname = worker_map[asgn.worker_id].name
            print(
                f"    [{_fmt_time(asgn.start)} → {_fmt_time(asgn.end)}]  "
                f"Op {asgn.operation_id:12s}  Order {order.id}  "
                f"Worker {asgn.worker_id} ({wname})"
            )

    # =========================================================
    # 2. Skip reasons
    # =========================================================
    if skip_reasons:
        print("\n⚠️   UNSCHEDULED OPERATIONS (scheduler could not place)\n" + _sep())
        for sr in skip_reasons:
            print(f"  Op {sr.operation_id:12s} (Order {sr.order_id}): {sr.reason}")

    # =========================================================
    # 3. Violations
    # =========================================================
    print("\n🚦  VIOLATIONS\n" + _sep())
    if violations:
        for v in violations:
            print(f"  [{v.code}] {v.message}")
            if v.affected_ids:
                print(f"    Affected: {', '.join(v.affected_ids)}")
    else:
        print("  ✅ No violations – schedule is fully valid.")

    # =========================================================
    # 4. Metrics
    # =========================================================
    print("\n📊  METRICS\n" + _sep())
    print(f"  Complete on-time orders  : {len(metrics.complete_ontime_orders)}")
    print(f"  Complete late orders     : {metrics.late_order_count}")
    print(f"  Incomplete orders        : {len(metrics.incomplete_orders)}")
    print(f"  Unscheduled operations   : {metrics.unscheduled_op_count}")
    print(f"  Total late minutes       : {metrics.total_late_minutes}")
    print(f"  Total late penalty (INR) : ₹{metrics.total_late_penalty:,}")
    print(f"  Total overtime minutes   : {metrics.total_overtime_minutes}")
    print(f"  Total overtime cost (INR): ₹{metrics.total_overtime_cost:,}")

    if metrics.late_minutes_by_order:
        print("\n  Late order detail:")
        for oid, late_m in metrics.late_minutes_by_order.items():
            if late_m > 0:
                print(f"    {oid}: {late_m} min late")

    if metrics.overtime_minutes_by_worker:
        print("\n  Overtime by worker:")
        for wid, ot_m in metrics.overtime_minutes_by_worker.items():
            cost = metrics.overtime_cost_by_worker.get(wid, 0)
            wname = worker_map[wid].name
            print(f"    {wid} ({wname}): {ot_m} min  ₹{cost:,}")

    if metrics.incomplete_orders:
        print(f"\n  Incomplete orders: {', '.join(metrics.incomplete_orders)}")

    # =========================================================
    # 5. Machine utilisation per day
    # =========================================================
    print("\n📈  MACHINE UTILISATION PER DAY\n" + _sep())
    # Regular window is 480 minutes per day
    reg_window_len = REG_END_OFFSET - DAY_START_OFFSET  # 480

    # Build per-machine, per-day busy minutes
    util: dict[str, dict[int, int]] = {m.id: defaultdict(int) for m in factory.machines}
    for asgn in schedule.assignments:
        d = day_of(asgn.start)
        base = (d - 1) * MINUTES_PER_DAY
        reg_start = base + DAY_START_OFFSET
        reg_end_abs = base + REG_END_OFFSET
        busy_in_reg = max(0, min(asgn.end, reg_end_abs) - max(asgn.start, reg_start))
        util[asgn.machine_id][d] += busy_in_reg

    header = "  Machine     " + "".join(f"  Day{d:1d}" for d in range(1, HORIZON_DAYS + 1))
    print(header)
    print("  " + "-" * (len(header) - 2))
    for mid in sorted(util.keys()):
        row = f"  {mid} ({machine_map[mid].name[:12]:12s})"
        for d in range(1, HORIZON_DAYS + 1):
            busy = util[mid][d]
            pct = busy * 100 // reg_window_len
            row += f"  {pct:3d}%"
        print(row)

    days_1_3_busy = sum(util[mid][d] for mid in util for d in (1, 2, 3))
    days_1_3_cap = len(util) * 3 * reg_window_len
    print(
        f"\n  Combined Days 1-3 regular-time utilisation: "
        f"{days_1_3_busy}/{days_1_3_cap} min ({days_1_3_busy * 100 / days_1_3_cap:.1f}%)"
    )

    # =========================================================
    # 6. Minimum slack per order
    # =========================================================
    print("\n⏱️   ORDER SLACK (due_time - last_op_end)\n" + _sep())

    asgn_end_map: dict[str, int] = {}
    for asgn in schedule.assignments:
        asgn_end_map[asgn.operation_id] = asgn.end

    print(f"  {'Order':<10} {'Product':<22} {'Due':>10} {'Last end':>10} {'Slack':>8}  Status")
    print("  " + "-" * 68)
    for order in sorted(factory.orders, key=lambda o: o.due_time):
        last_op = order.operations[-1]
        if order.id in metrics.incomplete_orders:
            status = "INCOMPLETE"
            last_end_str = "—"
            slack_str = "—"
        elif last_op.id in asgn_end_map:
            last_end = asgn_end_map[last_op.id]
            slack = order.due_time - last_end
            last_end_str = str(last_end)
            slack_str = str(slack)
            status = "LATE" if slack < 0 else "ON TIME"
        else:
            status = "INCOMPLETE"
            last_end_str = "—"
            slack_str = "—"

        print(
            f"  {order.id:<10} {order.product:<22} {order.due_time:>10} "
            f"{last_end_str:>10} {slack_str:>8}  {status}"
        )

    print("\n" + _sep("═"))
    print("  END OF REPORT")
    print(_sep("═"))


if __name__ == "__main__":
    main()
