"""
ReForge – Diagnostic stress script.

For each machine and each of Days 1-3, makes that machine unavailable for
the whole day, runs the baseline scheduler from scratch (no overtime),
validates with the independent checker, verifies nothing uses the blocked
machine on that day, and reports: late orders, total late minutes, and
unscheduled operations.

Usage (from backend/):
    python scripts/stress.py
"""

from __future__ import annotations

import sys
from pathlib import Path

from reforge import ensure_utf8_stdio
from reforge.loader import load_factory
from reforge.metrics import compute_metrics
from reforge.models import (
    DAY_START_OFFSET,
    MINUTES_PER_DAY,
    OT_END_OFFSET,
    day_of,
)
from reforge.scheduler import schedule_factory


def main() -> None:
    ensure_utf8_stdio()
    data_path = Path(__file__).resolve().parent.parent / "data" / "factory.json"
    factory = load_factory(data_path)

    print("REFORGE - MACHINE LOSS STRESS DIAGNOSTIC (Days 1-3, no overtime)")
    print("=" * 72)
    print(f"{'Machine':<10} {'Day':>3} {'LateOrders':>11} {'TotalLateMin':>13} {'UnschedOps':>11}  Check")
    print("-" * 72)

    for machine in factory.machines:
        for day in (1, 2, 3):
            base = (day - 1) * MINUTES_PER_DAY
            blocked = {
                machine.id: [(base + DAY_START_OFFSET, base + OT_END_OFFSET)]
            }
            schedule, _, violations = schedule_factory(
                factory, blocked_machine_intervals=blocked
            )

            # Verify nothing uses the blocked machine on the blocked day
            bad_use = [
                a for a in schedule.assignments
                if a.machine_id == machine.id and day_of(a.start) == day
            ]
            if bad_use:
                print(
                    f"ERROR: {machine.id} used on blocked day {day}: {bad_use}",
                    file=sys.stderr,
                )
                sys.exit(1)

            # Only UNSCHEDULED_OPERATION violations are acceptable in stress runs
            non_unsched = [v for v in violations if v.code != "UNSCHEDULED_OPERATION"]
            if non_unsched:
                print(
                    f"ERROR: unexpected checker violations for {machine.id} Day {day}: "
                    f"{non_unsched}",
                    file=sys.stderr,
                )
                sys.exit(1)

            metrics = compute_metrics(factory, schedule)
            print(
                f"{machine.id:<10} {day:>3} {metrics.late_order_count:>11} "
                f"{metrics.total_late_minutes:>13} {metrics.unscheduled_op_count:>11}  OK"
            )

    print("=" * 72)
    print("Note: A late/unscheduled result only shows this greedy scheduler could not")
    print("recover without overtime; it does not prove no on-time schedule exists.")


if __name__ == "__main__":
    main()
