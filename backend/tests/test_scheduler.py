"""
ReForge – Scheduler tests.

Tests:
  - Determinism test (same input → same schedule twice)
  - Baseline on factory.json: 0 violations, 0 late orders, 0 overtime
  - Scheduler places all ops in a simple single-order factory
"""

from __future__ import annotations

from pathlib import Path

import pytest

from reforge.loader import load_factory
from reforge.scheduler import schedule_factory
from reforge.checker import check
from reforge.metrics import compute_metrics
from reforge.models import (
    Assignment,
    Factory,
    Machine,
    Material,
    MaterialRequirement,
    OperationSpec,
    Order,
    Schedule,
    Worker,
)
from tests.conftest import make_minimal_factory


FACTORY_JSON = Path(__file__).parent.parent / "data" / "factory.json"


class TestSchedulerDeterminism:
    def test_same_output_on_repeated_calls(self):
        """Running the scheduler twice on the same factory produces identical schedules."""
        factory = make_minimal_factory()
        schedule1, skips1, viols1 = schedule_factory(factory)
        schedule2, skips2, viols2 = schedule_factory(factory)

        # Same assignments in same order
        assert len(schedule1.assignments) == len(schedule2.assignments)
        for a1, a2 in zip(schedule1.assignments, schedule2.assignments):
            assert a1 == a2, f"Mismatch: {a1} vs {a2}"

        # Same skip reasons
        assert skips1 == skips2


class TestBaselineOnFactoryJson:
    def test_no_violations(self):
        """Baseline scheduler on factory.json produces 0 checker violations."""
        factory = load_factory(FACTORY_JSON)
        schedule, skips, violations = schedule_factory(factory)
        assert violations == [], (
            f"Expected 0 violations, got {len(violations)}:\n"
            + "\n".join(f"  [{v.code}] {v.message}" for v in violations)
        )

    def test_no_late_orders(self):
        """Baseline scheduler on factory.json produces 0 late orders."""
        factory = load_factory(FACTORY_JSON)
        schedule, skips, violations = schedule_factory(factory)
        metrics = compute_metrics(factory, schedule)
        assert metrics.late_order_count == 0, (
            f"Expected 0 late orders, got {metrics.late_order_count}: "
            f"{metrics.complete_late_orders}"
        )

    def test_no_overtime(self):
        """Baseline scheduler uses no overtime."""
        factory = load_factory(FACTORY_JSON)
        schedule, skips, violations = schedule_factory(factory)
        metrics = compute_metrics(factory, schedule)
        assert metrics.total_overtime_minutes == 0, (
            f"Expected 0 OT minutes, got {metrics.total_overtime_minutes}"
        )

    def test_all_operations_scheduled(self):
        """Baseline scheduler schedules every operation."""
        factory = load_factory(FACTORY_JSON)
        schedule, skips, violations = schedule_factory(factory)
        assert skips == [], (
            f"Expected no skips, got {len(skips)}:\n"
            + "\n".join(f"  {s}" for s in skips)
        )
        metrics = compute_metrics(factory, schedule)
        assert metrics.unscheduled_op_count == 0


class TestSchedulerSimple:
    def test_schedules_single_order_two_ops(self):
        """Scheduler places both ops of a simple single-order factory."""
        factory = make_minimal_factory()
        schedule, skips, violations = schedule_factory(factory)
        assert skips == []
        assert violations == []
        scheduled_op_ids = {a.operation_id for a in schedule.assignments}
        assert "OP-X-A" in scheduled_op_ids
        assert "OP-X-B" in scheduled_op_ids

    def test_precedence_respected_by_scheduler(self):
        """Successor operation always starts >= predecessor end."""
        factory = load_factory(FACTORY_JSON)
        schedule, _, _ = schedule_factory(factory)
        asgn_map = {a.operation_id: a for a in schedule.assignments}
        for order in factory.orders:
            for i in range(1, len(order.operations)):
                pred = order.operations[i - 1]
                succ = order.operations[i]
                if pred.id in asgn_map and succ.id in asgn_map:
                    assert asgn_map[succ.id].start >= asgn_map[pred.id].end, (
                        f"Order {order.id}: {succ.id}.start={asgn_map[succ.id].start} "
                        f"< {pred.id}.end={asgn_map[pred.id].end}"
                    )

    def test_no_overtime_in_baseline(self):
        """Baseline scheduler places all operations within regular hours only."""
        factory = load_factory(FACTORY_JSON)
        schedule, _, _ = schedule_factory(factory)
        from reforge.models import REG_END_OFFSET, DAY_START_OFFSET, MINUTES_PER_DAY, day_of
        for asgn in schedule.assignments:
            d = day_of(asgn.start)
            base = (d - 1) * MINUTES_PER_DAY
            reg_end = base + REG_END_OFFSET
            assert asgn.end <= reg_end, (
                f"Op {asgn.operation_id} ends at {asgn.end}, "
                f"after reg end {reg_end} on day {d}"
            )


class TestSchedulerSlotSearch:
    def test_machine_free_before_worker_hand_calculated(self):
        """
        M2 (WELD) + W1 (CNC, WELD) run OP-1 at [480, 540).
        OP-2 needs M1 (CNC) + W1 (CNC). M1 is free at 480, W1 is busy [480, 540)
        and free at 540. Scheduler must keep searching and place OP-2 at [540, 600).
        """
        factory = Factory(
            machines=[
                Machine(id="M1", name="CNC", capabilities=["CNC"]),
                Machine(id="M2", name="Weld", capabilities=["WELD"]),
            ],
            workers=[
                Worker(
                    id="W1", name="Multi", skills=["CNC", "WELD"],
                    available_days=[1], overtime_rate=300,
                ),
            ],
            materials=[],
            orders=[
                Order(
                    id="ORD-1", product="P1", due_time=600, priority=1,
                    late_penalty_per_hour=100,
                    operations=[
                        OperationSpec(id="OP-1", required_capability="WELD",
                                      required_skill="WELD", duration=60),
                    ],
                ),
                Order(
                    id="ORD-2", product="P2", due_time=900, priority=1,
                    late_penalty_per_hour=100,
                    operations=[
                        OperationSpec(id="OP-2", required_capability="CNC",
                                      required_skill="CNC", duration=60),
                    ],
                ),
            ],
        )
        schedule, skips, violations = schedule_factory(factory)
        assert skips == []
        assert violations == []
        by_op = {a.operation_id: a for a in schedule.assignments}
        assert by_op["OP-1"] == Assignment(
            operation_id="OP-1", machine_id="M2", worker_id="W1", start=480, end=540
        )
        assert by_op["OP-2"] == Assignment(
            operation_id="OP-2", machine_id="M1", worker_id="W1", start=540, end=600
        )

    def test_material_delivery_delays_earliest_start(self):
        """
        M1 and W1 are free at 480, but MAT-X has initial_stock=0 and delivery
        at arrival=600. Scheduler must delay OP-1 start to 600 -> [600, 660).
        """
        from reforge.models import Delivery
        factory = Factory(
            machines=[Machine(id="M1", name="CNC", capabilities=["CNC"])],
            workers=[
                Worker(id="W1", name="W1", skills=["CNC"],
                       available_days=[1], overtime_rate=300),
            ],
            materials=[
                Material(
                    id="MAT-X", name="Mat X", unit="u",
                    initial_stock=0,
                    deliveries=[Delivery(arrival=600, quantity=5)],
                ),
            ],
            orders=[
                Order(
                    id="ORD-1", product="P1", due_time=960, priority=1,
                    late_penalty_per_hour=100,
                    material_requirements=[MaterialRequirement(material_id="MAT-X", quantity=5)],
                    operations=[
                        OperationSpec(id="OP-1", required_capability="CNC",
                                      required_skill="CNC", duration=60),
                    ],
                ),
            ],
        )
        schedule, skips, violations = schedule_factory(factory)
        assert skips == []
        assert violations == []
        assert len(schedule.assignments) == 1
        assert schedule.assignments[0] == Assignment(
            operation_id="OP-1", machine_id="M1", worker_id="W1", start=600, end=660
        )

    def test_fills_gap_between_existing_assignments(self):
        """
        M1 is blocked at [480, 540) and [600, 960). A 60-min op must fit in
        the gap [540, 600).
        """
        factory = Factory(
            machines=[Machine(id="M1", name="CNC", capabilities=["CNC"])],
            workers=[
                Worker(id="W1", name="W1", skills=["CNC"],
                       available_days=[1], overtime_rate=300),
            ],
            materials=[],
            orders=[
                Order(
                    id="ORD-1", product="P1", due_time=960, priority=1,
                    late_penalty_per_hour=100,
                    operations=[
                        OperationSpec(id="OP-1", required_capability="CNC",
                                      required_skill="CNC", duration=60),
                    ],
                ),
            ],
        )
        blocked = {"M1": [(480, 540), (600, 960)]}
        schedule, skips, violations = schedule_factory(
            factory, blocked_machine_intervals=blocked
        )
        assert skips == []
        assert violations == []
        assert schedule.assignments[0].start == 540
        assert schedule.assignments[0].end == 600
