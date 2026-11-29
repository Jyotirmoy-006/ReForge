"""
ReForge – Metrics tests.
"""

from __future__ import annotations

import pytest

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
from tests.conftest import make_minimal_factory, make_minimal_valid_schedule


class TestMetricsOnTime:
    def test_complete_on_time_order(self):
        factory = make_minimal_factory()
        schedule = make_minimal_valid_schedule(factory)
        # Last op ends at 600; due_time=1200 → on time
        m = compute_metrics(factory, schedule)
        assert m.late_order_count == 0
        assert m.unscheduled_op_count == 0
        assert m.incomplete_orders == []
        assert "ORD-X" in m.complete_ontime_orders


class TestMetricsLate:
    def test_late_order_counted(self):
        factory = make_minimal_factory()
        # Set due_time to 599 → last op ends at 600 → 1 min late
        factory.orders[0] = factory.orders[0].model_copy(update={"due_time": 599})
        schedule = make_minimal_valid_schedule(factory)
        m = compute_metrics(factory, schedule)
        assert m.late_order_count == 1
        assert m.late_minutes_by_order["ORD-X"] == 1
        # 1 min late → ceil(1/60) = 1 hour → penalty = 1 * 1000 = 1000
        assert m.total_late_penalty == 1000

    def test_late_penalty_per_started_hour(self):
        """Penalty = ceil(late_minutes / 60) * late_penalty_per_hour."""
        factory = make_minimal_factory()
        # Last op ends at 600; set due_time to 540 → 60 min late
        factory.orders[0] = factory.orders[0].model_copy(update={"due_time": 540})
        schedule = make_minimal_valid_schedule(factory)
        m = compute_metrics(factory, schedule)
        # 60 min late → ceil(60/60) = 1 hour → penalty = 1 * 1000
        assert m.total_late_penalty == 1000

    def test_late_penalty_61_minutes(self):
        """61 minutes late → ceil(61/60) = 2 started hours → 2 * penalty_rate."""
        factory = make_minimal_factory()
        # Last op ends at 600; due_time = 539 → 61 min late
        factory.orders[0] = factory.orders[0].model_copy(update={"due_time": 539})
        schedule = make_minimal_valid_schedule(factory)
        m = compute_metrics(factory, schedule)
        assert m.late_minutes_by_order["ORD-X"] == 61
        assert m.total_late_penalty == 2 * 1000


class TestMetricsIncomplete:
    def test_incomplete_order_not_counted_as_late(self):
        factory = make_minimal_factory()
        # Schedule only one of the two ops
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            # OP-X-B missing
        ])
        m = compute_metrics(factory, schedule)
        assert "ORD-X" in m.incomplete_orders
        assert m.late_order_count == 0  # incomplete, not late
        assert m.unscheduled_op_count == 1


class TestMetricsOvertime:
    def test_overtime_minutes_computed(self):
        """Overtime minutes = minutes in [reg_end, ot_end) window."""
        factory = Factory(
            machines=[Machine(id="M1", name="M", capabilities=["CNC"])],
            workers=[
                Worker(id="W1", name="W", skills=["CNC"],
                       available_days=[1], overtime_rate=300,
                       max_overtime_per_day=120),
            ],
            materials=[],
            orders=[Order(
                id="ORD-OT2", product="P", due_time=2000, priority=1,
                late_penalty_per_hour=100,
                operations=[
                    OperationSpec(id="OP-OT2-A", required_capability="CNC",
                                  required_skill="CNC", duration=120),
                ],
            )],
        )
        # start=960 (16:00), end=1080 (18:00) → 120 OT minutes
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-OT2-A", machine_id="M1", worker_id="W1",
                       start=960, end=1080),
        ])
        m = compute_metrics(factory, schedule)
        assert m.overtime_minutes_by_worker.get("W1", 0) == 120
        assert m.total_overtime_minutes == 120
        # ceil(120/60) * 300 = 2 * 300 = 600
        assert m.overtime_cost_by_worker.get("W1", 0) == 600
        assert m.total_overtime_cost == 600

    def test_overtime_cost_rounded_up_per_worker(self):
        """OT cost is prorated by minute and rounded up once per worker: (mins * rate + 59) // 60."""
        factory = Factory(
            machines=[Machine(id="M1", name="M", capabilities=["CNC"])],
            workers=[
                Worker(id="W1", name="W", skills=["CNC"],
                       available_days=[1], overtime_rate=300,
                       max_overtime_per_day=120),
            ],
            materials=[],
            orders=[Order(
                id="ORD-OT3", product="P", due_time=2000, priority=1,
                late_penalty_per_hour=100,
                operations=[
                    OperationSpec(id="OP-OT3-A", required_capability="CNC",
                                  required_skill="CNC", duration=61),
                ],
            )],
        )
        # start=960 (16:00), end=1021 → 61 OT minutes → (61*300 + 59) // 60 = 305
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-OT3-A", machine_id="M1", worker_id="W1",
                       start=960, end=1021),
        ])
        m = compute_metrics(factory, schedule)
        assert m.overtime_minutes_by_worker["W1"] == 61
        assert m.overtime_cost_by_worker["W1"] == 305

    def test_overtime_cost_rounded_once_across_multiple_days(self):
        """Worker OT across multiple days is summed first, then rounded up once."""
        factory = Factory(
            machines=[Machine(id="M1", name="M", capabilities=["CNC"])],
            workers=[
                Worker(id="W1", name="W", skills=["CNC"],
                       available_days=[1, 2], overtime_rate=300,
                       max_overtime_per_day=120),
            ],
            materials=[],
            orders=[Order(
                id="ORD-OT4", product="P", due_time=4000, priority=1,
                late_penalty_per_hour=100,
                operations=[
                    OperationSpec(id="OP-OT4-A", required_capability="CNC",
                                  required_skill="CNC", duration=30),
                    OperationSpec(id="OP-OT4-B", required_capability="CNC",
                                  required_skill="CNC", duration=31),
                ],
            )],
        )
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-OT4-A", machine_id="M1", worker_id="W1",
                       start=960, end=990),       # Day 1: 30 OT min
            Assignment(operation_id="OP-OT4-B", machine_id="M1", worker_id="W1",
                       start=2400, end=2431),     # Day 2: 31 OT min
        ])
        m = compute_metrics(factory, schedule)
        assert m.overtime_minutes_by_worker["W1"] == 61
        assert m.overtime_cost_by_worker["W1"] == 305  # NOT 150 + 155 or 300 + 300
