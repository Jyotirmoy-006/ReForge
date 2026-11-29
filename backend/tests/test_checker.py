"""
ReForge – Checker tests.

Coverage:
  Every violation code (13 codes) has at least one test asserting the exact code.
  Boundary tests as required.
"""

from __future__ import annotations

import pytest

from reforge.checker import check
from reforge.models import (
    Assignment,
    Delivery,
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


# ---------------------------------------------------------------------------
# Helper: assert that exactly one violation code matches
# ---------------------------------------------------------------------------

def codes(violations) -> list[str]:
    return [v.code for v in violations]


def has_code(violations, code: str) -> bool:
    return any(v.code == code for v in violations)


# ---------------------------------------------------------------------------
# Baseline: valid schedule produces no violations
# ---------------------------------------------------------------------------

class TestNoViolations:
    def test_valid_schedule_has_no_violations(self):
        factory = make_minimal_factory()
        schedule = make_minimal_valid_schedule(factory)
        viols = check(factory, schedule)
        assert viols == [], f"Expected no violations, got: {viols}"


# ---------------------------------------------------------------------------
# UNKNOWN_REFERENCE
# ---------------------------------------------------------------------------

class TestUnknownReference:
    def test_unknown_operation_id(self):
        factory = make_minimal_factory()
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-DOES-NOT-EXIST",
                       machine_id="M1", worker_id="W1",
                       start=480, end=540),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "UNKNOWN_REFERENCE")

    def test_unknown_machine_id(self):
        factory = make_minimal_factory()
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A",
                       machine_id="M-GHOST", worker_id="W1",
                       start=480, end=540),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "UNKNOWN_REFERENCE")

    def test_unknown_worker_id(self):
        factory = make_minimal_factory()
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A",
                       machine_id="M1", worker_id="W-GHOST",
                       start=480, end=540),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "UNKNOWN_REFERENCE")


# ---------------------------------------------------------------------------
# UNSCHEDULED_OPERATION
# ---------------------------------------------------------------------------

class TestUnscheduledOperation:
    def test_missing_operation_flagged(self):
        factory = make_minimal_factory()
        # Schedule only OP-X-A; OP-X-B is missing
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "UNSCHEDULED_OPERATION")
        # The missing op should be identified
        unscheduled = [v for v in viols if v.code == "UNSCHEDULED_OPERATION"]
        assert any("OP-X-B" in v.affected_ids for v in unscheduled)

    def test_empty_schedule_all_ops_unscheduled(self):
        factory = make_minimal_factory()
        schedule = Schedule(assignments=[])
        viols = check(factory, schedule)
        unscheduled = [v for v in viols if v.code == "UNSCHEDULED_OPERATION"]
        # Both OP-X-A and OP-X-B should be reported
        assert len(unscheduled) == 2


# ---------------------------------------------------------------------------
# DUPLICATE_ASSIGNMENT
# ---------------------------------------------------------------------------

class TestDuplicateAssignment:
    def test_same_op_assigned_twice(self):
        factory = make_minimal_factory()
        # Assign OP-X-A twice, OP-X-B once
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            Assignment(operation_id="OP-X-A", machine_id="M2", worker_id="W2",
                       start=600, end=660),
            Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W1",
                       start=540, end=600),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "DUPLICATE_ASSIGNMENT")


# ---------------------------------------------------------------------------
# WRONG_DURATION
# ---------------------------------------------------------------------------

class TestWrongDuration:
    def test_end_minus_start_ne_duration(self):
        factory = make_minimal_factory()
        # OP-X-A has duration=60; we give it 90 minutes
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=480, end=570),   # 90 minutes, should be 60
            Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W1",
                       start=570, end=630),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "WRONG_DURATION")

    def test_operation_duration_exceeds_240(self):
        """An operation spec with duration > 240 (e.g. unvalidated/corrupted model) is invalid."""
        bad_op = OperationSpec.model_construct(
            id="OP-Z-A", required_capability="CNC", required_skill="CNC", duration=241
        )
        bad_order = Order.model_construct(
            id="ORD-Z", product="P", due_time=2000,
            priority=1, late_penalty_per_hour=100,
            material_requirements=[],
            operations=[bad_op],
        )
        factory = Factory.model_construct(
            machines=[Machine(id="M1", name="M", capabilities=["CNC"])],
            workers=[Worker(id="W1", name="W", skills=["CNC"],
                            available_days=[1], overtime_rate=100)],
            materials=[],
            orders=[bad_order],
        )
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-Z-A", machine_id="M1", worker_id="W1",
                       start=480, end=721),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "WRONG_DURATION")


# ---------------------------------------------------------------------------
# OUTSIDE_WORK_WINDOW
# ---------------------------------------------------------------------------

class TestOutsideWorkWindow:
    def test_start_before_0800(self):
        factory = make_minimal_factory()
        # Day 1 starts at 480; start at 479 is before 08:00
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=479, end=539),
            Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W1",
                       start=539, end=599),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "OUTSIDE_WORK_WINDOW")

    def test_end_beyond_2000(self):
        factory = make_minimal_factory()
        # Day 1 OT ends at 1200; end=1201 is outside
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=1141, end=1201),  # starts at 19:01, ends 20:01
            Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W1",
                       start=600, end=660),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "OUTSIDE_WORK_WINDOW")

    def test_beyond_horizon(self):
        factory = make_minimal_factory()
        # Horizon = 7200; end=7201 is beyond
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=7141, end=7201),
            Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W1",
                       start=600, end=660),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "OUTSIDE_WORK_WINDOW")

    # Boundary: ending exactly at 20:00 (1200 on Day 1) is valid
    def test_boundary_end_exactly_at_2000_is_valid(self):
        factory = make_minimal_factory()
        # OP-X-A: 60 min, start=1140 (19:00), end=1200 (20:00) – should be valid
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=1140, end=1200),
            Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W1",
                       start=540, end=600),
        ])
        viols = check(factory, schedule)
        outside = [v for v in viols if v.code == "OUTSIDE_WORK_WINDOW"]
        assert outside == [], f"Should not flag end=1200: {outside}"

    # Boundary: ending exactly at 16:00 (960 on Day 1) is valid
    def test_boundary_end_exactly_at_1600_is_valid(self):
        factory = make_minimal_factory()
        # OP-X-A: 60 min, start=900 (15:00), end=960 (16:00) – should be valid
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=900, end=960),
            Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W1",
                       start=540, end=600),
        ])
        viols = check(factory, schedule)
        outside = [v for v in viols if v.code == "OUTSIDE_WORK_WINDOW"]
        assert outside == [], f"Should not flag end=960: {outside}"


# ---------------------------------------------------------------------------
# MACHINE_CAPABILITY
# ---------------------------------------------------------------------------

class TestMachineCapability:
    def test_machine_lacks_required_capability(self):
        # M1 only has CNC; OP-X-B needs WELD → assign to M1
        factory = Factory(
            machines=[
                Machine(id="M1", name="CNC only", capabilities=["CNC"]),
                Machine(id="M2", name="WELD only", capabilities=["WELD"]),
            ],
            workers=[
                Worker(id="W1", name="W", skills=["CNC", "WELD"],
                       available_days=[1], overtime_rate=100),
            ],
            materials=[],
            orders=[Order(
                id="ORD-Y", product="P", due_time=2000, priority=1,
                late_penalty_per_hour=100,
                operations=[
                    OperationSpec(id="OP-Y-A", required_capability="CNC",
                                  required_skill="CNC", duration=60),
                    OperationSpec(id="OP-Y-B", required_capability="WELD",
                                  required_skill="WELD", duration=60),
                ],
            )],
        )
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-Y-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            # OP-Y-B assigned to M1 which has no WELD
            Assignment(operation_id="OP-Y-B", machine_id="M1", worker_id="W1",
                       start=540, end=600),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "MACHINE_CAPABILITY")


# ---------------------------------------------------------------------------
# MACHINE_OVERLAP
# ---------------------------------------------------------------------------

class TestMachineOverlap:
    def test_two_ops_on_same_machine_overlap(self):
        factory = make_minimal_factory()
        # Both ops on M1 at overlapping times
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            # OP-X-B starts at 530, overlapping [480,540) on M1
            Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W2",
                       start=530, end=590),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "MACHINE_OVERLAP")

    # Boundary: back-to-back is NOT an overlap (half-open intervals)
    def test_back_to_back_on_same_machine_is_not_overlap(self):
        factory = make_minimal_factory()
        # OP-X-A ends at 540; OP-X-B starts at 540 — adjacent, no overlap
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W1",
                       start=540, end=600),
        ])
        viols = check(factory, schedule)
        overlap = [v for v in viols if v.code == "MACHINE_OVERLAP"]
        assert overlap == [], f"Back-to-back should not overlap: {overlap}"


# ---------------------------------------------------------------------------
# WORKER_SKILL
# ---------------------------------------------------------------------------

class TestWorkerSkill:
    def test_worker_lacks_required_skill(self):
        factory = Factory(
            machines=[Machine(id="M1", name="M", capabilities=["CNC", "WELD"])],
            workers=[
                Worker(id="W1", name="CNC only", skills=["CNC"],
                       available_days=[1], overtime_rate=100),
            ],
            materials=[],
            orders=[Order(
                id="ORD-S", product="P", due_time=2000, priority=1,
                late_penalty_per_hour=100,
                operations=[
                    OperationSpec(id="OP-S-A", required_capability="CNC",
                                  required_skill="CNC", duration=60),
                    OperationSpec(id="OP-S-B", required_capability="WELD",
                                  required_skill="WELD", duration=60),
                ],
            )],
        )
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-S-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            # W1 has no WELD skill
            Assignment(operation_id="OP-S-B", machine_id="M1", worker_id="W1",
                       start=540, end=600),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "WORKER_SKILL")


# ---------------------------------------------------------------------------
# WORKER_UNAVAILABLE
# ---------------------------------------------------------------------------

class TestWorkerUnavailable:
    def test_worker_assigned_on_unavailable_day(self):
        factory = Factory(
            machines=[Machine(id="M1", name="M", capabilities=["CNC"])],
            workers=[
                Worker(id="W1", name="W", skills=["CNC"],
                       available_days=[2, 3],  # NOT available on day 1
                       overtime_rate=100),
            ],
            materials=[],
            orders=[Order(
                id="ORD-U", product="P", due_time=2000, priority=1,
                late_penalty_per_hour=100,
                operations=[
                    OperationSpec(id="OP-U-A", required_capability="CNC",
                                  required_skill="CNC", duration=60),
                ],
            )],
        )
        # Day 1 window: start=480
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-U-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "WORKER_UNAVAILABLE")


# ---------------------------------------------------------------------------
# WORKER_OVERLAP
# ---------------------------------------------------------------------------

class TestWorkerOverlap:
    def test_worker_assigned_overlapping_intervals(self):
        factory = make_minimal_factory()
        # W1 assigned to two overlapping operations
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            Assignment(operation_id="OP-X-B", machine_id="M2", worker_id="W1",
                       start=520, end=580),  # overlaps W1's [480,540)
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "WORKER_OVERLAP")

    # Boundary: back-to-back for same worker is NOT overlap
    def test_back_to_back_same_worker_is_not_overlap(self):
        factory = make_minimal_factory()
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            Assignment(operation_id="OP-X-B", machine_id="M2", worker_id="W1",
                       start=540, end=600),
        ])
        viols = check(factory, schedule)
        overlap = [v for v in viols if v.code == "WORKER_OVERLAP"]
        assert overlap == [], f"Back-to-back should not overlap for worker: {overlap}"


# ---------------------------------------------------------------------------
# OVERTIME_LIMIT
# ---------------------------------------------------------------------------

class TestOvertimeLimit:
    def _make_ot_factory(self):
        return Factory(
            machines=[Machine(id="M1", name="M", capabilities=["CNC"])],
            workers=[
                Worker(id="W1", name="W", skills=["CNC"],
                       available_days=[1], overtime_rate=300,
                       max_overtime_per_day=120),
            ],
            materials=[],
            orders=[Order(
                id="ORD-OT", product="P", due_time=2000, priority=1,
                late_penalty_per_hour=100,
                operations=[
                    OperationSpec(id="OP-OT-A", required_capability="CNC",
                                  required_skill="CNC", duration=121),
                ],
            )],
        )

    def test_overtime_exceeds_120_minutes(self):
        factory = self._make_ot_factory()
        # Day 1 OT starts at 960, limit is 120 min.
        # We assign 121 min of overtime: start=960, end=1081 (19:01)
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-OT-A", machine_id="M1", worker_id="W1",
                       start=960, end=1081),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "OVERTIME_LIMIT")

    def test_exactly_120_overtime_minutes_is_valid(self):
        """Exactly 120 OT minutes is at the limit — should NOT trigger OVERTIME_LIMIT."""
        factory = self._make_ot_factory()
        # Change duration to 120 for this test
        factory.orders[0].operations[0] = factory.orders[0].operations[0].model_copy(
            update={"duration": 120}
        )
        # start=960 (16:00), end=1080 (18:00) — exactly 120 OT minutes
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-OT-A", machine_id="M1", worker_id="W1",
                       start=960, end=1080),
        ])
        viols = check(factory, schedule)
        ot_viols = [v for v in viols if v.code == "OVERTIME_LIMIT"]
        assert ot_viols == [], f"120 OT min should be allowed: {ot_viols}"


# ---------------------------------------------------------------------------
# PRECEDENCE
# ---------------------------------------------------------------------------

class TestPrecedence:
    def test_successor_starts_before_predecessor_ends(self):
        factory = make_minimal_factory()
        # OP-X-A ends at 540, but OP-X-B starts at 530 → precedence violation
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            Assignment(operation_id="OP-X-B", machine_id="M2", worker_id="W2",
                       start=530, end=590),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "PRECEDENCE")

    def test_successor_starts_exactly_at_predecessor_end_is_valid(self):
        """Successor starting exactly at predecessor's end is valid (not a precedence violation)."""
        factory = make_minimal_factory()
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            Assignment(operation_id="OP-X-B", machine_id="M2", worker_id="W2",
                       start=540, end=600),
        ])
        viols = check(factory, schedule)
        prec = [v for v in viols if v.code == "PRECEDENCE"]
        assert prec == [], f"Successor starting at pred end should be valid: {prec}"


# ---------------------------------------------------------------------------
# MATERIAL_SHORTAGE
# ---------------------------------------------------------------------------

class TestMaterialShortage:
    def _make_material_factory(self, initial_stock: int,
                                delivery_arrival: int | None = None,
                                delivery_qty: int = 0) -> Factory:
        deliveries = []
        if delivery_arrival is not None:
            deliveries.append(Delivery(arrival=delivery_arrival, quantity=delivery_qty))
        return Factory(
            machines=[Machine(id="M1", name="M", capabilities=["CNC"])],
            workers=[
                Worker(id="W1", name="W", skills=["CNC"],
                       available_days=[1, 2], overtime_rate=100),
            ],
            materials=[
                Material(id="MAT-X", name="Material X", unit="units",
                         initial_stock=initial_stock, deliveries=deliveries),
            ],
            orders=[Order(
                id="ORD-M", product="P", due_time=2000, priority=1,
                late_penalty_per_hour=100,
                material_requirements=[
                    MaterialRequirement(material_id="MAT-X", quantity=5),
                ],
                operations=[
                    OperationSpec(id="OP-M-A", required_capability="CNC",
                                  required_skill="CNC", duration=60),
                ],
            )],
        )

    def test_insufficient_stock_triggers_shortage(self):
        factory = self._make_material_factory(initial_stock=4)  # needs 5
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-M-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "MATERIAL_SHORTAGE")

    def test_exact_stock_no_shortage(self):
        factory = self._make_material_factory(initial_stock=5)  # exactly 5
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-M-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
        ])
        viols = check(factory, schedule)
        shortage = [v for v in viols if v.code == "MATERIAL_SHORTAGE"]
        assert shortage == [], f"Exact stock should not trigger shortage: {shortage}"

    def test_delivery_arriving_exactly_at_start_is_usable(self):
        """
        A delivery arriving at exactly the first op's start time is usable
        (arrival <= start).
        """
        # initial_stock=0, delivery arrives at t=480 (exactly when op starts)
        factory = self._make_material_factory(
            initial_stock=0, delivery_arrival=480, delivery_qty=10
        )
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-M-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
        ])
        viols = check(factory, schedule)
        shortage = [v for v in viols if v.code == "MATERIAL_SHORTAGE"]
        assert shortage == [], f"Delivery at start time should be usable: {shortage}"

    def test_delivery_arriving_after_start_is_not_usable(self):
        """A delivery arriving after the first op's start is not usable for that op."""
        # initial_stock=0, delivery arrives at t=481 (after op starts at 480)
        factory = self._make_material_factory(
            initial_stock=0, delivery_arrival=481, delivery_qty=10
        )
        schedule = Schedule(assignments=[
            Assignment(operation_id="OP-M-A", machine_id="M1", worker_id="W1",
                       start=480, end=540),
        ])
        viols = check(factory, schedule)
        assert has_code(viols, "MATERIAL_SHORTAGE")


# ---------------------------------------------------------------------------
# Boundary tests
# ---------------------------------------------------------------------------

class TestBoundaryConditions:
    def test_finishing_exactly_at_due_time_is_not_late(self):
        """An order finishing exactly at its due_time should have 0 late minutes."""
        from reforge.metrics import compute_metrics

        factory = make_minimal_factory()
        # OP-X-A: start=480, end=540; OP-X-B: start=540, end=600
        # Order ORD-X due_time=1200; last op ends at 600 → slack=600
        schedule = make_minimal_valid_schedule(factory)
        # Adjust due_time to match last op end (600)
        factory.orders[0] = factory.orders[0].model_copy(update={"due_time": 600})
        m = compute_metrics(factory, schedule)
        assert m.late_order_count == 0
        assert m.late_minutes_by_order.get("ORD-X", 0) == 0

    def test_finishing_one_minute_after_due_is_late(self):
        """Finishing one minute after due_time → 1 late minute."""
        from reforge.metrics import compute_metrics

        factory = make_minimal_factory()
        # Last op ends at 600; set due=599 → 1 minute late
        factory.orders[0] = factory.orders[0].model_copy(update={"due_time": 599})
        schedule = make_minimal_valid_schedule(factory)
        m = compute_metrics(factory, schedule)
        assert m.late_order_count == 1
        assert m.late_minutes_by_order["ORD-X"] == 1


class TestCombinedAndMalformedSchedules:
    def test_single_bad_schedule_returns_all_expected_codes(self):
        """
        One schedule with multiple distinct problems must return ALL expected
        violation codes, not stop at the first.
        """
        factory = Factory(
            machines=[
                Machine(id="M1", name="M1", capabilities=["CNC"]),
                Machine(id="M2", name="M2", capabilities=["WELD"]),
            ],
            workers=[
                Worker(id="W1", name="W1", skills=["CNC"],
                       available_days=[1], overtime_rate=300,
                       max_overtime_per_day=120),
                Worker(id="W2", name="W2", skills=["WELD"],
                       available_days=[2], overtime_rate=300,
                       max_overtime_per_day=120),
            ],
            materials=[
                Material(id="MAT-A", name="Mat A", unit="u",
                         initial_stock=1, deliveries=[]),
            ],
            orders=[
                Order(
                    id="ORD-1", product="P1", due_time=2000, priority=1,
                    late_penalty_per_hour=100,
                    material_requirements=[MaterialRequirement(material_id="MAT-A", quantity=5)],
                    operations=[
                        OperationSpec(id="OP-1A", required_capability="CNC",
                                      required_skill="CNC", duration=60),
                        OperationSpec(id="OP-1B", required_capability="WELD",
                                      required_skill="WELD", duration=60),
                        OperationSpec(id="OP-1C", required_capability="CNC",
                                      required_skill="CNC", duration=60),
                    ],
                ),
            ],
        )
        schedule = Schedule(assignments=[
            # Unknown reference
            Assignment(operation_id="OP-NOPE", machine_id="M1", worker_id="W1",
                       start=480, end=540),
            # OP-1A: wrong duration (130 instead of 60), OT > 120 (960..1090 -> 130 OT min)
            Assignment(operation_id="OP-1A", machine_id="M1", worker_id="W1",
                       start=960, end=1090),
            # Duplicate OP-1A: also wrong machine capability (M2 lacks CNC),
            # wrong worker skill (W2 lacks CNC), worker unavailable (W2 not avail Day 1),
            # outside work window (start 400 < 480)
            Assignment(operation_id="OP-1A", machine_id="M2", worker_id="W2",
                       start=400, end=460),
            # OP-1B: starts at 500 < OP-1A end 1090 (PRECEDENCE),
            # overlaps nothing on M2/W2? Wait: W2 unavailable Day 1, M1/M2 check
            Assignment(operation_id="OP-1B", machine_id="M2", worker_id="W2",
                       start=500, end=560),
            # OP-1C is left unscheduled -> UNSCHEDULED_OPERATION
        ])
        viols = check(factory, schedule)
        found_codes = {v.code for v in viols}
        expected_codes = {
            "UNKNOWN_REFERENCE",
            "UNSCHEDULED_OPERATION",
            "DUPLICATE_ASSIGNMENT",
            "WRONG_DURATION",
            "OUTSIDE_WORK_WINDOW",
            "MACHINE_CAPABILITY",
            "WORKER_SKILL",
            "WORKER_UNAVAILABLE",
            "OVERTIME_LIMIT",
            "PRECEDENCE",
            "MATERIAL_SHORTAGE",
        }
        assert expected_codes.issubset(found_codes), (
            f"Missing codes: {expected_codes - found_codes}; got {found_codes}"
        )

    def test_malformed_times_and_unknown_ids_do_not_crash(self):
        """
        end < start, zero duration, negative times (including -600..-540), and
        unknown IDs mixed together must produce violations without crashing.
        """
        factory = make_minimal_factory()
        schedule = Schedule(assignments=[
            # end < start
            Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                       start=540, end=480),
            # zero duration + negative times (-600..-600 and -600..-540)
            Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W1",
                       start=-600, end=-600),
            # unknown IDs with negative times and end < start
            Assignment(operation_id="OP-BAD", machine_id="M-BAD", worker_id="W-BAD",
                       start=-10, end=-50),
        ])
        viols = check(factory, schedule)
        found_codes = {v.code for v in viols}
        assert "UNKNOWN_REFERENCE" in found_codes
        assert "WRONG_DURATION" in found_codes
        assert "OUTSIDE_WORK_WINDOW" in found_codes
