"""
ReForge – Phase 1B tests: RecoveryContext, context-aware checker,
repair engine, strategy comparison, Pareto filtering, and S1-S4 scenarios.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from reforge.checker import check
from reforge.loader import load_event, load_factory
from reforge.models import (
    Assignment,
    Delivery,
    Factory,
    Machine,
    MachineBreakdown,
    Material,
    MaterialRequirement,
    OperationSpec,
    Order,
    RecoveryContext,
    RushOrder,
    Schedule,
    Worker,
)
from reforge.repair import (
    build_recovery_context,
    compare_repair_strategies,
    identify_affected_operations,
    repair_schedule,
)
from reforge.scheduler import schedule_factory

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ---------------------------------------------------------------------------
# 1. Context-aware checker violation codes
# ---------------------------------------------------------------------------

class TestContextCheckerViolations:
    def _base_factory(self) -> Factory:
        return Factory(
            machines=[
                Machine(id="M1", name="M1", capabilities=["CNC"]),
                Machine(id="M2", name="M2", capabilities=["CNC"]),
            ],
            workers=[
                Worker(id="W1", name="W1", skills=["CNC"], available_days=[1, 2], overtime_rate=300),
                Worker(id="W2", name="W2", skills=["CNC"], available_days=[1, 2], overtime_rate=300),
            ],
            materials=[],
            orders=[
                Order(id="O1", product="P1", due_time=1440, priority=1, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP1", required_capability="CNC", required_skill="CNC", duration=60)]),
                Order(id="O2", product="P2", due_time=1440, priority=1, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP2", required_capability="CNC", required_skill="CNC", duration=60)]),
            ],
        )

    def test_machine_unavailable_violation(self):
        factory = self._base_factory()
        ctx = RecoveryContext(
            now=480,
            machine_downtime={"M1": [(480, 600)]},
            frozen_assignments=[],
        )
        sched = Schedule(assignments=[
            Assignment(operation_id="OP1", machine_id="M1", worker_id="W1", start=540, end=600),
            Assignment(operation_id="OP2", machine_id="M2", worker_id="W2", start=480, end=540),
        ])
        viols = check(factory, sched, context=ctx)
        assert any(v.code == "MACHINE_UNAVAILABLE" and "OP1" in v.affected_ids for v in viols)

    def test_machine_unavailable_exempts_frozen_ended_by_now(self):
        factory = self._base_factory()
        frozen_a = Assignment(operation_id="OP1", machine_id="M1", worker_id="W1", start=480, end=540)
        ctx = RecoveryContext(
            now=540,
            machine_downtime={"M1": [(540, 700)]},
            frozen_assignments=[frozen_a],
        )
        sched = Schedule(assignments=[
            frozen_a,
            Assignment(operation_id="OP2", machine_id="M2", worker_id="W2", start=540, end=600),
        ])
        viols = check(factory, sched, context=ctx)
        assert viols == []

    def test_frozen_assignment_changed_violation(self):
        factory = self._base_factory()
        frozen_a = Assignment(operation_id="OP1", machine_id="M1", worker_id="W1", start=480, end=540)
        ctx = RecoveryContext(now=540, machine_downtime={}, frozen_assignments=[frozen_a])
        # Altered start/end on frozen OP1
        sched = Schedule(assignments=[
            Assignment(operation_id="OP1", machine_id="M1", worker_id="W1", start=540, end=600),
            Assignment(operation_id="OP2", machine_id="M2", worker_id="W2", start=540, end=600),
        ])
        viols = check(factory, sched, context=ctx)
        assert any(v.code == "FROZEN_ASSIGNMENT_CHANGED" and "OP1" in v.affected_ids for v in viols)

    def test_starts_before_now_violation(self):
        factory = self._base_factory()
        ctx = RecoveryContext(now=600, machine_downtime={}, frozen_assignments=[])
        sched = Schedule(assignments=[
            Assignment(operation_id="OP1", machine_id="M1", worker_id="W1", start=540, end=600),
            Assignment(operation_id="OP2", machine_id="M2", worker_id="W2", start=600, end=660),
        ])
        viols = check(factory, sched, context=ctx)
        assert any(v.code == "STARTS_BEFORE_NOW" and "OP1" in v.affected_ids for v in viols)


# ---------------------------------------------------------------------------
# 2. RecoveryContext derivation (frozen vs aborted & boundaries)
# ---------------------------------------------------------------------------

class TestRecoveryContextDerivation:
    def test_abort_vs_frozen_and_boundaries(self):
        orig = Schedule(assignments=[
            # Ends exactly at now=540 on breaking machine M1 -> FROZEN
            Assignment(operation_id="OP-END-AT-NOW", machine_id="M1", worker_id="W1", start=480, end=540),
            # In-progress across now=540 on breaking machine M1 -> ABORTED
            Assignment(operation_id="OP-ABORT", machine_id="M1", worker_id="W2", start=500, end=620),
            # In-progress across now=540 on non-breaking machine M2 -> FROZEN
            Assignment(operation_id="OP-OTHER-INPROG", machine_id="M2", worker_id="W3", start=500, end=620),
            # Starts exactly at now=540 on breaking machine M1 -> NOT frozen, NOT aborted (future affected)
            Assignment(operation_id="OP-START-AT-NOW", machine_id="M1", worker_id="W4", start=540, end=600),
        ])
        event = MachineBreakdown(machine_id="M1", start=540, end=700)
        ctx, aborted = build_recovery_context(orig, event)

        assert ctx.now == 540
        assert ctx.machine_downtime == {"M1": [(540, 700)]}
        frozen_ids = {a.operation_id for a in ctx.frozen_assignments}
        assert frozen_ids == {"OP-END-AT-NOW", "OP-OTHER-INPROG"}
        assert aborted == ["OP-ABORT"]

    def test_aborted_first_op_returns_material_to_stock(self):
        """
        If an order's first op is aborted, its material returns to stock
        and is consumed at its new start time.
        """
        factory = Factory(
            machines=[
                Machine(id="M1", name="M1", capabilities=["CNC"]),
                Machine(id="M2", name="M2", capabilities=["CNC"]),
            ],
            workers=[Worker(id="W1", name="W1", skills=["CNC"], available_days=[1], overtime_rate=300)],
            materials=[Material(id="MAT-A", name="A", unit="u", initial_stock=5)],
            orders=[
                Order(
                    id="O1", product="P1", due_time=1200, priority=1, late_penalty_per_hour=100,
                    material_requirements=[MaterialRequirement(material_id="MAT-A", quantity=5)],
                    operations=[OperationSpec(id="OP1", required_capability="CNC", required_skill="CNC", duration=120)],
                ),
            ],
        )
        orig = Schedule(assignments=[
            Assignment(operation_id="OP1", machine_id="M1", worker_id="W1", start=480, end=600),
        ])
        event = MachineBreakdown(machine_id="M1", start=540, end=800)
        ctx, aborted = build_recovery_context(orig, event)
        assert aborted == ["OP1"]

        repaired, skips, viols = repair_schedule(
            factory, orig, ctx, sequencing="EDD", change_mode="MINIMAL", allow_overtime=False
        )
        assert skips == []
        assert viols == []
        assert repaired.assignments[0].machine_id == "M2"
        assert repaired.assignments[0].start == 540
        assert repaired.assignments[0].end == 660


# ---------------------------------------------------------------------------
# 3. Repair engine behaviour (MINIMAL, pinned material, OT, cap, rollback, determinism)
# ---------------------------------------------------------------------------

class TestRepairEngine:
    def test_minimal_keeps_unaffected_work_identical(self):
        factory = Factory(
            machines=[
                Machine(id="M1", name="M1", capabilities=["CNC"]),
                Machine(id="M2", name="M2", capabilities=["CNC"]),
            ],
            workers=[
                Worker(id="W1", name="W1", skills=["CNC"], available_days=[1, 2], overtime_rate=300),
                Worker(id="W2", name="W2", skills=["CNC"], available_days=[1, 2], overtime_rate=300),
            ],
            materials=[],
            orders=[
                Order(id="O1", product="P1", due_time=1000, priority=1, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP1", required_capability="CNC", required_skill="CNC", duration=60)]),
                Order(id="O2", product="P2", due_time=2400, priority=2, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP2", required_capability="CNC", required_skill="CNC", duration=60)]),
            ],
        )
        orig = Schedule(assignments=[
            Assignment(operation_id="OP1", machine_id="M1", worker_id="W1", start=480, end=540),
            Assignment(operation_id="OP2", machine_id="M2", worker_id="W2", start=600, end=660),
        ])
        event = MachineBreakdown(machine_id="M1", start=480, end=960)
        ctx, _ = build_recovery_context(orig, event)
        affected = identify_affected_operations(factory, orig, ctx)
        assert affected == {"OP1"}

        repaired, skips, viols = repair_schedule(
            factory, orig, ctx, sequencing="EDD", change_mode="MINIMAL", allow_overtime=False
        )
        assert skips == []
        assert viols == []
        by_op = {a.operation_id: a for a in repaired.assignments}
        # OP2 was unaffected, so it stays at M2/W2 [600, 660)
        assert by_op["OP2"] == Assignment(operation_id="OP2", machine_id="M2", worker_id="W2", start=600, end=660)
        # OP1 moves to M2/W2 at [480, 540)
        assert by_op["OP1"].machine_id == "M2"
        assert by_op["OP1"].start == 480

    def test_pinned_material_not_stolen_by_rush_order(self):
        """
        O_PINNED is pinned at t=800 needing 5 MAT-A. initial_stock=5, delivery of 5 at t=900.
        Rush order arrives at t=500 needing 5 MAT-A. It must NOT steal O_PINNED's stock;
        it must wait until delivery at t=900.
        """
        factory = Factory(
            machines=[
                Machine(id="M1", name="M1", capabilities=["CNC"]),
                Machine(id="M2", name="M2", capabilities=["CNC"]),
            ],
            workers=[
                Worker(id="W1", name="W1", skills=["CNC"], available_days=[1], overtime_rate=300),
                Worker(id="W2", name="W2", skills=["CNC"], available_days=[1], overtime_rate=300),
            ],
            materials=[
                Material(id="MAT-A", name="A", unit="u", initial_stock=5,
                         deliveries=[Delivery(arrival=900, quantity=5)]),
            ],
            orders=[
                Order(id="O-PIN", product="Pinned", due_time=1200, priority=2, late_penalty_per_hour=100,
                      material_requirements=[MaterialRequirement(material_id="MAT-A", quantity=5)],
                      operations=[OperationSpec(id="OP-PIN", required_capability="CNC", required_skill="CNC", duration=60)]),
            ],
        )
        orig = Schedule(assignments=[
            Assignment(operation_id="OP-PIN", machine_id="M1", worker_id="W1", start=800, end=860),
        ])
        rush = RushOrder(
            arrival=500,
            order=Order(
                id="O-RUSH", product="Rush", due_time=1200, priority=1, late_penalty_per_hour=500,
                material_requirements=[MaterialRequirement(material_id="MAT-A", quantity=5)],
                operations=[OperationSpec(id="OP-RUSH", required_capability="CNC", required_skill="CNC", duration=60)],
            ),
        )
        f2 = factory.add_order(rush.order)
        ctx, _ = build_recovery_context(orig, rush)
        repaired, skips, viols = repair_schedule(
            f2, orig, ctx, sequencing="PRIORITY_FIRST", change_mode="MINIMAL",
            allow_overtime=False, rush_first=["O-RUSH"]
        )
        assert skips == []
        assert viols == []
        by_op = {a.operation_id: a for a in repaired.assignments}
        assert by_op["OP-PIN"].start == 800
        assert by_op["OP-RUSH"].start == 900

    def test_overtime_used_only_when_it_helps(self):
        """
        O1 finishes at 540 (due 600) -> no OT used even with allow_overtime=True.
        O2 cannot fit in regular hours on Day 1 (M1 busy 480..960), due 1080 -> uses OT [960, 1020).
        """
        factory = Factory(
            machines=[Machine(id="M1", name="M1", capabilities=["CNC"])],
            workers=[Worker(id="W1", name="W1", skills=["CNC"], available_days=[1], overtime_rate=300)],
            materials=[],
            orders=[
                Order(id="O1", product="P1", due_time=600, priority=1, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP1", required_capability="CNC", required_skill="CNC", duration=240)]),
                Order(id="O2", product="P2", due_time=1080, priority=2, late_penalty_per_hour=100,
                      operations=[
                          OperationSpec(id="OP2A", required_capability="CNC", required_skill="CNC", duration=240),
                          OperationSpec(id="OP2B", required_capability="CNC", required_skill="CNC", duration=60),
                      ]),
            ],
        )
        orig = Schedule(assignments=[
            Assignment(operation_id="OP1", machine_id="M1", worker_id="W1", start=480, end=720),
        ])
        ctx = RecoveryContext(now=480, machine_downtime={}, frozen_assignments=[orig.assignments[0]])
        repaired, skips, viols = repair_schedule(
            factory, orig, ctx, sequencing="EDD", change_mode="MINIMAL", allow_overtime=True
        )
        assert skips == []
        assert viols == []
        by_op = {a.operation_id: a for a in repaired.assignments}
        # OP2A fits in regular [720, 960), OP2B needs OT [960, 1020) to meet due 1080
        assert by_op["OP2A"].start == 720 and by_op["OP2A"].end == 960
        assert by_op["OP2B"].start == 960 and by_op["OP2B"].end == 1020

    def test_daily_ot_cap_includes_pinned_work_and_rollback_leaves_no_ghost_state(self):
        """
        W1 already has 90 OT min pinned on Day 1 ([960, 1050)) on M2.
        OP-NEW needs 60 min and due=1110 (would need 60 OT min on Day 1 -> 90+60=150 > 120 cap).
        So Day 1 OT fails, rolls back cleanly, and OP-NEW is placed on Day 2 [1920, 1980) with
        no ghost reservations left behind.
        """
        factory = Factory(
            machines=[
                Machine(id="M1", name="M1", capabilities=["CNC"]),
                Machine(id="M2", name="M2", capabilities=["CNC"]),
            ],
            workers=[
                Worker(id="W1", name="W1", skills=["CNC"], available_days=[1, 2],
                       overtime_rate=300, max_overtime_per_day=120),
            ],
            materials=[],
            orders=[
                Order(id="O-PIN", product="Pin", due_time=1200, priority=1, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP-PIN", required_capability="CNC", required_skill="CNC", duration=90)]),
                Order(id="O-BUSY", product="Busy", due_time=1200, priority=1, late_penalty_per_hour=100,
                      operations=[
                          OperationSpec(id="OP-B1", required_capability="CNC", required_skill="CNC", duration=240),
                          OperationSpec(id="OP-B2", required_capability="CNC", required_skill="CNC", duration=240),
                      ]),
                Order(id="O-NEW", product="New", due_time=1150, priority=2, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP-NEW", required_capability="CNC", required_skill="CNC", duration=60)]),
            ],
        )
        orig = Schedule(assignments=[
            Assignment(operation_id="OP-B1", machine_id="M1", worker_id="W1", start=480, end=720),
            Assignment(operation_id="OP-B2", machine_id="M1", worker_id="W1", start=720, end=960),
            Assignment(operation_id="OP-PIN", machine_id="M2", worker_id="W1", start=960, end=1050),
        ])
        ctx = RecoveryContext(now=480, machine_downtime={}, frozen_assignments=list(orig.assignments))
        repaired, skips, viols = repair_schedule(
            factory, orig, ctx, sequencing="EDD", change_mode="MINIMAL", allow_overtime=True
        )
        assert skips == []
        assert viols == []
        by_op = {a.operation_id: a for a in repaired.assignments}
        # Cannot use Day 1 OT (90 + 60 = 150 > 120), must fall back to Day 2 regular [1920, 1980)
        assert by_op["OP-NEW"].start == 1920 and by_op["OP-NEW"].end == 1980

    def test_determinism_and_rush_validation_rejection(self):
        factory = load_factory(DATA_DIR / "factory.json")
        base_sched, _, _ = schedule_factory(factory)
        event = load_event(DATA_DIR / "events" / "S4.json")

        res1 = compare_repair_strategies(factory, base_sched, event)
        res2 = compare_repair_strategies(factory, base_sched, event)
        assert [p.pareto_tuple for p in res1.pareto_plans] == [p.pareto_tuple for p in res2.pareto_plans]
        assert [p.schedule for p in res1.pareto_plans] == [p.schedule for p in res2.pareto_plans]

        # Rush order with duplicate op ID
        bad_rush_dup = RushOrder(
            arrival=720,
            order=Order(
                id="ORD-BAD-1", product="Bad", due_time=2400, priority=1, late_penalty_per_hour=100,
                operations=[OperationSpec(id="OP-01-A", required_capability="CNC", required_skill="CNC", duration=60)],
            ),
        )
        with pytest.raises(ValidationError):
            compare_repair_strategies(factory, base_sched, bad_rush_dup)

        # Rush order with unknown material
        bad_rush_mat = RushOrder(
            arrival=720,
            order=Order(
                id="ORD-BAD-2", product="Bad", due_time=2400, priority=1, late_penalty_per_hour=100,
                material_requirements=[MaterialRequirement(material_id="MAT-NOPE", quantity=2)],
                operations=[OperationSpec(id="OP-NEW-99", required_capability="CNC", required_skill="CNC", duration=60)],
            ),
        )
        with pytest.raises(ValidationError):
            compare_repair_strategies(factory, base_sched, bad_rush_mat)


# ---------------------------------------------------------------------------
# 4. Pareto filtering & S1-S4 end-to-end validation
# ---------------------------------------------------------------------------

class TestParetoAndScenarios:
    def test_pareto_filtering_property(self):
        factory = load_factory(DATA_DIR / "factory.json")
        base_sched, _, _ = schedule_factory(factory)
        event = load_event(DATA_DIR / "events" / "S1.json")
        res = compare_repair_strategies(factory, base_sched, event)

        assert len(res.pareto_plans) >= 2
        # No plan in pareto_plans may dominate another
        for a in res.pareto_plans:
            for b in res.pareto_plans:
                if a is b:
                    continue
                at, bt = a.pareto_tuple, b.pareto_tuple
                dominates = all(x <= y for x, y in zip(at, bt)) and any(x < y for x, y in zip(at, bt))
                assert not dominates, f"{a.label} {at} dominates {b.label} {bt}"
        # Sorted by pareto_tuple
        tuples = [p.pareto_tuple for p in res.pareto_plans]
        assert tuples == sorted(tuples)

    @pytest.mark.parametrize("scenario_name", ["S1.json", "S2.json", "S3.json", "S4.json"])
    def test_all_s1_to_s4_offered_plans_pass_checker(self, scenario_name: str):
        factory = load_factory(DATA_DIR / "factory.json")
        base_sched, skips, viols = schedule_factory(factory)
        assert skips == [] and viols == []

        event = load_event(DATA_DIR / "events" / scenario_name)
        res = compare_repair_strategies(factory, base_sched, event)
        assert len(res.pareto_plans) >= 1

        for plan in res.pareto_plans:
            plan_viols = check(res.factory_used, plan.schedule, context=res.context)
            hard = [v for v in plan_viols if v.code != "UNSCHEDULED_OPERATION"]
            assert hard == [], f"{scenario_name} {plan.label} failed checker: {hard}"
