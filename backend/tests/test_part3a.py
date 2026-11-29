"""
ReForge – Phase 3 Part A fix tests (A1-A4).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from reforge.models import (
    Assignment,
    Factory,
    Machine,
    MachineBreakdown,
    OperationSpec,
    Order,
    RecoveryContext,
    RushOrder,
    Schedule,
    Worker,
    HORIZON_MINUTES,
)
from reforge.repair import compare_repair_strategies, repair_schedule
from tests.conftest import make_minimal_factory

BACKEND_DIR = Path(__file__).resolve().parent.parent


class TestUtf8PipeSafety:
    def test_cli_cp1252_pipe_succeeds(self):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "cp1252"
        proc = subprocess.run(
            [sys.executable, "-m", "reforge.cli"],
            cwd=str(BACKEND_DIR),
            env=env,
            capture_output=True,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")

    def test_recover_cp1252_pipe_succeeds(self):
        env = dict(os.environ)
        env["PYTHONIOENCODING"] = "cp1252"
        proc = subprocess.run(
            [sys.executable, "-m", "reforge.recover", "--scenario", "data/events/S1.json"],
            cwd=str(BACKEND_DIR),
            env=env,
            capture_output=True,
        )
        assert proc.returncode == 0, proc.stderr.decode("utf-8", errors="replace")


class TestRepairTieBreakPreferOriginal:
    def test_prefers_original_machine_and_worker_on_same_start(self):
        """
        M1 and M2 both have CNC; W1 and W2 both have CNC.
        OP1 was originally on (M2, W2) at [480, 540).
        In FULL mode at now=480, OP1 can start at 480 on any (M, W).
        Repair must prefer (M2, W2) over (M1, W1).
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
            materials=[],
            orders=[
                Order(
                    id="O1", product="P1", due_time=1000, priority=1, late_penalty_per_hour=100,
                    operations=[OperationSpec(id="OP1", required_capability="CNC", required_skill="CNC", duration=60)],
                ),
            ],
        )
        orig = Schedule(assignments=[
            Assignment(operation_id="OP1", machine_id="M2", worker_id="W2", start=480, end=540),
        ])
        ctx = RecoveryContext(now=480, machine_downtime={}, frozen_assignments=[])
        repaired, skips, viols = repair_schedule(
            factory, orig, ctx, sequencing="EDD", change_mode="FULL", allow_overtime=False
        )
        assert skips == [] and viols == []
        assert repaired.assignments[0] == Assignment(
            operation_id="OP1", machine_id="M2", worker_id="W2", start=480, end=540
        )


class TestEventValidation:
    def test_breakdown_outside_horizon_rejected(self):
        with pytest.raises(ValidationError):
            MachineBreakdown(machine_id="M1", start=-1, end=100)
        with pytest.raises(ValidationError):
            MachineBreakdown(machine_id="M1", start=480, end=HORIZON_MINUTES + 1)
        with pytest.raises(ValidationError):
            MachineBreakdown(machine_id="M1", start=HORIZON_MINUTES, end=HORIZON_MINUTES + 10)

    def test_rush_arrival_outside_horizon_rejected(self):
        order = Order(
            id="ORD-R", product="P", due_time=1000, priority=1, late_penalty_per_hour=100,
            operations=[OperationSpec(id="OP-R1", required_capability="CNC", required_skill="CNC", duration=60)],
        )
        with pytest.raises(ValidationError):
            RushOrder(arrival=-1, order=order)
        with pytest.raises(ValidationError):
            RushOrder(arrival=HORIZON_MINUTES, order=order)

    def test_breakdown_unknown_machine_rejected(self):
        factory = make_minimal_factory()
        orig = Schedule(assignments=[])
        bad_event = MachineBreakdown(machine_id="M-UNKNOWN", start=480, end=960)
        with pytest.raises(ValueError, match="unknown machine_id"):
            compare_repair_strategies(factory, orig, bad_event)


class TestIncompleteMinUnschedPareto:
    def test_only_min_unscheduled_enter_pareto_when_no_complete_plan_exists(self):
        """
        Day 1..5: W1 only available on Day 1 (480..960 regular, 960..1080 OT = 600 min max).
        O1 (240 min, due 1000, prio 1, pen 5000) and O2 (240 min, due 1000, prio 2, pen 100)
        and O3 (240 min, due 1000, prio 3, pen 100).
        With regular-only (480 min), max 2 ops fit (1 unscheduled).
        With OT (600 min), still max 2 ops fit (1 unscheduled), OR if O3 is skipped.
        Verify no plan with > min_unscheduled enters pareto_plans.
        """
        factory = Factory(
            machines=[Machine(id="M1", name="M1", capabilities=["CNC"])],
            workers=[Worker(id="W1", name="W1", skills=["CNC"], available_days=[1], overtime_rate=300)],
            materials=[],
            orders=[
                Order(id="O1", product="P1", due_time=720, priority=1, late_penalty_per_hour=5000,
                      operations=[OperationSpec(id="OP1", required_capability="CNC", required_skill="CNC", duration=240)]),
                Order(id="O2", product="P2", due_time=960, priority=2, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP2", required_capability="CNC", required_skill="CNC", duration=240)]),
                Order(id="O3", product="P3", due_time=960, priority=3, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP3", required_capability="CNC", required_skill="CNC", duration=240)]),
            ],
        )
        orig = Schedule(assignments=[])
        event = MachineBreakdown(machine_id="M1", start=480, end=481)
        res = compare_repair_strategies(factory, orig, event)
        assert res.pareto_plans
        min_u = min(r.unscheduled_ops for r in res.all_strategies if r.accepted)
        assert all(p.unscheduled_ops == min_u for p in res.pareto_plans)
