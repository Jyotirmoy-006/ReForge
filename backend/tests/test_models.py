"""
ReForge – Domain model validation tests (Part A2).
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from reforge.models import (
    Delivery,
    Factory,
    Machine,
    Material,
    MaterialRequirement,
    OperationSpec,
    Order,
    Worker,
)
from tests.conftest import make_minimal_factory


class TestModelValidation:
    def test_duplicate_op_id_across_orders_rejected(self):
        with pytest.raises(ValidationError):
            Factory(
                machines=[Machine(id="M1", name="M1", capabilities=["CNC"])],
                workers=[Worker(id="W1", name="W1", skills=["CNC"], available_days=[1], overtime_rate=300)],
                materials=[],
                orders=[
                    Order(id="O1", product="P", due_time=1000, priority=1, late_penalty_per_hour=100,
                          operations=[OperationSpec(id="OP-DUP", required_capability="CNC", required_skill="CNC", duration=60)]),
                    Order(id="O2", product="P", due_time=1000, priority=1, late_penalty_per_hour=100,
                          operations=[OperationSpec(id="OP-DUP", required_capability="CNC", required_skill="CNC", duration=60)]),
                ],
            )

    def test_unknown_material_referenced_rejected(self):
        with pytest.raises(ValidationError):
            Factory(
                machines=[Machine(id="M1", name="M1", capabilities=["CNC"])],
                workers=[Worker(id="W1", name="W1", skills=["CNC"], available_days=[1], overtime_rate=300)],
                materials=[Material(id="MAT-A", name="A", unit="u", initial_stock=10)],
                orders=[
                    Order(id="O1", product="P", due_time=1000, priority=1, late_penalty_per_hour=100,
                          material_requirements=[MaterialRequirement(material_id="MAT-NOPE", quantity=5)],
                          operations=[OperationSpec(id="OP-1", required_capability="CNC", required_skill="CNC", duration=60)]),
                ],
            )

    def test_duplicate_material_requirement_in_order_rejected(self):
        with pytest.raises(ValidationError):
            Order(
                id="O1", product="P", due_time=1000, priority=1, late_penalty_per_hour=100,
                material_requirements=[
                    MaterialRequirement(material_id="MAT-A", quantity=2),
                    MaterialRequirement(material_id="MAT-A", quantity=3),
                ],
                operations=[OperationSpec(id="OP-1", required_capability="CNC", required_skill="CNC", duration=60)],
            )

    def test_duration_bounds(self):
        with pytest.raises(ValidationError):
            OperationSpec(id="OP-0", required_capability="CNC", required_skill="CNC", duration=0)
        with pytest.raises(ValidationError):
            OperationSpec(id="OP-241", required_capability="CNC", required_skill="CNC", duration=241)
        assert OperationSpec(id="OP-1", required_capability="CNC", required_skill="CNC", duration=1).duration == 1
        assert OperationSpec(id="OP-240", required_capability="CNC", required_skill="CNC", duration=240).duration == 240

    def test_quantities_positive_and_stock_non_negative(self):
        with pytest.raises(ValidationError):
            MaterialRequirement(material_id="MAT-A", quantity=0)
        with pytest.raises(ValidationError):
            Delivery(arrival=480, quantity=0)
        with pytest.raises(ValidationError):
            Material(id="M", name="M", unit="u", initial_stock=-1)
        assert Material(id="M", name="M", unit="u", initial_stock=0).initial_stock == 0

    def test_worker_max_overtime_bounds(self):
        with pytest.raises(ValidationError):
            Worker(id="W1", name="W", skills=["CNC"], available_days=[1], overtime_rate=100, max_overtime_per_day=-1)
        with pytest.raises(ValidationError):
            Worker(id="W1", name="W", skills=["CNC"], available_days=[1], overtime_rate=100, max_overtime_per_day=121)
        assert Worker(id="W1", name="W", skills=["CNC"], available_days=[1], overtime_rate=100, max_overtime_per_day=0).max_overtime_per_day == 0
        assert Worker(id="W1", name="W", skills=["CNC"], available_days=[1], overtime_rate=100, max_overtime_per_day=120).max_overtime_per_day == 120

    def test_add_order_revalidates_whole_factory(self):
        factory = make_minimal_factory()
        # Adding an order with duplicate op ID or unknown material must fail
        dup_op_order = Order(
            id="ORD-NEW", product="P", due_time=1000, priority=1, late_penalty_per_hour=100,
            operations=[OperationSpec(id="OP-X-A", required_capability="CNC", required_skill="CNC", duration=30)],
        )
        with pytest.raises(ValidationError):
            factory.add_order(dup_op_order)

        bad_mat_order = Order(
            id="ORD-NEW", product="P", due_time=1000, priority=1, late_penalty_per_hour=100,
            material_requirements=[MaterialRequirement(material_id="MAT-UNKNOWN", quantity=2)],
            operations=[OperationSpec(id="OP-NEW-1", required_capability="CNC", required_skill="CNC", duration=30)],
        )
        with pytest.raises(ValidationError):
            factory.add_order(bad_mat_order)
