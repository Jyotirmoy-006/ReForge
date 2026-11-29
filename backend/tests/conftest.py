"""
ReForge – shared test fixtures and helpers.
"""

from __future__ import annotations

from reforge.models import (
    Assignment,
    Factory,
    Machine,
    MaterialRequirement,
    Order,
    OperationSpec,
    Schedule,
    Worker,
    Material,
    Delivery,
)

# ---------------------------------------------------------------------------
# Minimal valid factory for unit tests
# ---------------------------------------------------------------------------
# Day 1 regular window: [480, 960)
# Day 2 regular window: [1920, 2400)


def make_minimal_factory() -> Factory:
    """
    Smallest believable factory:
      2 machines (CNC cap on both, WELD cap on both)
      2 workers  (CNC+WELD skills, available all 5 days)
      1 material (ample stock)
      1 order    (2 ops: CNC then WELD, 60 min each)
    """
    return Factory(
        machines=[
            Machine(id="M1", name="Machine 1", capabilities=["CNC", "WELD"]),
            Machine(id="M2", name="Machine 2", capabilities=["CNC", "WELD"]),
        ],
        workers=[
            Worker(id="W1", name="Worker 1", skills=["CNC", "WELD"],
                   available_days=[1, 2, 3, 4, 5], overtime_rate=300),
            Worker(id="W2", name="Worker 2", skills=["CNC", "WELD"],
                   available_days=[1, 2, 3, 4, 5], overtime_rate=300),
        ],
        materials=[
            Material(id="MAT-A", name="Material A", unit="units",
                     initial_stock=100, deliveries=[]),
        ],
        orders=[
            Order(
                id="ORD-X",
                product="Widget",
                due_time=1200,
                priority=1,
                late_penalty_per_hour=1000,
                material_requirements=[
                    MaterialRequirement(material_id="MAT-A", quantity=5),
                ],
                operations=[
                    OperationSpec(id="OP-X-A", required_capability="CNC",
                                  required_skill="CNC", duration=60),
                    OperationSpec(id="OP-X-B", required_capability="WELD",
                                  required_skill="WELD", duration=60),
                ],
            ),
        ],
    )


def make_minimal_valid_schedule(factory: Factory) -> Schedule:
    """
    A valid schedule for the minimal factory:
      OP-X-A: M1, W1, start=480, end=540  (Day 1 08:00-09:00)
      OP-X-B: M1, W1, start=540, end=600  (Day 1 09:00-10:00)
    """
    return Schedule(assignments=[
        Assignment(operation_id="OP-X-A", machine_id="M1", worker_id="W1",
                   start=480, end=540),
        Assignment(operation_id="OP-X-B", machine_id="M1", worker_id="W1",
                   start=540, end=600),
    ])
