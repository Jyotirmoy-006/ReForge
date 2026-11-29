"""
ReForge – Domain models (Pydantic v2).

Time is integer minutes from Day 1 00:00.
Horizon: 5 days  → 0 … 7199 inclusive.
Regular time each day: 08:00–16:00  (480–960 relative to day start).
Overtime each day:     16:00–20:00  (960–1200 relative to day start).
Day offset for day d (1-indexed): (d-1) * 1440.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MINUTES_PER_DAY = 1440
DAY_START_OFFSET = 480   # 08:00
REG_END_OFFSET = 960     # 16:00
OT_END_OFFSET = 1200     # 20:00
HORIZON_DAYS = 5
HORIZON_MINUTES = HORIZON_DAYS * MINUTES_PER_DAY   # 7200
MAX_OPERATION_DURATION = 240   # minutes
MAX_OVERTIME_PER_WORKER_PER_DAY = 120   # minutes


def day_of(t: int) -> int:
    """1-indexed calendar day for absolute minute t."""
    return t // MINUTES_PER_DAY + 1


def day_window(day: int) -> tuple[int, int]:
    """Absolute [work_start, work_end) for the given day (1-indexed)."""
    base = (day - 1) * MINUTES_PER_DAY
    return base + DAY_START_OFFSET, base + OT_END_OFFSET


def reg_window(day: int) -> tuple[int, int]:
    """Absolute [reg_start, reg_end) for the given day."""
    base = (day - 1) * MINUTES_PER_DAY
    return base + DAY_START_OFFSET, base + REG_END_OFFSET


# ---------------------------------------------------------------------------
# Factory entities
# ---------------------------------------------------------------------------

class Machine(BaseModel):
    id: str
    name: str
    capabilities: list[str] = Field(min_length=1)


class Worker(BaseModel):
    id: str
    name: str
    skills: list[str] = Field(min_length=1)
    available_days: list[int]           # 1-indexed days worker is available
    overtime_rate: int = Field(ge=0)    # INR per hour
    max_overtime_per_day: int = Field(
        default=MAX_OVERTIME_PER_WORKER_PER_DAY,
        ge=0,
        le=MAX_OVERTIME_PER_WORKER_PER_DAY,
    )


class Delivery(BaseModel):
    arrival: int    # absolute minute
    quantity: int = Field(gt=0)   # units


class Material(BaseModel):
    id: str
    name: str
    unit: str
    initial_stock: int = Field(ge=0)
    deliveries: list[Delivery] = Field(default_factory=list)


class OperationSpec(BaseModel):
    """One step within an order."""
    id: str
    required_capability: str
    required_skill: str
    duration: int = Field(ge=1, le=MAX_OPERATION_DURATION)   # minutes


class MaterialRequirement(BaseModel):
    material_id: str
    quantity: int = Field(gt=0)


class Order(BaseModel):
    id: str
    product: str
    due_time: int           # absolute minute
    priority: Literal[1, 2, 3]
    late_penalty_per_hour: int = Field(ge=0)   # INR, per *started* late hour
    material_requirements: list[MaterialRequirement] = Field(default_factory=list)
    operations: list[OperationSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def _op_ids_unique(self) -> "Order":
        ids = [op.id for op in self.operations]
        if len(ids) != len(set(ids)):
            raise ValueError(f"Order {self.id}: duplicate operation IDs {ids}")
        mat_ids = [req.material_id for req in self.material_requirements]
        if len(mat_ids) != len(set(mat_ids)):
            raise ValueError(f"Order {self.id}: duplicate material_requirements {mat_ids}")
        return self


class Factory(BaseModel):
    machines: list[Machine]
    workers: list[Worker]
    materials: list[Material]
    orders: list[Order]

    @model_validator(mode="after")
    def _validate_factory(self) -> "Factory":
        for entity_list, label in [
            (self.machines, "machine"),
            (self.workers, "worker"),
            (self.materials, "material"),
            (self.orders, "order"),
        ]:
            ids = [e.id for e in entity_list]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Duplicate {label} IDs: {ids}")

        # Operation IDs unique across ALL orders
        all_op_ids: list[str] = []
        for order in self.orders:
            for op in order.operations:
                all_op_ids.append(op.id)
        if len(all_op_ids) != len(set(all_op_ids)):
            raise ValueError(f"Duplicate operation IDs across orders: {all_op_ids}")

        # Every referenced material exists
        mat_ids = {m.id for m in self.materials}
        for order in self.orders:
            for req in order.material_requirements:
                if req.material_id not in mat_ids:
                    raise ValueError(
                        f"Order {order.id}: unknown material_id '{req.material_id}'"
                    )
        return self

    def add_order(self, order: Order | dict) -> "Factory":
        """Return a new Factory with *order* appended, revalidating the whole factory."""
        validated_order = order if isinstance(order, Order) else Order.model_validate(order)
        return Factory.model_validate({
            "machines": [m.model_dump() for m in self.machines],
            "workers": [w.model_dump() for w in self.workers],
            "materials": [m.model_dump() for m in self.materials],
            "orders": [o.model_dump() for o in self.orders] + [validated_order.model_dump()],
        })

    # Convenience look-ups (built lazily)
    def machine_by_id(self, mid: str) -> Machine | None:
        return next((m for m in self.machines if m.id == mid), None)

    def worker_by_id(self, wid: str) -> Worker | None:
        return next((w for w in self.workers if w.id == wid), None)

    def material_by_id(self, mid: str) -> Material | None:
        return next((m for m in self.materials if m.id == mid), None)

    def op_by_id(self, op_id: str) -> tuple[Order, OperationSpec] | None:
        for order in self.orders:
            for op in order.operations:
                if op.id == op_id:
                    return order, op
        return None


# ---------------------------------------------------------------------------
# Schedule
# ---------------------------------------------------------------------------

class Assignment(BaseModel):
    operation_id: str
    machine_id: str
    worker_id: str
    start: int   # absolute minute, inclusive
    end: int     # absolute minute, exclusive


class Schedule(BaseModel):
    assignments: list[Assignment] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Checker output
# ---------------------------------------------------------------------------

ViolationCode = Literal[
    "UNKNOWN_REFERENCE",
    "UNSCHEDULED_OPERATION",
    "DUPLICATE_ASSIGNMENT",
    "WRONG_DURATION",
    "OUTSIDE_WORK_WINDOW",
    "MACHINE_CAPABILITY",
    "MACHINE_OVERLAP",
    "WORKER_SKILL",
    "WORKER_UNAVAILABLE",
    "WORKER_OVERLAP",
    "OVERTIME_LIMIT",
    "PRECEDENCE",
    "MATERIAL_SHORTAGE",
    "MACHINE_UNAVAILABLE",
    "FROZEN_ASSIGNMENT_CHANGED",
    "STARTS_BEFORE_NOW",
]


class Violation(BaseModel):
    code: ViolationCode
    message: str
    affected_ids: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Disruption events & recovery context (Phase 1B)
# ---------------------------------------------------------------------------

class MachineBreakdown(BaseModel):
    type: Literal["machine_breakdown"] = "machine_breakdown"
    machine_id: str
    start: int = Field(ge=0, lt=HORIZON_MINUTES)
    end: int = Field(gt=0, le=HORIZON_MINUTES)

    @model_validator(mode="after")
    def _valid_interval(self) -> "MachineBreakdown":
        if self.end <= self.start:
            raise ValueError(
                f"MachineBreakdown end ({self.end}) must be > start ({self.start})"
            )
        return self


class RushOrder(BaseModel):
    type: Literal["rush_order"] = "rush_order"
    arrival: int = Field(ge=0, lt=HORIZON_MINUTES)
    order: Order


DisruptionEvent = MachineBreakdown | RushOrder


def validate_event_for_factory(factory: Factory, event: DisruptionEvent) -> None:
    """Validate event references against *factory* (e.g., breakdown machine_id)."""
    if isinstance(event, MachineBreakdown):
        if factory.machine_by_id(event.machine_id) is None:
            raise ValueError(
                f"MachineBreakdown references unknown machine_id '{event.machine_id}'"
            )


class RecoveryContext(BaseModel):
    now: int = Field(ge=0)
    machine_downtime: dict[str, list[tuple[int, int]]] = Field(default_factory=dict)
    frozen_assignments: list[Assignment] = Field(default_factory=list)
