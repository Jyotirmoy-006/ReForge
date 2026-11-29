"""
ReForge – Greedy baseline scheduler & shared slot-search primitives.

Algorithm: Earliest-Due-Date first (EDD).

Deterministic tie-breaks:
  1. Order processing order:
       (order.due_time, order.priority, order.id) ascending.
     (priority 1 is highest.)
  2. Operation slot selection (within an order, sequentially):
       Across days 1..HORIZON_DAYS, within regular hours [08:00, 16:00),
       evaluate every compatible (machine, worker) pair where:
         - machine has op.required_capability
         - worker has op.required_skill and is available on that day
       For each pair, find the earliest start t >= earliest_allowed where
       BOTH machine and worker are free for the entire [t, t + duration)
       interval (including gaps between existing assignments) and, for the
       first operation of an order, material stock at t (and at all later
       scheduled consumption times) remains non-negative.
       Pick the placement minimizing (start, machine.id, worker.id).

Overtime is NOT used by the baseline scheduler.
Operations must start and end within a single day's regular window [08:00, 16:00).

If an operation cannot be placed, it and all subsequent operations in the same
order are left unscheduled, and a reason string is recorded.

After constructing the schedule, the independent checker is called to validate
it. Any violations are surfaced so the caller knows the schedule is invalid.
"""

from __future__ import annotations

from collections import defaultdict
from typing import NamedTuple

from reforge.checker import check
from reforge.models import (
    Assignment,
    Factory,
    Machine,
    OperationSpec,
    Order,
    Schedule,
    Violation,
    Worker,
    DAY_START_OFFSET,
    OT_END_OFFSET,
    REG_END_OFFSET,
    MINUTES_PER_DAY,
    HORIZON_DAYS,
    day_of,
)


class SkipReason(NamedTuple):
    operation_id: str
    order_id: str
    reason: str


class SchedulingState:
    """Mutable resource-occupancy & material-consumption state with snapshot/restore."""

    def __init__(
        self,
        factory: Factory,
        blocked_machine_intervals: dict[str, list[tuple[int, int]]] | None = None,
    ) -> None:
        self.factory = factory
        self.machine_busy: dict[str, list[tuple[int, int]]] = defaultdict(list)
        if blocked_machine_intervals:
            for mid, intervals in blocked_machine_intervals.items():
                self.machine_busy[mid].extend(intervals)

        self.worker_busy: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.worker_ot_by_day: dict[str, dict[int, int]] = defaultdict(lambda: defaultdict(int))

        self.initial_stock: dict[str, int] = {m.id: m.initial_stock for m in factory.materials}
        self.material_deliveries: dict[str, list[tuple[int, int]]] = {
            m.id: sorted((d.arrival, d.quantity) for d in m.deliveries)
            for m in factory.materials
        }
        self.committed_consumptions: dict[str, list[tuple[int, int]]] = defaultdict(list)

        self.machines_with_cap: dict[str, list[Machine]] = defaultdict(list)
        for m in factory.machines:
            for cap in m.capabilities:
                self.machines_with_cap[cap].append(m)

        self.workers_with_skill: dict[str, list[Worker]] = defaultdict(list)
        for w in factory.workers:
            for sk in w.skills:
                self.workers_with_skill[sk].append(w)

    def snapshot(self) -> tuple:
        return (
            {k: list(v) for k, v in self.machine_busy.items()},
            {k: list(v) for k, v in self.worker_busy.items()},
            {k: dict(v) for k, v in self.worker_ot_by_day.items()},
            {k: list(v) for k, v in self.committed_consumptions.items()},
        )

    def restore(self, snap: tuple) -> None:
        mb, wb, wot, cc = snap
        self.machine_busy = defaultdict(list, {k: list(v) for k, v in mb.items()})
        self.worker_busy = defaultdict(list, {k: list(v) for k, v in wb.items()})
        self.worker_ot_by_day = defaultdict(
            lambda: defaultdict(int),
            {k: defaultdict(int, v) for k, v in wot.items()},
        )
        self.committed_consumptions = defaultdict(list, {k: list(v) for k, v in cc.items()})

    def reserve_assignment(self, asgn: Assignment, consume_materials_for: Order | None = None) -> None:
        """Reserve machine, worker, worker daily OT, and (optionally) order materials."""
        self.machine_busy[asgn.machine_id].append((asgn.start, asgn.end))
        self.worker_busy[asgn.worker_id].append((asgn.start, asgn.end))

        d = day_of(asgn.start)
        base = (d - 1) * MINUTES_PER_DAY
        reg_end = base + REG_END_OFFSET
        ot_end = base + OT_END_OFFSET
        ot_s = max(asgn.start, reg_end)
        ot_e = min(asgn.end, ot_end)
        if ot_e > ot_s:
            self.worker_ot_by_day[asgn.worker_id][d] += ot_e - ot_s

        if consume_materials_for is not None:
            for req in consume_materials_for.material_requirements:
                self.committed_consumptions[req.material_id].append((asgn.start, req.quantity))

    def material_ok_at(self, mat_id: str, qty: int, t: int) -> bool:
        """
        Return True iff consuming *qty* of *mat_id* at time *t* leaves
        non-negative stock at *t* and at every already-committed consumption
        time >= *t*.
        """
        if qty == 0:
            return True
        if mat_id not in self.initial_stock:
            return False

        events: list[tuple[int, int, int]] = []  # (time, kind_order, delta)
        for arr, dq in self.material_deliveries[mat_id]:
            events.append((arr, 0, dq))
        for ct, cq in self.committed_consumptions[mat_id]:
            events.append((ct, 1, -cq))
        events.append((t, 1, -qty))
        events.sort(key=lambda x: (x[0], x[1]))

        stock = self.initial_stock[mat_id]
        for _, kind, delta in events:
            stock += delta
            if kind == 1 and stock < 0:
                return False
        return True

    def order_materials_ok_at(self, order: Order, t: int) -> bool:
        for req in order.material_requirements:
            if not self.material_ok_at(req.material_id, req.quantity, t):
                return False
        return True

    def next_material_delivery_after(self, order: Order, t: int) -> int | None:
        next_arr: int | None = None
        for req in order.material_requirements:
            for arr, _ in self.material_deliveries.get(req.material_id, []):
                if arr > t:
                    if next_arr is None or arr < next_arr:
                        next_arr = arr
                    break
        return next_arr


def earliest_joint_slot(
    state: SchedulingState,
    m_busy_sorted: list[tuple[int, int]],
    w_busy_sorted: list[tuple[int, int]],
    worker: Worker,
    day: int,
    earliest: int,
    duration: int,
    window_end: int,
    order: Order,
    check_materials: bool,
) -> int | None:
    """
    Find the earliest start t >= earliest such that [t, t + duration) <= window_end,
    neither machine nor worker is busy, worker daily overtime cap is respected,
    and (if check_materials) materials are available at t.
    """
    base = (day - 1) * MINUTES_PER_DAY
    reg_end = base + REG_END_OFFSET
    ot_end = base + OT_END_OFFSET
    used_ot = state.worker_ot_by_day[worker.id].get(day, 0)

    t = earliest
    while t + duration <= window_end:
        m_conflict = False
        for s, e in m_busy_sorted:
            if s >= t + duration:
                break
            if e > t:
                t = e
                m_conflict = True
                break
        if m_conflict:
            continue

        w_conflict = False
        for s, e in w_busy_sorted:
            if s >= t + duration:
                break
            if e > t:
                t = e
                w_conflict = True
                break
        if w_conflict:
            continue

        # Enforce worker daily overtime cap (added_ot only increases as t increases)
        added_ot = max(0, min(t + duration, ot_end) - max(t, reg_end))
        if used_ot + added_ot > worker.max_overtime_per_day:
            return None

        if check_materials and not state.order_materials_ok_at(order, t):
            next_arr = state.next_material_delivery_after(order, t)
            if next_arr is None or next_arr + duration > window_end:
                return None
            t = next_arr
            continue

        return t

    return None


def find_earliest_slot_for_op(
    state: SchedulingState,
    order: Order,
    op: OperationSpec,
    is_first_op_of_order: bool,
    min_start: int,
    allow_overtime: bool = False,
    orig_assignment: Assignment | None = None,
) -> tuple[int, str, str] | None:
    """
    Find the earliest valid (start, machine_id, worker_id) for *op* starting
    at or after *min_start*, using regular hours only unless *allow_overtime*
    is True.

    Tie-break:
      - When *orig_assignment* is None (baseline): (start, machine_id, worker_id).
      - When *orig_assignment* is provided (repair): (start, same_mw, same_m, same_w, machine_id, worker_id)
        where same_mw/same_m/same_w are 0 if matching original else 1.
    """
    cap_machines = sorted(
        state.machines_with_cap.get(op.required_capability, []),
        key=lambda m: m.id,
    )
    skill_workers = sorted(
        state.workers_with_skill.get(op.required_skill, []),
        key=lambda w: w.id,
    )
    if not cap_machines or not skill_workers:
        return None

    best_key: tuple | None = None
    best_choice: tuple[int, str, str] | None = None

    for day in range(1, HORIZON_DAYS + 1):
        base = (day - 1) * MINUTES_PER_DAY
        day_start = base + DAY_START_OFFSET
        window_end = base + (OT_END_OFFSET if allow_overtime else REG_END_OFFSET)

        earliest = max(day_start, min_start)
        if earliest + op.duration > window_end:
            continue

        for machine in cap_machines:
            m_busy_sorted = sorted(state.machine_busy[machine.id])
            for worker in skill_workers:
                if day not in worker.available_days:
                    continue
                w_busy_sorted = sorted(state.worker_busy[worker.id])
                cand_start = earliest_joint_slot(
                    state=state,
                    m_busy_sorted=m_busy_sorted,
                    w_busy_sorted=w_busy_sorted,
                    worker=worker,
                    day=day,
                    earliest=earliest,
                    duration=op.duration,
                    window_end=window_end,
                    order=order,
                    check_materials=is_first_op_of_order,
                )
                if cand_start is None:
                    continue

                if orig_assignment is not None:
                    same_mw = 0 if (machine.id == orig_assignment.machine_id and worker.id == orig_assignment.worker_id) else 1
                    same_m = 0 if machine.id == orig_assignment.machine_id else 1
                    same_w = 0 if worker.id == orig_assignment.worker_id else 1
                    key: tuple = (cand_start, same_mw, same_m, same_w, machine.id, worker.id)
                else:
                    key = (cand_start, machine.id, worker.id)

                if best_key is None or key < best_key:
                    best_key = key
                    best_choice = (cand_start, machine.id, worker.id)

        if best_choice is not None:
            break

    return best_choice


def schedule_factory(
    factory: Factory,
    blocked_machine_intervals: dict[str, list[tuple[int, int]]] | None = None,
) -> tuple[Schedule, list[SkipReason], list[Violation]]:
    """
    Greedy EDD baseline scheduler.

    Parameters
    ----------
    factory : Factory
        The factory specification.
    blocked_machine_intervals : dict[str, list[tuple[int, int]]] | None
        Optional mapping of machine_id -> list of [start, end) intervals
        during which that machine is unavailable.

    Returns
    -------
    schedule : Schedule
        The constructed (possibly partial) schedule.
    skip_reasons : list[SkipReason]
        One entry per operation that could not be placed.
    violations : list[Violation]
        Output of the independent checker on the produced schedule.
    """
    sorted_orders = sorted(
        factory.orders,
        key=lambda o: (o.due_time, o.priority, o.id),
    )

    state = SchedulingState(factory, blocked_machine_intervals=blocked_machine_intervals)
    assignments: list[Assignment] = []
    skip_reasons: list[SkipReason] = []

    for order in sorted_orders:
        skip_rest = False
        skip_reason_str = ""
        prev_end: int = 0

        for op_idx, op in enumerate(order.operations):
            if skip_rest:
                skip_reasons.append(SkipReason(
                    op.id,
                    order.id,
                    f"Skipped because predecessor failed: {skip_reason_str}",
                ))
                continue

            if not state.machines_with_cap.get(op.required_capability):
                skip_rest = True
                skip_reason_str = f"No machine has capability '{op.required_capability}'"
                skip_reasons.append(SkipReason(op.id, order.id, skip_reason_str))
                continue

            if not state.workers_with_skill.get(op.required_skill):
                skip_rest = True
                skip_reason_str = f"No worker has skill '{op.required_skill}'"
                skip_reasons.append(SkipReason(op.id, order.id, skip_reason_str))
                continue

            choice = find_earliest_slot_for_op(
                state=state,
                order=order,
                op=op,
                is_first_op_of_order=(op_idx == 0),
                min_start=prev_end,
                allow_overtime=False,
            )

            if choice is None:
                skip_rest = True
                skip_reason_str = (
                    f"No valid slot found for op '{op.id}' "
                    f"(cap='{op.required_capability}', skill='{op.required_skill}', "
                    f"duration={op.duration})"
                )
                skip_reasons.append(SkipReason(op.id, order.id, skip_reason_str))
            else:
                start, mid, wid = choice
                end = start + op.duration
                asgn = Assignment(
                    operation_id=op.id,
                    machine_id=mid,
                    worker_id=wid,
                    start=start,
                    end=end,
                )
                state.reserve_assignment(
                    asgn,
                    consume_materials_for=order if op_idx == 0 else None,
                )
                assignments.append(asgn)
                prev_end = end

    schedule = Schedule(assignments=assignments)
    violations = check(factory, schedule)
    return schedule, skip_reasons, violations
