"""
ReForge – Metrics computation.

compute_metrics(factory, schedule) -> Metrics

Metrics:
  - late_order_count          : int
  - late_minutes_by_order     : dict[order_id, int]  (0 for on-time)
  - total_late_minutes        : int
  - total_late_penalty        : int   (INR; per *started* late hour per order)
  - overtime_minutes_by_worker: dict[worker_id, int]
  - total_overtime_minutes    : int
  - overtime_cost_by_worker   : dict[worker_id, int]  (INR, rounded up per worker)
  - total_overtime_cost       : int
  - unscheduled_op_count      : int
  - incomplete_orders         : list[order_id]  (at least one op unscheduled)
  - complete_late_orders      : list[order_id]
  - complete_ontime_orders    : list[order_id]

Late = last operation ends after due_time.
Penalty = ceil(late_minutes / 60) * late_penalty_per_hour.
Overtime cost: sum of per-worker (ot_minutes * rate + 59) // 60 (prorated by minute, rounded up once per worker).
Incomplete orders are listed separately and NOT counted as late or on-time.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from reforge.models import (
    Factory,
    Schedule,
    REG_END_OFFSET,
    OT_END_OFFSET,
    MINUTES_PER_DAY,
    day_of,
)


@dataclass
class Metrics:
    late_order_count: int = 0
    late_minutes_by_order: dict[str, int] = field(default_factory=dict)
    total_late_minutes: int = 0
    total_late_penalty: int = 0

    overtime_minutes_by_worker: dict[str, int] = field(default_factory=dict)
    total_overtime_minutes: int = 0
    overtime_cost_by_worker: dict[str, int] = field(default_factory=dict)
    total_overtime_cost: int = 0

    unscheduled_op_count: int = 0
    incomplete_orders: list[str] = field(default_factory=list)
    complete_late_orders: list[str] = field(default_factory=list)
    complete_ontime_orders: list[str] = field(default_factory=list)


def compute_metrics(factory: Factory, schedule: Schedule) -> Metrics:
    m = Metrics()

    # Build op->assignment map
    asgn_map: dict[str, int] = {}  # op_id -> end time
    asgn_start_map: dict[str, int] = {}  # op_id -> start time
    for asgn in schedule.assignments:
        if asgn.operation_id not in asgn_map:
            asgn_map[asgn.operation_id] = asgn.end
            asgn_start_map[asgn.operation_id] = asgn.start

    scheduled_ops = set(asgn_map.keys())

    # --- Unscheduled and incomplete ---
    for order in factory.orders:
        op_ids = [op.id for op in order.operations]
        unscheduled_in_order = [oid for oid in op_ids if oid not in scheduled_ops]
        m.unscheduled_op_count += len(unscheduled_in_order)
        if unscheduled_in_order:
            m.incomplete_orders.append(order.id)

    # --- Late / on-time (complete orders only) ---
    for order in factory.orders:
        if order.id in m.incomplete_orders:
            continue
        last_op_id = order.operations[-1].id
        last_end = asgn_map[last_op_id]
        late_mins = max(0, last_end - order.due_time)
        m.late_minutes_by_order[order.id] = late_mins
        if late_mins > 0:
            m.late_order_count += 1
            m.total_late_minutes += late_mins
            penalty = math.ceil(late_mins / 60) * order.late_penalty_per_hour
            m.total_late_penalty += penalty
            m.complete_late_orders.append(order.id)
        else:
            m.complete_ontime_orders.append(order.id)

    # --- Overtime ---
    worker_ot: dict[str, int] = defaultdict(int)
    for asgn in schedule.assignments:
        wid = asgn.worker_id
        d = day_of(asgn.start)
        base = (d - 1) * MINUTES_PER_DAY
        reg_end = base + REG_END_OFFSET
        ot_end = base + OT_END_OFFSET
        ot_s = max(asgn.start, reg_end)
        ot_e = min(asgn.end, ot_end)
        if ot_e > ot_s:
            worker_ot[wid] += ot_e - ot_s

    worker_map = {w.id: w for w in factory.workers}
    for wid, ot_mins in worker_ot.items():
        m.overtime_minutes_by_worker[wid] = ot_mins
        m.total_overtime_minutes += ot_mins
        worker = worker_map.get(wid)
        if worker:
            cost = (ot_mins * worker.overtime_rate + 59) // 60
            m.overtime_cost_by_worker[wid] = cost
            m.total_overtime_cost += cost

    return m
