"""
ReForge – Constraint checker.

check(factory, schedule) -> list[Violation]

The function is a pure function: it never raises, never modifies its inputs,
and returns ALL violations (not just the first).

Violation codes checked (in order):
  1. UNKNOWN_REFERENCE   – op/machine/worker ID not in factory
  2. UNSCHEDULED_OPERATION – op in factory has no assignment
  3. DUPLICATE_ASSIGNMENT  – same operation_id assigned twice
  4. WRONG_DURATION        – end-start != op.duration, or duration > 240
  5. OUTSIDE_WORK_WINDOW   – start/end outside day [08:00,20:00), or beyond horizon
  6. MACHINE_CAPABILITY    – machine lacks required capability
  7. MACHINE_OVERLAP       – same machine, overlapping half-open intervals
  8. WORKER_SKILL          – worker lacks required skill
  9. WORKER_UNAVAILABLE    – worker not listed as available on that day
 10. WORKER_OVERLAP        – same worker, overlapping half-open intervals
 11. OVERTIME_LIMIT        – worker OT minutes on a day exceed 120
 12. PRECEDENCE            – op_i starts before op_{i-1} ends (within order)
 13. MATERIAL_SHORTAGE     – cumulative stock < demand at first-op start time

Lateness is NOT a violation; compute it via metrics.py.
"""

from __future__ import annotations

from collections import defaultdict

from reforge.models import (
    Assignment,
    Factory,
    RecoveryContext,
    Schedule,
    Violation,
    ViolationCode,
    DAY_START_OFFSET,
    OT_END_OFFSET,
    REG_END_OFFSET,
    MINUTES_PER_DAY,
    HORIZON_MINUTES,
    MAX_OPERATION_DURATION,
    MAX_OVERTIME_PER_WORKER_PER_DAY,
    day_of,
)


def _v(code: ViolationCode, message: str, *affected: str) -> Violation:
    return Violation(code=code, message=message, affected_ids=list(affected))


def _intervals_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    """Half-open [a_start, a_end) overlaps [b_start, b_end) iff they share a point."""
    return a_start < b_end and b_start < a_end


def check(
    factory: Factory,
    schedule: Schedule,
    context: RecoveryContext | None = None,
) -> list[Violation]:
    """
    Validate *schedule* against *factory*.  Returns every violation found.
    Never raises; bad input (wrong types, missing fields) returns violations
    for the parts that can be checked.
    """
    violations: list[Violation] = []

    # -----------------------------------------------------------------------
    # Build look-up maps from factory
    # -----------------------------------------------------------------------
    machine_map = {m.id: m for m in factory.machines}
    worker_map = {w.id: w for w in factory.workers}

    # Map operation_id -> (order, op_spec)
    op_map: dict[str, tuple] = {}
    for order in factory.orders:
        for op in order.operations:
            op_map[op.id] = (order, op)

    # -----------------------------------------------------------------------
    # 1. UNKNOWN_REFERENCE  &  3. DUPLICATE_ASSIGNMENT
    # -----------------------------------------------------------------------
    seen_op_ids: dict[str, list[int]] = defaultdict(list)   # op_id -> [indices]

    for idx, asgn in enumerate(schedule.assignments):
        ids_ok = True

        if asgn.operation_id not in op_map:
            violations.append(_v(
                "UNKNOWN_REFERENCE",
                f"Assignment #{idx}: operation_id '{asgn.operation_id}' not found in factory.",
                asgn.operation_id,
            ))
            ids_ok = False

        if asgn.machine_id not in machine_map:
            violations.append(_v(
                "UNKNOWN_REFERENCE",
                f"Assignment #{idx}: machine_id '{asgn.machine_id}' not found in factory.",
                asgn.machine_id,
            ))
            ids_ok = False

        if asgn.worker_id not in worker_map:
            violations.append(_v(
                "UNKNOWN_REFERENCE",
                f"Assignment #{idx}: worker_id '{asgn.worker_id}' not found in factory.",
                asgn.worker_id,
            ))
            ids_ok = False

        if ids_ok:
            seen_op_ids[asgn.operation_id].append(idx)

    for op_id, indices in seen_op_ids.items():
        if len(indices) > 1:
            violations.append(_v(
                "DUPLICATE_ASSIGNMENT",
                f"Operation '{op_id}' is assigned {len(indices)} times "
                f"(assignment indices: {indices}).",
                op_id,
            ))

    # -----------------------------------------------------------------------
    # 2. UNSCHEDULED_OPERATION
    # -----------------------------------------------------------------------
    scheduled_ops = {asgn.operation_id for asgn in schedule.assignments}
    for order in factory.orders:
        for op in order.operations:
            if op.id not in scheduled_ops:
                violations.append(_v(
                    "UNSCHEDULED_OPERATION",
                    f"Operation '{op.id}' (order '{order.id}') has no assignment.",
                    op.id, order.id,
                ))

    # -----------------------------------------------------------------------
    # Build a filtered list of assignments that have valid references
    # (to avoid spurious downstream errors from unknown-ref assignments)
    # -----------------------------------------------------------------------
    valid_assignments: list[Assignment] = [
        a for a in schedule.assignments
        if (a.operation_id in op_map
            and a.machine_id in machine_map
            and a.worker_id in worker_map)
    ]

    # -----------------------------------------------------------------------
    # Per-assignment checks (4, 5, 6, 8, 9)
    # -----------------------------------------------------------------------
    for asgn in valid_assignments:
        order, op = op_map[asgn.operation_id]
        machine = machine_map[asgn.machine_id]
        worker = worker_map[asgn.worker_id]

        duration = asgn.end - asgn.start

        # 4. WRONG_DURATION
        if duration != op.duration:
            violations.append(_v(
                "WRONG_DURATION",
                f"Operation '{op.id}': expected duration {op.duration} min, "
                f"got {duration} min (start={asgn.start}, end={asgn.end}).",
                op.id, asgn.machine_id, asgn.worker_id,
            ))
        if op.duration > MAX_OPERATION_DURATION:
            violations.append(_v(
                "WRONG_DURATION",
                f"Operation '{op.id}' duration {op.duration} exceeds max "
                f"{MAX_OPERATION_DURATION} minutes.",
                op.id,
            ))

        # 5. OUTSIDE_WORK_WINDOW
        d = day_of(asgn.start)
        base = (d - 1) * MINUTES_PER_DAY
        day_ws = base + DAY_START_OFFSET
        day_we = base + OT_END_OFFSET

        outside = False
        if asgn.start < 0 or asgn.end < 0:
            violations.append(_v(
                "OUTSIDE_WORK_WINDOW",
                f"Operation '{op.id}': negative time (start={asgn.start}, end={asgn.end}).",
                op.id,
            ))
            outside = True
        if asgn.end > HORIZON_MINUTES:
            violations.append(_v(
                "OUTSIDE_WORK_WINDOW",
                f"Operation '{op.id}': end={asgn.end} is beyond the 5-day horizon "
                f"({HORIZON_MINUTES}).",
                op.id,
            ))
            outside = True
        if not outside and (asgn.start < day_ws or asgn.start >= day_we):
            violations.append(_v(
                "OUTSIDE_WORK_WINDOW",
                f"Operation '{op.id}': start={asgn.start} is outside work window "
                f"[{day_ws}, {day_we}) on day {d}.",
                op.id,
            ))
            outside = True
        # end must be <= day_we (operations cannot span days)
        if not outside and asgn.end > day_we:
            violations.append(_v(
                "OUTSIDE_WORK_WINDOW",
                f"Operation '{op.id}': end={asgn.end} exceeds day {d} work window "
                f"end {day_we}.",
                op.id,
            ))
        # start and end must be on the same calendar day
        if day_of(asgn.end - 1) != d and asgn.end != day_we:
            # end is exclusive; end-1 is the last occupied minute
            # If end == day_we that's fine (boundary).  Otherwise different day = bad.
            violations.append(_v(
                "OUTSIDE_WORK_WINDOW",
                f"Operation '{op.id}': spans across midnight "
                f"(start day {d}, end-1 day {day_of(asgn.end - 1)}).",
                op.id,
            ))

        # 6. MACHINE_CAPABILITY
        if op.required_capability not in machine.capabilities:
            violations.append(_v(
                "MACHINE_CAPABILITY",
                f"Machine '{machine.id}' lacks capability '{op.required_capability}' "
                f"required by operation '{op.id}'.",
                op.id, machine.id,
            ))

        # 8. WORKER_SKILL
        if op.required_skill not in worker.skills:
            violations.append(_v(
                "WORKER_SKILL",
                f"Worker '{worker.id}' lacks skill '{op.required_skill}' "
                f"required by operation '{op.id}'.",
                op.id, worker.id,
            ))

        # 9. WORKER_UNAVAILABLE
        if d not in worker.available_days:
            violations.append(_v(
                "WORKER_UNAVAILABLE",
                f"Worker '{worker.id}' is not available on day {d} "
                f"(operation '{op.id}').",
                op.id, worker.id,
            ))

    # -----------------------------------------------------------------------
    # 7. MACHINE_OVERLAP
    # -----------------------------------------------------------------------
    machine_intervals: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for asgn in valid_assignments:
        machine_intervals[asgn.machine_id].append((asgn.start, asgn.end, asgn.operation_id))

    for mid, intervals in machine_intervals.items():
        intervals_sorted = sorted(intervals)
        for i in range(len(intervals_sorted)):
            for j in range(i + 1, len(intervals_sorted)):
                s1, e1, oid1 = intervals_sorted[i]
                s2, e2, oid2 = intervals_sorted[j]
                if s2 >= e1:
                    break  # sorted; no further overlap possible
                violations.append(_v(
                    "MACHINE_OVERLAP",
                    f"Machine '{mid}': operations '{oid1}' [{s1},{e1}) and "
                    f"'{oid2}' [{s2},{e2}) overlap.",
                    mid, oid1, oid2,
                ))

    # -----------------------------------------------------------------------
    # 10. WORKER_OVERLAP  &  11. OVERTIME_LIMIT
    # -----------------------------------------------------------------------
    worker_intervals: dict[str, list[tuple[int, int, str]]] = defaultdict(list)
    for asgn in valid_assignments:
        worker_intervals[asgn.worker_id].append((asgn.start, asgn.end, asgn.operation_id))

    for wid, intervals in worker_intervals.items():
        worker = worker_map[wid]
        intervals_sorted = sorted(intervals)

        # 10. overlap
        for i in range(len(intervals_sorted)):
            for j in range(i + 1, len(intervals_sorted)):
                s1, e1, oid1 = intervals_sorted[i]
                s2, e2, oid2 = intervals_sorted[j]
                if s2 >= e1:
                    break
                violations.append(_v(
                    "WORKER_OVERLAP",
                    f"Worker '{wid}': operations '{oid1}' [{s1},{e1}) and "
                    f"'{oid2}' [{s2},{e2}) overlap.",
                    wid, oid1, oid2,
                ))

        # 11. OVERTIME_LIMIT – count OT minutes per day
        ot_by_day: dict[int, int] = defaultdict(int)
        for s, e, _ in intervals:
            d = day_of(s)
            base = (d - 1) * MINUTES_PER_DAY
            reg_end = base + REG_END_OFFSET
            ot_start = reg_end
            ot_end_abs = base + OT_END_OFFSET
            # OT is the intersection of [s,e) with [reg_end, ot_end_abs)
            ot_s = max(s, ot_start)
            ot_e = min(e, ot_end_abs)
            if ot_e > ot_s:
                ot_by_day[d] += ot_e - ot_s

        for d, ot_mins in ot_by_day.items():
            if ot_mins > worker.max_overtime_per_day:
                violations.append(_v(
                    "OVERTIME_LIMIT",
                    f"Worker '{wid}' has {ot_mins} OT minutes on day {d}, "
                    f"exceeding the limit of {worker.max_overtime_per_day}.",
                    wid,
                ))

    # -----------------------------------------------------------------------
    # 12. PRECEDENCE
    # -----------------------------------------------------------------------
    # Build map: op_id -> assignment end time (for valid ones)
    asgn_map: dict[str, Assignment] = {}
    for asgn in valid_assignments:
        # Only the first occurrence matters (duplicates already flagged)
        if asgn.operation_id not in asgn_map:
            asgn_map[asgn.operation_id] = asgn

    for order in factory.orders:
        for i in range(1, len(order.operations)):
            pred_op = order.operations[i - 1]
            succ_op = order.operations[i]
            if pred_op.id in asgn_map and succ_op.id in asgn_map:
                pred_end = asgn_map[pred_op.id].end
                succ_start = asgn_map[succ_op.id].start
                if succ_start < pred_end:
                    violations.append(_v(
                        "PRECEDENCE",
                        f"Order '{order.id}': operation '{succ_op.id}' starts at "
                        f"{succ_start} before predecessor '{pred_op.id}' ends at "
                        f"{pred_end}.",
                        order.id, pred_op.id, succ_op.id,
                    ))

    # -----------------------------------------------------------------------
    # 13. MATERIAL_SHORTAGE
    # -----------------------------------------------------------------------
    # For each order, material is consumed at the start of its first operation.
    # Stock = initial_stock + deliveries with arrival <= consumption_time.
    # We must check at each distinct consumption time whether cumulative
    # consumption (across orders consuming the same material by that time)
    # exceeds cumulative available stock.

    # Gather consumption events: (time, material_id, quantity, order_id)
    consumption_events: list[tuple[int, str, int, str]] = []
    for order in factory.orders:
        first_op = order.operations[0]
        if first_op.id in asgn_map:
            first_start = asgn_map[first_op.id].start
            for req in order.material_requirements:
                consumption_events.append((first_start, req.material_id, req.quantity, order.id))

    # Sort by time
    consumption_events.sort(key=lambda x: x[0])

    # For each material, build stock timeline
    for mat in factory.materials:
        # Sort deliveries by arrival
        sorted_deliveries = sorted(mat.deliveries, key=lambda d: d.arrival)
        delivery_idx = 0
        cumulative_stock = mat.initial_stock

        # Process consumption events for this material in time order
        for evt_time, mat_id, qty, order_id in consumption_events:
            if mat_id != mat.id:
                continue
            # Add deliveries that arrive <= evt_time
            while delivery_idx < len(sorted_deliveries):
                dlv = sorted_deliveries[delivery_idx]
                if dlv.arrival <= evt_time:
                    cumulative_stock += dlv.quantity
                    delivery_idx += 1
                else:
                    break
            # Check sufficiency
            if cumulative_stock < qty:
                violations.append(_v(
                    "MATERIAL_SHORTAGE",
                    f"Order '{order_id}': requires {qty} units of '{mat.id}' at t={evt_time}, "
                    f"but only {cumulative_stock} available.",
                    order_id, mat.id,
                ))
            else:
                cumulative_stock -= qty

    # -----------------------------------------------------------------------
    # 14. Recovery context checks (when context is provided)
    # -----------------------------------------------------------------------
    if context is not None:
        def _asgn_key(a: Assignment) -> tuple[str, str, str, int, int]:
            return (a.operation_id, a.machine_id, a.worker_id, a.start, a.end)

        frozen_keys = {_asgn_key(fa) for fa in context.frozen_assignments}
        actual_keys = {_asgn_key(a) for a in schedule.assignments}

        # FROZEN_ASSIGNMENT_CHANGED: frozen assignment missing or altered
        for fa in context.frozen_assignments:
            if _asgn_key(fa) not in actual_keys:
                violations.append(_v(
                    "FROZEN_ASSIGNMENT_CHANGED",
                    f"Frozen assignment for operation '{fa.operation_id}' "
                    f"(machine={fa.machine_id}, worker={fa.worker_id}, "
                    f"[{fa.start}, {fa.end})) is missing or altered.",
                    fa.operation_id, fa.machine_id, fa.worker_id,
                ))

        # STARTS_BEFORE_NOW & MACHINE_UNAVAILABLE
        for asgn in schedule.assignments:
            is_frozen = _asgn_key(asgn) in frozen_keys
            if not is_frozen and asgn.start < context.now:
                violations.append(_v(
                    "STARTS_BEFORE_NOW",
                    f"Non-frozen operation '{asgn.operation_id}' starts at {asgn.start} "
                    f"before recovery time now={context.now}.",
                    asgn.operation_id,
                ))

            # Exempt frozen work that ended by now
            if is_frozen and asgn.end <= context.now:
                continue

            for ds, de in context.machine_downtime.get(asgn.machine_id, []):
                if _intervals_overlap(asgn.start, asgn.end, ds, de):
                    violations.append(_v(
                        "MACHINE_UNAVAILABLE",
                        f"Operation '{asgn.operation_id}' [{asgn.start}, {asgn.end}) on "
                        f"machine '{asgn.machine_id}' overlaps downtime [{ds}, {de}).",
                        asgn.operation_id, asgn.machine_id,
                    ))

    return violations
