"""
ReForge – Deterministic disruption repair engine & strategy comparison (Phase 1B).

Reuses slot-search and material-timeline primitives from reforge.scheduler
without duplicating them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from reforge.checker import check
from reforge.metrics import compute_metrics
from reforge.models import (
    Assignment,
    DisruptionEvent,
    Factory,
    MachineBreakdown,
    Order,
    RecoveryContext,
    RushOrder,
    Schedule,
    Violation,
    validate_event_for_factory,
)
from reforge.scheduler import (
    SchedulingState,
    SkipReason,
    find_earliest_slot_for_op,
)

SequencingRule = Literal["EDD", "PRIORITY_FIRST", "PENALTY_FIRST"]
ChangeMode = Literal["MINIMAL", "FULL"]


class RepairDirective(BaseModel):
    """Strict directive controlling repair sequencing, pinning, and overtime scope."""
    model_config = ConfigDict(extra="forbid")

    sequencing: SequencingRule = "EDD"
    change_mode: ChangeMode = "MINIMAL"
    allow_overtime: bool = False
    front_orders: list[str] = Field(default_factory=list)
    lock_orders: list[str] = Field(default_factory=list)
    unlock_orders: list[str] = Field(default_factory=list)
    overtime_orders: list[str] | None = None

    @model_validator(mode="after")
    def _validate_self(self) -> "RepairDirective":
        for fname, lst in [
            ("front_orders", self.front_orders),
            ("lock_orders", self.lock_orders),
            ("unlock_orders", self.unlock_orders),
        ]:
            if len(lst) != len(set(lst)):
                raise ValueError(f"Duplicate order IDs in {fname}: {lst}")
        if self.overtime_orders is not None:
            if len(self.overtime_orders) != len(set(self.overtime_orders)):
                raise ValueError(f"Duplicate order IDs in overtime_orders: {self.overtime_orders}")
            if not self.allow_overtime:
                raise ValueError("overtime_orders cannot be set when allow_overtime is False")
        if self.change_mode == "FULL" and self.unlock_orders:
            raise ValueError("unlock_orders cannot be non-empty when change_mode is FULL")
        overlap = set(self.lock_orders) & set(self.unlock_orders)
        if overlap:
            raise ValueError(f"Orders cannot be both locked and unlocked: {sorted(overlap)}")
        return self

    def canonical_key(self) -> tuple:
        return (
            self.sequencing,
            self.change_mode,
            self.allow_overtime,
            tuple(self.front_orders),
            tuple(sorted(self.lock_orders)),
            tuple(sorted(self.unlock_orders)),
            None if self.overtime_orders is None else tuple(sorted(self.overtime_orders)),
        )


def schedule_key(schedule: Schedule) -> tuple[tuple[str, str, str, int, int], ...]:
    """Canonical hashable key for deduplicating schedules."""
    return tuple(sorted(
        (a.operation_id, a.machine_id, a.worker_id, a.start, a.end)
        for a in schedule.assignments
    ))


def validate_directive_for_factory(
    factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
    directive: RepairDirective,
    affected_op_ids: set[str] | None = None,
) -> str | None:
    """
    Validate *directive* against *factory*, *original_schedule*, and *context*.
    Returns None if valid, or a clear error reason string if invalid.
    """
    order_ids = {o.id for o in factory.orders}
    for fname, lst in [
        ("front_orders", directive.front_orders),
        ("lock_orders", directive.lock_orders),
        ("unlock_orders", directive.unlock_orders),
    ]:
        unknown = [oid for oid in lst if oid not in order_ids]
        if unknown:
            return f"Unknown order IDs in {fname}: {unknown}"

    if directive.overtime_orders is not None:
        unknown_ot = [oid for oid in directive.overtime_orders if oid not in order_ids]
        if unknown_ot:
            return f"Unknown order IDs in overtime_orders: {unknown_ot}"

    if directive.lock_orders:
        if affected_op_ids is None:
            affected_op_ids = identify_affected_operations(factory, original_schedule, context)
        orig_op_ids = {a.operation_id for a in original_schedule.assignments}
        frozen_op_ids = {a.operation_id for a in context.frozen_assignments}
        order_map = {o.id: o for o in factory.orders}
        orig_by_op = {a.operation_id: a for a in original_schedule.assignments}

        for oid in directive.lock_orders:
            order = order_map[oid]
            # Reject if order is new (not in original_schedule)
            if not any(op.id in orig_op_ids for op in order.operations):
                return f"Cannot lock order '{oid}': new order not in original schedule"
            for op in order.operations:
                if op.id in frozen_op_ids:
                    continue
                if op.id in affected_op_ids:
                    return f"Cannot lock order '{oid}': operation '{op.id}' is aborted or affected"
                oa = orig_by_op.get(op.id)
                if oa is None:
                    return f"Cannot lock order '{oid}': operation '{op.id}' missing from original schedule"
                if oa.start < context.now:
                    return f"Cannot lock order '{oid}': operation '{op.id}' starts before now"
                overlaps_dt = any(
                    _overlaps(oa.start, oa.end, ds, de)
                    for ds, de in context.machine_downtime.get(oa.machine_id, [])
                )
                if overlaps_dt:
                    return f"Cannot lock order '{oid}': operation '{op.id}' overlaps downtime"

    return None


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def build_recovery_context(
    original_schedule: Schedule,
    event: DisruptionEvent,
    prior_downtime: dict[str, list[tuple[int, int]]] | None = None,
) -> tuple[RecoveryContext, list[str]]:
    """
    Derive RecoveryContext(now, machine_downtime, frozen_assignments) and
    the list of aborted operation IDs from *original_schedule* and *event*,
    merging any *prior_downtime* from previously approved events.

    Rules:
      - Finished work (end <= now) is frozen.
      - In-progress work (start < now < end) is frozen, unless its machine
        breaks at now; then it is aborted (progress lost, whole op rescheduled).
      - Future work (start >= now) is not frozen.
    """
    downtime: dict[str, list[tuple[int, int]]] = {}
    if prior_downtime:
        for mid, intervals in prior_downtime.items():
            downtime[mid] = list(intervals)

    if isinstance(event, MachineBreakdown):
        now = event.start
        downtime.setdefault(event.machine_id, []).append((event.start, event.end))
    else:
        now = event.arrival

    frozen: list[Assignment] = []
    aborted_op_ids: list[str] = []

    for asgn in original_schedule.assignments:
        if asgn.end <= now:
            frozen.append(asgn)
        elif asgn.start < now < asgn.end:
            breaks_at_now = any(
                ds <= now < de
                for ds, de in downtime.get(asgn.machine_id, [])
            )
            if breaks_at_now:
                aborted_op_ids.append(asgn.operation_id)
            else:
                frozen.append(asgn)

    ctx = RecoveryContext(
        now=now,
        machine_downtime=downtime,
        frozen_assignments=frozen,
    )
    return ctx, aborted_op_ids


def identify_affected_operations(
    factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
) -> set[str]:
    """
    Identify all operations affected by the disruption for MINIMAL mode:
      - aborted work
      - non-frozen assignments overlapping machine_downtime
      - all later operations of any order with an affected operation
      - new operations (e.g. rush order) not in original_schedule
    """
    frozen_op_ids = {a.operation_id for a in context.frozen_assignments}
    orig_map = {a.operation_id: a for a in original_schedule.assignments}
    affected: set[str] = set()

    for order in factory.orders:
        order_affected = False
        for op in order.operations:
            if order_affected:
                affected.add(op.id)
                continue

            if op.id in frozen_op_ids:
                continue

            orig_a = orig_map.get(op.id)
            if orig_a is None:
                # Rush order or previously unscheduled op
                order_affected = True
                affected.add(op.id)
                continue

            # Aborted in-progress op
            if orig_a.start < context.now < orig_a.end:
                order_affected = True
                affected.add(op.id)
                continue

            # Future op overlapping downtime
            overlaps_dt = any(
                _overlaps(orig_a.start, orig_a.end, ds, de)
                for ds, de in context.machine_downtime.get(orig_a.machine_id, [])
            )
            if overlaps_dt:
                order_affected = True
                affected.add(op.id)

    return affected


def _order_sort_key(
    order: Order,
    sequencing: SequencingRule,
    rush_set: set[str],
) -> tuple:
    rush_rank = 0 if order.id in rush_set else 1
    if sequencing == "EDD":
        return (rush_rank, order.due_time, order.priority, order.id)
    if sequencing == "PRIORITY_FIRST":
        return (rush_rank, order.priority, order.due_time, order.id)
    if sequencing == "PENALTY_FIRST":
        return (rush_rank, -order.late_penalty_per_hour, order.due_time, order.priority, order.id)
    raise ValueError(f"Unknown sequencing rule: {sequencing}")


def _total_ot_cost(factory: Factory, worker_ot_by_day: dict[str, dict[int, int]]) -> int:
    total = 0
    for w in factory.workers:
        mins = sum(worker_ot_by_day.get(w.id, {}).values())
        if mins > 0:
            total += (mins * w.overtime_rate + 59) // 60
    return total


def repair_schedule(
    factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
    sequencing: SequencingRule = "EDD",
    change_mode: ChangeMode = "MINIMAL",
    allow_overtime: bool = False,
    rush_first: list[str] | None = None,
    front_orders: list[str] | None = None,
    lock_orders: list[str] | None = None,
    unlock_orders: list[str] | None = None,
    overtime_orders: list[str] | None = None,
) -> tuple[Schedule, list[SkipReason], list[Violation]]:
    """
    Deterministic repair scheduler.
    Reuses SchedulingState and find_earliest_slot_for_op from scheduler.py.
    """
    frozen_op_ids = {a.operation_id for a in context.frozen_assignments}
    lock_op_ids: set[str] = set()
    unlock_op_ids: set[str] = set()
    order_map = {o.id: o for o in factory.orders}
    for oid in (lock_orders or []):
        if oid in order_map:
            lock_op_ids.update(op.id for op in order_map[oid].operations)
    for oid in (unlock_orders or []):
        if oid in order_map:
            unlock_op_ids.update(op.id for op in order_map[oid].operations)

    if change_mode == "FULL":
        pinned: list[Assignment] = list(context.frozen_assignments) + [
            a for a in original_schedule.assignments
            if a.operation_id not in frozen_op_ids and a.operation_id in lock_op_ids
        ]
    elif change_mode == "MINIMAL":
        affected_ids = identify_affected_operations(factory, original_schedule, context)
        pinned = list(context.frozen_assignments) + [
            a for a in original_schedule.assignments
            if a.operation_id not in frozen_op_ids
            and (
                a.operation_id in lock_op_ids
                or (a.operation_id not in affected_ids and a.operation_id not in unlock_op_ids)
            )
        ]
    else:
        raise ValueError(f"Unknown change_mode: {change_mode}")

    pinned_by_op: dict[str, Assignment] = {a.operation_id: a for a in pinned}
    orig_by_op: dict[str, Assignment] = {a.operation_id: a for a in original_schedule.assignments}
    first_op_to_order: dict[str, Order] = {o.operations[0].id: o for o in factory.orders}

    state = SchedulingState(factory, blocked_machine_intervals=context.machine_downtime)
    for pa in pinned:
        state.reserve_assignment(
            pa,
            consume_materials_for=first_op_to_order.get(pa.operation_id),
        )

    assignments: list[Assignment] = list(pinned)
    skip_reasons: list[SkipReason] = []

    effective_front = list(front_orders) if front_orders is not None else list(rush_first or [])
    front_rank = {oid: idx for idx, oid in enumerate(effective_front)}
    sorted_orders = sorted(
        factory.orders,
        key=lambda o: (
            0 if o.id in front_rank else 1,
            front_rank.get(o.id, 0),
            _order_sort_key(o, sequencing, set()),
        ),
    )
    overtime_set = set(overtime_orders) if overtime_orders is not None else None

    for order in sorted_orders:
        # Determine pinned prefix and unpinned operations
        unpinned_ops: list[tuple[int, object]] = []
        last_pinned_end = 0
        for idx, op in enumerate(order.operations):
            if op.id in pinned_by_op:
                last_pinned_end = max(last_pinned_end, pinned_by_op[op.id].end)
            else:
                unpinned_ops.append((idx, op))

        if not unpinned_ops:
            continue

        def _try_place_order(use_ot: bool) -> tuple[list[Assignment], list[SkipReason], int | None]:
            placed: list[Assignment] = []
            skips: list[SkipReason] = []
            prev_end = max(context.now, last_pinned_end)
            skip_rest = False
            skip_reason_str = ""

            for op_idx, op in unpinned_ops:
                if skip_rest:
                    skips.append(SkipReason(
                        op.id,
                        order.id,
                        f"Skipped because predecessor failed: {skip_reason_str}",
                    ))
                    continue

                if not state.machines_with_cap.get(op.required_capability):
                    skip_rest = True
                    skip_reason_str = f"No machine has capability '{op.required_capability}'"
                    skips.append(SkipReason(op.id, order.id, skip_reason_str))
                    continue

                if not state.workers_with_skill.get(op.required_skill):
                    skip_rest = True
                    skip_reason_str = f"No worker has skill '{op.required_skill}'"
                    skips.append(SkipReason(op.id, order.id, skip_reason_str))
                    continue

                choice = find_earliest_slot_for_op(
                    state=state,
                    order=order,
                    op=op,
                    is_first_op_of_order=(op_idx == 0),
                    min_start=prev_end,
                    allow_overtime=use_ot,
                    orig_assignment=orig_by_op.get(op.id),
                )
                if choice is None:
                    skip_rest = True
                    skip_reason_str = (
                        f"No valid slot found for op '{op.id}' "
                        f"(cap='{op.required_capability}', skill='{op.required_skill}', "
                        f"duration={op.duration})"
                    )
                    skips.append(SkipReason(op.id, order.id, skip_reason_str))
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
                    placed.append(asgn)
                    prev_end = end

            last_end = prev_end if not skips else None
            return placed, skips, last_end

        snap_before = state.snapshot()
        ot_cost_before = _total_ot_cost(factory, state.worker_ot_by_day)

        placed1, skips1, last_end1 = _try_place_order(use_ot=False)
        is_late_or_incomplete = bool(skips1) or (last_end1 is not None and last_end1 > order.due_time)
        order_can_ot = allow_overtime and (overtime_set is None or order.id in overtime_set)

        if order_can_ot and is_late_or_incomplete:
            score1 = (
                len(skips1),
                max(0, (last_end1 or 0) - order.due_time),
                0,
            )
            snap_after_1 = state.snapshot()
            state.restore(snap_before)

            placed2, skips2, last_end2 = _try_place_order(use_ot=True)
            ot_cost_after_2 = _total_ot_cost(factory, state.worker_ot_by_day)
            score2 = (
                len(skips2),
                max(0, (last_end2 or 0) - order.due_time),
                ot_cost_after_2 - ot_cost_before,
            )

            if score2 < score1:
                assignments.extend(placed2)
                skip_reasons.extend(skips2)
            else:
                state.restore(snap_after_1)
                assignments.extend(placed1)
                skip_reasons.extend(skips1)
        else:
            assignments.extend(placed1)
            skip_reasons.extend(skips1)

    schedule = Schedule(assignments=assignments)
    violations = check(factory, schedule, context=context)
    return schedule, skip_reasons, violations


@dataclass
class StrategyResult:
    sequencing: SequencingRule
    change_mode: ChangeMode
    allow_overtime: bool
    rush_first: list[str]
    schedule: Schedule
    skip_reasons: list[SkipReason]
    violations: list[Violation]
    accepted: bool
    reject_reason: str
    incomplete: bool
    unscheduled_ops: int
    late_orders: int
    late_minutes: int
    late_penalty: int
    overtime_cost: int
    changed_assignments: int
    changed_op_ids: list[str] = field(default_factory=list)
    new_rush_op_ids: list[str] = field(default_factory=list)
    plan_id: str = ""
    source: str = "GRID"
    found_by_both: bool = False
    directive: RepairDirective | None = None

    @property
    def label(self) -> str:
        ot = "OT" if self.allow_overtime else "NO_OT"
        rf = f"+RUSH({','.join(self.rush_first)})" if self.rush_first else ""
        return f"{self.sequencing}|{self.change_mode}|{ot}{rf}"

    @property
    def pareto_tuple(self) -> tuple[int, int, int, int, int]:
        return (
            self.unscheduled_ops,
            self.late_orders,
            self.late_penalty,
            self.overtime_cost,
            self.changed_assignments,
        )


@dataclass
class ComparisonResult:
    factory_used: Factory
    context: RecoveryContext
    aborted_op_ids: list[str]
    affected_op_ids: set[str]
    all_strategies: list[StrategyResult]
    pareto_plans: list[StrategyResult]


def _compute_diff(
    original_schedule: Schedule,
    new_schedule: Schedule,
) -> tuple[list[str], list[str]]:
    orig_map = {a.operation_id: a for a in original_schedule.assignments}
    new_map = {a.operation_id: a for a in new_schedule.assignments}

    changed: list[str] = []
    for op_id, orig_a in sorted(orig_map.items()):
        new_a = new_map.get(op_id)
        if new_a is None or new_a != orig_a:
            changed.append(op_id)

    new_rush = [
        a.operation_id
        for a in sorted(new_schedule.assignments, key=lambda x: (x.start, x.operation_id))
        if a.operation_id not in orig_map
    ]
    return changed, new_rush


def evaluate_directive(
    factory: Factory,
    original_schedule: Schedule,
    context: RecoveryContext,
    directive: RepairDirective,
    affected_op_ids: set[str] | None = None,
    directive_cache: dict[tuple, StrategyResult] | None = None,
    schedule_cache: dict[tuple, StrategyResult] | None = None,
    source: str = "DIRECTIVE",
    plan_id: str = "",
) -> tuple[StrategyResult, bool]:
    """
    Validate, repair, check, and compute metrics for *directive*.
    Never crashes on invalid directives; returns accepted=False with reject_reason.
    Returns (StrategyResult, is_new_schedule).
    """
    d_key = directive.canonical_key()
    if directive_cache is not None and d_key in directive_cache:
        cached = directive_cache[d_key]
        return cached, False

    err = validate_directive_for_factory(
        factory, original_schedule, context, directive, affected_op_ids=affected_op_ids
    )
    if err is not None:
        res = StrategyResult(
            sequencing=directive.sequencing,
            change_mode=directive.change_mode,
            allow_overtime=directive.allow_overtime,
            rush_first=list(directive.front_orders),
            schedule=Schedule(assignments=[]),
            skip_reasons=[],
            violations=[],
            accepted=False,
            reject_reason=err,
            incomplete=True,
            unscheduled_ops=sum(len(o.operations) for o in factory.orders),
            late_orders=0,
            late_minutes=0,
            late_penalty=0,
            overtime_cost=0,
            changed_assignments=0,
            plan_id=plan_id,
            source=source,
            directive=directive,
        )
        if directive_cache is not None:
            directive_cache[d_key] = res
        return res, False

    sched, skips, viols = repair_schedule(
        factory=factory,
        original_schedule=original_schedule,
        context=context,
        sequencing=directive.sequencing,
        change_mode=directive.change_mode,
        allow_overtime=directive.allow_overtime,
        front_orders=directive.front_orders,
        lock_orders=directive.lock_orders,
        unlock_orders=directive.unlock_orders,
        overtime_orders=directive.overtime_orders,
    )
    m = compute_metrics(factory, sched)
    changed_ids, rush_ids = _compute_diff(original_schedule, sched)
    hard_viols = [v for v in viols if v.code != "UNSCHEDULED_OPERATION"]
    if hard_viols:
        accepted = False
        reject_reason = "; ".join(f"{v.code}: {v.message}" for v in hard_viols)
    else:
        accepted = True
        reject_reason = ""

    res = StrategyResult(
        sequencing=directive.sequencing,
        change_mode=directive.change_mode,
        allow_overtime=directive.allow_overtime,
        rush_first=list(directive.front_orders),
        schedule=sched,
        skip_reasons=skips,
        violations=viols,
        accepted=accepted,
        reject_reason=reject_reason,
        incomplete=m.unscheduled_op_count > 0,
        unscheduled_ops=m.unscheduled_op_count,
        late_orders=m.late_order_count,
        late_minutes=m.total_late_minutes,
        late_penalty=m.total_late_penalty,
        overtime_cost=m.total_overtime_cost,
        changed_assignments=len(changed_ids),
        changed_op_ids=changed_ids,
        new_rush_op_ids=rush_ids,
        plan_id=plan_id,
        source=source,
        directive=directive,
    )

    s_key = schedule_key(sched)
    if schedule_cache is not None and s_key in schedule_cache:
        existing = schedule_cache[s_key]
        if directive_cache is not None:
            directive_cache[d_key] = existing
        return existing, False

    if schedule_cache is not None:
        schedule_cache[s_key] = res

    if directive_cache is not None:
        directive_cache[d_key] = res

    return res, accepted


def filter_pareto_plans(results: list[StrategyResult]) -> list[StrategyResult]:
    """
    Apply A4 + B5 Pareto filtering over:
      (unscheduled_ops, late_orders, late_penalty, overtime_cost, changed_assignments).
    """
    valid_results = [r for r in results if r.accepted]
    complete_results = [r for r in valid_results if not r.incomplete]
    if complete_results:
        pool = complete_results
    elif valid_results:
        min_unsched = min(r.unscheduled_ops for r in valid_results)
        pool = [r for r in valid_results if r.unscheduled_ops == min_unsched]
    else:
        pool = []

    seq_rank = {"EDD": 0, "PRIORITY_FIRST": 1, "PENALTY_FIRST": 2}
    mode_rank = {"MINIMAL": 0, "FULL": 1}

    def _source_rank(src: str) -> int:
        if src == "GRID":
            return 0
        if src.startswith("RULE:"):
            return 1
        if src.startswith("LLM:"):
            return 2
        return 3

    def _tie_break_key(r: StrategyResult) -> tuple:
        return (
            r.pareto_tuple,
            r.late_minutes,
            _source_rank(r.source),
            mode_rank[r.change_mode],
            1 if r.allow_overtime else 0,
            seq_rank[r.sequencing],
            len(r.rush_first),
            r.plan_id,
        )

    by_metrics: dict[tuple[int, int, int, int, int], StrategyResult] = {}
    for r in sorted(pool, key=_tie_break_key):
        if r.pareto_tuple not in by_metrics:
            by_metrics[r.pareto_tuple] = r

    deduped = list(by_metrics.values())
    pareto: list[StrategyResult] = []
    for cand in deduped:
        c_tup = cand.pareto_tuple
        dominated = any(
            other.pareto_tuple != c_tup
            and all(o <= c for o, c in zip(other.pareto_tuple, c_tup))
            and any(o < c for o, c in zip(other.pareto_tuple, c_tup))
            for other in deduped
        )
        if not dominated:
            pareto.append(cand)

    pareto.sort(key=lambda r: r.pareto_tuple)
    return pareto


def compare_repair_strategies(
    factory: Factory,
    original_schedule: Schedule,
    event: DisruptionEvent,
    prior_downtime: dict[str, list[tuple[int, int]]] | None = None,
) -> ComparisonResult:
    """
    Generate all combinations of sequencing x change_mode x allow_overtime
    (and rush_first empty / [rush_order.id] for RushOrder events), validate
    each with check(), filter incomplete plans if any complete plan exists,
    deduplicate, and return the Pareto-optimal set.
    """
    validate_event_for_factory(factory, event)
    working_factory = (
        factory.add_order(event.order)
        if isinstance(event, RushOrder)
        else factory
    )
    context, aborted_op_ids = build_recovery_context(
        original_schedule, event, prior_downtime=prior_downtime
    )
    affected_op_ids = identify_affected_operations(
        working_factory, original_schedule, context
    )

    rush_options: list[list[str]] = [[]]
    if isinstance(event, RushOrder):
        rush_options.append([event.order.id])

    all_results: list[StrategyResult] = []
    for sequencing in ("EDD", "PRIORITY_FIRST", "PENALTY_FIRST"):
        for change_mode in ("MINIMAL", "FULL"):
            for allow_overtime in (False, True):
                for rush_first in rush_options:
                    sched, skips, viols = repair_schedule(
                        factory=working_factory,
                        original_schedule=original_schedule,
                        context=context,
                        sequencing=sequencing,
                        change_mode=change_mode,
                        allow_overtime=allow_overtime,
                        rush_first=rush_first or None,
                    )
                    m = compute_metrics(working_factory, sched)
                    changed_ids, rush_ids = _compute_diff(original_schedule, sched)

                    hard_viols = [v for v in viols if v.code != "UNSCHEDULED_OPERATION"]
                    if hard_viols:
                        accepted = False
                        reject_reason = "; ".join(
                            f"{v.code}: {v.message}" for v in hard_viols
                        )
                    else:
                        accepted = True
                        reject_reason = ""

                    all_results.append(StrategyResult(
                        sequencing=sequencing,
                        change_mode=change_mode,
                        allow_overtime=allow_overtime,
                        rush_first=list(rush_first),
                        schedule=sched,
                        skip_reasons=skips,
                        violations=viols,
                        accepted=accepted,
                        reject_reason=reject_reason,
                        incomplete=m.unscheduled_op_count > 0,
                        unscheduled_ops=m.unscheduled_op_count,
                        late_orders=m.late_order_count,
                        late_minutes=m.total_late_minutes,
                        late_penalty=m.total_late_penalty,
                        overtime_cost=m.total_overtime_cost,
                        changed_assignments=len(changed_ids),
                        changed_op_ids=changed_ids,
                        new_rush_op_ids=rush_ids,
                    ))

    valid_results = [r for r in all_results if r.accepted]
    complete_results = [r for r in valid_results if not r.incomplete]
    if complete_results:
        for r in valid_results:
            if r.incomplete:
                r.accepted = False
                r.reject_reason = "Incomplete plan dropped (complete plan exists)"
        pool = complete_results
    elif valid_results:
        min_unsched = min(r.unscheduled_ops for r in valid_results)
        for r in valid_results:
            if r.unscheduled_ops > min_unsched:
                r.accepted = False
                r.reject_reason = (
                    f"More unscheduled ops ({r.unscheduled_ops}) than minimum ({min_unsched})"
                )
        pool = [r for r in valid_results if r.unscheduled_ops == min_unsched]
    else:
        pool = []

    # Deduplicate by pareto_tuple with deterministic tie-break
    seq_rank = {"EDD": 0, "PRIORITY_FIRST": 1, "PENALTY_FIRST": 2}
    mode_rank = {"MINIMAL": 0, "FULL": 1}

    def _tie_break_key(r: StrategyResult) -> tuple:
        return (
            r.pareto_tuple,
            r.late_minutes,
            mode_rank[r.change_mode],
            1 if r.allow_overtime else 0,
            seq_rank[r.sequencing],
            len(r.rush_first),
        )

    by_metrics: dict[tuple[int, int, int, int, int], StrategyResult] = {}
    for r in sorted(pool, key=_tie_break_key):
        if r.pareto_tuple not in by_metrics:
            by_metrics[r.pareto_tuple] = r

    deduped = list(by_metrics.values())

    # Pareto-optimal filtering (minimize every coordinate of pareto_tuple)
    pareto: list[StrategyResult] = []
    for cand in deduped:
        c_tup = cand.pareto_tuple
        dominated = False
        for other in deduped:
            o_tup = other.pareto_tuple
            if o_tup != c_tup and all(o <= c for o, c in zip(o_tup, c_tup)) and any(o < c for o, c in zip(o_tup, c_tup)):
                dominated = True
                break
        if not dominated:
            pareto.append(cand)

    pareto.sort(key=lambda r: r.pareto_tuple)

    return ComparisonResult(
        factory_used=working_factory,
        context=context,
        aborted_op_ids=aborted_op_ids,
        affected_op_ids=affected_op_ids,
        all_strategies=all_results,
        pareto_plans=pareto,
    )
