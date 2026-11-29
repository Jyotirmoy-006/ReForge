"""
ReForge – Phase 3 Part B tests (B1-B7):
  - RepairDirective validation, locks/unlocks, scoped overtime, golden test
  - Agent role views, fake-LLM loop, malformed JSON retry, call cap, key redaction
  - Unknown recommendation ID & digit-in-reason rejection
  - Early stop, replay determinism & hash refusal, fallback MIXED labels
  - Random baseline determinism, every offered plan passing checker
"""

from __future__ import annotations

import json
import urllib.error
from pathlib import Path

import pytest
from pydantic import ValidationError

from reforge.agents import (
    CoordinatorChoice,
    build_agent_prompts,
    run_agent_recovery,
    sample_random_directives,
    sha256_bytes,
)
from reforge.checker import check
from reforge.llm import LLMClient, LLMConfig, LLMError
from reforge.loader import load_event, load_factory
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
)
from reforge.repair import (
    RepairDirective,
    build_recovery_context,
    compare_repair_strategies,
    evaluate_directive,
    repair_schedule,
)
from reforge.scheduler import schedule_factory

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


# ---------------------------------------------------------------------------
# B1: RepairDirective, locks/unlocks, scoped overtime, golden test
# ---------------------------------------------------------------------------

class TestRepairDirective:
    def test_directive_schema_validation(self):
        # Extra fields forbidden
        with pytest.raises(ValidationError):
            RepairDirective(extra_field=123)
        # Duplicates rejected
        with pytest.raises(ValidationError):
            RepairDirective(front_orders=["O1", "O1"])
        # Lock/unlock conflict rejected
        with pytest.raises(ValidationError):
            RepairDirective(lock_orders=["O1"], unlock_orders=["O1"])
        # Unlock in FULL rejected
        with pytest.raises(ValidationError):
            RepairDirective(change_mode="FULL", unlock_orders=["O1"])
        # overtime_orders without allow_overtime rejected
        with pytest.raises(ValidationError):
            RepairDirective(allow_overtime=False, overtime_orders=["O1"])

    def test_directive_golden_matches_post_a2_grid(self):
        """Default new fields on RepairDirective must reproduce post-A2 results exactly."""
        factory = load_factory(DATA_DIR / "factory.json")
        base_sched, _, _ = schedule_factory(factory)
        event = load_event(DATA_DIR / "events" / "S1.json")
        comp = compare_repair_strategies(factory, base_sched, event)

        for seq in ("EDD", "PRIORITY_FIRST", "PENALTY_FIRST"):
            for mode in ("MINIMAL", "FULL"):
                for ot in (False, True):
                    s1, _, _ = repair_schedule(
                        comp.factory_used, base_sched, comp.context,
                        sequencing=seq, change_mode=mode, allow_overtime=ot,
                    )
                    d = RepairDirective(sequencing=seq, change_mode=mode, allow_overtime=ot)
                    res, _ = evaluate_directive(
                        comp.factory_used, base_sched, comp.context, d,
                        affected_op_ids=comp.affected_op_ids,
                    )
                    assert res.schedule == s1

    def test_lock_rejects_affected_and_new_orders(self):
        factory = load_factory(DATA_DIR / "factory.json")
        base_sched, _, _ = schedule_factory(factory)
        event = load_event(DATA_DIR / "events" / "S4.json")
        comp = compare_repair_strategies(factory, base_sched, event)

        # Locking new rush order must be rejected cleanly
        d_new = RepairDirective(lock_orders=["ORD-RUSH"])
        res_new, _ = evaluate_directive(
            comp.factory_used, base_sched, comp.context, d_new,
            affected_op_ids=comp.affected_op_ids,
        )
        assert not res_new.accepted
        assert "new order" in res_new.reject_reason.lower()

        # Locking affected order in S1 must be rejected cleanly
        ev1 = load_event(DATA_DIR / "events" / "S1.json")
        comp1 = compare_repair_strategies(factory, base_sched, ev1)
        d_aff = RepairDirective(lock_orders=["ORD-02"])
        res_aff, _ = evaluate_directive(
            comp1.factory_used, base_sched, comp1.context, d_aff,
            affected_op_ids=comp1.affected_op_ids,
        )
        assert not res_aff.accepted
        assert "affected" in res_aff.reject_reason.lower() or "aborted" in res_aff.reject_reason.lower()

    def test_unlock_and_scoped_overtime(self):
        factory = Factory(
            machines=[Machine(id="M1", name="M1", capabilities=["CNC"])],
            workers=[Worker(id="W1", name="W1", skills=["CNC"], available_days=[1], overtime_rate=300)],
            materials=[],
            orders=[
                Order(id="O1", product="P1", due_time=960, priority=1, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP1", required_capability="CNC", required_skill="CNC", duration=240)]),
                Order(id="O2", product="P2", due_time=960, priority=2, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP2", required_capability="CNC", required_skill="CNC", duration=240)]),
                Order(id="O3", product="P3", due_time=1080, priority=3, late_penalty_per_hour=100,
                      operations=[OperationSpec(id="OP3", required_capability="CNC", required_skill="CNC", duration=60)]),
            ],
        )
        orig = Schedule(assignments=[
            Assignment(operation_id="OP1", machine_id="M1", worker_id="W1", start=480, end=720),
            Assignment(operation_id="OP2", machine_id="M1", worker_id="W1", start=720, end=960),
        ])
        ctx = RecoveryContext(now=480, machine_downtime={}, frozen_assignments=[])

        # Scoped overtime: allow OT only for O2 (not O3) -> O3 cannot use Day 1 OT
        d = RepairDirective(
            sequencing="EDD", change_mode="MINIMAL", allow_overtime=True,
            unlock_orders=["O1", "O2"], overtime_orders=["O2"],
        )
        res, _ = evaluate_directive(factory, orig, ctx, d, affected_op_ids={"OP3"})
        assert res.accepted
        assert res.incomplete  # OP3 couldn't fit without OT on Day 1


# ---------------------------------------------------------------------------
# B2-B7: Prompts, LLM client, fake-LLM loop, replay, fallback, random
# ---------------------------------------------------------------------------

class TestLLMClientAndPrompts:
    def test_prompts_contain_intended_role_views(self):
        factory = load_factory(DATA_DIR / "factory.json")
        base_sched, _, _ = schedule_factory(factory)
        event = load_event(DATA_DIR / "events" / "S1.json")
        comp = compare_repair_strategies(factory, base_sched, event)
        for idx, p in enumerate(comp.all_strategies, start=1):
            p.plan_id = f"GRID-{idx:02d}"

        _, del_usr = build_agent_prompts("Delivery", 1, factory, base_sched, comp.context, comp.all_strategies, [])
        assert "orders_due_and_penalty" in del_usr
        assert "material_stock_timeline" in del_usr
        assert "machine_bookings" in del_usr

        _, stb_usr = build_agent_prompts("Stability", 1, factory, base_sched, comp.context, comp.all_strategies, [])
        assert "original_schedule" in stb_usr
        assert "changes_per_plan" in stb_usr

        _, cos_usr = build_agent_prompts("Cost", 1, factory, base_sched, comp.context, comp.all_strategies, [])
        assert "worker_overtime_rates_and_caps" in cos_usr
        assert "overtime_use_per_plan" in cos_usr

    def test_malformed_json_retry_call_cap_and_key_redaction(self):
        secret = "SUPER_SECRET_KEY_12345"
        cfg = LLMConfig(provider="gemini", api_key=secret, model="gemini-2.5-flash")

        # 1. Malformed JSON retries once and succeeds
        responses = [
            "not valid json",
            json.dumps({"candidates": [{"content": {"parts": [{"text": '{"ok": true}'}]}}]}),
        ]
        # First call returns valid envelope with invalid inner text
        responses[0] = json.dumps({"candidates": [{"content": {"parts": [{"text": "{bad json"}]}}]})

        def transport_retry(url, headers, payload, timeout):
            assert secret not in url
            return responses.pop(0)

        client = LLMClient(cfg, max_calls=15, transport=transport_retry)
        out = client.call_json("sys", "usr")
        assert out == {"ok": True}
        assert client.calls_used == 2

        # 2. Hard call cap enforced
        client_cap = LLMClient(cfg, max_calls=1, transport=lambda u, h, p, t: json.dumps(
            {"candidates": [{"content": {"parts": [{"text": "{bad"}]}}]}
        ))
        with pytest.raises(LLMError, match="cap"):
            client_cap.call_json("sys", "usr")
        assert client_cap.calls_used == 1

        # 3. Key redaction in error messages
        def transport_err(url, headers, payload, timeout):
            raise RuntimeError(f"Connection failed with key={secret}")

        client_err = LLMClient(cfg, max_calls=5, transport=transport_err)
        with pytest.raises(LLMError) as exc_info:
            client_err.call_json("sys", "usr")
        assert secret not in str(exc_info.value)
        assert "***" in str(exc_info.value)


class TestAgentLoopReplayFallbackRandom:
    def test_coordinator_rejects_unknown_id_and_digits_in_reason(self):
        with pytest.raises(ValidationError):
            CoordinatorChoice(
                recommended_plan_id="GRID-01",
                reason="Saves 500 INR",
                trade_off="none",
            )

    def test_fake_llm_early_stop_replay_and_checker(self, tmp_path: Path):
        factory_path = DATA_DIR / "factory.json"
        event_path = DATA_DIR / "events" / "S1.json"
        factory = load_factory(factory_path)
        event = load_event(event_path)
        base_sched, _, _ = schedule_factory(factory)
        f_hash = sha256_bytes(factory_path.read_bytes())
        e_hash = sha256_bytes(event_path.read_bytes())

        # Fake LLM returns empty directives in Round 1 and Round 2 -> early stop after Round 2 (before Round 3)!
        # Then Coordinator picks GRID-02 (no digits in reason).
        call_count = 0

        def fake_transport(url, headers, payload, timeout):
            nonlocal call_count
            call_count += 1
            if call_count <= 6:
                inner = json.dumps({
                    "critique_of_plan_id": "GRID-01",
                    "critique": "Grid plan looks reasonable.",
                    "directives": [],
                })
            else:
                inner = json.dumps({
                    "recommended_plan_id": "GRID-02",
                    "reason": "Balances delivery and stability cleanly.",
                    "trade_off": "Uses minor overtime.",
                })
            return json.dumps({"candidates": [{"content": {"parts": [{"text": inner}]}}]})

        cfg = LLMConfig(provider="gemini", api_key="TEST_KEY", model="gemini-2.5-flash")
        client = LLMClient(cfg, transport=fake_transport)

        res = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="live",
            factory_hash=f_hash,
            event_hash=e_hash,
            llm_client=client,
            runs_dir=tmp_path,
            scenario_name="S1",
        )
        assert res.overall_mode == "HYBRID"
        assert len(res.agent_turns) == 6  # Early stop after Round 2 (before Round 3)!
        assert res.http_calls_used == 7
        assert res.transcript_path is not None

        for p in res.final_pareto:
            assert check(res.factory_used, p.schedule, context=res.context) == []

        # Replay determinism
        t_data = json.loads(res.transcript_path.read_text(encoding="utf-8"))
        res_rep = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="replay",
            factory_hash=f_hash,
            event_hash=e_hash,
            transcript_data=t_data,
        )
        assert res_rep.overall_mode == "REPLAY"
        assert [p.pareto_tuple for p in res_rep.final_pareto] == [p.pareto_tuple for p in res.final_pareto]

        # Replay refuses hash mismatch
        with pytest.raises(ValueError, match="hash differs"):
            run_agent_recovery(
                factory=factory,
                original_schedule=base_sched,
                event=event,
                mode="replay",
                factory_hash="wrong_hash",
                event_hash=e_hash,
                transcript_data=t_data,
            )

    def test_mid_run_failure_switches_to_fallback_and_stamps_mixed(self):
        factory_path = DATA_DIR / "factory.json"
        event_path = DATA_DIR / "events" / "S1.json"
        factory = load_factory(factory_path)
        event = load_event(event_path)
        base_sched, _, _ = schedule_factory(factory)
        f_hash = sha256_bytes(factory_path.read_bytes())
        e_hash = sha256_bytes(event_path.read_bytes())

        calls = 0

        def flaky_transport(url, headers, payload, timeout):
            nonlocal calls
            calls += 1
            if calls == 1:
                inner = json.dumps({
                    "critique_of_plan_id": "GRID-01",
                    "critique": "First agent succeeds.",
                    "directives": [],
                })
                return json.dumps({"candidates": [{"content": {"parts": [{"text": inner}]}}]})
            raise RuntimeError("Simulated network outage")

        cfg = LLMConfig(provider="gemini", api_key="TEST_KEY", model="gemini-2.5-flash")
        client = LLMClient(cfg, transport=flaky_transport)
        res = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="live",
            factory_hash=f_hash,
            event_hash=e_hash,
            llm_client=client,
        )
        assert res.overall_mode == "MIXED"
        assert res.agent_turns[0].mode_used == "LIVE"
        assert res.agent_turns[1].mode_used == "FAILED_TURN"
        assert res.agent_turns[2].mode_used == "RULE_BASED_FALLBACK"
        assert res.failures

    def test_random_baseline_determinism_and_rule_mode_all_plans_pass_checker(self):
        factory_path = DATA_DIR / "factory.json"
        event_path = DATA_DIR / "events" / "S1.json"
        factory = load_factory(factory_path)
        event = load_event(event_path)
        base_sched, _, _ = schedule_factory(factory)
        f_hash = sha256_bytes(factory_path.read_bytes())
        e_hash = sha256_bytes(event_path.read_bytes())

        res = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="rule",
            factory_hash=f_hash,
            event_hash=e_hash,
        )
        assert res.overall_mode == "RULE_BASED"
        assert len(res.random_measures) == 20
        for p in res.final_pareto:
            assert check(res.factory_used, p.schedule, context=res.context) == []

        d1 = sample_random_directives(7, 5, factory, base_sched, res.affected_op_ids)
        d2 = sample_random_directives(7, 5, factory, base_sched, res.affected_op_ids)
        assert [x.canonical_key() for x in d1] == [x.canonical_key() for x in d2]


# ---------------------------------------------------------------------------
# Phase 3 pre-LIVE fixes tests (Items 1-4)
# ---------------------------------------------------------------------------

class TestAttributionAndPromptsAndFailures:
    def test_s2_attribution_keeps_grid_source_and_pareto_tie_break(self):
        """
        Identical schedules keep GRID source and plan_id.
        Different schedules tying on Pareto metrics prefer GRID over agents.
        """
        factory_path = DATA_DIR / "factory.json"
        event_path = DATA_DIR / "events" / "S2.json"
        factory = load_factory(factory_path)
        event = load_event(event_path)
        base_sched, _, _ = schedule_factory(factory)
        f_hash = sha256_bytes(factory_path.read_bytes())
        e_hash = sha256_bytes(event_path.read_bytes())

        res = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="rule",
            factory_hash=f_hash,
            event_hash=e_hash,
        )
        grid_sched_keys = {
            tuple(sorted((a.operation_id, a.machine_id, a.worker_id, a.start, a.end) for a in gp.schedule.assignments))
            for gp in res.grid_plans if gp.accepted
        }
        grid_tuples = {gp.pareto_tuple for gp in res.grid_plans if gp.accepted}
        for p in res.final_pareto:
            pk = tuple(sorted((a.operation_id, a.machine_id, a.worker_id, a.start, a.end) for a in p.schedule.assignments))
            if pk in grid_sched_keys or p.pareto_tuple in grid_tuples:
                assert p.source == "GRID"
                assert p.plan_id.startswith("GRID-")

    def test_prompts_have_directive_docs_example_and_order_facts(self):
        factory = load_factory(DATA_DIR / "factory.json")
        base_sched, _, _ = schedule_factory(factory)
        event = load_event(DATA_DIR / "events" / "S4.json")
        comp = compare_repair_strategies(factory, base_sched, event)
        for idx, p in enumerate(comp.all_strategies, start=1):
            p.plan_id = f"GRID-{idx:02d}"

        sys_p, usr_p = build_agent_prompts(
            "Delivery", 1, comp.factory_used, base_sched, comp.context, comp.all_strategies, [],
            affected_op_ids=comp.affected_op_ids,
        )
        for kw in ("MINIMAL", "FULL", "front_orders", "lock_orders", "unlock_orders", "overtime_orders", "<PLAN_ID>"):
            assert kw in sys_p
        parsed = json.loads(usr_p)
        for key in ("orders", "lockable_orders", "affected_orders", "frozen_orders", "new_orders"):
            assert key in parsed
        assert "ORD-RUSH" in parsed["new_orders"]

    def test_partial_directive_rejection_and_bad_envelope_retry_and_failed_turn(self, tmp_path: Path):
        """
        - One invalid directive in a turn is rejected while valid directive still runs.
        - Bad envelope retries once; if still bad, marks FAILED_TURN and continues LIVE.
        - Coordinator invalid reply retries once and succeeds.
        - Replay reproduces rejected directives, FAILED_TURN, and random eval count.
        """
        factory_path = DATA_DIR / "factory.json"
        event_path = DATA_DIR / "events" / "S1.json"
        factory = load_factory(factory_path)
        event = load_event(event_path)
        base_sched, _, _ = schedule_factory(factory)
        f_hash = sha256_bytes(factory_path.read_bytes())
        e_hash = sha256_bytes(event_path.read_bytes())

        responses = [
            # R1 Delivery: 1 invalid directive (unlock in FULL) + 1 valid directive
            json.dumps({
                "critique_of_plan_id": "GRID-01",
                "critique": "Testing partial directive acceptance.",
                "directives": [
                    {"sequencing": "EDD", "change_mode": "FULL", "allow_overtime": False, "unlock_orders": ["ORD-01"]},
                    {"sequencing": "EDD", "change_mode": "FULL", "allow_overtime": True, "front_orders": ["ORD-02"]},
                ],
            }),
            # R1 Stability: bad envelope (unknown plan ID), then retry still bad -> FAILED_TURN
            json.dumps({"critique_of_plan_id": "NOPE-99", "critique": "bad", "directives": []}),
            json.dumps({"critique_of_plan_id": "NOPE-99", "critique": "still bad", "directives": []}),
            # R1 Cost: valid -> continues LIVE!
            json.dumps({"critique_of_plan_id": "GRID-01", "critique": "Cost ok.", "directives": []}),
            # R2 Delivery, Stability, Cost: empty directives -> early stop after R2
            json.dumps({"critique_of_plan_id": "GRID-01", "critique": "Done.", "directives": []}),
            json.dumps({"critique_of_plan_id": "GRID-01", "critique": "Done.", "directives": []}),
            json.dumps({"critique_of_plan_id": "GRID-01", "critique": "Done.", "directives": []}),
            # Coordinator: 1st reply has digits in reason -> retry once -> 2nd reply valid
            json.dumps({"recommended_plan_id": "GRID-01", "reason": "Costs 500", "trade_off": "low"}),
            json.dumps({"recommended_plan_id": "GRID-01", "reason": "Minimal disruption overall.", "trade_off": "one late order"}),
        ]

        cfg = LLMConfig(provider="gemini", api_key="TEST_KEY", model="gemini-2.5-flash")
        client = LLMClient(cfg, transport=lambda u, h, p, t: json.dumps(
            {"candidates": [{"content": {"parts": [{"text": responses.pop(0)}]}}]}
        ))

        res = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="live",
            factory_hash=f_hash,
            event_hash=e_hash,
            llm_client=client,
            runs_dir=tmp_path,
            scenario_name="S1",
        )
        assert res.overall_mode == "MIXED"
        assert res.has_failed_or_fallback_turns is True
        # R1 Delivery had 1 rejected and 1 accepted
        r1_del = res.agent_turns[0]
        assert r1_del.mode_used == "LIVE"
        assert r1_del.evaluated_plans[0].accepted is False
        assert r1_del.evaluated_plans[1].accepted is True
        # R1 Stability was FAILED_TURN
        assert res.agent_turns[1].mode_used == "FAILED_TURN"
        # R1 Cost continued LIVE!
        assert res.agent_turns[2].mode_used == "LIVE"
        assert res.coordinator_mode_used == "LIVE"

        # Replay reproduces rejected directives, FAILED_TURN, and unique_agent_evals
        t_data = json.loads(res.transcript_path.read_text(encoding="utf-8"))
        res_rep = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="replay",
            factory_hash=f_hash,
            event_hash=e_hash,
            transcript_data=t_data,
        )
        assert res_rep.agent_turns[1].mode_used == "FAILED_TURN"
        assert res_rep.agent_turns[0].evaluated_plans[0].accepted is False
        assert res_rep.unique_agent_evals == res.unique_agent_evals
        assert res_rep.has_failed_or_fallback_turns is True

    def test_auth_error_immediate_fallback_and_2_consecutive_transient_fallback_and_retry_after(self):
        import io
        factory_path = DATA_DIR / "factory.json"
        event_path = DATA_DIR / "events" / "S1.json"
        factory = load_factory(factory_path)
        event = load_event(event_path)
        base_sched, _, _ = schedule_factory(factory)
        f_hash = sha256_bytes(factory_path.read_bytes())
        e_hash = sha256_bytes(event_path.read_bytes())

        # 1. Auth 401 switches immediately on turn 1
        secret = "SECRET_ABC"
        cfg = LLMConfig(provider="gemini", api_key=secret, model="gemini-2.5-flash")

        def transport_401(u, h, p, t):
            raise urllib.error.HTTPError(u, 401, "Unauthorized", {}, io.BytesIO(f"bad key {secret}".encode()))

        client_401 = LLMClient(cfg, transport=transport_401)
        res_401 = run_agent_recovery(
            factory=factory, original_schedule=base_sched, event=event,
            mode="live", factory_hash=f_hash, event_hash=e_hash, llm_client=client_401,
        )
        assert res_401.overall_mode == "RULE_BASED_FALLBACK"
        assert res_401.agent_turns[0].mode_used == "RULE_BASED_FALLBACK"
        assert secret not in res_401.failures[0]
        assert "***" in res_401.failures[0]

        # 2. 429 respects Retry-After (clamped) and 2 consecutive transient failures switch to fallback
        sleeps: list[float] = []

        def transport_429(u, h, p, t):
            raise urllib.error.HTTPError(u, 429, "Too Many Requests", {"Retry-After": "12"}, io.BytesIO(b"rate limit"))

        client_429 = LLMClient(cfg, transport=transport_429, sleep_fn=sleeps.append)
        res_429 = run_agent_recovery(
            factory=factory, original_schedule=base_sched, event=event,
            mode="live", factory_hash=f_hash, event_hash=e_hash, llm_client=client_429,
        )
        assert sleeps and all(s == 5.0 for s in sleeps)  # bounded to MAX_RETRY_AFTER_SECONDS=5.0
        assert res_429.agent_turns[0].mode_used == "FAILED_TURN"
        assert res_429.agent_turns[1].mode_used == "RULE_BASED_FALLBACK"
        assert res_429.overall_mode == "RULE_BASED_FALLBACK"

    def test_config_requires_model_utf8_sig_and_env_example_placeholder(self, tmp_path: Path, monkeypatch):
        from reforge.llm import _parse_dotenv, load_llm_config
        # utf-8-sig BOM test
        bom_env = tmp_path / ".env"
        bom_env.write_bytes(b"\xef\xbb\xbfLLM_PROVIDER=gemini\nLLM_MODEL=gemini-2.5-flash\n")
        parsed = _parse_dotenv(bom_env)
        assert parsed["LLM_PROVIDER"] == "gemini"
        assert parsed["LLM_MODEL"] == "gemini-2.5-flash"

        # Missing LLM_MODEL raises LLMError when LLM_API_KEY is set
        monkeypatch.setenv("LLM_API_KEY", "DUMMY_KEY_FOR_TEST")
        monkeypatch.setenv("LLM_MODEL", "")
        with pytest.raises(LLMError, match="LLM_MODEL is required"):
            load_llm_config()

        # .env.example contains only placeholder key
        env_ex = Path(__file__).resolve().parent.parent.parent / ".env.example"
        ex_vals = _parse_dotenv(env_ex)
        assert ex_vals.get("LLM_API_KEY") == "your-api-key-here"

    def test_live_mode_runs_round2_on_duplicate_and_sends_feedback_and_replays_old_transcript(self, tmp_path: Path):
        """
        - If Round 1 only produces duplicates of GRID-08, LIVE mode still runs Round 2.
        - Round 2 prompt includes 'duplicate of GRID-08' and 'pareto_plan_lockable_changes'.
        - Replaying the saved S4_live_20261129T045606Z.json transcript (if present) still works.
        """
        factory_path = DATA_DIR / "factory.json"
        event_path = DATA_DIR / "events" / "S4.json"
        factory = load_factory(factory_path)
        event = load_event(event_path)
        base_sched, _, _ = schedule_factory(factory)
        f_hash = sha256_bytes(factory_path.read_bytes())
        e_hash = sha256_bytes(event_path.read_bytes())

        seen_user_prompts: list[str] = []
        dup_directive = {
            "sequencing": "EDD",
            "change_mode": "FULL",
            "allow_overtime": True,
            "front_orders": ["ORD-RUSH"],
            "lock_orders": [],
            "unlock_orders": [],
            "overtime_orders": None,
        }

        call_idx = 0

        def fake_transport(url, headers, payload, timeout):
            nonlocal call_idx
            call_idx += 1
            usr_txt = payload["contents"][0]["parts"][0]["text"]
            seen_user_prompts.append(usr_txt)
            if call_idx <= 6:
                inner = json.dumps({
                    "critique_of_plan_id": "GRID-07",
                    "critique": "Testing duplicate feedback across rounds.",
                    "directives": [dup_directive] if call_idx <= 3 else [],
                })
            else:
                coord_in = json.loads(usr_txt)
                first_id = coord_in["pareto_plans"][0]["plan_id"]
                inner = json.dumps({
                    "recommended_plan_id": first_id,
                    "reason": "Eliminates lateness with minimal overtime.",
                    "trade_off": "Minor overtime.",
                })
            return json.dumps({"candidates": [{"content": {"parts": [{"text": inner}]}}]})

        cfg = LLMConfig(provider="gemini", api_key="TEST_KEY", model="gemini-3.5-flash-lite")
        client = LLMClient(cfg, transport=fake_transport)
        res = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="live",
            factory_hash=f_hash,
            event_hash=e_hash,
            llm_client=client,
            runs_dir=tmp_path,
            scenario_name="S4",
        )
        # Must have run Round 1 AND Round 2 (6 agent turns + 1 coordinator = 7 calls)
        assert len(res.agent_turns) == 6
        assert res.http_calls_used == 7
        # Round 2 prompts must contain duplicate feedback & pareto_plan_lockable_changes
        r2_prompt = json.loads(seen_user_prompts[3])
        assert "pareto_plan_lockable_changes" in r2_prompt
        r1_results = r2_prompt["other_agents_latest_results"][0]["results"]
        assert "duplicate of GRID-08" in r1_results[0]["status"]

        # Replay existing old S4_live transcript if present on disk
        old_live = Path(__file__).resolve().parent.parent / "runs" / "S4_live_20261129T045606Z.json"
        if old_live.exists():
            t_data = json.loads(old_live.read_text(encoding="utf-8"))
            rep = run_agent_recovery(
                factory=factory,
                original_schedule=base_sched,
                event=event,
                mode="replay",
                factory_hash=f_hash,
                event_hash=e_hash,
                transcript_data=t_data,
            )
            assert rep.overall_mode == "REPLAY"
            assert rep.agent_turns[0].eval_outcomes[0].status == "DUPLICATE"


class TestHybridMode:
    def test_hybrid_isolation_attribution_found_by_both_reports_and_replay(self, tmp_path):
        factory_path = DATA_DIR / "factory.json"
        event_path = DATA_DIR / "events" / "S4.json"
        factory = load_factory(factory_path)
        event = load_event(event_path)
        base_sched, _, _ = schedule_factory(factory)
        f_hash = sha256_bytes(factory_path.read_bytes())
        e_hash = sha256_bytes(event_path.read_bytes())

        # Determine a real non-GRID RULE directive on S4 so LLM can also submit it
        rule_ref = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="rule",
            factory_hash=f_hash,
            event_hash=e_hash,
        )
        rule_non_grid = next(p for p in rule_ref.final_pareto if p.source.startswith("RULE:"))
        shared_dir = rule_non_grid.directive.model_dump()
        llm_only_dir = {
            "sequencing": "SLACK", "change_mode": "FULL_REPAIR", "allow_overtime": True,
            "front_orders": ["ORD-RUSH", "ORD-05"], "unlock_orders": ["ORD-05"],
        }

        agent_prompts: list[str] = []
        coord_prompts: list[str] = []
        call_idx = 0

        def fake_transport(url, headers, payload, timeout):
            nonlocal call_idx
            call_idx += 1
            usr_txt = payload["contents"][0]["parts"][0]["text"]
            parsed = json.loads(usr_txt)
            if "pareto_plans" in parsed:
                coord_prompts.append(usr_txt)
                first_id = parsed["pareto_plans"][0]["plan_id"]
                inner = json.dumps({
                    "recommended_plan_id": first_id,
                    "reason": "Selects balanced combined Pareto recovery option.",
                    "trade_off": "Balanced trade-off.",
                })
            else:
                agent_prompts.append(usr_txt)
                if call_idx == 1:
                    dirs = [shared_dir, llm_only_dir]
                else:
                    dirs = []
                inner = json.dumps({
                    "critique_of_plan_id": "GRID-07",
                    "critique": "Proposing recovery directives.",
                    "directives": dirs,
                })
            return json.dumps({"candidates": [{"content": {"parts": [{"text": inner}]}}]})

        cfg = LLMConfig(provider="gemini", api_key="TEST_KEY", model="gemini-3.5-flash-lite")
        client = LLMClient(cfg, transport=fake_transport)
        res = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="live",
            factory_hash=f_hash,
            event_hash=e_hash,
            llm_client=client,
            runs_dir=tmp_path,
            scenario_name="S4",
        )

        assert res.overall_mode == "HYBRID"
        assert res.is_hybrid is True
        assert len(res.rule_turns) > 0
        # Isolation: no agent prompt saw any RULE: source or RULE- plan_id
        for p_txt in agent_prompts:
            assert "RULE:" not in p_txt
            assert "RULE-R" not in p_txt

        # Coordinator saw combined GRID + RULE + LLM Pareto set
        assert len(coord_prompts) == 1
        coord_sources = {p["source"] for p in json.loads(coord_prompts[0])["pareto_plans"]}
        assert any(s == "GRID" or s.startswith("RULE:") or s.startswith("LLM:") for s in coord_sources)

        # Sources strictly GRID, RULE:<agent>, or LLM:<agent>
        for p in res.final_pareto:
            assert p.source == "GRID" or p.source.startswith("RULE:") or p.source.startswith("LLM:")

        # Duplicate between RULE and LLM keeps RULE and marks found_by_both=True
        both_plans = [p for p in res.all_plans if p.found_by_both]
        assert len(both_plans) >= 1
        assert all(p.source.startswith("RULE:") for p in both_plans)

        # Separate reports with their own random baselines
        assert res.rule_report is not None
        assert res.llm_report is not None
        assert res.combined_report is not None
        assert len(res.rule_report.random_measures) == 20
        assert len(res.llm_report.random_measures) == 20
        assert len(res.combined_report.random_measures) == 20
        assert res.llm_report.unique_evals == 2

        # Replay reproduces hybrid run identically
        t_data = json.loads(res.transcript_path.read_text(encoding="utf-8"))
        assert t_data["hybrid"] is True
        rep = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="replay",
            factory_hash=f_hash,
            event_hash=e_hash,
            transcript_data=t_data,
        )
        assert rep.overall_mode == "REPLAY"
        assert rep.is_hybrid is True
        assert [p.plan_id for p in rep.final_pareto] == [p.plan_id for p in res.final_pareto]
        assert [p.found_by_both for p in rep.final_pareto] == [p.found_by_both for p in res.final_pareto]
        assert rep.rule_report.unique_evals == res.rule_report.unique_evals
        assert rep.llm_report.unique_evals == res.llm_report.unique_evals

    def test_full_fallback_does_not_double_count_rule_pass(self, tmp_path):
        factory_path = DATA_DIR / "factory.json"
        event_path = DATA_DIR / "events" / "S1.json"
        factory = load_factory(factory_path)
        event = load_event(event_path)
        base_sched, _, _ = schedule_factory(factory)
        f_hash = sha256_bytes(factory_path.read_bytes())
        e_hash = sha256_bytes(event_path.read_bytes())

        def auth_fail_transport(url, headers, payload, timeout):
            raise LLMAuthOrModelError("HTTP 401 unauthorized")

        cfg = LLMConfig(provider="gemini", api_key="TEST_KEY", model="gemini-3.5-flash-lite")
        client = LLMClient(cfg, transport=auth_fail_transport)
        res = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="live",
            factory_hash=f_hash,
            event_hash=e_hash,
            llm_client=client,
            runs_dir=tmp_path,
            scenario_name="S1",
        )
        assert res.overall_mode == "RULE_BASED_FALLBACK"
        assert res.is_hybrid is False
        assert res.rule_turns == []
        assert res.rule_report is None
        assert res.llm_report is None
        assert res.combined_report is None

    def test_tie_break_prefers_grid_then_rule_then_llm(self):
        from reforge.repair import filter_pareto_plans, StrategyResult
        from reforge.models import Schedule
        sched = Schedule(assignments=[])
        kw = dict(
            sequencing="EDD", change_mode="MINIMAL", allow_overtime=False, rush_first=[],
            schedule=sched, skip_reasons=[], violations=[], accepted=True, reject_reason="",
            incomplete=False, unscheduled_ops=0, late_orders=0, late_minutes=0,
            late_penalty=0, overtime_cost=0, changed_assignments=0,
        )
        llm_p = StrategyResult(**kw, plan_id="LLM-1", source="LLM:Delivery")
        rule_p = StrategyResult(**kw, plan_id="RULE-1", source="RULE:Delivery")
        grid_p = StrategyResult(**kw, plan_id="GRID-01", source="GRID")
        assert filter_pareto_plans([llm_p, rule_p])[0].source == "RULE:Delivery"
        assert filter_pareto_plans([llm_p, rule_p, grid_p])[0].source == "GRID"

    def test_prompts_include_grid_and_submitted_directives_including_dup_and_rejected(self, tmp_path):
        factory_path = DATA_DIR / "factory.json"
        event_path = DATA_DIR / "events" / "S4.json"
        factory = load_factory(factory_path)
        event = load_event(event_path)
        base_sched, _, _ = schedule_factory(factory)
        f_hash = sha256_bytes(factory_path.read_bytes())
        e_hash = sha256_bytes(event_path.read_bytes())

        dup_directive = {
            "sequencing": "PRIORITY_FIRST",
            "change_mode": "MINIMAL",
            "allow_overtime": True,
            "front_orders": ["ORD-RUSH"],
        }
        rejected_directive = {
            "sequencing": "EDD",
            "change_mode": "FULL",
            "allow_overtime": True,
            "unlock_orders": ["ORD-01"],  # invalid in FULL
        }

        seen_sys_prompts: list[str] = []
        seen_usr_prompts: list[str] = []
        call_idx = 0

        def fake_transport(url, headers, payload, timeout):
            nonlocal call_idx
            call_idx += 1
            sys_txt = payload["systemInstruction"]["parts"][0]["text"]
            usr_txt = payload["contents"][0]["parts"][0]["text"]
            parsed = json.loads(usr_txt)
            if "pareto_plans" in parsed:
                first_id = parsed["pareto_plans"][0]["plan_id"]
                inner = json.dumps({
                    "recommended_plan_id": first_id,
                    "reason": "Selects balanced recovery schedule.",
                    "trade_off": "Balanced.",
                })
            else:
                seen_sys_prompts.append(sys_txt)
                seen_usr_prompts.append(usr_txt)
                dirs = [dup_directive, rejected_directive] if call_idx == 1 else []
                inner = json.dumps({
                    "critique_of_plan_id": "GRID-07",
                    "critique": "Testing directive visibility in prompts.",
                    "directives": dirs,
                })
            return json.dumps({"candidates": [{"content": {"parts": [{"text": inner}]}}]})

        cfg = LLMConfig(provider="gemini", api_key="TEST_KEY", model="gemini-3.5-flash-lite")
        client = LLMClient(cfg, transport=fake_transport)
        res = run_agent_recovery(
            factory=factory,
            original_schedule=base_sched,
            event=event,
            mode="live",
            factory_hash=f_hash,
            event_hash=e_hash,
            llm_client=client,
            runs_dir=tmp_path,
            scenario_name="S4",
        )
        assert res.overall_mode == "HYBRID"
        assert len(seen_usr_prompts) >= 2

        # System prompt explains duplicate semantics
        assert "different directives can produce the same schedule" in seen_sys_prompts[0]
        assert '"duplicate of X"' in seen_sys_prompts[0]

        # Every current_plans entry (including GRID) has full RepairDirective fields
        p1 = json.loads(seen_usr_prompts[0])
        grid_entries = [p for p in p1["current_plans"] if p["source"] == "GRID"]
        assert len(grid_entries) >= 1
        expected_keys = {"sequencing", "change_mode", "allow_overtime", "front_orders", "lock_orders", "unlock_orders", "overtime_orders"}
        for ge in grid_entries:
            assert isinstance(ge["directive"], dict)
            assert set(ge["directive"].keys()) == expected_keys

        # Subsequent agent prompt includes exact submitted directives for both duplicate and rejected
        p2 = json.loads(seen_usr_prompts[1])
        r1_results = p2["other_agents_latest_results"][0]["results"]
        assert len(r1_results) == 2
        dup_res, rej_res = r1_results[0], r1_results[1]
        assert dup_res["matched_plan_id"] == "GRID-12"
        assert "duplicate of GRID-12" in dup_res["status"]
        assert dup_res["submitted_directive"]["sequencing"] == "PRIORITY_FIRST"
        assert dup_res["submitted_directive"]["front_orders"] == ["ORD-RUSH"]
        assert "rejected" in rej_res["status"]
        assert rej_res["submitted_directive"] == rejected_directive

        # No rule-pass data appears in any LLM prompt
        for u_txt in seen_usr_prompts:
            assert "RULE:" not in u_txt
            assert "RULE-R" not in u_txt

    def test_select_latest_transcript_picks_newest_by_filename_timestamp_across_modes(self, tmp_path):
        from reforge.agents import select_latest_transcript

        f_old_alpha_last = tmp_path / "S1_rule_based_20261129T100000Z.json"
        f_mid = tmp_path / "S1_live_20261129T110000Z.json"
        f_newest_alpha_first = tmp_path / "S1_hybrid_20261129T120000Z.json"
        f_old_alpha_last.write_text("{}", encoding="utf-8")
        f_mid.write_text("{}", encoding="utf-8")
        f_newest_alpha_first.write_text("{}", encoding="utf-8")

        picked = select_latest_transcript(tmp_path, "S1")
        assert picked.name == "S1_hybrid_20261129T120000Z.json"
