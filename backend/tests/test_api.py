"""
ReForge – FastAPI endpoint tests (Phase 4 + Audit Fixes A & B).
"""

from __future__ import annotations

from fastapi.testclient import TestClient

from reforge.api import app, session


def test_api_state_disrupt_approve_and_reset():
    session.reset()
    client = TestClient(app)

    assert client.get("/api/health").json() == {"status": "ok"}
    st = client.get("/api/state").json()
    v0 = st["state_version"]
    assert st["metrics"]["complete_ontime_orders"] == 10
    assert st["metrics"]["late_order_count"] == 0
    assert st["utilisation"]["days_1_3_pct"] == 72.9
    assert st["committed_downtime"] == {}
    assert st["last_approved_event_time"] is None
    assert len(st["scenarios"]) >= 4

    # Run S1 disruption in rule mode
    res = client.post("/api/disrupt", json={"preset": "S1.json", "mode": "rule"})
    assert res.status_code == 200, res.text
    run_data = res.json()
    assert run_data["overall_mode"] == "RULE_BASED"
    assert run_data["state_version"] == v0
    assert len(run_data["pareto_plans"]) >= 1
    chosen_id = run_data["pareto_plans"][0]["plan_id"]

    # Approve chosen Pareto plan
    app_res = client.post("/api/approve", json={"run_id": run_data["run_id"], "plan_id": chosen_id})
    assert app_res.status_code == 200, app_res.text
    new_st = app_res.json()
    assert new_st["state_version"] == v0 + 1
    assert new_st["committed_downtime"] == {"M2": [[480, 1200]]}
    assert new_st["last_approved_event_time"] == 480
    assert len(new_st["approval_history"]) == 1
    assert new_st["approval_history"][0]["plan_id"] == chosen_id
    assert new_st["active_run"] is None

    # Second approval from same run must fail with 409
    dup_app = client.post("/api/approve", json={"run_id": run_data["run_id"], "plan_id": chosen_id})
    assert dup_app.status_code == 409

    # Reset restores baseline, clears downtime & last_approved_event_time, bumps version
    rst = client.post("/api/reset").json()
    assert rst["state_version"] == v0 + 2
    assert rst["metrics"]["late_order_count"] == 0
    assert rst["approval_history"] == []
    assert rst["committed_downtime"] == {}
    assert rst["last_approved_event_time"] is None


def test_every_s1_plan_approved_then_s4_preserves_m2_downtime():
    """
    For EVERY S1 final Pareto plan: approve it, then run S4.
    Assert NO offered S4 plan overlaps M2 downtime [480, 1200).
    """
    session.reset()
    client = TestClient(app)
    s1_run = client.post("/api/disrupt", json={"preset": "S1.json", "mode": "rule"}).json()
    s1_plan_ids = [p["plan_id"] for p in s1_run["pareto_plans"]]
    assert len(s1_plan_ids) >= 1

    for pid in s1_plan_ids:
        session.reset()
        r1 = client.post("/api/disrupt", json={"preset": "S1.json", "mode": "rule"}).json()
        assert client.post("/api/approve", json={"run_id": r1["run_id"], "plan_id": pid}).status_code == 200

        r4 = client.post("/api/disrupt", json={"preset": "S4.json", "mode": "rule"})
        assert r4.status_code == 200, r4.text
        r4_data = r4.json()
        assert r4_data["context"]["machine_downtime"]["M2"] == [[480, 1200]]

        for p in r4_data["pareto_plans"]:
            for a in p["schedule"]["assignments"]:
                if a["machine_id"] == "M2":
                    overlaps = a["start"] < 1200 and 480 < a["end"]
                    assert not overlaps, f"S1({pid}) -> S4({p['plan_id']}) overlaps M2 downtime: {a}"


def test_two_breakdowns_in_sequence_and_earlier_event_rejected():
    session.reset()
    client = TestClient(app)

    # 1. Approve S1 (M2 down Day 1 480..1200, now=480)
    r1 = client.post("/api/disrupt", json={"preset": "S1.json", "mode": "rule"}).json()
    p1 = r1["pareto_plans"][0]["plan_id"]
    assert client.post("/api/approve", json={"run_id": r1["run_id"], "plan_id": p1}).status_code == 200

    # 2. Approve S2 (M1 down Day 2 1920..2640, now=1920)
    r2 = client.post("/api/disrupt", json={"preset": "S2.json", "mode": "rule"})
    assert r2.status_code == 200, r2.text
    r2_data = r2.json()
    assert r2_data["context"]["machine_downtime"]["M2"] == [[480, 1200]]
    assert r2_data["context"]["machine_downtime"]["M1"] == [[1920, 2640]]
    p2 = r2_data["pareto_plans"][0]["plan_id"]
    assert client.post("/api/approve", json={"run_id": r2_data["run_id"], "plan_id": p2}).status_code == 200

    # 3. An event earlier than last_approved_event_time (1920) must be rejected with 400
    r_early = client.post("/api/disrupt", json={"preset": "S4.json", "mode": "rule"})
    assert r_early.status_code == 400
    assert "earlier than last approved event time" in r_early.json()["detail"].lower()


def test_stale_run_rejected_with_409():
    session.reset()
    client = TestClient(app)

    # Start run A and run B at v_initial
    r_a = client.post("/api/disrupt", json={"preset": "S1.json", "mode": "rule"}).json()
    p_a = r_a["pareto_plans"][0]["plan_id"]
    r_b = client.post("/api/disrupt", json={"preset": "S2.json", "mode": "rule"}).json()
    p_b = r_b["pareto_plans"][0]["plan_id"]

    # Approve run B, bumping state_version and making run A stale
    assert client.post("/api/approve", json={"run_id": r_b["run_id"], "plan_id": p_b}).status_code == 200
    stale_resp = client.post("/api/approve", json={"run_id": r_a["run_id"], "plan_id": p_a})
    assert stale_resp.status_code == 409
    assert "stale" in stale_resp.json()["detail"].lower()


def test_hybrid_live_api_and_approve_rule_plan(monkeypatch):
    import json
    from reforge import agents as agents_mod
    from reforge.llm import LLMClient, LLMConfig

    def fake_transport(url, headers, payload, timeout):
        usr_txt = payload["contents"][0]["parts"][0]["text"]
        parsed = json.loads(usr_txt)
        if "pareto_plans" in parsed:
            first_id = parsed["pareto_plans"][0]["plan_id"]
            inner = json.dumps({
                "recommended_plan_id": first_id,
                "reason": "Selects best available recovery schedule.",
                "trade_off": "Balanced.",
            })
        else:
            inner = json.dumps({
                "critique_of_plan_id": parsed["pareto_plans_visible"][0]["plan_id"] if "pareto_plans_visible" in parsed else "GRID-01",
                "critique": "No better directive needed.",
                "directives": [],
            })
        return json.dumps({"candidates": [{"content": {"parts": [{"text": inner}]}}]})

    monkeypatch.setattr(agents_mod, "load_llm_config", lambda: LLMConfig(provider="gemini", api_key="TEST", model="gemini-3.5-flash-lite"))
    orig_client_cls = agents_mod.LLMClient
    monkeypatch.setattr(agents_mod, "LLMClient", lambda cfg: orig_client_cls(cfg, transport=fake_transport))

    client = TestClient(app)
    client.post("/api/reset")
    resp = client.post("/api/disrupt", json={"preset": "S4.json", "mode": "live"})
    assert resp.status_code == 200
    data = resp.json()
    assert data["overall_mode"] == "HYBRID"
    assert data["is_hybrid"] is True
    assert data["rule_report"] is not None
    assert data["llm_report"] is not None
    assert data["combined_report"] is not None
    # Part A: API omits LLM reason/trade_off and provides code-computed coordinator_explanation
    assert "reason" not in data["coordinator_choice"]
    assert "trade_off" not in data["coordinator_choice"]
    assert data["coordinator_explanation"] is not None
    assert len(data["coordinator_explanation"]["comparisons"]) == 5

    rule_plans = [p for p in data["pareto_plans"] if p["source"].startswith("RULE:")]
    assert len(rule_plans) >= 1
    app_resp = client.post("/api/approve", json={"run_id": data["run_id"], "plan_id": rule_plans[0]["plan_id"]})
    assert app_resp.status_code == 200
    st_after = app_resp.json()
    assert st_after["approval_history"][-1]["plan_id"] == rule_plans[0]["plan_id"]
    assert st_after["active_run"] is None


def test_api_parse_incident_message_length_limit_1000():
    client = TestClient(app)
    resp = client.post("/api/parse-incident", json={"message": "x" * 1001, "current_day": 1})
    assert resp.status_code == 400
    assert "1000" in resp.json()["detail"]


def test_api_unexpected_error_returns_generic_detail_and_redacts_log(monkeypatch, caplog):
    from reforge import api as api_mod

    monkeypatch.setenv("LLM_API_KEY", "SECRET_KEY_123")

    def boom(*args, **kwargs):
        raise RuntimeError("unexpected crash with SECRET_KEY_123 at C:\\private\\path")

    monkeypatch.setattr(api_mod, "run_agent_recovery", boom)
    client = TestClient(app)
    client.post("/api/reset")
    with caplog.at_level("ERROR", logger="reforge.api"):
        resp = client.post("/api/disrupt", json={"preset": "S1.json", "mode": "rule"})
    assert resp.status_code == 500
    detail = resp.json()["detail"]
    assert detail == "Recovery failed due to an internal error."
    assert "SECRET_KEY_123" not in detail
    assert "private" not in detail
    assert "SECRET_KEY_123" not in caplog.text
    assert "***" in caplog.text


def test_api_preset_404_strips_path():
    client = TestClient(app)
    resp = client.post("/api/disrupt", json={"preset": "../secret_dir/nope.json", "mode": "rule"})
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Preset 'nope.json' not found"


def test_api_500_log_redacts_key_from_dotenv_without_env_var(tmp_path, monkeypatch, caplog):
    from reforge import api as api_mod
    from reforge import llm as llm_mod

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    fake_pkg = tmp_path / "backend" / "reforge"
    fake_pkg.mkdir(parents=True)
    fake_env = tmp_path / "backend" / ".env"
    fake_env.write_text("LLM_API_KEY=FAKE_DOTENV_KEY_500\n", encoding="utf-8")
    monkeypatch.setattr(llm_mod, "__file__", str(fake_pkg / "llm.py"))

    def boom(*args, **kwargs):
        raise RuntimeError("crash FAKE_DOTENV_KEY_500")

    monkeypatch.setattr(api_mod, "run_agent_recovery", boom)
    client = TestClient(app)
    client.post("/api/reset")
    with caplog.at_level("ERROR", logger="reforge.api"):
        resp = client.post("/api/disrupt", json={"preset": "S1.json", "mode": "rule"})
    assert resp.status_code == 500
    assert "FAKE_DOTENV_KEY_500" not in resp.json()["detail"]
    assert "FAKE_DOTENV_KEY_500" not in caplog.text
    assert "***" in caplog.text


def test_api_400_response_redacts_key_from_dotenv_without_env_var(tmp_path, monkeypatch):
    from reforge import api as api_mod
    from reforge import llm as llm_mod

    monkeypatch.delenv("LLM_API_KEY", raising=False)
    fake_pkg = tmp_path / "backend" / "reforge"
    fake_pkg.mkdir(parents=True)
    fake_env = tmp_path / "backend" / ".env"
    fake_env.write_text("LLM_API_KEY=FAKE_DOTENV_KEY_400\n", encoding="utf-8")
    monkeypatch.setattr(llm_mod, "__file__", str(fake_pkg / "llm.py"))

    def bad_val(*args, **kwargs):
        raise ValueError("bad input FAKE_DOTENV_KEY_400")

    monkeypatch.setattr(api_mod, "validate_event_for_factory", bad_val)
    client = TestClient(app)
    client.post("/api/reset")
    resp = client.post("/api/disrupt", json={"preset": "S1.json", "mode": "rule"})
    assert resp.status_code == 400
    assert "FAKE_DOTENV_KEY_400" not in resp.json()["detail"]
    assert "***" in resp.json()["detail"]
