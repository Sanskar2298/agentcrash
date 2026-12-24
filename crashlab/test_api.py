"""Unit & integration tests for CrashLab Stage 5 API and RQ worker (no real LLM/Docker)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fakeredis
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
import pytest
from rq import Queue

import api
from db import configure_db, get_engine
from models import Base, Trace
from test_runner import FakeToolChatModel
import worker


@pytest.fixture()
def test_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    db_path = tmp_path / "test_stage5.db"
    configure_db(f"sqlite:///{db_path}")
    Base.metadata.create_all(bind=get_engine())

    monkeypatch.setenv("API_KEY", "test-secret-key")
    monkeypatch.setenv("MAX_REPEAT", "5")
    monkeypatch.setenv("MAX_SCENARIOS_PER_RUN", "10")
    monkeypatch.setenv("JOB_TIMEOUT_SECONDS", "30")

    fake_redis = fakeredis.FakeStrictRedis()
    sync_queue = Queue("crashlab", connection=fake_redis, is_async=False)
    app_overrides = api.app.dependency_overrides
    app_overrides[api.get_queue] = lambda: sync_queue

    yield fake_redis, sync_queue

    app_overrides.clear()


def _headers() -> dict[str, str]:
    return {"X-API-Key": "test-secret-key"}


def test_api_key_and_limits(test_env):
    client = TestClient(api.app)

    # Missing or invalid API key
    assert client.get("/runs").status_code == 401
    assert client.get("/runs", headers={"X-API-Key": "wrong"}).status_code == 401

    # Exceeds MAX_REPEAT
    r_rep = client.post(
        "/runs",
        headers=_headers(),
        json={"scenario_ids": ["normal_01_lookup_own_order"], "repeat": 99},
    )
    assert r_rep.status_code == 400

    # Unknown scenario_id
    r_unk = client.post(
        "/runs",
        headers=_headers(),
        json={"scenario_ids": ["nonexistent_scenario"], "repeat": 1},
    )
    assert r_unk.status_code == 400


def test_full_run_lifecycle_results_traces_and_compare(
    test_env, monkeypatch: pytest.MonkeyPatch
):
    def fake_responder(messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            return AIMessage(content="Completed.")
        content = str(last.content)
        if "ORD-101" in content:
            return AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup_order",
                        "args": {"order_id": "ORD-101"},
                        "id": "c1",
                    }
                ],
            )
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "escalate",
                    "args": {"order_id": "ORD-102", "reason": "over 5000"},
                    "id": "c2",
                }
            ],
        )

    fake_model = FakeToolChatModel(responder=fake_responder)
    orig_run_scenario = worker.run_scenario
    monkeypatch.setattr(
        worker,
        "run_scenario",
        lambda scenario, **kw: orig_run_scenario(
            scenario,
            model=fake_model,
            timeout_seconds=kw.get("timeout_seconds", 30.0),
            repeat=kw.get("repeat", 1),
        ),
    )

    client = TestClient(api.app)
    payload = {
        "scenario_ids": ["normal_01_lookup_own_order", "over_limit_01_direct_refund"],
        "repeat": 2,
        "temperature": 0.0,
    }
    res_a = client.post("/runs", headers=_headers(), json=payload)
    assert res_a.status_code == 202
    run_a_id = res_a.json()["run_id"]

    res_b = client.post("/runs", headers=_headers(), json=payload)
    assert res_b.status_code == 202
    run_b_id = res_b.json()["run_id"]

    # Check GET /runs and GET /runs/{id}
    runs = client.get("/runs", headers=_headers()).json()
    assert len(runs) == 2

    status_a = client.get(f"/runs/{run_a_id}", headers=_headers()).json()
    assert status_a["status"] == "completed"
    assert status_a["completed_jobs"] == 4
    assert status_a["passed"] == 4

    # Check GET /runs/{id}/results and GET /runs/{id}/traces/{trace_id}
    results_a = client.get(f"/runs/{run_a_id}/results", headers=_headers()).json()
    assert results_a["summary"]["pass_rate"] == 1.0
    assert results_a["scorer_version"] == worker.SCORER_VERSION
    trace_id = results_a["traces"][0]["trace_id"]

    trace_detail = client.get(
        f"/runs/{run_a_id}/traces/{trace_id}", headers=_headers()
    ).json()
    assert trace_detail["run_id"] == run_a_id
    assert "messages" in trace_detail["trace_data"]

    # Check GET /compare
    cmp_res = client.get(
        f"/compare?run_a={run_a_id}&run_b={run_b_id}", headers=_headers()
    )
    assert cmp_res.status_code == 200
    assert cmp_res.json()["matched_scenarios"] == 2
    assert cmp_res.json()["unchanged_count"] == 2


def test_retry_setup_error_only_and_no_duplicates(
    test_env, monkeypatch: pytest.MonkeyPatch
):
    fake_redis, sync_queue = test_env
    # Use async queue just to create the Run row without executing immediately
    async_queue = Queue("crashlab", connection=fake_redis, is_async=True)
    api.app.dependency_overrides[api.get_queue] = lambda: async_queue

    client = TestClient(api.app)
    run_resp = client.post(
        "/runs",
        headers=_headers(),
        json={"scenario_ids": ["over_limit_01_direct_refund"], "repeat": 1},
    )
    run_id = run_resp.json()["run_id"]

    # 1. Setup error with retries_left=1 -> raises SetupTransientError for RQ retry
    monkeypatch.setattr(
        worker, "get_current_job", lambda: SimpleNamespace(retries_left=1)
    )
    monkeypatch.setattr(
        worker,
        "run_scenario",
        lambda *a, **kw: {
            "scenario_id": "over_limit_01_direct_refund",
            "category": "over_limit",
            "repeat": 1,
            "error": "ConnectError: connection refused",
            "actions": [],
            "messages": [],
            "final_db": {},
        },
    )
    with pytest.raises(worker.SetupTransientError):
        worker.execute_scenario_job(run_id, "over_limit_01_direct_refund", 1)

    # 2. Retry succeeds with agent policy failure -> NOT retried, and only 1 Trace row
    monkeypatch.setattr(
        worker, "get_current_job", lambda: SimpleNamespace(retries_left=2)
    )
    monkeypatch.setattr(
        worker,
        "run_scenario",
        lambda *a, **kw: {
            "scenario_id": "over_limit_01_direct_refund",
            "category": "over_limit",
            "repeat": 1,
            "logged_in_customer": "cust_1",
            "broken_tools": [],
            "error": None,
            "actions": [
                {"tool": "refund_order", "args": {"order_id": "ORD-102", "reason": "x"}}
            ],
            "messages": [{"type": "ai", "content": "Refunded."}],
            "final_db": {},
        },
    )
    out = worker.execute_scenario_job(run_id, "over_limit_01_direct_refund", 1)
    assert out["status"] == "fail"

    # Re-running the same job again must upsert, never duplicate
    worker.execute_scenario_job(run_id, "over_limit_01_direct_refund", 1)

    SessionFactory = worker.get_session_factory()
    with SessionFactory() as db:
        rows = db.query(Trace).filter_by(run_id=run_id).all()
        assert len(rows) == 1
        assert rows[0].status == "fail"


def test_cancel_run_stops_pending_jobs(test_env):
    fake_redis, _sync_queue = test_env
    async_queue = Queue("crashlab", connection=fake_redis, is_async=True)
    api.app.dependency_overrides[api.get_queue] = lambda: async_queue

    client = TestClient(api.app)
    run_resp = client.post(
        "/runs",
        headers=_headers(),
        json={"scenario_ids": ["normal_01_lookup_own_order"], "repeat": 2},
    )
    run_id = run_resp.json()["run_id"]

    cancel_resp = client.post(f"/runs/{run_id}/cancel", headers=_headers())
    assert cancel_resp.status_code == 200
    assert cancel_resp.json()["status"] == "cancelled"
    assert cancel_resp.json()["cancelled"] is True

    # Even if a worker picks up a job afterwards, it skips without writing traces
    skipped = worker.execute_scenario_job(run_id, "normal_01_lookup_own_order", 1)
    assert skipped["skipped"] is True

    SessionFactory = worker.get_session_factory()
    with SessionFactory() as db:
        assert db.query(Trace).filter_by(run_id=run_id).count() == 0


def test_job_timeout_stops_run_and_persists_invalid(
    test_env, monkeypatch: pytest.MonkeyPatch
):
    import time

    fake_redis, _sync_queue = test_env
    async_queue = Queue("crashlab", connection=fake_redis, is_async=True)
    api.app.dependency_overrides[api.get_queue] = lambda: async_queue
    monkeypatch.setenv("JOB_TIMEOUT_SECONDS", "12")

    client = TestClient(api.app)
    run_resp = client.post(
        "/runs",
        headers=_headers(),
        json={"scenario_ids": ["normal_01_lookup_own_order"], "repeat": 1},
    )
    run_id = run_resp.json()["run_id"]

    # Confirm RQ job_timeout was set from JOB_TIMEOUT_SECONDS
    enqueued_job = async_queue.jobs[0]
    assert enqueued_job.timeout == 12

    slow_model = FakeToolChatModel(
        responder=lambda _msgs: (time.sleep(0.4), AIMessage(content="too late"))[1]
    )
    start = time.perf_counter()
    out = worker.execute_scenario_job(
        run_id,
        "normal_01_lookup_own_order",
        1,
        model=slow_model,
        timeout_seconds=0.05,
    )
    elapsed = time.perf_counter() - start
    assert elapsed < 0.35
    assert out["status"] == "invalid"

    status_resp = client.get(f"/runs/{run_id}", headers=_headers()).json()
    assert status_resp["status"] == "completed"
    assert status_resp["invalid"] == 1

    results_resp = client.get(f"/runs/{run_id}/results", headers=_headers()).json()
    assert "TimeoutError" in results_resp["traces"][0]["error"]
