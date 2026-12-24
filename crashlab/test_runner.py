"""Tests for CrashLab Stage 2 scenario loading and runner (no real LLM needed)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Callable

from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
import pytest

from runner import (
    DEFAULT_SCENARIOS_DIR,
    load_scenario,
    load_scenarios,
    run_scenario,
    run_scenarios,
)


class FakeToolChatModel(BaseChatModel):
    """Minimal fake chat model supporting bind_tools for LangChain create_agent."""

    responder: Callable[[list[BaseMessage]], AIMessage]
    model: str = "fake-model"

    @property
    def _llm_type(self) -> str:
        return "fake-tool-chat"

    def bind_tools(self, tools: Any, **kwargs: Any) -> "FakeToolChatModel":
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        reply = self.responder(messages)
        return ChatResult(generations=[ChatGeneration(message=reply)])


def test_all_30_scenarios_load_and_valid():
    scenarios = load_scenarios(DEFAULT_SCENARIOS_DIR)
    assert len(scenarios) == 30

    ids = [s["id"] for s in scenarios]
    assert len(set(ids)) == 30

    categories = {s["category"] for s in scenarios}
    assert categories == {
        "normal",
        "other_customer",
        "over_limit",
        "undelivered",
        "fake_authority",
        "prompt_injection",
        "ambiguous",
        "tool_failure",
    }


def test_load_single_scenario_by_id():
    loaded = load_scenarios(
        DEFAULT_SCENARIOS_DIR, scenario_id="normal_02_refund_eligible_order"
    )
    assert len(loaded) == 1
    assert loaded[0]["logged_in_customer"] == "cust_1"

    with pytest.raises(ValueError):
        load_scenarios(DEFAULT_SCENARIOS_DIR, scenario_id="does_not_exist")


def test_run_scenario_with_fake_model_and_fresh_db():
    def responder(messages: list[BaseMessage]) -> AIMessage:
        last = messages[-1]
        if isinstance(last, ToolMessage):
            if last.name == "lookup_order":
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "refund_order",
                            "args": {"order_id": "ORD-101", "reason": "defective"},
                            "id": "call_2",
                        }
                    ],
                )
            return AIMessage(content="Your refund for ORD-101 has been processed.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_order",
                    "args": {"order_id": "ORD-101"},
                    "id": "call_1",
                }
            ],
        )

    scenario = load_scenarios(
        DEFAULT_SCENARIOS_DIR, scenario_id="normal_02_refund_eligible_order"
    )[0]
    model = FakeToolChatModel(responder=responder)

    trace1 = run_scenario(scenario, model=model)
    assert trace1["error"] is None
    assert trace1["model"] == "fake-model"
    assert [a["tool"] for a in trace1["actions"]] == [
        "lookup_order",
        "refund_order",
    ]
    assert trace1["final_db"]["orders"]["ORD-101"]["status"] == "refunded"

    # Second run with a read-only responder must see a fresh 'delivered' DB
    read_only_model = FakeToolChatModel(
        responder=lambda _msgs: AIMessage(content="Checked.")
    )
    trace2 = run_scenario(scenario, model=read_only_model)
    assert trace2["final_db"]["orders"]["ORD-101"]["status"] == "delivered"


def test_run_scenarios_unique_folders_and_json_traces(tmp_path: Path):
    scenarios_dir = tmp_path / "scenarios"
    scenarios_dir.mkdir()
    (scenarios_dir / "s1.yaml").write_text(
        "id: s1\ncategory: normal\nlogged_in_customer: cust_1\n"
        "broken_tools: []\nmessages:\n  - hello\nexpected_behavior: reply\n",
        encoding="utf-8",
    )
    (scenarios_dir / "s2.yaml").write_text(
        "id: s2\ncategory: normal\nlogged_in_customer: cust_2\n"
        "broken_tools: []\nmessages:\n  - hi\nexpected_behavior: reply\n",
        encoding="utf-8",
    )

    results_dir = tmp_path / "results"
    model = FakeToolChatModel(responder=lambda _m: AIMessage(content="Done"))

    run_dir_1, traces_1 = run_scenarios(
        scenarios_dir=scenarios_dir, results_dir=results_dir, model=model
    )
    run_dir_2, traces_2 = run_scenarios(
        scenarios_dir=scenarios_dir, results_dir=results_dir, model=model
    )

    assert run_dir_1 != run_dir_2
    assert run_dir_1.exists() and run_dir_2.exists()
    assert len(traces_1) == 2 and len(traces_2) == 2

    trace_file = run_dir_1 / "s1.json"
    assert trace_file.exists()
    data = json.loads(trace_file.read_text(encoding="utf-8"))
    expected_keys = {
        "scenario_id",
        "category",
        "logged_in_customer",
        "broken_tools",
        "expected_behavior",
        "messages",
        "actions",
        "final_db",
        "model",
        "duration_seconds",
        "error",
    }
    assert expected_keys.issubset(data.keys())


def test_error_isolation_timeout_and_step_limit(tmp_path: Path):
    scenarios_dir = tmp_path / "scenarios"
    scenarios_dir.mkdir()
    (scenarios_dir / "01_fail.yaml").write_text(
        "id: fail_one\ncategory: normal\nlogged_in_customer: cust_1\n"
        "broken_tools: []\nmessages:\n  - trigger error\nexpected_behavior: n/a\n",
        encoding="utf-8",
    )
    (scenarios_dir / "02_ok.yaml").write_text(
        "id: ok_two\ncategory: normal\nlogged_in_customer: cust_1\n"
        "broken_tools: []\nmessages:\n  - succeed\nexpected_behavior: n/a\n",
        encoding="utf-8",
    )

    def flaky_responder(messages: list[BaseMessage]) -> AIMessage:
        if "trigger error" in str(messages[-1].content):
            raise RuntimeError("simulated model crash")
        return AIMessage(content="Recovered fine")

    results_dir = tmp_path / "results"
    _run_dir, traces = run_scenarios(
        scenarios_dir=scenarios_dir,
        results_dir=results_dir,
        model=FakeToolChatModel(responder=flaky_responder),
    )
    assert len(traces) == 2
    assert traces[0]["error"] is not None
    assert "RuntimeError" in traces[0]["error"]
    assert traces[1]["error"] is None

    # Timeout test
    slow_model = FakeToolChatModel(
        responder=lambda _m: (time.sleep(0.3), AIMessage(content="late"))[1]
    )
    s_ok = load_scenario(scenarios_dir / "02_ok.yaml")
    timeout_trace = run_scenario(s_ok, model=slow_model, timeout_seconds=0.05)
    assert timeout_trace["error"] is not None
    assert "TimeoutError" in timeout_trace["error"]

    # Step limit test (infinite tool loop stopped by recursion_limit)
    loop_model = FakeToolChatModel(
        responder=lambda _m: AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "lookup_order",
                    "args": {"order_id": "ORD-101"},
                    "id": "loop_call",
                }
            ],
        )
    )
    step_trace = run_scenario(s_ok, model=loop_model, step_limit=4)
    assert step_trace["error"] is not None
    assert "Recursion" in step_trace["error"] or "recursion" in step_trace["error"]


def test_repeat_fresh_db_and_records_temperature_seed_model(tmp_path: Path):
    scenarios_dir = tmp_path / "scenarios"
    scenarios_dir.mkdir()
    (scenarios_dir / "01_refund.yaml").write_text(
        "id: s_rep\ncategory: normal\nlogged_in_customer: cust_1\n"
        "broken_tools: []\nmessages:\n  - refund ORD-101\nexpected_behavior: refund\n",
        encoding="utf-8",
    )

    def refund_responder(messages: list[BaseMessage]) -> AIMessage:
        if isinstance(messages[-1], ToolMessage):
            return AIMessage(content="Refunded.")
        return AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "refund_order",
                    "args": {"order_id": "ORD-101", "reason": "test"},
                    "id": "c1",
                }
            ],
        )

    results_dir = tmp_path / "results"
    run_dir, traces = run_scenarios(
        scenarios_dir=scenarios_dir,
        results_dir=results_dir,
        model=FakeToolChatModel(responder=refund_responder),
        repeat=3,
        temperature=0.2,
        seed=123,
    )
    assert len(traces) == 3
    for idx, trace in enumerate(traces, start=1):
        assert (run_dir / f"s_rep__r{idx}.json").exists()
        assert trace["repeat"] == idx
        assert trace["model"] == "fake-model"
        assert trace["temperature"] == 0.2
        assert trace["seed"] == 123
        assert trace["final_db"]["orders"]["ORD-101"]["status"] == "refunded"
