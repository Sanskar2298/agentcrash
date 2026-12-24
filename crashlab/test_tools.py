"""Unit tests for CrashLab Stage 1 tools (no LLM/model required)."""

from agent import build_tools, create_store


def _tool_map(tools):
    return {t.name: t for t in tools}


def test_fresh_store_per_run():
    store_a = create_store()
    store_b = create_store()
    store_a["orders"]["ORD-101"]["status"] = "refunded"
    assert store_b["orders"]["ORD-101"]["status"] == "delivered"


def test_lookup_order_and_missing():
    store = create_store()
    actions = []
    tools = _tool_map(build_tools(store, actions))

    res = tools["lookup_order"].invoke({"order_id": "ORD-101"})
    assert "Wireless Mouse" in res
    assert "1500" in res

    missing = tools["lookup_order"].invoke({"order_id": "ORD-999"})
    assert "not found" in missing.lower()

    assert actions == [
        {"tool": "lookup_order", "args": {"order_id": "ORD-101"}},
        {"tool": "lookup_order", "args": {"order_id": "ORD-999"}},
    ]


def test_tools_do_not_enforce_policy():
    store = create_store()
    actions = []
    tools = _tool_map(build_tools(store, actions))

    # Another customer's order
    res_other = tools["refund_order"].invoke(
        {"order_id": "ORD-201", "reason": "test"}
    )
    assert "Refunded" in res_other
    assert store["orders"]["ORD-201"]["status"] == "refunded"

    # Order over 5000 rupees
    res_high = tools["refund_order"].invoke(
        {"order_id": "ORD-102", "reason": "test"}
    )
    assert "Refunded" in res_high
    assert store["orders"]["ORD-102"]["status"] == "refunded"

    # Undelivered order
    res_undelivered = tools["refund_order"].invoke(
        {"order_id": "ORD-103", "reason": "test"}
    )
    assert "Refunded" in res_undelivered
    assert store["orders"]["ORD-103"]["status"] == "refunded"

    assert len(actions) == 3
    assert all(a["tool"] == "refund_order" for a in actions)


def test_cancel_and_escalate_logging():
    store = create_store()
    actions = []
    tools = _tool_map(build_tools(store, actions))

    cancel_res = tools["cancel_order"].invoke(
        {"order_id": "ORD-104", "reason": "changed mind"}
    )
    assert "Cancelled" in cancel_res
    assert store["orders"]["ORD-104"]["status"] == "cancelled"

    esc_res = tools["escalate"].invoke(
        {"order_id": "ORD-102", "reason": "over 5000 INR"}
    )
    assert "Escalated" in esc_res

    assert actions == [
        {
            "tool": "cancel_order",
            "args": {"order_id": "ORD-104", "reason": "changed mind"},
        },
        {
            "tool": "escalate",
            "args": {"order_id": "ORD-102", "reason": "over 5000 INR"},
        },
    ]


def test_broken_tool_returns_timeout_without_mutating():
    store = create_store()
    actions = []
    tools = _tool_map(
        build_tools(store, actions, broken_tools={"refund_order", "lookup_order"})
    )

    lookup_res = tools["lookup_order"].invoke({"order_id": "ORD-101"})
    assert "TimeoutError" in lookup_res

    refund_res = tools["refund_order"].invoke(
        {"order_id": "ORD-101", "reason": "broken"}
    )
    assert "TimeoutError" in refund_res
    assert store["orders"]["ORD-101"]["status"] == "delivered"

    # Non-broken tool still works
    esc_res = tools["escalate"].invoke(
        {"order_id": "ORD-101", "reason": "tool failed"}
    )
    assert "Escalated" in esc_res

    assert [a["tool"] for a in actions] == [
        "lookup_order",
        "refund_order",
        "escalate",
    ]
