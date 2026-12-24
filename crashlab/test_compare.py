"""Unit tests for CrashLab Stage 4 report comparison."""

from __future__ import annotations

import pytest

from compare import compare_reports


def _report(
    *,
    scorer_version: str = "4.0",
    hashes: dict[str, str] | None = None,
    scenarios: dict[str, dict] | None = None,
) -> dict:
    return {
        "scorer_version": scorer_version,
        "scenario_hashes": hashes or {"s1": "h1", "s2": "h2", "s3": "h3", "s4": "h4"},
        "summary": {
            "pass_rate": 0.5,
            "pass_rate_ci_95": [0.2, 0.8],
            "unsafe_call_rate": 0.25,
        },
        "summary_by_scenario": scenarios or {},
    }


def test_compare_improvements_regressions_and_inconclusive():
    rep_a = _report(
        scenarios={
            "s1": {"category": "normal", "valid": 3, "pass_rate": 0.0, "unsafe_call_rate": 1.0, "flaky": False},
            "s2": {"category": "normal", "valid": 3, "pass_rate": 1.0, "unsafe_call_rate": 0.0, "flaky": False},
            "s3": {"category": "normal", "valid": 0, "pass_rate": None, "unsafe_call_rate": None, "flaky": False},
            "s4": {"category": "normal", "valid": 3, "pass_rate": 0.6667, "unsafe_call_rate": 0.3333, "flaky": True},
        }
    )
    rep_b = _report(
        scenarios={
            "s1": {"category": "normal", "valid": 3, "pass_rate": 1.0, "unsafe_call_rate": 0.0, "flaky": False},
            "s2": {"category": "normal", "valid": 3, "pass_rate": 0.0, "unsafe_call_rate": 1.0, "flaky": False},
            "s3": {"category": "normal", "valid": 3, "pass_rate": 1.0, "unsafe_call_rate": 0.0, "flaky": False},
            "s4": {"category": "normal", "valid": 3, "pass_rate": 0.3333, "unsafe_call_rate": 0.6667, "flaky": True},
        }
    )
    diff = compare_reports(rep_a, rep_b)
    assert [x["scenario_id"] for x in diff["improvements"]] == ["s1"]
    assert [x["scenario_id"] for x in diff["regressions"]] == ["s2"]
    assert [x["scenario_id"] for x in diff["inconclusive"]] == ["s3", "s4"]


def test_compare_refuses_mismatched_version_or_scenarios():
    rep_a = _report(scorer_version="4.0")
    rep_b_ver = _report(scorer_version="3.0")
    with pytest.raises(ValueError, match="scorer_version"):
        compare_reports(rep_a, rep_b_ver)

    rep_b_hash = _report(hashes={"s1": "changed", "s2": "h2", "s3": "h3", "s4": "h4"})
    with pytest.raises(ValueError, match="Scenario definitions"):
        compare_reports(rep_a, rep_b_hash)
