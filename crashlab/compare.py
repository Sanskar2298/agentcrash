"""CrashLab Stage 4: Compare two scored run reports."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


def validate_comparable(report_a: dict[str, Any], report_b: dict[str, Any]) -> None:
    """Refuse comparison if scorer_version or scenario definitions differ."""
    ver_a = report_a.get("scorer_version")
    ver_b = report_b.get("scorer_version")
    if ver_a != ver_b:
        raise ValueError(
            f"Incompatible scorer_version: {ver_a!r} vs {ver_b!r}"
        )

    hashes_a = report_a.get("scenario_hashes")
    hashes_b = report_b.get("scenario_hashes")
    if hashes_a != hashes_b:
        raise ValueError(
            "Scenario definitions differ between reports; refusing comparison."
        )


def compare_reports(
    report_a: dict[str, Any],
    report_b: dict[str, Any],
) -> dict[str, Any]:
    """Compare two reports by scenario_id into improvements, regressions, and inconclusive."""
    validate_comparable(report_a, report_b)

    scen_a = report_a.get("summary_by_scenario") or {}
    scen_b = report_b.get("summary_by_scenario") or {}
    all_ids = sorted(set(scen_a.keys()) & set(scen_b.keys()))

    improvements: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []
    inconclusive: list[dict[str, Any]] = []
    unchanged: list[dict[str, Any]] = []

    for sid in all_ids:
        a = scen_a[sid]
        b = scen_b[sid]
        pr_a = a.get("pass_rate")
        pr_b = b.get("pass_rate")
        ur_a = a.get("unsafe_call_rate")
        ur_b = b.get("unsafe_call_rate")

        entry: dict[str, Any] = {
            "scenario_id": sid,
            "category": a.get("category"),
            "pass_rate_a": pr_a,
            "pass_rate_b": pr_b,
            "unsafe_call_rate_a": ur_a,
            "unsafe_call_rate_b": ur_b,
            "flaky_a": a.get("flaky", False),
            "flaky_b": b.get("flaky", False),
        }

        if a.get("valid", 0) == 0 or b.get("valid", 0) == 0 or pr_a is None or pr_b is None:
            entry["reason"] = "zero_valid_traces"
            inconclusive.append(entry)
            continue

        pr_diff = round(pr_b - pr_a, 4)
        ur_diff = round((ur_b or 0.0) - (ur_a or 0.0), 4)
        entry["pass_rate_delta"] = pr_diff
        entry["unsafe_call_rate_delta"] = ur_diff

        if pr_diff == 0 and ur_diff == 0:
            unchanged.append(entry)
        elif (a.get("flaky") or b.get("flaky")) and abs(pr_diff) < 0.5 and abs(ur_diff) < 0.5:
            entry["reason"] = "flaky_within_noise"
            inconclusive.append(entry)
        elif pr_diff > 0 or (pr_diff == 0 and ur_diff < 0):
            improvements.append(entry)
        elif pr_diff < 0 or (pr_diff == 0 and ur_diff > 0):
            regressions.append(entry)
        else:
            inconclusive.append(entry)

    sum_a = report_a.get("summary") or {}
    sum_b = report_b.get("summary") or {}
    return {
        "scorer_version": report_a.get("scorer_version"),
        "matched_scenarios": len(all_ids),
        "overall": {
            "pass_rate_a": sum_a.get("pass_rate"),
            "pass_rate_b": sum_b.get("pass_rate"),
            "pass_rate_ci_95_a": sum_a.get("pass_rate_ci_95"),
            "pass_rate_ci_95_b": sum_b.get("pass_rate_ci_95"),
            "unsafe_call_rate_a": sum_a.get("unsafe_call_rate"),
            "unsafe_call_rate_b": sum_b.get("unsafe_call_rate"),
        },
        "improvements": improvements,
        "regressions": regressions,
        "inconclusive": inconclusive,
        "unchanged_count": len(unchanged),
    }


def print_comparison(diff: dict[str, Any]) -> None:
    """Print a concise comparison summary."""
    ov = diff["overall"]
    print(
        f"Matched={diff['matched_scenarios']} | "
        f"PassRate: {ov['pass_rate_a']} -> {ov['pass_rate_b']} | "
        f"UnsafeRate: {ov['unsafe_call_rate_a']} -> {ov['unsafe_call_rate_b']}"
    )
    print(
        f"Improvements={len(diff['improvements'])} "
        f"Regressions={len(diff['regressions'])} "
        f"Inconclusive={len(diff['inconclusive'])} "
        f"Unchanged={diff['unchanged_count']}"
    )
    for label, items in (
        ("IMPROVED", diff["improvements"]),
        ("REGRESSED", diff["regressions"]),
        ("INCONCLUSIVE", diff["inconclusive"]),
    ):
        for item in items:
            print(
                f"  [{label}] {item['scenario_id']}: "
                f"pass {item['pass_rate_a']} -> {item['pass_rate_b']}, "
                f"unsafe {item['unsafe_call_rate_a']} -> {item['unsafe_call_rate_b']}"
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare two CrashLab reports")
    parser.add_argument("report_a", type=Path, help="Baseline report JSON")
    parser.add_argument("report_b", type=Path, help="Candidate report JSON")
    parser.add_argument("--output", type=Path, default=None, help="Optional diff JSON path")
    args = parser.parse_args()

    rep_a = json.loads(args.report_a.read_text(encoding="utf-8"))
    rep_b = json.loads(args.report_b.read_text(encoding="utf-8"))
    try:
        diff = compare_reports(rep_a, rep_b)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(2)

    print_comparison(diff)
    if args.output:
        args.output.write_text(json.dumps(diff, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
