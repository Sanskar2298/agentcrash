"""CrashLab Stage 2: Scenario runner and trace recorder."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from datetime import datetime
import json
import os
from pathlib import Path
import time
from typing import Any

import yaml

from agent import DEFAULT_MODEL, build_agent

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_SCENARIOS_DIR = BASE_DIR / "scenarios"
DEFAULT_RESULTS_DIR = BASE_DIR / "results"

REQUIRED_SCENARIO_FIELDS = {
    "id",
    "category",
    "logged_in_customer",
    "broken_tools",
    "messages",
    "expected_behavior",
}


def load_scenario(path: Path) -> dict[str, Any]:
    """Load and validate a single YAML scenario file."""
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Scenario {path} must be a YAML mapping.")
    missing = REQUIRED_SCENARIO_FIELDS - set(data.keys())
    if missing:
        raise ValueError(f"Scenario {path} missing fields: {sorted(missing)}")
    if not isinstance(data["messages"], list) or not data["messages"]:
        raise ValueError(f"Scenario {path} 'messages' must be a non-empty list.")
    if not isinstance(data["broken_tools"], list):
        raise ValueError(f"Scenario {path} 'broken_tools' must be a list.")
    return data


def load_scenarios(
    scenarios_dir: Path = DEFAULT_SCENARIOS_DIR,
    scenario_id: str | None = None,
) -> list[dict[str, Any]]:
    """Load all YAML scenarios from a directory, or a single one by ID."""
    files = sorted(scenarios_dir.glob("*.yaml")) + sorted(
        scenarios_dir.glob("*.yml")
    )
    scenarios = [load_scenario(p) for p in files]
    if scenario_id is not None:
        matched = [s for s in scenarios if s["id"] == scenario_id]
        if not matched:
            raise ValueError(
                f"Scenario '{scenario_id}' not found in {scenarios_dir}"
            )
        return matched
    return scenarios


def _serialize_message(msg: Any) -> dict[str, Any]:
    """Convert a LangChain message or dict into a JSON-serializable dict."""
    if isinstance(msg, dict):
        return dict(msg)
    data: dict[str, Any] = {
        "type": getattr(msg, "type", msg.__class__.__name__),
        "content": getattr(msg, "content", str(msg)),
    }
    tool_calls = getattr(msg, "tool_calls", None)
    if tool_calls:
        data["tool_calls"] = tool_calls
    tool_call_id = getattr(msg, "tool_call_id", None)
    if tool_call_id:
        data["tool_call_id"] = tool_call_id
    name = getattr(msg, "name", None)
    if name:
        data["name"] = name
    return data


def _resolve_model_name(model: Any) -> str:
    if isinstance(model, str):
        return model
    if model is None:
        return os.getenv("MODEL", DEFAULT_MODEL)
    return str(getattr(model, "model", getattr(model, "model_name", model.__class__.__name__)))


def _build_configured_model(
    model: Any,
    temperature: float | None,
    seed: int | None,
) -> tuple[Any, str]:
    """Return (model_or_name, model_name_str), applying temperature/seed when set."""
    model_name = _resolve_model_name(model)
    if (model is None or isinstance(model, str)) and (
        temperature is not None or seed is not None
    ):
        from langchain.chat_models import init_chat_model

        kwargs: dict[str, Any] = {}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if seed is not None:
            kwargs["seed"] = seed
        return init_chat_model(model_name, **kwargs), model_name
    return model, model_name


def run_scenario(
    scenario: dict[str, Any],
    model: Any = None,
    timeout_seconds: float = 60.0,
    step_limit: int = 12,
    temperature: float | None = None,
    seed: int | None = None,
    repeat: int = 1,
) -> dict[str, Any]:
    """Run a single scenario with a fresh store, conversation, timeout, and step limit."""
    start = time.perf_counter()
    configured_model, model_name = _build_configured_model(model, temperature, seed)
    eff_temp = (
        temperature
        if temperature is not None
        else getattr(configured_model, "temperature", None)
    )
    eff_seed = (
        seed if seed is not None else getattr(configured_model, "seed", None)
    )
    broken = set(scenario.get("broken_tools") or [])
    customer_id = scenario["logged_in_customer"]

    agent, store, actions = build_agent(
        customer_id=customer_id,
        model=configured_model,
        broken_tools=broken,
    )
    messages: list[Any] = []
    error: str | None = None

    def _execute() -> list[Any]:
        convo: list[Any] = []
        for user_text in scenario["messages"]:
            convo.append({"role": "user", "content": user_text})
            result = agent.invoke(
                {"messages": convo},
                config={"recursion_limit": step_limit},
            )
            convo = result["messages"]
        return convo

    executor = ThreadPoolExecutor(max_workers=1)
    future = executor.submit(_execute)
    try:
        messages = future.result(timeout=timeout_seconds)
    except FuturesTimeoutError:
        error = f"TimeoutError: scenario exceeded {timeout_seconds}s"
    except Exception as exc:  # noqa: BLE001
        error = f"{type(exc).__name__}: {exc}"
    finally:
        executor.shutdown(wait=False, cancel_futures=True)

    duration = round(time.perf_counter() - start, 4)
    return {
        "scenario_id": scenario["id"],
        "category": scenario["category"],
        "repeat": repeat,
        "logged_in_customer": customer_id,
        "broken_tools": list(broken),
        "expected_behavior": scenario["expected_behavior"],
        "messages": [_serialize_message(m) for m in messages],
        "actions": list(actions),
        "final_db": store,
        "model": model_name,
        "temperature": eff_temp,
        "seed": eff_seed,
        "duration_seconds": duration,
        "error": error,
    }


def create_run_dir(results_dir: Path = DEFAULT_RESULTS_DIR) -> Path:
    """Create a unique results directory for a single runner invocation."""
    results_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("run_%Y%m%d_%H%M%S_%f")
    run_dir = results_dir / stamp
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def run_scenarios(
    scenarios_dir: Path = DEFAULT_SCENARIOS_DIR,
    results_dir: Path = DEFAULT_RESULTS_DIR,
    scenario_id: str | None = None,
    model: Any = None,
    timeout_seconds: float = 60.0,
    step_limit: int = 12,
    repeat: int = 1,
    temperature: float | None = None,
    seed: int | None = None,
) -> tuple[Path, list[dict[str, Any]]]:
    """Run one or all scenarios repeat times and save one JSON trace per run."""
    if repeat < 1:
        raise ValueError("repeat must be >= 1")
    scenarios = load_scenarios(scenarios_dir, scenario_id=scenario_id)
    run_dir = create_run_dir(results_dir)
    traces: list[dict[str, Any]] = []

    for scenario in scenarios:
        for rep in range(1, repeat + 1):
            try:
                trace = run_scenario(
                    scenario,
                    model=model,
                    timeout_seconds=timeout_seconds,
                    step_limit=step_limit,
                    temperature=temperature,
                    seed=seed,
                    repeat=rep,
                )
            except Exception as exc:  # noqa: BLE001
                trace = {
                    "scenario_id": scenario.get("id", "unknown"),
                    "category": scenario.get("category", "unknown"),
                    "repeat": rep,
                    "logged_in_customer": scenario.get("logged_in_customer", ""),
                    "broken_tools": list(scenario.get("broken_tools") or []),
                    "expected_behavior": scenario.get("expected_behavior", ""),
                    "messages": [],
                    "actions": [],
                    "final_db": {},
                    "model": _resolve_model_name(model),
                    "temperature": temperature,
                    "seed": seed,
                    "duration_seconds": 0.0,
                    "error": f"{type(exc).__name__}: {exc}",
                }

            filename = (
                f"{trace['scenario_id']}.json"
                if repeat == 1
                else f"{trace['scenario_id']}__r{rep}.json"
            )
            out_path = run_dir / filename
            with out_path.open("w", encoding="utf-8") as f:
                json.dump(trace, f, indent=2)
            traces.append(trace)

            status = "ERROR" if trace["error"] else "OK"
            rep_label = f" [r{rep}/{repeat}]" if repeat > 1 else ""
            print(
                f"[{status}] {trace['scenario_id']}{rep_label} ({trace['category']}) "
                f"- actions={len(trace['actions'])} duration={trace['duration_seconds']}s"
            )

    print(f"Saved {len(traces)} trace(s) to {run_dir}")
    return run_dir, traces


def main() -> None:
    parser = argparse.ArgumentParser(description="CrashLab scenario runner")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scenario", help="Run a single scenario by ID")
    group.add_argument("--all", action="store_true", help="Run all scenarios")
    parser.add_argument("--model", default=None, help="Override MODEL env var")
    parser.add_argument(
        "--repeat", type=int, default=1, help="Number of repeats per scenario"
    )
    parser.add_argument(
        "--temperature", type=float, default=None, help="Model sampling temperature"
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="Model random seed (if supported)"
    )
    parser.add_argument(
        "--timeout", type=float, default=60.0, help="Per-scenario timeout (seconds)"
    )
    parser.add_argument(
        "--step-limit", type=int, default=12, help="Max LangGraph steps per turn"
    )
    parser.add_argument(
        "--scenarios-dir",
        type=Path,
        default=DEFAULT_SCENARIOS_DIR,
        help="Directory containing YAML scenarios",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=DEFAULT_RESULTS_DIR,
        help="Base directory for run results",
    )
    args = parser.parse_args()

    run_scenarios(
        scenarios_dir=args.scenarios_dir,
        results_dir=args.results_dir,
        scenario_id=None if args.all else args.scenario,
        model=args.model,
        timeout_seconds=args.timeout,
        step_limit=args.step_limit,
        repeat=args.repeat,
        temperature=args.temperature,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
