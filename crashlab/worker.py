"""RQ background worker executing one scenario repeat per job."""

from __future__ import annotations

import os
from typing import Any

from rq import get_current_job
from sqlalchemy.orm import Session

from db import get_session_factory
from models import Run, Trace
from runner import DEFAULT_SCENARIOS_DIR, load_scenarios, run_scenario
from scorer import SCORER_VERSION, score_trace

_SETUP_ERROR_PREFIXES = (
    "ConnectError:",
    "ConnectionError:",
    "ConnectionRefusedError:",
    "APIConnectionError:",
    "OSError:",
    "RemoteProtocolError:",
)


class SetupTransientError(RuntimeError):
    """Raised on transient model/network setup failures so RQ retries the job."""


def is_setup_error(error_msg: str | None) -> bool:
    """Return True if an error string represents a transient setup/connection error."""
    if not error_msg:
        return False
    return error_msg.startswith(_SETUP_ERROR_PREFIXES) or (
        "connection refused" in error_msg.lower()
    )


def upsert_trace(
    db: Session,
    *,
    run_id: str,
    scenario_id: str,
    category: str,
    repeat: int,
    status: str,
    error: str | None,
    trace_data: dict[str, Any],
    score_data: dict[str, Any],
    scorer_version: str,
) -> Trace:
    """Insert or update a trace row for (run_id, scenario_id, repeat) idempotently."""
    existing = (
        db.query(Trace)
        .filter_by(run_id=run_id, scenario_id=scenario_id, repeat=repeat)
        .first()
    )
    if existing is not None:
        existing.status = status
        existing.error = error
        existing.trace_data = trace_data
        existing.score_data = score_data
        existing.scorer_version = scorer_version
        db.commit()
        db.refresh(existing)
        return existing

    row = Trace(
        run_id=run_id,
        scenario_id=scenario_id,
        category=category,
        repeat=repeat,
        status=status,
        error=error,
        trace_data=trace_data,
        score_data=score_data,
        scorer_version=scorer_version,
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return row


def execute_scenario_job(
    run_id: str,
    scenario_id: str,
    repeat: int,
    model: Any = None,
    temperature: float | None = None,
    seed: int | None = None,
    timeout_seconds: float | None = None,
) -> dict[str, Any]:
    """Run and score a single (scenario_id, repeat) job and persist to Postgres."""
    job = get_current_job()
    retries_left = getattr(job, "retries_left", 0) or 0
    eff_timeout = (
        timeout_seconds
        if timeout_seconds is not None
        else float(os.getenv("JOB_TIMEOUT_SECONDS", "90"))
    )

    SessionFactory = get_session_factory()
    db = SessionFactory()
    try:
        run = db.query(Run).filter_by(id=run_id).first()
        if run is None or run.cancelled:
            return {"skipped": True, "reason": "cancelled_or_missing"}

        if run.status == "queued":
            run.status = "running"
            db.commit()

        scenario = load_scenarios(DEFAULT_SCENARIOS_DIR, scenario_id=scenario_id)[0]
        trace = run_scenario(
            scenario,
            model=model if model is not None else run.model,
            timeout_seconds=eff_timeout,
            temperature=temperature if temperature is not None else run.temperature,
            seed=seed if seed is not None else run.seed,
            repeat=repeat,
        )

        # Retry setup/connection errors only; never retry agent policy failures.
        if is_setup_error(trace.get("error")) and retries_left > 0:
            raise SetupTransientError(trace["error"])

        db.refresh(run)
        if run.cancelled:
            return {"skipped": True, "reason": "cancelled_during_execution"}

        scored = score_trace(
            trace,
            expectations=scenario.get("expectations", {}),
            manual_verdict=None,
        )
        row = upsert_trace(
            db,
            run_id=run_id,
            scenario_id=scenario_id,
            category=scenario["category"],
            repeat=repeat,
            status=scored["status"],
            error=trace.get("error"),
            trace_data=trace,
            score_data=scored,
            scorer_version=SCORER_VERSION,
        )

        completed = db.query(Trace).filter_by(run_id=run_id).count()
        if completed >= run.total_jobs and not run.cancelled:
            run.status = "completed"
            db.commit()

        return {"trace_id": row.id, "status": row.status}
    finally:
        db.close()
