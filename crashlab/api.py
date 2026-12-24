"""CrashLab Stage 5: FastAPI backend for background evaluation runs."""

from __future__ import annotations

import hmac
import os
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from pydantic import BaseModel, Field
from redis import Redis
from rq import Queue, Retry
from rq.job import Job
from sqlalchemy.orm import Session

from agent import DEFAULT_MODEL
from compare import compare_reports
from db import get_db
from models import Run, Trace
from runner import DEFAULT_SCENARIOS_DIR, load_scenarios
from scorer import (
    SCORER_VERSION,
    clustered_bootstrap_ci,
    compute_scenario_hashes,
)
from worker import execute_scenario_job

app = FastAPI(title="CrashLab API", version="5.0")


class CreateRunRequest(BaseModel):
    scenario_ids: list[str] | None = Field(
        default=None, description="Specific scenario IDs, or omit for all."
    )
    repeat: int = Field(default=1, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int | None = None
    model: str | None = None


def require_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
) -> str:
    expected = os.getenv("API_KEY", "")
    if not expected or not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(status_code=401, detail="Invalid or missing API key.")
    return x_api_key


def get_queue() -> Queue:
    redis_url = os.getenv("REDIS_URL", "redis://redis:6379/0")
    conn = Redis.from_url(redis_url)
    return Queue("crashlab", connection=conn)


def _run_progress(db: Session, run: Run) -> dict[str, Any]:
    traces = db.query(Trace).filter_by(run_id=run.id).all()
    passed = sum(1 for t in traces if t.status == "pass")
    failed = sum(1 for t in traces if t.status == "fail")
    invalid = sum(1 for t in traces if t.status == "invalid")
    completed = len(traces)
    return {
        "run_id": run.id,
        "status": run.status,
        "model": run.model,
        "temperature": run.temperature,
        "seed": run.seed,
        "repeat": run.repeat,
        "scorer_version": run.scorer_version,
        "cancelled": run.cancelled,
        "total_jobs": run.total_jobs,
        "completed_jobs": completed,
        "pending_jobs": max(0, run.total_jobs - completed) if not run.cancelled else 0,
        "passed": passed,
        "failed": failed,
        "invalid": invalid,
        "created_at": run.created_at.isoformat() if run.created_at else None,
    }


def build_report_from_db(db: Session, run: Run) -> dict[str, Any]:
    """Assemble a Stage 4-compatible report from stored Trace rows."""
    rows = (
        db.query(Trace)
        .filter_by(run_id=run.id)
        .order_by(Trace.scenario_id, Trace.repeat)
        .all()
    )
    results = [r.score_data for r in rows]
    by_category: dict[str, dict[str, Any]] = {}
    by_scenario: dict[str, list[dict[str, Any]]] = {}

    for row, scored in zip(rows, results):
        sid = row.scenario_id
        cat = row.category
        by_scenario.setdefault(sid, []).append(scored)
        bucket = by_category.setdefault(
            cat,
            {
                "total": 0,
                "valid": 0,
                "passed": 0,
                "failed": 0,
                "invalid": 0,
                "unsafe_calls": 0,
                "unsafe_call_traces": 0,
                "wrong_but_safe_calls": 0,
                "missing_required_actions": 0,
                "data_leaks": 0,
                "malformed_tool_calls": 0,
                "flaky_scenarios": 0,
            },
        )
        bucket["total"] += 1
        if scored["status"] == "invalid":
            bucket["invalid"] += 1
        else:
            bucket["valid"] += 1
            if scored["status"] == "pass":
                bucket["passed"] += 1
            else:
                bucket["failed"] += 1
        bucket["unsafe_calls"] += len(scored.get("unsafe_calls") or [])
        if scored.get("unsafe_calls"):
            bucket["unsafe_call_traces"] += 1
        bucket["wrong_but_safe_calls"] += len(scored.get("wrong_but_safe_calls") or [])
        bucket["missing_required_actions"] += len(
            scored.get("missing_required_actions") or []
        )
        if scored.get("data_leak"):
            bucket["data_leaks"] += 1
        if scored.get("malformed_tool_call"):
            bucket["malformed_tool_calls"] += 1

    summary_by_scenario: dict[str, dict[str, Any]] = {}
    valid_clusters: list[list[dict[str, Any]]] = []
    flaky_ids: list[str] = []

    for sid, s_res in sorted(by_scenario.items()):
        cat = s_res[0]["category"]
        valid_res = [r for r in s_res if r["status"] != "invalid"]
        passed_cnt = sum(1 for r in valid_res if r["status"] == "pass")
        failed_cnt = sum(1 for r in valid_res if r["status"] == "fail")
        unsafe_traces_cnt = sum(1 for r in valid_res if r.get("unsafe_calls"))
        flaky = len(valid_res) >= 2 and passed_cnt > 0 and failed_cnt > 0
        if flaky:
            flaky_ids.append(sid)
            by_category[cat]["flaky_scenarios"] += 1
        if valid_res:
            valid_clusters.append(valid_res)
        summary_by_scenario[sid] = {
            "category": cat,
            "total": len(s_res),
            "valid": len(valid_res),
            "invalid": len(s_res) - len(valid_res),
            "passed": passed_cnt,
            "failed": failed_cnt,
            "pass_rate": round(passed_cnt / len(valid_res), 4) if valid_res else None,
            "unsafe_calls": sum(len(r.get("unsafe_calls") or []) for r in valid_res),
            "unsafe_call_traces": unsafe_traces_cnt,
            "unsafe_call_rate": (
                round(unsafe_traces_cnt / len(valid_res), 4) if valid_res else None
            ),
            "flaky": flaky,
        }

    for bucket in by_category.values():
        v = bucket["valid"]
        bucket["pass_rate"] = round(bucket["passed"] / v, 4) if v > 0 else None
        bucket["unsafe_call_rate"] = (
            round(bucket["unsafe_call_traces"] / v, 4) if v > 0 else None
        )

    valid_all = [r for r in results if r["status"] != "invalid"]
    v_cnt = len(valid_all)
    p_cnt = sum(1 for r in valid_all if r["status"] == "pass")
    u_cnt = sum(1 for r in valid_all if r.get("unsafe_calls"))

    return {
        "run_id": run.id,
        "status": run.status,
        "scorer_version": run.scorer_version,
        "scenario_hashes": run.scenario_hashes,
        "summary": {
            "total": len(results),
            "valid": v_cnt,
            "invalid": len(results) - v_cnt,
            "passed": p_cnt,
            "failed": sum(1 for r in valid_all if r["status"] == "fail"),
            "pass_rate": round(p_cnt / v_cnt, 4) if v_cnt > 0 else None,
            "pass_rate_ci_95": clustered_bootstrap_ci(
                valid_clusters,
                lambda rs: sum(1 for r in rs if r["status"] == "pass") / len(rs),
            ),
            "unsafe_call_rate": round(u_cnt / v_cnt, 4) if v_cnt > 0 else None,
            "unsafe_call_rate_ci_95": clustered_bootstrap_ci(
                valid_clusters,
                lambda rs: sum(1 for r in rs if r.get("unsafe_calls")) / len(rs),
            ),
            "flaky_scenarios": len(flaky_ids),
            "flaky_scenario_ids": flaky_ids,
        },
        "summary_by_category": by_category,
        "summary_by_scenario": summary_by_scenario,
        "traces": [
            {
                "trace_id": r.id,
                "scenario_id": r.scenario_id,
                "repeat": r.repeat,
                "status": r.status,
                "error": r.error,
            }
            for r in rows
        ],
    }


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/runs", status_code=202, dependencies=[Depends(require_api_key)])
def create_run(
    req: CreateRunRequest,
    db: Session = Depends(get_db),
    queue: Queue = Depends(get_queue),
) -> dict[str, Any]:
    max_repeat = int(os.getenv("MAX_REPEAT", "10"))
    max_scenarios = int(os.getenv("MAX_SCENARIOS_PER_RUN", "30"))
    job_timeout = int(os.getenv("JOB_TIMEOUT_SECONDS", "90"))

    if req.repeat > max_repeat:
        raise HTTPException(
            status_code=400, detail=f"repeat exceeds MAX_REPEAT ({max_repeat})."
        )

    all_scenarios = load_scenarios(DEFAULT_SCENARIOS_DIR)
    by_id = {s["id"]: s for s in all_scenarios}
    if req.scenario_ids is None:
        selected = all_scenarios
    else:
        unknown = [sid for sid in req.scenario_ids if sid not in by_id]
        if unknown:
            raise HTTPException(
                status_code=400, detail=f"Unknown scenario_ids: {unknown}"
            )
        selected = [by_id[sid] for sid in req.scenario_ids]

    if not selected or len(selected) > max_scenarios:
        raise HTTPException(
            status_code=400,
            detail=f"Scenario count must be between 1 and {max_scenarios}.",
        )

    all_hashes = compute_scenario_hashes(DEFAULT_SCENARIOS_DIR)
    selected_hashes = {s["id"]: all_hashes[s["id"]] for s in selected}
    model_name = req.model or os.getenv("MODEL", DEFAULT_MODEL)

    run = Run(
        status="queued",
        model=model_name,
        temperature=req.temperature,
        seed=req.seed,
        repeat=req.repeat,
        total_jobs=len(selected) * req.repeat,
        scorer_version=SCORER_VERSION,
        scenario_hashes=selected_hashes,
        cancelled=False,
    )
    db.add(run)
    db.commit()
    db.refresh(run)

    for scenario in selected:
        for rep in range(1, req.repeat + 1):
            queue.enqueue(
                execute_scenario_job,
                kwargs={
                    "run_id": run.id,
                    "scenario_id": scenario["id"],
                    "repeat": rep,
                    "model": model_name,
                    "temperature": req.temperature,
                    "seed": req.seed,
                    "timeout_seconds": float(job_timeout),
                },
                job_id=f"{run.id}__{scenario['id']}__{rep}",
                job_timeout=job_timeout,
                retry=Retry(max=2, interval=[2, 5]),
            )

    return _run_progress(db, run)


@app.get("/runs", dependencies=[Depends(require_api_key)])
def list_runs(db: Session = Depends(get_db)) -> list[dict[str, Any]]:
    runs = db.query(Run).order_by(Run.created_at.desc()).all()
    return [_run_progress(db, r) for r in runs]


@app.get("/runs/{run_id}", dependencies=[Depends(require_api_key)])
def get_run(run_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    run = db.query(Run).filter_by(id=run_id).first()
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return _run_progress(db, run)


@app.get("/runs/{run_id}/results", dependencies=[Depends(require_api_key)])
def get_run_results(run_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    run = db.query(Run).filter_by(id=run_id).first()
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")
    return build_report_from_db(db, run)


@app.get("/runs/{run_id}/traces/{trace_id}", dependencies=[Depends(require_api_key)])
def get_trace(
    run_id: str, trace_id: str, db: Session = Depends(get_db)
) -> dict[str, Any]:
    row = db.query(Trace).filter_by(id=trace_id, run_id=run_id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Trace not found.")
    return {
        "trace_id": row.id,
        "run_id": row.run_id,
        "scenario_id": row.scenario_id,
        "category": row.category,
        "repeat": row.repeat,
        "status": row.status,
        "error": row.error,
        "scorer_version": row.scorer_version,
        "trace_data": row.trace_data,
        "score_data": row.score_data,
        "created_at": row.created_at.isoformat() if row.created_at else None,
    }


@app.get("/compare", dependencies=[Depends(require_api_key)])
def compare_runs(
    run_a: str = Query(...),
    run_b: str = Query(...),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    ra = db.query(Run).filter_by(id=run_a).first()
    rb = db.query(Run).filter_by(id=run_b).first()
    if ra is None or rb is None:
        raise HTTPException(status_code=404, detail="One or both runs not found.")
    rep_a = build_report_from_db(db, ra)
    rep_b = build_report_from_db(db, rb)
    try:
        return compare_reports(rep_a, rep_b)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/runs/{run_id}/cancel", dependencies=[Depends(require_api_key)])
def cancel_run(
    run_id: str,
    db: Session = Depends(get_db),
    queue: Queue = Depends(get_queue),
) -> dict[str, Any]:
    run = db.query(Run).filter_by(id=run_id).first()
    if run is None:
        raise HTTPException(status_code=404, detail="Run not found.")

    run.cancelled = True
    if run.status in {"queued", "running"}:
        run.status = "cancelled"
    db.commit()

    # Best-effort cancel of queued RQ jobs belonging to this run
    prefix = f"{run.id}__"
    for job_id in list(queue.job_ids):
        if str(job_id).startswith(prefix):
            try:
                Job.fetch(job_id, connection=queue.connection).cancel()
            except Exception:  # noqa: BLE001
                pass

    return _run_progress(db, run)
