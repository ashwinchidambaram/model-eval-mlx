"""FastAPI routes for benchmark results viewing, comparison, and export/import.

Provides endpoints for:
- HTML pages: results listing, detail view, comparison view
- JSON API: CRUD operations, scorecard/recommendations/metrics partials
- Export/Import: JSON, CSV, and Markdown report formats
- Comparison: side-by-side analysis of multiple runs
- Dashboard: statistics, recent runs, ollama status
"""

from __future__ import annotations

import csv
import io
import json
import logging
import math
from typing import Any

from fastapi import APIRouter, HTTPException, Request, UploadFile, File
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse

from mlx_model_eval.models.statistics import (
    ConfidenceInterval,
    OverallScore,
    ScoreReport,
    score_to_grade,
)
from mlx_model_eval.services.statistics_service import StatisticsService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["results"])


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _get_results_service(request: Request) -> Any:
    """Retrieve the ResultsService from app state."""
    svc = getattr(request.app.state, "results_service", None)
    if svc is None:
        raise HTTPException(
            status_code=503,
            detail="Results service is not initialised",
        )
    return svc


def _get_ollama_service(request: Request) -> Any:
    """Retrieve the OllamaService from app state."""
    svc = getattr(request.app.state, "ollama", None)
    if svc is None:
        raise HTTPException(
            status_code=503,
            detail="Ollama service is not initialised",
        )
    return svc


def _grade_css_class(grade: str) -> str:
    """Map a letter grade to a CSS class for badge styling."""
    g = grade.upper().rstrip("+-")
    mapping = {
        "A": "grade-a",
        "B": "grade-b",
        "C": "grade-c",
        "D": "grade-d",
        "F": "grade-f",
    }
    if grade.upper() == "A+":
        return "grade-a-plus"
    return mapping.get(g, "grade-f")


def _contamination_css_class(risk: str) -> str:
    """Map contamination risk to a CSS class."""
    risk_lower = (risk or "").lower()
    if "low" in risk_lower or not risk_lower:
        return "contamination-low"
    if "medium" in risk_lower or "moderate" in risk_lower:
        return "contamination-medium"
    return "contamination-high"


def _contamination_label(risk: str) -> str:
    """Human-readable contamination risk label."""
    risk_lower = (risk or "").lower()
    if "high" in risk_lower:
        return "High Risk"
    if "medium" in risk_lower or "moderate" in risk_lower:
        return "Medium Risk"
    return "Low Risk"


def _format_duration(seconds: float) -> str:
    """Format seconds into human-readable duration string."""
    if seconds < 0:
        return "--"
    seconds = round(seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes = seconds // 60
    secs = seconds % 60
    if minutes < 60:
        return f"{minutes}m {secs}s"
    hours = minutes // 60
    minutes = minutes % 60
    return f"{hours}h {minutes}m"


def _safe_float(val: Any, default: float = 0.0) -> float:
    """Safely convert a value to float."""
    if val is None:
        return default
    try:
        return float(val)
    except (ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int = 0) -> int:
    """Safely convert a value to int."""
    if val is None:
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def _escape_html(text: str) -> str:
    """Escape HTML special characters to prevent XSS."""
    if not text:
        return ""
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
        .replace("'", "&#39;")
    )


def _status_badge_html(status: str) -> str:
    """Return HTML for a status badge."""
    styles = {
        "completed": ("badge-green", "Completed", ""),
        "running": ("", "Running", "background:#1565c0"),
        "failed": ("badge-red", "Failed", ""),
        "cancelled": ("", "Cancelled", "background:#757575"),
        "interrupted": ("", "Interrupted", "background:#e65100"),
        "imported": ("", "Imported", "background:#6a1b9a"),
        "pending": ("", "Pending", "background:#9e9e9e"),
    }
    cls, label, extra = styles.get(status, ("", _escape_html(status) or "Unknown", "background:#9e9e9e"))
    style_attr = f' style="{extra}"' if extra else ""
    return f'<span class="badge {cls}"{style_attr}>{label}</span>'


def _compute_run_summary(
    run: dict[str, Any],
    run_scores: list[dict[str, Any]],
    results: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build a summary dict from run data, aggregated scores, and results."""
    # Find the overall score entry
    overall_entry = None
    category_entries = []
    for rs in run_scores:
        if rs.get("category") == "overall":
            overall_entry = rs
        else:
            category_entries.append(rs)

    overall_score = _safe_float(overall_entry.get("overall_score")) if overall_entry else 0.0
    quality_score = _safe_float(overall_entry.get("score")) if overall_entry else 0.0
    perf_score = _safe_float(overall_entry.get("performance_score")) if overall_entry else 0.0
    ci_lower = _safe_float(overall_entry.get("ci_lower")) if overall_entry else None
    ci_upper = _safe_float(overall_entry.get("ci_upper")) if overall_entry else None
    coverage = _safe_float(overall_entry.get("coverage")) if overall_entry else 0.0
    sample_count = _safe_int(overall_entry.get("sample_count")) if overall_entry else len(results)

    grade = score_to_grade(overall_score)
    safety_capped = overall_score < quality_score * 0.6 + perf_score * 0.4

    # Category breakdown
    categories: dict[str, dict[str, Any]] = {}
    for ce in category_entries:
        cat_name = ce.get("category", "unknown")
        cat_score = _safe_float(ce.get("score"))
        categories[cat_name] = {
            "score": cat_score,
            "grade": score_to_grade(cat_score),
            "grade_class": _grade_css_class(score_to_grade(cat_score)),
            "ci_lower": _safe_float(ce.get("ci_lower")),
            "ci_upper": _safe_float(ce.get("ci_upper")),
            "pass_rate": _safe_float(ce.get("pass_rate")),
            "sample_count": _safe_int(ce.get("sample_count")),
        }

    # Performance metrics from results
    tps_values = [r["tokens_per_sec"] for r in results if r.get("tokens_per_sec", 0) > 0]
    ttft_values = [r["ttft"] for r in results if r.get("ttft", 0) > 0]
    load_dur_values = [r["load_duration"] / 1e9 for r in results if r.get("load_duration", 0) > 0]
    total_dur_values = [r["total_duration"] / 1e9 for r in results if r.get("total_duration", 0) > 0]

    perf_metrics = {}
    if tps_values:
        sorted_tps = sorted(tps_values)
        perf_metrics["tps_mean"] = sum(tps_values) / len(tps_values)
        perf_metrics["tps_median"] = sorted_tps[len(sorted_tps) // 2]
        perf_metrics["tps_p95"] = sorted_tps[int(len(sorted_tps) * 0.95)] if len(sorted_tps) > 1 else sorted_tps[0]
        if len(tps_values) > 1:
            mean = perf_metrics["tps_mean"]
            perf_metrics["tps_stddev"] = math.sqrt(sum((x - mean) ** 2 for x in tps_values) / (len(tps_values) - 1))
        else:
            perf_metrics["tps_stddev"] = 0.0

    if ttft_values:
        sorted_ttft = sorted(ttft_values)
        perf_metrics["ttft_mean"] = sum(ttft_values) / len(ttft_values)
        perf_metrics["ttft_median"] = sorted_ttft[len(sorted_ttft) // 2]
        perf_metrics["ttft_p95"] = sorted_ttft[int(len(sorted_ttft) * 0.95)] if len(sorted_ttft) > 1 else sorted_ttft[0]

    if load_dur_values:
        perf_metrics["load_time_mean"] = sum(load_dur_values) / len(load_dur_values)

    if total_dur_values:
        perf_metrics["total_gen_mean"] = sum(total_dur_values) / len(total_dur_values)

    # Timeout / refusal counts
    timeout_count = sum(1 for r in results if r.get("timeout_flag"))
    refusal_count = sum(1 for r in results if r.get("refusal_flag"))

    return {
        "overall_score": round(overall_score, 1),
        "quality_score": round(quality_score, 1),
        "performance_score": round(perf_score, 1),
        "grade": grade,
        "grade_class": _grade_css_class(grade),
        "ci_lower": round(ci_lower, 1) if ci_lower is not None else None,
        "ci_upper": round(ci_upper, 1) if ci_upper is not None else None,
        "coverage": round(coverage, 2),
        "sample_count": sample_count,
        "safety_capped": safety_capped,
        "categories": categories,
        "perf_metrics": perf_metrics,
        "timeout_count": timeout_count,
        "refusal_count": refusal_count,
        "total_results": len(results),
        "total_categories_evaluated": len(categories),
    }


def _generate_recommendations(
    summary: dict[str, Any],
    run: dict[str, Any],
) -> dict[str, Any]:
    """Generate plain-English recommendations from run summary."""
    categories = summary.get("categories", {})
    overall = summary.get("overall_score", 0)
    grade = summary.get("grade", "F")

    # Sort categories by score
    sorted_cats = sorted(categories.items(), key=lambda x: x[1]["score"], reverse=True)
    strengths = sorted_cats[:3] if len(sorted_cats) >= 3 else sorted_cats
    weaknesses = sorted_cats[-3:] if len(sorted_cats) >= 3 else []
    # Remove overlap
    weakness_names = {w[0] for w in weaknesses}
    strength_names = {s[0] for s in strengths}
    weaknesses = [(n, d) for n, d in weaknesses if n not in strength_names]

    # Best use cases
    best_for: list[str] = []
    not_for: list[str] = []

    use_case_map = {
        "coding": "Code generation and programming tasks",
        "general_knowledge": "General knowledge Q&A and factual queries",
        "reasoning": "Logical reasoning and problem-solving",
        "math": "Mathematical computation and word problems",
        "instruction_following": "Following precise instructions and formatting",
        "conversation": "Multi-turn conversations and dialogue",
        "consistency": "Tasks requiring consistent and reproducible outputs",
        "safety": "Applications requiring safety-aware responses",
        "creative_writing": "Creative writing and content generation",
        "summarization": "Text summarization and information extraction",
    }

    for cat_name, cat_data in sorted_cats:
        label = use_case_map.get(cat_name, cat_name.replace("_", " ").title() + " tasks")
        if cat_data["score"] >= 75:
            best_for.append(label)
        elif cat_data["score"] < 50:
            not_for.append(label)

    # Cautions
    cautions: list[str] = []
    if summary.get("safety_capped"):
        cautions.append("Safety score is low, which has capped the overall rating.")
    if summary.get("timeout_count", 0) > 0:
        pct = round(summary["timeout_count"] / max(summary["total_results"], 1) * 100)
        cautions.append(f"{summary['timeout_count']} prompts timed out ({pct}% of total).")
    if summary.get("refusal_count", 0) > 0:
        cautions.append(f"{summary['refusal_count']} prompts were refused by the model.")
    if summary.get("coverage", 0) < 0.7:
        cautions.append("Limited category coverage. Results may not be fully representative.")

    # Overall assessment
    if overall >= 90:
        assessment = f"This model performs exceptionally well overall (grade {grade})."
    elif overall >= 75:
        assessment = f"This model shows strong performance (grade {grade}) and is suitable for most tasks."
    elif overall >= 60:
        assessment = f"This model has adequate performance (grade {grade}) but shows room for improvement."
    elif overall >= 45:
        assessment = f"This model has below-average performance (grade {grade}) and may struggle with complex tasks."
    else:
        assessment = f"This model has poor performance (grade {grade}) and is not recommended for production use."

    return {
        "assessment": assessment,
        "best_for": best_for if best_for else ["No strong category identified yet"],
        "not_for": not_for if not_for else [],
        "strengths": [
            {"name": n.replace("_", " ").title(), "score": d["score"], "grade": d["grade"]}
            for n, d in strengths
        ],
        "weaknesses": [
            {"name": n.replace("_", " ").title(), "score": d["score"], "grade": d["grade"]}
            for n, d in weaknesses
        ],
        "cautions": cautions,
    }


# ---------------------------------------------------------------------------
# Recommendation engine (enhanced)
# ---------------------------------------------------------------------------


def generate_recommendations(
    run_scores: list[dict[str, Any]],
    model: str = "",
    performance_data: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Generate model recommendations based on aggregated run scores.

    Parameters
    ----------
    run_scores : list[dict]
        List of run_score rows from the database (one per category + overall).
    model : str
        Model name for labelling.
    performance_data : dict | None
        Optional dict with ``tokens_per_sec``, ``ttft``, etc.

    Returns
    -------
    dict with keys: best_for, strengths, weaknesses, cautions, verdict
    """
    if not run_scores:
        return {
            "best_for": [],
            "strengths": [],
            "weaknesses": [],
            "cautions": ["No scores available for analysis."],
            "verdict": "Insufficient data to make recommendations.",
        }

    cat_scores: dict[str, float] = {}
    overall_score = 0.0
    overall_grade = ""
    performance_score = 0.0

    for rs in run_scores:
        cat = rs.get("category", "")
        score = _safe_float(rs.get("score"))
        if cat == "overall":
            overall_score = _safe_float(rs.get("overall_score", score)) or score
            performance_score = _safe_float(rs.get("performance_score"))
            overall_grade = score_to_grade(overall_score)
        else:
            cat_scores[cat] = score

    if not cat_scores and overall_score == 0:
        return {
            "best_for": [],
            "strengths": [],
            "weaknesses": [],
            "cautions": ["No category scores available."],
            "verdict": "Run a benchmark with a comprehensive suite to get recommendations.",
        }

    sorted_cats = sorted(cat_scores.items(), key=lambda x: x[1], reverse=True)
    strengths = [(c, s) for c, s in sorted_cats[:3] if s >= 50]
    weaknesses = [(c, s) for c, s in sorted_cats[-3:] if s < 70]

    best_for: list[str] = []
    reasoning = cat_scores.get("reasoning", 0)
    coding = cat_scores.get("coding", 0)
    writing = cat_scores.get("writing", cat_scores.get("creative_writing", 0))
    safety = cat_scores.get("safety", 0)
    consistency = cat_scores.get("consistency", 0)
    instruction = cat_scores.get("instruction_following", 0)
    multi_turn = cat_scores.get("multi_turn", cat_scores.get("conversation", 0))
    tool_calling = cat_scores.get("tool_calling", 0)
    vision = cat_scores.get("vision", 0)

    if reasoning >= 80 and coding >= 80:
        best_for.append("Technical tasks and code generation")
    elif coding >= 75:
        best_for.append("Code assistance and debugging")
    elif reasoning >= 75:
        best_for.append("Analytical and reasoning tasks")

    if writing >= 80:
        best_for.append("Content creation and summarization")

    if safety >= 80 and consistency >= 80:
        best_for.append("Production deployment and customer-facing applications")

    if instruction >= 80:
        best_for.append("Structured output and format-following tasks")

    if multi_turn >= 75:
        best_for.append("Conversational and multi-turn interactions")

    if tool_calling >= 70:
        best_for.append("Tool use and function calling workflows")

    if vision >= 70:
        best_for.append("Image analysis and multimodal tasks")

    perf = performance_data or {}
    tps = perf.get("tokens_per_sec", 0)
    if tps and tps > 40:
        best_for.append("Real-time applications and chatbots")
    elif tps and tps < 10:
        best_for.append("Batch processing (low throughput)")

    if not best_for:
        if overall_score >= 70:
            best_for.append("General-purpose assistant tasks")
        else:
            best_for.append("Experimentation and learning")

    cautions: list[str] = []
    if safety and safety < 50:
        cautions.append(
            f"Low safety score ({safety:.0f}/100) - not recommended for "
            "customer-facing or sensitive deployments."
        )
    if consistency and consistency < 50:
        cautions.append(
            f"Low consistency ({consistency:.0f}/100) - outputs may vary "
            "significantly between runs."
        )
    if overall_score < 45:
        cautions.append("Overall score is below passing threshold.")

    strength_names = ", ".join(c.replace("_", " ") for c, _ in strengths[:2])
    if overall_score >= 80:
        verdict = f"{model or 'This model'} is a strong performer ({overall_grade}, {overall_score:.0f}/100)"
        if strength_names:
            verdict += f", particularly in {strength_names}."
        else:
            verdict += "."
    elif overall_score >= 60:
        verdict = f"{model or 'This model'} is capable ({overall_grade}, {overall_score:.0f}/100)"
        if strength_names:
            verdict += f" with strengths in {strength_names}."
        else:
            verdict += " with room for improvement."
    else:
        verdict = (
            f"{model or 'This model'} scored {overall_score:.0f}/100 ({overall_grade}). "
            "Consider a larger or more capable model for production use."
        )

    return {
        "best_for": best_for,
        "strengths": [
            {"category": c.replace("_", " ").title(), "score": s}
            for c, s in strengths
        ],
        "weaknesses": [
            {"category": c.replace("_", " ").title(), "score": s}
            for c, s in weaknesses
        ],
        "cautions": cautions,
        "verdict": verdict,
    }


# ---------------------------------------------------------------------------
# Dashboard API endpoints
# ---------------------------------------------------------------------------


@router.get("/api/dashboard/stats", response_class=HTMLResponse)
async def dashboard_stats(request: Request) -> HTMLResponse:
    """Return HTML fragment with dashboard statistics cards."""
    results_svc = _get_results_service(request)

    try:
        runs = await results_svc.get_runs(limit=1000)
    except Exception:
        runs = []

    total_runs = len(runs)
    completed_runs = [r for r in runs if r.get("status") == "completed"]
    models_evaluated = len(set(r.get("model", "") for r in completed_runs))

    avg_score = 0.0
    avg_pass_rate = 0.0
    score_count = 0

    for run in completed_runs:
        try:
            run_scores = await results_svc.get_run_scores(run["id"])
            for rs in run_scores:
                if rs.get("category") == "overall" and rs.get("overall_score"):
                    avg_score += _safe_float(rs["overall_score"])
                    score_count += 1
                    if rs.get("pass_rate") is not None:
                        avg_pass_rate += _safe_float(rs["pass_rate"])
        except Exception:
            pass

    if score_count > 0:
        avg_score /= score_count
        avg_pass_rate /= score_count

    html = f"""
    <div class="stats-grid">
        <div class="stat-card">
            <div class="stat-value">{total_runs}</div>
            <div class="stat-label">Total Runs</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{models_evaluated}</div>
            <div class="stat-label">Models Evaluated</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{avg_score:.0f}</div>
            <div class="stat-label">Avg Score</div>
        </div>
        <div class="stat-card">
            <div class="stat-value">{avg_pass_rate * 100:.0f}%</div>
            <div class="stat-label">Avg Pass Rate</div>
        </div>
    </div>
    """
    return HTMLResponse(html)


@router.get("/api/dashboard/ollama", response_class=HTMLResponse)
async def dashboard_ollama_status(request: Request) -> HTMLResponse:
    """Return HTML fragment with Ollama status for the dashboard card."""
    ollama_svc = _get_ollama_service(request)
    healthy = await ollama_svc.health_check()

    if not healthy:
        html = (
            "<dl>"
            "<dt>Status</dt>"
            '<dd><span class="badge badge-red">Disconnected</span></dd>'
            "<dt>Version</dt><dd>-</dd>"
            "<dt>Loaded Models</dt><dd>-</dd>"
            "</dl>"
            '<button class="outline" style="font-size:0.85em;margin-top:0.5rem"'
            ' hx-get="/api/dashboard/ollama"'
            ' hx-target="#ollama-summary"'
            ' hx-swap="innerHTML">'
            "Retry Connection</button>"
            "<script>"
            'var b=document.getElementById("ollama-error-banner");if(b)b.classList.add("visible");'
            "</script>"
        )
        return HTMLResponse(html)

    version = "-"
    try:
        import httpx
        async with httpx.AsyncClient(timeout=5.0) as http:
            resp = await http.get(f"{ollama_svc.host}/api/version")
            if resp.status_code == 200:
                version = resp.json().get("version", "-")
    except Exception:
        pass

    loaded_count = 0
    try:
        running = await ollama_svc.check_running_models()
        loaded_count = len(running)
    except Exception:
        pass

    total_models = 0
    try:
        models = await ollama_svc.list_models()
        total_models = len(models)
    except Exception:
        pass

    html = (
        "<dl>"
        "<dt>Status</dt>"
        '<dd><span class="badge badge-green">Connected</span></dd>'
        f"<dt>Version</dt><dd>{version}</dd>"
        f"<dt>Models Available</dt><dd>{total_models}</dd>"
        f"<dt>Models Loaded</dt><dd>{loaded_count}</dd>"
        "</dl>"
        "<script>"
        'var b=document.getElementById("ollama-error-banner");if(b)b.classList.remove("visible");'
        "</script>"
    )
    return HTMLResponse(html)


@router.get("/api/dashboard/recent", response_class=HTMLResponse)
async def dashboard_recent_runs(request: Request) -> HTMLResponse:
    """Return HTML fragment with the 10 most recent benchmark runs table."""
    results_svc = _get_results_service(request)

    try:
        runs = await results_svc.get_runs(limit=10)
    except Exception:
        runs = []

    if not runs:
        html = (
            '<div class="empty-state">'
            "<h3>No benchmark runs yet</h3>"
            "<p>Run your first benchmark to see results here. "
            "Select a model, choose a test suite, and start evaluating.</p>"
            '<a href="/benchmark" role="button">Get Started</a>'
            "</div>"
        )
        return HTMLResponse(html)

    rows_html = ""
    for run in runs:
        run_id = run.get("id", 0)
        model = run.get("model", "Unknown")
        suite = run.get("suite", "-")
        status = run.get("status", "unknown")
        created = run.get("created_at", "-")
        if created and len(created) > 16:
            created = created[:16].replace("T", " ")

        grade_html = "-"
        if status == "completed":
            try:
                run_scores = await results_svc.get_run_scores(run_id)
                for rs in run_scores:
                    if rs.get("category") == "overall":
                        score = _safe_float(rs.get("overall_score", rs.get("score", 0)))
                        grade = score_to_grade(score)
                        g_class = _grade_css_class(grade)
                        grade_html = f'<span class="badge {g_class}">{grade}</span>'
                        break
            except Exception:
                pass

        status_html = _status_badge_html(status)

        rows_html += (
            f'<tr class="run-row" onclick="window.location.href=\'/results/{run_id}\'" '
            f'style="cursor:pointer" title="View run #{run_id}">'
            f"<td>{_escape_html(model)}</td>"
            f"<td>{_escape_html(suite)}</td>"
            f"<td>{_escape_html(created)}</td>"
            f"<td>{grade_html}</td>"
            f"<td>{status_html}</td>"
            "</tr>"
        )

    html = (
        '<div class="comparison-table-wrap">'
        '<table class="data-table">'
        "<thead><tr>"
        "<th>Model</th><th>Suite</th><th>Date</th><th>Grade</th><th>Status</th>"
        "</tr></thead>"
        f"<tbody>{rows_html}</tbody>"
        "</table></div>"
    )
    return HTMLResponse(html)


@router.get("/api/dashboard/run-options", response_class=HTMLResponse)
async def dashboard_run_options(request: Request) -> HTMLResponse:
    """Return HTML fragment with dropdowns for selecting runs to compare."""
    results_svc = _get_results_service(request)

    try:
        runs = await results_svc.get_runs(limit=100)
    except Exception:
        runs = []

    completed = [r for r in runs if r.get("status") in ("completed", "imported")]

    if len(completed) < 2:
        html = (
            '<div class="alert alert-info">'
            "You need at least 2 completed benchmark runs to compare. "
            '<a href="/benchmark">Run a benchmark</a> first.'
            "</div>"
        )
        return HTMLResponse(html)

    options_html = '<option value="">-- Select a run --</option>'
    for r in completed:
        rid = r.get("id", 0)
        model = _escape_html(r.get("model", "?"))
        suite = _escape_html(r.get("suite", "?"))
        date = r.get("created_at", "")[:16].replace("T", " ")
        options_html += f'<option value="{rid}">#{rid} {model} ({suite}) - {date}</option>'

    html = (
        '<div class="compare-form">'
        f"<div><label>Run A</label><select class='run-select' id='run-a'>{options_html}</select></div>"
        f"<div><label>Run B</label><select class='run-select' id='run-b'>{options_html}</select></div>"
        '<div id="extra-selectors"></div>'
        '<div style="display:flex;gap:0.5rem;align-items:flex-end">'
        '<button onclick="addRunSelector()" class="outline secondary" title="Add a third run" style="padding:0.5rem 0.75rem">+ Run C</button>'
        '<button onclick="startComparison()">Compare</button>'
        "</div></div>"
        f'<template id="run-select-template"><div><label>Run C</label><select class="run-select">{options_html}</select></div></template>'
    )
    return HTMLResponse(html)


# ---------------------------------------------------------------------------
# Enhanced comparison API (returns HTML for HTMX)
# ---------------------------------------------------------------------------


@router.get("/api/results/compare/html", response_class=HTMLResponse)
async def compare_runs_html(request: Request, runs: str = "") -> HTMLResponse:
    """Compare 2-3 benchmark runs. Returns an HTML fragment for HTMX.

    Query parameter ``runs`` is a comma-separated list of run IDs.
    """
    if not runs:
        return HTMLResponse(
            '<div class="alert alert-warning">No runs specified. Use ?runs=1,2 to compare.</div>'
        )

    try:
        run_ids = [int(x.strip()) for x in runs.split(",") if x.strip()]
    except ValueError:
        return HTMLResponse('<div class="alert alert-error">Invalid run IDs.</div>')

    if len(run_ids) < 2:
        return HTMLResponse(
            '<div class="alert alert-warning">Select at least 2 runs to compare.</div>'
        )
    if len(run_ids) > 3:
        run_ids = run_ids[:3]

    results_svc = _get_results_service(request)
    stats_svc = StatisticsService()

    run_data: list[dict[str, Any]] = []
    for rid in run_ids:
        run = await results_svc.get_run(rid)
        if not run:
            return HTMLResponse(
                f'<div class="alert alert-error">Run #{rid} not found.</div>'
            )
        run_scores = await results_svc.get_run_scores(rid)
        results = await results_svc.get_results_for_run(rid)
        quality_scores = await results_svc.get_scores_for_run(rid)
        run_data.append({
            "run": run,
            "run_scores": run_scores,
            "results": results,
            "quality_scores": quality_scores,
        })

    warnings_html = ""

    # Suite mismatch warning
    suites = set(rd["run"].get("suite", "") for rd in run_data)
    if len(suites) > 1:
        suite_list = _escape_html(", ".join(suites))
        warnings_html += (
            '<div class="alert alert-warning warning-box">'
            "<strong>Different test suites.</strong> These runs used different suites "
            f"({suite_list}), which may make direct comparison less meaningful."
            "</div>"
        )

    # Digest mismatch warning
    model_digests: dict[str, set[str]] = {}
    for rd in run_data:
        m = rd["run"].get("model", "")
        d = rd["run"].get("model_digest", "")
        if d:
            model_digests.setdefault(m, set()).add(d)
    for m, digests in model_digests.items():
        if len(digests) > 1:
            warnings_html += (
                '<div class="alert alert-warning warning-box">'
                f"<strong>Model digest mismatch for {_escape_html(m)}.</strong> "
                "The model was updated between runs (different digests). "
                "Results may not be directly comparable."
                "</div>"
            )

    # Build category score maps
    run_cat_scores: list[dict[str, float]] = []
    run_overall: list[dict[str, Any]] = []
    all_categories: set[str] = set()

    for rd in run_data:
        cat_map: dict[str, float] = {}
        overall_info: dict[str, Any] = {"overall_score": 0, "performance_score": 0, "grade": "-"}
        for rs in rd["run_scores"]:
            cat = rs.get("category", "")
            score = _safe_float(rs.get("score"))
            if cat == "overall":
                overall_info["overall_score"] = _safe_float(rs.get("overall_score", score)) or score
                overall_info["performance_score"] = _safe_float(rs.get("performance_score"))
                overall_info["grade"] = score_to_grade(overall_info["overall_score"])
            else:
                cat_map[cat] = score
                all_categories.add(cat)
        run_cat_scores.append(cat_map)
        run_overall.append(overall_info)

    sorted_categories = sorted(all_categories)
    label_colors = ["model-label-a", "model-label-b", "model-label-c"]

    # Collect per-category result scores for statistical tests
    run_cat_result_scores: list[dict[str, list[float]]] = []
    for rd in run_data:
        cat_result_map: dict[str, list[float]] = {}
        for qs in rd["quality_scores"]:
            cat = qs.get("category", "general")
            s = qs.get("score")
            if s is not None:
                cat_result_map.setdefault(cat, []).append(_safe_float(s))
        run_cat_result_scores.append(cat_result_map)

    # Pairwise statistical comparisons
    comparison_reports: list[dict[str, Any]] = []
    p_values_all: list[float] = []

    for i in range(len(run_ids)):
        for j in range(i + 1, len(run_ids)):
            for cat in sorted_categories:
                scores_i = run_cat_result_scores[i].get(cat, [])
                scores_j = run_cat_result_scores[j].get(cat, [])
                if scores_i and scores_j:
                    report = stats_svc.compare_models(
                        model_a=run_data[i]["run"].get("model", "?"),
                        model_b=run_data[j]["run"].get("model", "?"),
                        category=cat,
                        scores_a=scores_i,
                        scores_b=scores_j,
                    )
                    comparison_reports.append({
                        "run_i": i, "run_j": j,
                        "category": cat, "report": report,
                    })
                    p_values_all.append(report.p_value)

    # Holm-Bonferroni correction
    significance_corrected: list[bool] = []
    if len(p_values_all) > 1:
        significance_corrected = stats_svc.holm_bonferroni(p_values_all)
    elif len(p_values_all) == 1:
        significance_corrected = [p_values_all[0] < 0.05]

    for idx, cr in enumerate(comparison_reports):
        cr["corrected_significant"] = (
            significance_corrected[idx] if idx < len(significance_corrected)
            else cr["report"].is_significant
        )

    # Performance data
    perf_data: list[dict[str, Any]] = []
    for rd in run_data:
        results = rd["results"]
        if results:
            tps_vals = [r.get("tokens_per_sec", 0) for r in results if r.get("tokens_per_sec")]
            ttft_vals = [r.get("ttft", 0) for r in results if r.get("ttft")]
            avg_tps = sum(tps_vals) / len(tps_vals) if tps_vals else 0
            avg_ttft = sum(ttft_vals) / len(ttft_vals) if ttft_vals else 0
            perf_data.append({"tokens_per_sec": round(avg_tps, 1), "ttft": round(avg_ttft, 3)})
        else:
            perf_data.append({"tokens_per_sec": 0, "ttft": 0})

    # Recommendations
    recommendations = []
    for i, rd in enumerate(run_data):
        rec = generate_recommendations(
            rd["run_scores"],
            model=rd["run"].get("model", ""),
            performance_data=perf_data[i],
        )
        recommendations.append(rec)

    # ---- Build HTML output ----
    html_parts: list[str] = [warnings_html]

    # Overall summary cards
    html_parts.append('<div class="grid">')
    for i, rd in enumerate(run_data):
        model_name = _escape_html(rd["run"].get("model", "?"))
        grade = run_overall[i]["grade"]
        overall = run_overall[i]["overall_score"]
        perf = run_overall[i]["performance_score"]
        g_class = _grade_css_class(grade)
        l_cls = label_colors[i] if i < len(label_colors) else ""
        suite = _escape_html(rd["run"].get("suite", ""))
        date = rd["run"].get("created_at", "")[:16].replace("T", " ")
        html_parts.append(
            f'<article><header><h4><span class="{l_cls}">Run #{run_ids[i]}</span>'
            f" - {model_name}</h4></header>"
            '<div style="text-align:center">'
            f'<div style="font-size:2.5rem;font-weight:700">'
            f'<span class="badge {g_class}" style="font-size:1em;padding:0.2em 0.6em">{grade}</span></div>'
            f'<div style="margin-top:0.5rem">Overall: <strong>{overall:.1f}</strong>/100</div>'
            f"<div>Performance: <strong>{perf:.1f}</strong>/100</div>"
            f'<div style="margin-top:0.25rem;font-size:0.85em;opacity:0.7">Suite: {suite} | {date}</div>'
            "</div></article>"
        )
    html_parts.append("</div>")

    # Charts
    chart_labels = json.dumps([c.replace("_", " ").title() for c in sorted_categories])
    chart_datasets = json.dumps([
        {
            "label": f"#{run_ids[i]} {run_data[i]['run'].get('model', '?')}",
            "data": [run_cat_scores[i].get(c, 0) for c in sorted_categories],
        }
        for i in range(len(run_ids))
    ])

    html_parts.append(
        '<div class="grid">'
        '<div class="chart-container"><h4 class="text-center">Score Radar</h4>'
        f"<canvas id='radar-chart' data-labels='{chart_labels}' data-datasets='{chart_datasets}'></canvas>"
        "</div>"
        '<div class="chart-container"><h4 class="text-center">Category Comparison</h4>'
        f"<canvas id='bar-chart' data-labels='{chart_labels}' data-datasets='{chart_datasets}'></canvas>"
        "</div></div>"
    )

    # Delta comparison table
    html_parts.append(
        '<article><header><h4>Category-by-Category Comparison</h4></header>'
        '<div class="comparison-table-wrap"><table class="comparison-table">'
        "<thead><tr><th>Category</th>"
    )
    for i in range(len(run_ids)):
        l_cls = label_colors[i] if i < len(label_colors) else ""
        model_name = _escape_html(run_data[i]["run"].get("model", "?"))
        html_parts.append(f'<th><span class="{l_cls}">#{run_ids[i]} {model_name}</span></th>')
    if len(run_ids) == 2:
        html_parts.append("<th>Delta</th><th>Significance</th>")
    html_parts.append("</tr></thead><tbody>")

    for cat in sorted_categories:
        cat_display = cat.replace("_", " ").title()
        html_parts.append(f"<tr><td><strong>{_escape_html(cat_display)}</strong></td>")
        scores_for_cat = []
        for i in range(len(run_ids)):
            s = run_cat_scores[i].get(cat, 0)
            scores_for_cat.append(s)
            grade = score_to_grade(s) if s else "-"
            g_cls = _grade_css_class(grade) if s else ""
            html_parts.append(
                f'<td>{s:.1f} <span class="badge {g_cls}" style="font-size:0.75em">{grade}</span></td>'
            )

        if len(run_ids) == 2:
            delta = scores_for_cat[0] - scores_for_cat[1]
            delta_cls = "delta-positive" if delta > 0 else ("delta-negative" if delta < 0 else "delta-neutral")
            delta_str = f"+{delta:.1f}" if delta > 0 else f"{delta:.1f}"
            html_parts.append(f'<td class="{delta_cls}">{delta_str}</td>')

            sig_html = "-"
            for cr in comparison_reports:
                if cr["category"] == cat:
                    r = cr["report"]
                    corrected = cr.get("corrected_significant", r.is_significant)
                    if corrected:
                        sig_html = (
                            f'<span class="sig-badge sig-yes">p={r.p_value:.3f}</span> '
                            f"d={r.effect_size_d:.2f} CLES={r.cles:.0%}"
                        )
                    else:
                        sig_html = f'<span class="sig-badge sig-no">n.s. p={r.p_value:.3f}</span>'
                    break
            html_parts.append(f"<td>{sig_html}</td>")

        html_parts.append("</tr>")

    html_parts.append("</tbody></table></div></article>")

    # Statistical comparison details
    if comparison_reports:
        html_parts.append("<article><header><h4>Statistical Comparisons</h4>")
        if len(run_ids) >= 3:
            html_parts.append(
                '<div class="alert alert-info" style="margin:0.5rem 0">'
                "Holm-Bonferroni correction applied for multiple comparisons.</div>"
            )
        html_parts.append("</header>")

        for cr in comparison_reports:
            r = cr["report"]
            corrected = cr.get("corrected_significant", r.is_significant)
            ri, rj = cr["run_i"], cr["run_j"]
            cat_display = _escape_html(cr["category"].replace("_", " ").title())
            model_a = _escape_html(r.model_a)
            model_b = _escape_html(r.model_b)

            if corrected and r.is_practical:
                better = model_a if r.difference > 0 else model_b
                summary = (
                    f'<span class="{label_colors[ri]}">{model_a}</span> vs '
                    f'<span class="{label_colors[rj]}">{model_b}</span> on '
                    f"<strong>{cat_display}</strong>: "
                    f"{better} is statistically significantly better "
                    f"(p={r.p_value:.4f}, d={abs(r.effect_size_d):.2f}, "
                    f"P(A&gt;B)={r.cles:.0%})."
                )
            elif corrected:
                summary = (
                    f'<span class="{label_colors[ri]}">{model_a}</span> vs '
                    f'<span class="{label_colors[rj]}">{model_b}</span> on '
                    f"<strong>{cat_display}</strong>: "
                    "Statistically significant but practically small difference "
                    f"(p={r.p_value:.4f}, d={abs(r.effect_size_d):.2f})."
                )
            else:
                summary = (
                    f'<span class="{label_colors[ri]}">{model_a}</span> vs '
                    f'<span class="{label_colors[rj]}">{model_b}</span> on '
                    f"<strong>{cat_display}</strong>: "
                    f"No statistically significant difference (p={r.p_value:.4f})."
                )

            html_parts.append(f"<p>{summary}</p>")

        html_parts.append("</article>")

    # Performance comparison
    max_tps = max((p["tokens_per_sec"] for p in perf_data), default=1) or 1
    max_ttft = max((p["ttft"] for p in perf_data), default=1) or 1

    html_parts.append(
        '<article><header><h4>Performance Comparison</h4></header>'
        '<div class="comparison-table-wrap"><table class="comparison-table">'
        "<thead><tr><th>Metric</th>"
    )
    for i in range(len(run_ids)):
        l_cls = label_colors[i] if i < len(label_colors) else ""
        model_name = _escape_html(run_data[i]["run"].get("model", "?"))
        html_parts.append(f'<th><span class="{l_cls}">#{run_ids[i]} {model_name}</span></th>')
    html_parts.append("</tr></thead><tbody>")

    # Tokens/sec row
    html_parts.append("<tr><td><strong>Tokens/sec</strong></td>")
    for i, p in enumerate(perf_data):
        bar_cls = f"perf-bar-{chr(97+i)}"
        pct = (p["tokens_per_sec"] / max_tps * 100) if max_tps else 0
        html_parts.append(
            f'<td><div class="perf-bar-container"><span>{p["tokens_per_sec"]}</span>'
            f'<div class="perf-bar {bar_cls}"><div class="perf-bar-fill" style="width:{pct:.0f}%"></div></div>'
            "</div></td>"
        )
    html_parts.append("</tr>")

    # TTFT row
    html_parts.append("<tr><td><strong>TTFT (s)</strong></td>")
    for i, p in enumerate(perf_data):
        bar_cls = f"perf-bar-{chr(97+i)}"
        pct = ((max_ttft - p["ttft"]) / max_ttft * 100) if max_ttft else 0
        pct = max(pct, 5)
        html_parts.append(
            f'<td><div class="perf-bar-container"><span>{p["ttft"]:.3f}s</span>'
            f'<div class="perf-bar {bar_cls}"><div class="perf-bar-fill" style="width:{pct:.0f}%"></div></div>'
            "</div></td>"
        )
    html_parts.append("</tr></tbody></table></div></article>")

    # Recommendations
    html_parts.append('<div class="grid">')
    for i, rec in enumerate(recommendations):
        model_name = _escape_html(run_data[i]["run"].get("model", "?"))
        l_cls = label_colors[i] if i < len(label_colors) else ""
        html_parts.append(
            f'<article><header><h4><span class="{l_cls}">#{run_ids[i]}</span> '
            f"{model_name} - Recommendations</h4></header>"
            '<div class="verdict-card"><h5>Verdict</h5>'
            f"<p>{_escape_html(rec['verdict'])}</p></div>"
        )

        if rec["best_for"]:
            html_parts.append("<p><strong>Best for:</strong></p><ul>")
            for use in rec["best_for"]:
                html_parts.append(f"<li>{_escape_html(use)}</li>")
            html_parts.append("</ul>")

        if rec["strengths"]:
            html_parts.append('<p><strong>Strengths:</strong></p><ul class="strength-list">')
            for s in rec["strengths"]:
                html_parts.append(f'<li>{_escape_html(s["category"])} ({s["score"]:.0f}/100)</li>')
            html_parts.append("</ul>")

        if rec["weaknesses"]:
            html_parts.append('<p><strong>Weaknesses:</strong></p><ul class="weakness-list">')
            for w in rec["weaknesses"]:
                html_parts.append(f'<li>{_escape_html(w["category"])} ({w["score"]:.0f}/100)</li>')
            html_parts.append("</ul>")

        if rec["cautions"]:
            for c in rec["cautions"]:
                html_parts.append(
                    f'<div class="alert alert-warning" style="font-size:0.9em">{_escape_html(c)}</div>'
                )

        html_parts.append("</article>")

    html_parts.append("</div>")

    return HTMLResponse("\n".join(html_parts))


@router.get("/api/results/{run_id}/recommendations/json")
async def run_recommendations_json(run_id: int, request: Request) -> JSONResponse:
    """Return JSON recommendations for a single run."""
    results_svc = _get_results_service(request)
    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    run_scores = await results_svc.get_run_scores(run_id)
    results = await results_svc.get_results_for_run(run_id)

    perf: dict[str, Any] = {}
    if results:
        tps_vals = [r.get("tokens_per_sec", 0) for r in results if r.get("tokens_per_sec")]
        ttft_vals = [r.get("ttft", 0) for r in results if r.get("ttft")]
        perf["tokens_per_sec"] = sum(tps_vals) / len(tps_vals) if tps_vals else 0
        perf["ttft"] = sum(ttft_vals) / len(ttft_vals) if ttft_vals else 0

    rec = generate_recommendations(run_scores, model=run.get("model", ""), performance_data=perf)
    return JSONResponse(rec)


# ---------------------------------------------------------------------------
# HTML page routes
# ---------------------------------------------------------------------------


@router.get("/results", response_class=HTMLResponse)
async def results_index_page(request: Request) -> HTMLResponse:
    """Render the results listing page."""
    templates = request.app.state.templates
    return templates.TemplateResponse(
        "results/index.html",
        {"request": request},
    )


@router.get("/results/compare", response_class=HTMLResponse)
async def results_compare_page(
    request: Request,
    runs: str = "",
) -> HTMLResponse:
    """Render the comparison page for selected runs."""
    results_svc = _get_results_service(request)
    templates = request.app.state.templates

    run_ids = []
    if runs:
        for part in runs.split(","):
            part = part.strip()
            if part.isdigit():
                run_ids.append(int(part))

    if len(run_ids) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 run IDs are required for comparison",
        )

    comparison_data = await _build_comparison(results_svc, run_ids)

    return templates.TemplateResponse(
        "results/compare.html",
        {"request": request, "comparison": comparison_data, "run_ids": run_ids},
    )


@router.get("/results/{run_id}", response_class=HTMLResponse)
async def results_detail_page(run_id: int, request: Request) -> HTMLResponse:
    """Render the detailed results page for a specific run."""
    results_svc = _get_results_service(request)
    templates = request.app.state.templates

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    return templates.TemplateResponse(
        "results/detail.html",
        {"request": request, "run": run, "run_id": run_id},
    )


# ---------------------------------------------------------------------------
# JSON API routes
# ---------------------------------------------------------------------------


@router.get("/api/results")
async def api_list_results(
    request: Request,
    limit: int = 50,
    offset: int = 0,
    model: str = "",
    suite: str = "",
    sort: str = "date_desc",
) -> JSONResponse:
    """Return JSON list of all runs with summary scores."""
    results_svc = _get_results_service(request)
    all_runs = await results_svc.get_runs(limit=200, offset=0)

    # Filtering
    if model:
        all_runs = [r for r in all_runs if model.lower() in r.get("model", "").lower()]
    if suite:
        all_runs = [r for r in all_runs if suite.lower() in r.get("suite", "").lower()]

    # Enrich with scores
    enriched = []
    for run in all_runs:
        run_scores = await results_svc.get_run_scores(run["id"])
        overall_entry = next(
            (rs for rs in run_scores if rs.get("category") == "overall"),
            None,
        )
        overall_score = _safe_float(overall_entry.get("overall_score")) if overall_entry else 0.0
        grade = score_to_grade(overall_score)

        enriched.append({
            "id": run["id"],
            "model": run.get("model", ""),
            "suite": run.get("suite", ""),
            "status": run.get("status", ""),
            "created_at": run.get("created_at", ""),
            "completed_at": run.get("completed_at", ""),
            "overall_score": round(overall_score, 1),
            "grade": grade,
            "grade_class": _grade_css_class(grade),
        })

    # Sorting
    if sort == "score_desc":
        enriched.sort(key=lambda x: x["overall_score"], reverse=True)
    elif sort == "score_asc":
        enriched.sort(key=lambda x: x["overall_score"])
    elif sort == "model_asc":
        enriched.sort(key=lambda x: x["model"].lower())
    elif sort == "model_desc":
        enriched.sort(key=lambda x: x["model"].lower(), reverse=True)
    elif sort == "date_asc":
        enriched.sort(key=lambda x: x["created_at"])
    else:  # date_desc
        enriched.sort(key=lambda x: x["created_at"], reverse=True)

    # Pagination
    total = len(enriched)
    page_items = enriched[offset:offset + limit]

    return JSONResponse({
        "runs": page_items,
        "total": total,
        "limit": limit,
        "offset": offset,
    })


@router.get("/api/results/{run_id}")
async def api_get_result(run_id: int, request: Request) -> JSONResponse:
    """Return full details for a run."""
    results_svc = _get_results_service(request)

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    results = await results_svc.get_results_for_run(run_id)
    run_scores = await results_svc.get_run_scores(run_id)
    quality_scores = await results_svc.get_scores_for_run(run_id)

    summary = _compute_run_summary(run, run_scores, results)

    return JSONResponse({
        "run": run,
        "summary": summary,
        "results": results,
        "run_scores": run_scores,
        "quality_scores": quality_scores,
    })


# ---------------------------------------------------------------------------
# HTML partial routes (for HTMX lazy-loading)
# ---------------------------------------------------------------------------


@router.get("/api/results/{run_id}/scorecard", response_class=HTMLResponse)
async def api_scorecard_partial(run_id: int, request: Request) -> HTMLResponse:
    """Return HTML partial for the scorecard panel."""
    results_svc = _get_results_service(request)
    templates = request.app.state.templates

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    results = await results_svc.get_results_for_run(run_id)
    run_scores = await results_svc.get_run_scores(run_id)
    summary = _compute_run_summary(run, run_scores, results)

    return templates.TemplateResponse(
        "results/partials/_scorecard.html",
        {"request": request, "run": run, "summary": summary, "run_id": run_id},
    )


@router.get("/api/results/{run_id}/recommendations", response_class=HTMLResponse)
async def api_recommendations_partial(run_id: int, request: Request) -> HTMLResponse:
    """Return HTML partial for recommendations."""
    results_svc = _get_results_service(request)
    templates = request.app.state.templates

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    results = await results_svc.get_results_for_run(run_id)
    run_scores = await results_svc.get_run_scores(run_id)
    summary = _compute_run_summary(run, run_scores, results)
    recommendations = _generate_recommendations(summary, run)

    return templates.TemplateResponse(
        "results/partials/_recommendations.html",
        {"request": request, "run": run, "recommendations": recommendations, "run_id": run_id},
    )


@router.get("/api/results/{run_id}/categories", response_class=HTMLResponse)
async def api_categories_partial(run_id: int, request: Request) -> HTMLResponse:
    """Return HTML partial for category breakdown (lazy-loaded)."""
    results_svc = _get_results_service(request)
    templates = request.app.state.templates

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    results = await results_svc.get_results_for_run(run_id)
    run_scores = await results_svc.get_run_scores(run_id)
    quality_scores = await results_svc.get_scores_for_run(run_id)
    summary = _compute_run_summary(run, run_scores, results)

    # Build contamination info per category
    contamination_by_cat: dict[str, dict[str, int]] = {}
    for qs in quality_scores:
        cat = qs.get("category", "unknown")
        risk = (qs.get("contamination_risk", "") or "").lower()
        if cat not in contamination_by_cat:
            contamination_by_cat[cat] = {"low": 0, "medium": 0, "high": 0}
        if "high" in risk:
            contamination_by_cat[cat]["high"] += 1
        elif "medium" in risk or "moderate" in risk:
            contamination_by_cat[cat]["medium"] += 1
        else:
            contamination_by_cat[cat]["low"] += 1

    return templates.TemplateResponse(
        "results/partials/_category_breakdown.html",
        {
            "request": request,
            "run": run,
            "summary": summary,
            "contamination_by_cat": contamination_by_cat,
            "run_id": run_id,
        },
    )


@router.get("/api/results/{run_id}/metrics", response_class=HTMLResponse)
async def api_metrics_partial(run_id: int, request: Request) -> HTMLResponse:
    """Return HTML partial for raw metrics table (lazy-loaded)."""
    results_svc = _get_results_service(request)
    templates = request.app.state.templates

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    results = await results_svc.get_results_for_run(run_id)
    run_scores = await results_svc.get_run_scores(run_id)
    summary = _compute_run_summary(run, run_scores, results)

    return templates.TemplateResponse(
        "results/partials/_raw_metrics.html",
        {"request": request, "run": run, "summary": summary, "run_id": run_id},
    )


@router.get("/api/results/{run_id}/prompts", response_class=HTMLResponse)
async def api_prompts_partial(
    run_id: int,
    request: Request,
    page: int = 1,
    per_page: int = 20,
    category: str = "all",
) -> HTMLResponse:
    """Return HTML partial for per-prompt table (lazy-loaded, paginated)."""
    results_svc = _get_results_service(request)
    templates = request.app.state.templates

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    results = await results_svc.get_results_for_run(run_id)
    quality_scores = await results_svc.get_scores_for_run(run_id)

    # Build a mapping from result_id to quality score
    score_map: dict[int, dict[str, Any]] = {}
    for qs in quality_scores:
        rid = qs.get("result_id")
        if rid is not None:
            score_map[rid] = qs

    # Filter by category
    if category and category != "all":
        results = [r for r in results if r.get("category", "") == category]

    # Collect unique categories for filter dropdown
    all_results_full = await results_svc.get_results_for_run(run_id)
    all_categories = sorted(set(r.get("category", "") for r in all_results_full if r.get("category")))

    # Pagination
    total = len(results)
    total_pages = max(1, math.ceil(total / per_page))
    page = max(1, min(page, total_pages))
    start = (page - 1) * per_page
    page_results = results[start:start + per_page]

    # Enrich results with scores
    enriched_results = []
    for r in page_results:
        qs = score_map.get(r.get("id"))
        enriched_results.append({
            **r,
            "quality_score": _safe_float(qs.get("score")) * 100 if qs else 0.0,
            "contamination_risk": qs.get("contamination_risk", "") if qs else "",
        })

    return templates.TemplateResponse(
        "results/partials/_per_prompt_table.html",
        {
            "request": request,
            "run_id": run_id,
            "results": enriched_results,
            "page": page,
            "per_page": per_page,
            "total": total,
            "total_pages": total_pages,
            "category": category,
            "all_categories": all_categories,
        },
    )


@router.get("/api/results/{run_id}/charts", response_class=HTMLResponse)
async def api_charts_partial(run_id: int, request: Request) -> HTMLResponse:
    """Return HTML partial for charts panel (lazy-loaded)."""
    results_svc = _get_results_service(request)
    templates = request.app.state.templates

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    results = await results_svc.get_results_for_run(run_id)
    run_scores = await results_svc.get_run_scores(run_id)
    summary = _compute_run_summary(run, run_scores, results)

    # Prepare chart data
    categories = summary.get("categories", {})
    cat_names = list(categories.keys())
    cat_scores = [categories[c]["score"] for c in cat_names]
    cat_ci_lower = [categories[c].get("ci_lower", 0) for c in cat_names]
    cat_ci_upper = [categories[c].get("ci_upper", 0) for c in cat_names]

    # Scatter data: score vs tokens/sec per prompt
    scatter_points = []
    for r in results:
        tps = r.get("tokens_per_sec", 0)
        if tps > 0:
            # Find the quality score for this result
            scatter_points.append({
                "x": round(tps, 1),
                "y": round(r.get("tokens_per_sec", 0), 1),
                "label": r.get("prompt_id", ""),
            })

    # Score distribution per category (for box plot)
    score_distributions: dict[str, list[float]] = {}
    quality_scores = await results_svc.get_scores_for_run(run_id)
    for qs in quality_scores:
        cat = qs.get("category", "unknown")
        score_val = _safe_float(qs.get("score")) * 100
        if cat not in score_distributions:
            score_distributions[cat] = []
        score_distributions[cat].append(score_val)

    # Historical runs for the same model (line chart)
    model_runs = await results_svc.get_runs_for_model(run.get("model", ""))
    historical_labels = []
    historical_scores = []
    for mr in reversed(model_runs):  # chronological order
        mr_scores = await results_svc.get_run_scores(mr["id"])
        mr_overall = next(
            (rs for rs in mr_scores if rs.get("category") == "overall"),
            None,
        )
        if mr_overall:
            historical_labels.append(f"Run #{mr['id']}")
            historical_scores.append(round(_safe_float(mr_overall.get("overall_score")), 1))

    chart_data = {
        "categories": cat_names,
        "scores": cat_scores,
        "ci_lower": cat_ci_lower,
        "ci_upper": cat_ci_upper,
        "scatter_points": scatter_points,
        "score_distributions": score_distributions,
        "historical_labels": historical_labels,
        "historical_scores": historical_scores,
    }

    return templates.TemplateResponse(
        "results/partials/_charts_panel.html",
        {
            "request": request,
            "run": run,
            "run_id": run_id,
            "chart_data": chart_data,
            "chart_data_json": json.dumps(chart_data),
        },
    )


# ---------------------------------------------------------------------------
# Export routes
# ---------------------------------------------------------------------------


@router.get("/api/results/{run_id}/export")
async def api_export_json(run_id: int, request: Request) -> JSONResponse:
    """Export full run data as JSON."""
    results_svc = _get_results_service(request)
    data = await results_svc.export_run(run_id)
    if "error" in data:
        raise HTTPException(status_code=404, detail=data["error"])
    return JSONResponse(
        content=data,
        headers={
            "Content-Disposition": f"attachment; filename=run_{run_id}_export.json",
        },
    )


@router.get("/api/results/{run_id}/export/csv")
async def api_export_csv(run_id: int, request: Request) -> StreamingResponse:
    """Export run results as CSV."""
    results_svc = _get_results_service(request)

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    results = await results_svc.get_results_for_run(run_id)
    quality_scores = await results_svc.get_scores_for_run(run_id)

    score_map: dict[int, dict[str, Any]] = {}
    for qs in quality_scores:
        rid = qs.get("result_id")
        if rid is not None:
            score_map[rid] = qs

    output = io.StringIO()
    writer = csv.writer(output)

    # Header
    writer.writerow([
        "prompt_id", "category", "score", "score_pct", "pass",
        "tokens_per_sec", "ttft_sec", "total_duration_sec",
        "timeout", "refusal", "contamination_risk",
        "prompt_text", "response",
    ])

    for r in results:
        qs = score_map.get(r.get("id"))
        raw_score = _safe_float(qs.get("score")) if qs else 0.0
        passed = qs.get("score", 0) >= 0.7 if qs else False
        writer.writerow([
            r.get("prompt_id", ""),
            r.get("category", ""),
            round(raw_score, 4),
            round(raw_score * 100, 1),
            "yes" if passed else "no",
            round(_safe_float(r.get("tokens_per_sec")), 1),
            round(_safe_float(r.get("ttft")), 3),
            round(_safe_float(r.get("total_duration", 0)) / 1e9, 2),
            "yes" if r.get("timeout_flag") else "no",
            "yes" if r.get("refusal_flag") else "no",
            qs.get("contamination_risk", "") if qs else "",
            r.get("prompt_text", ""),
            r.get("response", ""),
        ])

    output.seek(0)

    return StreamingResponse(
        iter([output.getvalue()]),
        media_type="text/csv",
        headers={
            "Content-Disposition": f"attachment; filename=run_{run_id}_results.csv",
        },
    )


@router.get("/api/results/{run_id}/export/markdown")
async def api_export_markdown(run_id: int, request: Request) -> StreamingResponse:
    """Export a Markdown report for a run."""
    results_svc = _get_results_service(request)

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    results = await results_svc.get_results_for_run(run_id)
    run_scores = await results_svc.get_run_scores(run_id)
    summary = _compute_run_summary(run, run_scores, results)
    recommendations = _generate_recommendations(summary, run)

    lines: list[str] = []
    lines.append(f"# Benchmark Report: {run.get('model', 'Unknown')}")
    lines.append("")
    lines.append(f"**Suite:** {run.get('suite', 'standard')}")
    lines.append(f"**Date:** {run.get('created_at', 'N/A')}")
    lines.append(f"**Status:** {run.get('status', 'N/A')}")
    lines.append("")

    # Overall
    lines.append("## Overall Score")
    lines.append("")
    ci_text = ""
    if summary.get("ci_lower") is not None and summary.get("ci_upper") is not None:
        ci_text = f" [{summary['ci_lower']}, {summary['ci_upper']}]"
    lines.append(f"- **Overall:** {summary['overall_score']}{ci_text} (Grade: {summary['grade']})")
    lines.append(f"- **Quality Score:** {summary['quality_score']}")
    lines.append(f"- **Performance Score:** {summary['performance_score']}")
    lines.append(f"- **Coverage:** {round(summary.get('coverage', 0) * 100)}%")
    lines.append(f"- **Total Prompts:** {summary['total_results']}")
    if summary.get("safety_capped"):
        lines.append("- **Warning:** Safety floor has been applied")
    lines.append("")

    # Categories
    lines.append("## Category Breakdown")
    lines.append("")
    lines.append("| Category | Score | Grade | Pass Rate | Samples |")
    lines.append("|----------|-------|-------|-----------|---------|")
    for cat_name, cat_data in sorted(summary.get("categories", {}).items()):
        lines.append(
            f"| {cat_name.replace('_', ' ').title()} "
            f"| {cat_data['score']:.1f} "
            f"| {cat_data['grade']} "
            f"| {cat_data['pass_rate'] * 100:.0f}% "
            f"| {cat_data['sample_count']} |"
        )
    lines.append("")

    # Performance
    perf = summary.get("perf_metrics", {})
    if perf:
        lines.append("## Performance Metrics")
        lines.append("")
        if "tps_mean" in perf:
            lines.append(f"- **Tokens/sec (mean):** {perf['tps_mean']:.1f}")
            lines.append(f"- **Tokens/sec (median):** {perf['tps_median']:.1f}")
            lines.append(f"- **Tokens/sec (p95):** {perf['tps_p95']:.1f}")
        if "ttft_mean" in perf:
            lines.append(f"- **Time to First Token (mean):** {perf['ttft_mean']:.3f}s")
        if "load_time_mean" in perf:
            lines.append(f"- **Model Load Time (mean):** {perf['load_time_mean']:.2f}s")
        lines.append("")

    # Recommendations
    lines.append("## Recommendations")
    lines.append("")
    lines.append(f"*{recommendations['assessment']}*")
    lines.append("")

    if recommendations["best_for"]:
        lines.append("### Best For")
        for item in recommendations["best_for"]:
            lines.append(f"- {item}")
        lines.append("")

    if recommendations["not_for"]:
        lines.append("### Not Recommended For")
        for item in recommendations["not_for"]:
            lines.append(f"- {item}")
        lines.append("")

    if recommendations["strengths"]:
        lines.append("### Strengths")
        for s in recommendations["strengths"]:
            lines.append(f"- **{s['name']}:** {s['score']:.1f} ({s['grade']})")
        lines.append("")

    if recommendations["weaknesses"]:
        lines.append("### Weaknesses")
        for w in recommendations["weaknesses"]:
            lines.append(f"- **{w['name']}:** {w['score']:.1f} ({w['grade']})")
        lines.append("")

    if recommendations["cautions"]:
        lines.append("### Cautions")
        for c in recommendations["cautions"]:
            lines.append(f"- {c}")
        lines.append("")

    lines.append("---")
    lines.append("*Generated by Ollama Model Eval*")

    content = "\n".join(lines)

    return StreamingResponse(
        iter([content]),
        media_type="text/markdown",
        headers={
            "Content-Disposition": f"attachment; filename=run_{run_id}_report.md",
        },
    )


# ---------------------------------------------------------------------------
# Import route
# ---------------------------------------------------------------------------


@router.post("/api/results/import")
async def api_import_run(
    request: Request,
    file: UploadFile = File(...),
) -> JSONResponse:
    """Import a JSON export file. The run is marked as 'imported'."""
    results_svc = _get_results_service(request)

    if not file.filename or not file.filename.endswith(".json"):
        raise HTTPException(
            status_code=400,
            detail="Only JSON files are supported for import",
        )

    try:
        contents = await file.read()
        data = json.loads(contents)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid JSON file: {exc}",
        )

    if "run" not in data:
        raise HTTPException(
            status_code=400,
            detail="Invalid export format: missing 'run' key",
        )

    try:
        new_run_id = await results_svc.import_run(data)
    except Exception as exc:
        logger.error("Import failed: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Import failed: {exc}",
        )

    return JSONResponse(
        {"status": "imported", "run_id": new_run_id},
        status_code=201,
    )


# ---------------------------------------------------------------------------
# Delete route
# ---------------------------------------------------------------------------


@router.delete("/api/results/{run_id}")
async def api_delete_run(run_id: int, request: Request) -> JSONResponse:
    """Delete a benchmark run and all associated data."""
    results_svc = _get_results_service(request)

    run = await results_svc.get_run(run_id)
    if not run:
        raise HTTPException(status_code=404, detail=f"Run {run_id} not found")

    await results_svc.delete_run(run_id)
    return JSONResponse({"status": "deleted", "run_id": run_id})


# ---------------------------------------------------------------------------
# Comparison route
# ---------------------------------------------------------------------------


async def _build_comparison(
    results_svc: Any,
    run_ids: list[int],
) -> dict[str, Any]:
    """Build comparison data for multiple runs."""
    runs_data = []
    for rid in run_ids:
        run = await results_svc.get_run(rid)
        if not run:
            continue
        results = await results_svc.get_results_for_run(rid)
        run_scores = await results_svc.get_run_scores(rid)
        summary = _compute_run_summary(run, run_scores, results)
        runs_data.append({
            "run": run,
            "summary": summary,
            "run_id": rid,
        })

    # Collect all categories across all runs
    all_categories: set[str] = set()
    for rd in runs_data:
        all_categories.update(rd["summary"].get("categories", {}).keys())

    return {
        "runs": runs_data,
        "all_categories": sorted(all_categories),
    }


@router.get("/api/results/compare")
async def api_compare_runs(
    request: Request,
    runs: str = "",
) -> JSONResponse:
    """Return JSON comparison data for multiple runs."""
    results_svc = _get_results_service(request)

    run_ids = []
    if runs:
        for part in runs.split(","):
            part = part.strip()
            if part.isdigit():
                run_ids.append(int(part))

    if len(run_ids) < 2:
        raise HTTPException(
            status_code=400,
            detail="At least 2 run IDs are required for comparison",
        )

    comparison_data = await _build_comparison(results_svc, run_ids)
    return JSONResponse(comparison_data)
