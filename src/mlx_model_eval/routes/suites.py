"""Routes for test suite management.

Provides endpoints for listing, viewing, creating, updating, and deleting
evaluation suites (both built-in presets and user-created custom suites).
"""

from __future__ import annotations

import logging
import tomllib
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from mlx_model_eval.models.presets import (
    ContaminationMeta,
    EvaluationPreset,
    PresetMeta,
    TestCase,
    TestCategory,
    TestTurn,
)
from mlx_model_eval.services.contamination_service import ContaminationService

logger = logging.getLogger(__name__)

router = APIRouter(tags=["suites"])

_PKG_DIR = Path(__file__).resolve().parent.parent
_PRESETS_DIR = _PKG_DIR / "presets"

# In-memory store for custom suites (would be database-backed in production)
_custom_suites: dict[str, dict[str, Any]] = {}
_next_custom_id: int = 1

_contamination_svc = ContaminationService()


# ---------------------------------------------------------------------------
# TOML Preset Loading
# ---------------------------------------------------------------------------


def _parse_test_from_dict(data: dict[str, Any]) -> TestCase:
    """Parse a single test case from a TOML dict."""
    contamination_data = data.pop("contamination", {})
    turns_data = data.pop("turns", [])

    contamination = ContaminationMeta(**contamination_data) if contamination_data else ContaminationMeta()
    turns = [TestTurn(**t) for t in turns_data] if turns_data else []

    return TestCase(
        **data,
        contamination=contamination,
        turns=turns,
    )


def load_preset(path: Path) -> EvaluationPreset:
    """Load and validate a single TOML preset file.

    Parameters
    ----------
    path:
        Path to a ``.toml`` preset file.

    Returns
    -------
    A validated :class:`EvaluationPreset` instance.

    Raises
    ------
    ValueError
        If the file cannot be parsed or fails validation.
    """
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except Exception as exc:
        raise ValueError(f"Failed to parse {path}: {exc}") from exc

    meta_data = raw.get("meta", {})
    tests_data = raw.get("tests", [])

    meta = PresetMeta(**meta_data)
    tests: list[TestCase] = []

    for test_dict in tests_data:
        # Make a copy so we don't mutate the parsed dict
        td = dict(test_dict)
        tests.append(_parse_test_from_dict(td))

    return EvaluationPreset(meta=meta, tests=tests)


def load_all_presets() -> dict[str, EvaluationPreset]:
    """Load all TOML preset files from the presets directory.

    Returns
    -------
    Dict mapping preset name to :class:`EvaluationPreset`.
    """
    presets: dict[str, EvaluationPreset] = {}

    if not _PRESETS_DIR.exists():
        logger.warning("Presets directory not found: %s", _PRESETS_DIR)
        return presets

    for toml_file in sorted(_PRESETS_DIR.glob("*.toml")):
        try:
            preset = load_preset(toml_file)
            presets[preset.meta.name] = preset
            logger.debug(
                "Loaded preset '%s' with %d tests from %s",
                preset.meta.name,
                len(preset.tests),
                toml_file.name,
            )
        except Exception as exc:
            logger.error("Failed to load preset %s: %s", toml_file.name, exc)

    return presets


def _preset_to_summary(preset: EvaluationPreset) -> dict[str, Any]:
    """Convert a preset to a summary dict for API responses."""
    # Gather scoring methods used
    scoring_methods = list({t.scoring_method for t in preset.tests})

    # Gather subcategories
    subcategories = list({t.subcategory for t in preset.tests if t.subcategory})

    # Difficulty distribution
    difficulty_dist: dict[str, int] = {"easy": 0, "medium": 0, "hard": 0}
    for t in preset.tests:
        if t.difficulty in difficulty_dist:
            difficulty_dist[t.difficulty] += 1

    # Contamination summary
    test_dicts = [{"contamination": {"risk_tier": t.contamination.risk_tier}} for t in preset.tests]
    contamination = _contamination_svc.get_risk_summary(test_dicts)

    return {
        "name": preset.meta.name,
        "version": preset.meta.version,
        "category": preset.meta.category,
        "description": preset.meta.description,
        "default_max_tokens": preset.meta.default_max_tokens,
        "test_count": len(preset.tests),
        "scoring_methods": scoring_methods,
        "subcategories": subcategories,
        "difficulty_distribution": difficulty_dist,
        "contamination": contamination,
        "type": "preset",
    }


def _preset_to_detail(preset: EvaluationPreset) -> dict[str, Any]:
    """Convert a preset to a detailed dict including all tests."""
    summary = _preset_to_summary(preset)
    summary["tests"] = [t.model_dump() for t in preset.tests]
    return summary


# ---------------------------------------------------------------------------
# Request models
# ---------------------------------------------------------------------------


class CreateSuiteRequest(BaseModel):
    """Body for creating a custom suite."""

    name: str
    description: str = ""
    category: str = "custom"
    test_ids: list[str] = []
    source_presets: list[str] = []


class UpdateSuiteRequest(BaseModel):
    """Body for updating a custom suite."""

    name: str | None = None
    description: str | None = None
    category: str | None = None
    test_ids: list[str] | None = None


# ---------------------------------------------------------------------------
# HTML page route
# ---------------------------------------------------------------------------


@router.get("/suites", response_class=HTMLResponse)
async def suites_page(request: Request) -> HTMLResponse:
    """Render the test suites management page."""
    templates = request.app.state.templates
    presets = load_all_presets()

    preset_summaries = [_preset_to_summary(p) for p in presets.values()]

    return templates.TemplateResponse(
        "suites.html",
        {
            "request": request,
            "presets": preset_summaries,
            "custom_suites": list(_custom_suites.values()),
        },
    )


# ---------------------------------------------------------------------------
# JSON API routes
# ---------------------------------------------------------------------------


@router.get("/api/suites")
async def api_list_suites() -> dict[str, Any]:
    """List all available presets and custom suites."""
    presets = load_all_presets()

    preset_list = [_preset_to_summary(p) for p in presets.values()]
    custom_list = list(_custom_suites.values())

    return {
        "presets": preset_list,
        "custom_suites": custom_list,
        "total_presets": len(preset_list),
        "total_custom": len(custom_list),
    }


@router.get("/api/suites/{name}")
async def api_get_suite(name: str) -> dict[str, Any]:
    """Get suite details including all tests.

    Looks up preset suites first, then custom suites.
    """
    presets = load_all_presets()

    if name in presets:
        return _preset_to_detail(presets[name])

    # Check custom suites
    for suite in _custom_suites.values():
        if suite.get("name") == name:
            return suite

    raise HTTPException(status_code=404, detail=f"Suite '{name}' not found")


@router.post("/api/suites")
async def api_create_suite(body: CreateSuiteRequest) -> dict[str, Any]:
    """Create a custom suite from selected test IDs or source presets."""
    global _next_custom_id

    presets = load_all_presets()

    # Collect tests from source presets
    collected_tests: list[dict[str, Any]] = []

    if body.source_presets:
        for preset_name in body.source_presets:
            if preset_name in presets:
                preset = presets[preset_name]
                for test in preset.tests:
                    if not body.test_ids or test.id in body.test_ids:
                        collected_tests.append(test.model_dump())

    elif body.test_ids:
        # Collect specific tests from all presets
        all_tests: dict[str, TestCase] = {}
        for preset in presets.values():
            for test in preset.tests:
                all_tests[test.id] = test

        for test_id in body.test_ids:
            if test_id in all_tests:
                collected_tests.append(all_tests[test_id].model_dump())
            else:
                logger.warning("Test ID '%s' not found in any preset", test_id)

    suite_id = f"custom_{_next_custom_id}"
    _next_custom_id += 1

    # Build contamination summary
    contamination = _contamination_svc.get_risk_summary(
        [{"contamination": t.get("contamination", {})} for t in collected_tests]
    )

    suite = {
        "id": suite_id,
        "name": body.name,
        "description": body.description,
        "category": body.category,
        "test_count": len(collected_tests),
        "tests": collected_tests,
        "contamination": contamination,
        "type": "custom",
    }

    _custom_suites[suite_id] = suite

    return {"status": "created", "suite": suite}


@router.put("/api/suites/{suite_id}")
async def api_update_suite(suite_id: str, body: UpdateSuiteRequest) -> dict[str, Any]:
    """Update a custom suite."""
    if suite_id not in _custom_suites:
        raise HTTPException(status_code=404, detail=f"Custom suite '{suite_id}' not found")

    suite = _custom_suites[suite_id]

    if body.name is not None:
        suite["name"] = body.name
    if body.description is not None:
        suite["description"] = body.description
    if body.category is not None:
        suite["category"] = body.category
    if body.test_ids is not None:
        # Re-collect tests from presets
        presets = load_all_presets()
        all_tests: dict[str, TestCase] = {}
        for preset in presets.values():
            for test in preset.tests:
                all_tests[test.id] = test

        collected: list[dict[str, Any]] = []
        for test_id in body.test_ids:
            if test_id in all_tests:
                collected.append(all_tests[test_id].model_dump())

        suite["tests"] = collected
        suite["test_count"] = len(collected)
        suite["contamination"] = _contamination_svc.get_risk_summary(
            [{"contamination": t.get("contamination", {})} for t in collected]
        )

    return {"status": "updated", "suite": suite}


@router.delete("/api/suites/{suite_id}")
async def api_delete_suite(suite_id: str) -> dict[str, Any]:
    """Delete a custom suite."""
    if suite_id not in _custom_suites:
        raise HTTPException(status_code=404, detail=f"Custom suite '{suite_id}' not found")

    deleted = _custom_suites.pop(suite_id)
    return {"status": "deleted", "name": deleted.get("name", suite_id)}


@router.get("/api/suites/{name}/contamination")
async def api_suite_contamination(name: str) -> dict[str, Any]:
    """Get contamination risk summary for a suite."""
    presets = load_all_presets()

    if name in presets:
        preset = presets[name]
        test_dicts = [{"contamination": {"risk_tier": t.contamination.risk_tier, "source": t.contamination.source, "original_benchmark": t.contamination.original_benchmark}} for t in preset.tests]
        return _contamination_svc.get_risk_summary(test_dicts)

    # Check custom suites
    for suite in _custom_suites.values():
        if suite.get("name") == name:
            tests = suite.get("tests", [])
            return _contamination_svc.get_risk_summary(tests)

    raise HTTPException(status_code=404, detail=f"Suite '{name}' not found")


@router.get("/api/suites/categories/all")
async def api_list_categories() -> dict[str, Any]:
    """List all test categories with summary information."""
    presets = load_all_presets()

    categories: dict[str, TestCategory] = {}

    for preset in presets.values():
        cat_name = preset.meta.category
        scoring = list({t.scoring_method for t in preset.tests})

        if cat_name in categories:
            existing = categories[cat_name]
            categories[cat_name] = TestCategory(
                name=existing.name,
                description=existing.description,
                test_count=existing.test_count + len(preset.tests),
                scoring_methods=list(set(existing.scoring_methods + scoring)),
            )
        else:
            categories[cat_name] = TestCategory(
                name=cat_name,
                description=preset.meta.description,
                test_count=len(preset.tests),
                scoring_methods=scoring,
            )

    return {
        "categories": [c.model_dump() for c in categories.values()],
        "total": len(categories),
    }
