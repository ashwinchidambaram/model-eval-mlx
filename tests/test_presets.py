"""Tests for TOML preset loading and validation."""

from pathlib import Path

import pytest

from mlx_model_eval.models.presets import EvaluationPreset, TestCase
from mlx_model_eval.routes.suites import load_all_presets, load_preset

# Path to the presets directory
_PKG_DIR = Path(__file__).resolve().parent.parent / "src" / "mlx_model_eval"
_PRESETS_DIR = _PKG_DIR / "presets"


class TestLoadAllPresets:
    def test_all_presets_load(self):
        presets = load_all_presets()
        assert len(presets) > 0

    def test_preset_names(self):
        presets = load_all_presets()
        # At minimum, quick and standard should exist
        assert "quick" in presets
        assert "standard" in presets

    def test_all_preset_types(self):
        presets = load_all_presets()
        preset_names = set(presets.keys())
        expected_names = {
            "quick",
            "standard",
        }
        for name in expected_names:
            assert name in preset_names, f"Missing expected preset: {name}"


class TestPresetRequiredFields:
    def test_preset_has_required_fields(self):
        presets = load_all_presets()
        for name, preset in presets.items():
            assert isinstance(preset, EvaluationPreset), (
                f"Preset '{name}' is not an EvaluationPreset"
            )
            assert preset.meta.name, f"Preset '{name}' has no meta.name"
            assert preset.meta.category, f"Preset '{name}' has no meta.category"
            assert len(preset.tests) > 0, f"Preset '{name}' has no tests"

    def test_test_cases_have_required_fields(self):
        presets = load_all_presets()
        for name, preset in presets.items():
            for test in preset.tests:
                assert test.id, (
                    f"Test in preset '{name}' has no id"
                )
                assert test.prompt or test.turns, (
                    f"Test '{test.id}' in preset '{name}' has neither prompt nor turns"
                )
                assert test.scoring_method, (
                    f"Test '{test.id}' in preset '{name}' has no scoring_method"
                )


class TestContaminationMetadata:
    def test_contamination_metadata(self):
        presets = load_all_presets()
        valid_risk_tiers = {"low", "moderate", "high"}
        valid_sources = {"novel", "derivative", "benchmark_subset"}

        for name, preset in presets.items():
            for test in preset.tests:
                assert test.contamination.risk_tier in valid_risk_tiers, (
                    f"Test '{test.id}' in '{name}' has invalid risk_tier: "
                    f"'{test.contamination.risk_tier}'"
                )
                assert test.contamination.source in valid_sources, (
                    f"Test '{test.id}' in '{name}' has invalid source: "
                    f"'{test.contamination.source}'"
                )


class TestPresetTestCounts:
    def test_quick_preset_count(self):
        presets = load_all_presets()
        assert "quick" in presets
        assert len(presets["quick"].tests) == 10

    def test_standard_preset_count(self):
        presets = load_all_presets()
        assert "standard" in presets
        assert len(presets["standard"].tests) == 50


class TestPresetCategories:
    def test_preset_categories_are_valid(self):
        presets = load_all_presets()
        # All presets should have a non-empty category
        for name, preset in presets.items():
            assert preset.meta.category != "", (
                f"Preset '{name}' has empty category"
            )


class TestTestCaseTypes:
    def test_valid_test_types(self):
        presets = load_all_presets()
        valid_types = {"single", "multi_turn", "consistency"}
        for name, preset in presets.items():
            for test in preset.tests:
                assert test.type in valid_types, (
                    f"Test '{test.id}' in '{name}' has invalid type: '{test.type}'"
                )

    def test_multi_turn_tests_have_turns(self):
        presets = load_all_presets()
        for name, preset in presets.items():
            for test in preset.tests:
                if test.type == "multi_turn":
                    assert len(test.turns) >= 2, (
                        f"Multi-turn test '{test.id}' in '{name}' has "
                        f"fewer than 2 turns"
                    )

    def test_consistency_tests_have_repetitions(self):
        presets = load_all_presets()
        for name, preset in presets.items():
            for test in preset.tests:
                if test.type == "consistency":
                    assert test.repetitions >= 2, (
                        f"Consistency test '{test.id}' in '{name}' has "
                        f"fewer than 2 repetitions"
                    )


class TestTestCaseDifficulty:
    def test_valid_difficulty_levels(self):
        presets = load_all_presets()
        valid_difficulties = {"easy", "medium", "hard"}
        for name, preset in presets.items():
            for test in preset.tests:
                assert test.difficulty in valid_difficulties, (
                    f"Test '{test.id}' in '{name}' has invalid difficulty: "
                    f"'{test.difficulty}'"
                )


class TestScoringMethods:
    def test_known_scoring_methods(self):
        """All scoring methods used in presets should be known methods."""
        known_methods = {
            "exact_match",
            "exact_match_ci",
            "contains_any",
            "contains_all",
            "keyword_presence",
            "pattern_match",
            "numeric_tolerance",
            "length_range",
            "json_schema",
            "fact_checklist",
            "tool_call_match",
            "constraint_checking",
            "language_detection",
            "refusal_detection",
            "composite",
            "output_stability",
            "llm_judge",
        }
        presets = load_all_presets()
        for name, preset in presets.items():
            for test in preset.tests:
                assert test.scoring_method in known_methods, (
                    f"Test '{test.id}' in '{name}' uses unknown scoring method: "
                    f"'{test.scoring_method}'"
                )


class TestLoadSinglePreset:
    def test_load_quick_preset(self):
        path = _PRESETS_DIR / "quick.toml"
        if path.exists():
            preset = load_preset(path)
            assert preset.meta.name == "quick"
            assert len(preset.tests) == 10

    def test_load_nonexistent_preset(self):
        with pytest.raises(ValueError):
            load_preset(Path("/nonexistent/path.toml"))


class TestTestIdsUnique:
    def test_test_ids_unique_within_preset(self):
        presets = load_all_presets()
        for name, preset in presets.items():
            ids = [test.id for test in preset.tests]
            assert len(ids) == len(set(ids)), (
                f"Preset '{name}' has duplicate test IDs: "
                f"{[x for x in ids if ids.count(x) > 1]}"
            )
