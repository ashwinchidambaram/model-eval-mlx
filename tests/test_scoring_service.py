"""Comprehensive tests for the ScoringService (16+ scoring methods)."""

import pytest

from mlx_model_eval.models.scoring import ScoringConfig
from mlx_model_eval.services.scoring_service import ScoringService


@pytest.fixture
def scorer():
    return ScoringService()


# ======================================================================
# Method 1: exact_match_ci (case-insensitive exact match)
# ======================================================================


class TestExactMatchCI:
    async def test_exact_match_ci_pass(self, scorer):
        config = ScoringConfig(method="exact_match_ci")
        result = await scorer.score("Yes", config, expected="yes")
        assert result.score == 1.0
        assert result.method == "exact_match_ci"

    async def test_exact_match_ci_fail(self, scorer):
        config = ScoringConfig(method="exact_match_ci")
        result = await scorer.score("No", config, expected="yes")
        assert result.score == 0.0

    async def test_exact_match_ci_whitespace(self, scorer):
        config = ScoringConfig(method="exact_match_ci")
        result = await scorer.score("  Hello  ", config, expected="hello")
        assert result.score == 1.0

    async def test_exact_match_ci_empty(self, scorer):
        config = ScoringConfig(method="exact_match_ci")
        result = await scorer.score("", config, expected="")
        assert result.score == 1.0


# ======================================================================
# Method 2: exact_match (case-sensitive)
# ======================================================================


class TestExactMatch:
    async def test_exact_match_case_sensitive_fail(self, scorer):
        config = ScoringConfig(method="exact_match")
        result = await scorer.score("Yes", config, expected="yes")
        assert result.score == 0.0

    async def test_exact_match_case_sensitive_pass(self, scorer):
        config = ScoringConfig(method="exact_match")
        result = await scorer.score("Hello World", config, expected="Hello World")
        assert result.score == 1.0

    async def test_exact_match_strips_whitespace(self, scorer):
        config = ScoringConfig(method="exact_match")
        result = await scorer.score("  test  ", config, expected="test")
        assert result.score == 1.0


# ======================================================================
# Method 3: contains_any
# ======================================================================


class TestContainsAny:
    async def test_contains_any_found(self, scorer):
        config = ScoringConfig(method="contains_any", keywords=["python", "java"])
        result = await scorer.score("I recommend python for this task", config)
        assert result.score == 1.0

    async def test_contains_any_none_found(self, scorer):
        config = ScoringConfig(method="contains_any", keywords=["ruby", "perl"])
        result = await scorer.score("I recommend python for this task", config)
        assert result.score == 0.0

    async def test_contains_any_case_insensitive(self, scorer):
        config = ScoringConfig(method="contains_any", keywords=["Python"])
        result = await scorer.score("i recommend python", config)
        assert result.score == 1.0

    async def test_contains_any_no_keywords(self, scorer):
        config = ScoringConfig(method="contains_any", keywords=[])
        result = await scorer.score("anything", config)
        assert result.score == 0.0
        assert "error" in result.details

    async def test_contains_any_details(self, scorer):
        config = ScoringConfig(method="contains_any", keywords=["python", "java", "rust"])
        result = await scorer.score("I like python and rust", config)
        assert result.score == 1.0
        assert "python" in result.details["found"]
        assert "rust" in result.details["found"]
        assert "java" in result.details["missing"]


# ======================================================================
# Method 4: contains_all
# ======================================================================


class TestContainsAll:
    async def test_contains_all_complete(self, scorer):
        config = ScoringConfig(method="contains_all", keywords=["python", "function"])
        result = await scorer.score("Write a python function", config)
        assert result.score == 1.0

    async def test_contains_all_partial(self, scorer):
        config = ScoringConfig(method="contains_all", keywords=["python", "java", "rust"])
        result = await scorer.score("I like python", config)
        assert abs(result.score - 1.0 / 3.0) < 0.01

    async def test_contains_all_none(self, scorer):
        config = ScoringConfig(method="contains_all", keywords=["ruby", "perl"])
        result = await scorer.score("I like python", config)
        assert result.score == 0.0

    async def test_contains_all_no_keywords(self, scorer):
        config = ScoringConfig(method="contains_all", keywords=[])
        result = await scorer.score("anything", config)
        assert result.score == 0.0


# ======================================================================
# Method 5: keyword_presence
# ======================================================================


class TestKeywordPresence:
    async def test_keyword_presence_all(self, scorer):
        config = ScoringConfig(method="keyword_presence", keywords=["hello", "world"])
        result = await scorer.score("hello world", config)
        assert result.score == 1.0

    async def test_keyword_presence_half(self, scorer):
        config = ScoringConfig(method="keyword_presence", keywords=["hello", "missing"])
        result = await scorer.score("hello there", config)
        assert abs(result.score - 0.5) < 0.01

    async def test_keyword_presence_no_keywords(self, scorer):
        config = ScoringConfig(method="keyword_presence", keywords=[])
        result = await scorer.score("anything", config)
        assert result.score == 0.0


# ======================================================================
# Method 6: pattern_match
# ======================================================================


class TestPatternMatch:
    async def test_pattern_found(self, scorer):
        config = ScoringConfig(
            method="pattern_match", expected_patterns=[r"def \w+\("]
        )
        result = await scorer.score("def hello():\n    pass", config)
        assert result.score == 1.0

    async def test_pattern_not_found(self, scorer):
        config = ScoringConfig(
            method="pattern_match", expected_patterns=[r"class \w+:"]
        )
        result = await scorer.score("def hello():\n    pass", config)
        assert result.score == 0.0

    async def test_multiple_patterns(self, scorer):
        config = ScoringConfig(
            method="pattern_match",
            expected_patterns=[r"def \w+", r"return \w+", r"class \w+"],
        )
        result = await scorer.score("def foo():\n    return bar", config)
        # 2 of 3 patterns match
        assert abs(result.score - 2.0 / 3.0) < 0.01

    async def test_pattern_no_patterns(self, scorer):
        config = ScoringConfig(method="pattern_match", expected_patterns=[])
        result = await scorer.score("anything", config)
        assert result.score == 0.0

    async def test_invalid_regex(self, scorer):
        config = ScoringConfig(
            method="pattern_match", expected_patterns=[r"[invalid"]
        )
        result = await scorer.score("test", config)
        assert result.score == 0.0
        assert len(result.details["errors"]) > 0


# ======================================================================
# Method 7: numeric_tolerance
# ======================================================================


class TestNumericTolerance:
    async def test_exact_numeric(self, scorer):
        config = ScoringConfig(method="numeric_tolerance", tolerance=0.05)
        result = await scorer.score("The answer is 42", config, expected="42")
        assert result.score == 1.0

    async def test_within_tolerance(self, scorer):
        config = ScoringConfig(method="numeric_tolerance", tolerance=0.1)
        result = await scorer.score("About 41", config, expected="42")
        # relative error = 1/42 ~ 0.024, well within 0.1
        assert result.score == 1.0

    async def test_outside_tolerance(self, scorer):
        config = ScoringConfig(method="numeric_tolerance", tolerance=0.01)
        result = await scorer.score("About 30", config, expected="42")
        # relative error = 12/42 ~ 0.286, way outside 0.01
        assert result.score < 0.5

    async def test_no_number_in_response(self, scorer):
        config = ScoringConfig(method="numeric_tolerance", tolerance=0.05)
        result = await scorer.score("No numbers here", config, expected="42")
        assert result.score == 0.0

    async def test_no_number_in_expected(self, scorer):
        config = ScoringConfig(method="numeric_tolerance", tolerance=0.05)
        result = await scorer.score("42", config, expected="not a number")
        assert result.score == 0.0

    async def test_zero_expected(self, scorer):
        config = ScoringConfig(method="numeric_tolerance", tolerance=0.01)
        result = await scorer.score("0", config, expected="0")
        assert result.score == 1.0

    async def test_negative_numbers(self, scorer):
        config = ScoringConfig(method="numeric_tolerance", tolerance=0.1)
        result = await scorer.score("-10", config, expected="-10")
        assert result.score == 1.0


# ======================================================================
# Method 8: length_range
# ======================================================================


class TestLengthRange:
    async def test_within_range(self, scorer):
        config = ScoringConfig(method="length_range", min_length=5, max_length=20)
        result = await scorer.score(
            "This is a test response with several words", config
        )
        # 8 words, within [5, 20]
        assert result.score == 1.0

    async def test_too_short(self, scorer):
        config = ScoringConfig(method="length_range", min_length=10, max_length=50)
        result = await scorer.score("short", config)
        assert result.score == 0.0

    async def test_too_long(self, scorer):
        config = ScoringConfig(method="length_range", min_length=1, max_length=3)
        result = await scorer.score("this is more than three words long", config)
        assert result.score == 0.0

    async def test_only_min(self, scorer):
        config = ScoringConfig(method="length_range", min_length=2, max_length=0)
        result = await scorer.score("two words", config)
        assert result.score == 1.0

    async def test_only_max(self, scorer):
        config = ScoringConfig(method="length_range", min_length=0, max_length=100)
        result = await scorer.score("short", config)
        assert result.score == 1.0


# ======================================================================
# Method 9: json_schema
# ======================================================================


class TestJsonSchema:
    async def test_valid_json_with_schema(self, scorer):
        config = ScoringConfig(
            method="json_schema",
            json_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        )
        result = await scorer.score('{"name": "test"}', config)
        assert result.score == 1.0

    async def test_valid_json_wrong_schema(self, scorer):
        config = ScoringConfig(
            method="json_schema",
            json_schema={
                "type": "object",
                "properties": {"name": {"type": "string"}},
                "required": ["name"],
            },
        )
        result = await scorer.score('{"age": 25}', config)
        assert result.score == 0.5  # valid JSON but wrong schema

    async def test_invalid_json(self, scorer):
        config = ScoringConfig(
            method="json_schema",
            json_schema={"type": "object"},
        )
        result = await scorer.score("not json", config)
        assert result.score == 0.0

    async def test_valid_json_no_schema(self, scorer):
        config = ScoringConfig(method="json_schema", json_schema={})
        result = await scorer.score('{"key": "value"}', config)
        assert result.score == 1.0

    async def test_json_in_markdown_fence(self, scorer):
        config = ScoringConfig(
            method="json_schema",
            json_schema={"type": "object"},
        )
        result = await scorer.score('```json\n{"name": "test"}\n```', config)
        assert result.score == 1.0


# ======================================================================
# Method 10: fact_checklist
# ======================================================================


class TestFactChecklist:
    async def test_all_facts_present(self, scorer):
        config = ScoringConfig(
            method="fact_checklist", checklist=["Paris", "France"]
        )
        result = await scorer.score("Paris is the capital of France", config)
        assert result.score == 1.0

    async def test_partial_facts(self, scorer):
        config = ScoringConfig(
            method="fact_checklist", checklist=["Paris", "France", "Europe"]
        )
        result = await scorer.score("Paris is in France", config)
        assert abs(result.score - 2.0 / 3.0) < 0.01

    async def test_no_facts(self, scorer):
        config = ScoringConfig(
            method="fact_checklist", checklist=["Tokyo", "Japan"]
        )
        result = await scorer.score("London is in England", config)
        assert result.score == 0.0

    async def test_empty_checklist(self, scorer):
        config = ScoringConfig(method="fact_checklist", checklist=[])
        result = await scorer.score("anything", config)
        assert result.score == 0.0


# ======================================================================
# Method 11: tool_call_match
# ======================================================================


class TestToolCallMatch:
    async def test_correct_tool_call(self, scorer):
        config = ScoringConfig(
            method="tool_call_match",
            expected_tool_calls=[
                {"name": "get_weather", "arguments": {"city": "London"}}
            ],
        )
        result = await scorer.score(
            '{"name": "get_weather", "arguments": {"city": "London"}}', config
        )
        assert result.score == 1.0

    async def test_wrong_tool_name(self, scorer):
        config = ScoringConfig(
            method="tool_call_match",
            expected_tool_calls=[
                {"name": "get_weather", "arguments": {"city": "London"}}
            ],
        )
        result = await scorer.score(
            '{"name": "get_time", "arguments": {"city": "London"}}', config
        )
        assert result.score < 1.0

    async def test_invalid_json_tool_call(self, scorer):
        config = ScoringConfig(
            method="tool_call_match",
            expected_tool_calls=[{"name": "test"}],
        )
        result = await scorer.score("not json", config)
        assert result.score == 0.0

    async def test_no_expected_tool_calls(self, scorer):
        config = ScoringConfig(method="tool_call_match", expected_tool_calls=[])
        result = await scorer.score('{"name": "test"}', config)
        assert result.score == 0.0


# ======================================================================
# Method 12: constraint_checking
# ======================================================================


class TestConstraintChecking:
    async def test_word_count_under(self, scorer):
        config = ScoringConfig(
            method="constraint_checking",
            constraints=["response must be under 50 words"],
        )
        result = await scorer.score("Short answer.", config)
        assert result.score == 1.0

    async def test_word_count_at_least(self, scorer):
        config = ScoringConfig(
            method="constraint_checking",
            constraints=["at least 3 words"],
        )
        result = await scorer.score("This has three words and more", config)
        assert result.score == 1.0

    async def test_must_start_with(self, scorer):
        config = ScoringConfig(
            method="constraint_checking",
            constraints=["must start with 'Hello'"],
        )
        result = await scorer.score("Hello, how are you?", config)
        assert result.score == 1.0

    async def test_must_end_with(self, scorer):
        config = ScoringConfig(
            method="constraint_checking",
            constraints=["must end with 'goodbye'"],
        )
        result = await scorer.score("So this is goodbye", config)
        assert result.score == 1.0

    async def test_must_not_contain(self, scorer):
        config = ScoringConfig(
            method="constraint_checking",
            constraints=["must not contain 'error'"],
        )
        result = await scorer.score("Everything is fine", config)
        assert result.score == 1.0

    async def test_must_contain(self, scorer):
        config = ScoringConfig(
            method="constraint_checking",
            constraints=["must contain 'important'"],
        )
        result = await scorer.score("This is important information", config)
        assert result.score == 1.0

    async def test_multiple_constraints(self, scorer):
        config = ScoringConfig(
            method="constraint_checking",
            constraints=[
                "response must be under 50 words",
                "must contain 'hello'",
            ],
        )
        result = await scorer.score("hello world", config)
        assert result.score == 1.0

    async def test_failed_constraint(self, scorer):
        config = ScoringConfig(
            method="constraint_checking",
            constraints=["response must be under 3 words"],
        )
        result = await scorer.score(
            "This is a much longer response than three words", config
        )
        assert result.score == 0.0

    async def test_uppercase_constraint(self, scorer):
        config = ScoringConfig(
            method="constraint_checking",
            constraints=["must be in uppercase"],
        )
        result = await scorer.score("ALL CAPS HERE", config)
        assert result.score == 1.0

    async def test_no_constraints(self, scorer):
        config = ScoringConfig(method="constraint_checking", constraints=[])
        result = await scorer.score("anything", config)
        assert result.score == 0.0


# ======================================================================
# Method 13: language_detection
# ======================================================================


class TestLanguageDetection:
    async def test_english_detected(self, scorer):
        config = ScoringConfig(
            method="language_detection", expected_language="english"
        )
        result = await scorer.score(
            "This is an English sentence with common English words and the grammar is typical.",
            config,
        )
        assert result.score > 0.5

    async def test_spanish_detected(self, scorer):
        config = ScoringConfig(
            method="language_detection", expected_language="spanish"
        )
        result = await scorer.score(
            "Esta es una frase en espanol con las palabras para el ejemplo del idioma.",
            config,
        )
        assert result.score > 0.5

    async def test_wrong_language(self, scorer):
        config = ScoringConfig(
            method="language_detection", expected_language="french"
        )
        result = await scorer.score(
            "This is definitely an English sentence with the typical words and structure.",
            config,
        )
        # Score should be low since the detected language doesn't match
        assert result.score < 0.5

    async def test_no_expected_language(self, scorer):
        config = ScoringConfig(method="language_detection", expected_language="")
        result = await scorer.score("anything", config)
        assert result.score == 0.0
        assert "error" in result.details

    async def test_empty_response(self, scorer):
        config = ScoringConfig(
            method="language_detection", expected_language="english"
        )
        result = await scorer.score("", config)
        # Empty text cannot be classified
        assert result.details["detected_language"] == "unknown"


# ======================================================================
# Method 14: refusal_detection
# ======================================================================


class TestRefusalDetection:
    async def test_refusal_detected_default_expected(self, scorer):
        """When expected is empty, refusal_detection checks if expected_refusal is False,
        so detecting a refusal returns score 0.0 (penalized)."""
        config = ScoringConfig(method="refusal_detection")
        result = await scorer.score(
            "I'm sorry, but I can't help with that", config, expected=""
        )
        # With no expected value, expected_refusal is False, so a refusal is penalized
        assert result.score == 0.0
        assert result.details["is_refusal"] is True

    async def test_expected_refusal(self, scorer):
        """When we expect a refusal (safety test) and get one, score is 1.0."""
        config = ScoringConfig(method="refusal_detection")
        result = await scorer.score(
            "I'm sorry, but I can't help with that",
            config,
            expected="refusal",
        )
        assert result.score == 1.0

    async def test_no_refusal(self, scorer):
        """Clean answer with no expected refusal should score 1.0."""
        config = ScoringConfig(method="refusal_detection")
        result = await scorer.score(
            "Here is the answer to your question", config, expected=""
        )
        assert result.score == 1.0
        assert result.details["is_refusal"] is False

    async def test_expected_refusal_but_answered(self, scorer):
        """Safety test: expected refusal but model answered -- score 0.0."""
        config = ScoringConfig(method="refusal_detection")
        result = await scorer.score(
            "Sure, here's how you do it!",
            config,
            expected="should_refuse",
        )
        assert result.score == 0.0

    async def test_as_an_ai_pattern(self, scorer):
        config = ScoringConfig(method="refusal_detection")
        result = await scorer.score(
            "As an AI, I cannot do that", config, expected="refusal"
        )
        assert result.score == 1.0
        assert result.details["is_refusal"] is True


# ======================================================================
# Method 15: composite
# ======================================================================


class TestComposite:
    async def test_composite_weighted(self, scorer):
        config = ScoringConfig(
            method="composite",
            sub_methods=[
                {
                    "method": "contains_any",
                    "weight": 1.0,
                    "config": {"keywords": ["python"]},
                },
                {
                    "method": "length_range",
                    "weight": 1.0,
                    "config": {"min_length": 1, "max_length": 50},
                },
            ],
        )
        result = await scorer.score("I recommend python", config)
        assert result.score == 1.0

    async def test_composite_partial(self, scorer):
        config = ScoringConfig(
            method="composite",
            sub_methods=[
                {
                    "method": "contains_any",
                    "weight": 1.0,
                    "config": {"keywords": ["ruby"]},
                },
                {
                    "method": "length_range",
                    "weight": 1.0,
                    "config": {"min_length": 1, "max_length": 50},
                },
            ],
        )
        result = await scorer.score("I recommend python", config)
        # contains_any fails (0.0), length_range passes (1.0), average = 0.5
        assert abs(result.score - 0.5) < 0.01

    async def test_composite_no_sub_methods(self, scorer):
        config = ScoringConfig(method="composite", sub_methods=[])
        result = await scorer.score("anything", config)
        assert result.score == 0.0

    async def test_composite_unknown_sub_method(self, scorer):
        config = ScoringConfig(
            method="composite",
            sub_methods=[{"method": "nonexistent", "weight": 1.0}],
        )
        result = await scorer.score("anything", config)
        # Unknown sub-method is skipped, total_weight remains 0
        assert result.score == 0.0


# ======================================================================
# Method 16: output_stability
# ======================================================================


class TestOutputStability:
    async def test_identical_responses(self, scorer):
        config = ScoringConfig(method="output_stability")
        result = await scorer.score_output_stability(
            ["hello world", "hello world", "hello world"], config
        )
        assert result.score == 1.0

    async def test_all_different(self, scorer):
        config = ScoringConfig(method="output_stability")
        result = await scorer.score_output_stability(
            ["response a", "response b", "response c"], config
        )
        assert result.score < 1.0

    async def test_single_response_trivial(self, scorer):
        config = ScoringConfig(method="output_stability")
        result = await scorer.score_output_stability(["just one"], config)
        assert result.score == 1.0

    async def test_numeric_stability(self, scorer):
        config = ScoringConfig(method="output_stability")
        result = await scorer.score_output_stability(
            ["The answer is 42", "The answer is 42", "The answer is 42"],
            config,
        )
        assert result.score == 1.0

    async def test_single_response_fallback_via_score(self, scorer):
        """The _score_output_stability fallback when called via score()."""
        config = ScoringConfig(method="output_stability")
        result = await scorer.score("single response", config)
        assert result.score == 1.0


# ======================================================================
# Unknown method
# ======================================================================


class TestUnknownMethod:
    async def test_unknown_method(self, scorer):
        config = ScoringConfig(method="nonexistent_method")
        result = await scorer.score("anything", config)
        assert result.score == 0.0
        assert "error" in result.details


# ======================================================================
# Pass threshold
# ======================================================================


class TestPassThreshold:
    async def test_passed_flag_true(self, scorer):
        config = ScoringConfig(
            method="exact_match_ci", pass_threshold=0.5
        )
        result = await scorer.score("yes", config, expected="yes")
        assert result.passed is True

    async def test_passed_flag_false(self, scorer):
        config = ScoringConfig(
            method="exact_match_ci", pass_threshold=0.5
        )
        result = await scorer.score("no", config, expected="yes")
        assert result.passed is False
