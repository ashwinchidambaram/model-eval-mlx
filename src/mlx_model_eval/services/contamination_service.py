"""Service for tracking and reporting benchmark contamination risk.

Benchmark contamination occurs when a model has been trained on data that
overlaps with evaluation test cases, inflating scores.  This service provides
utilities for summarising contamination risk across test suites and optionally
probing a model for memorised completions.
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# Risk-tier colour coding used in the UI
_BADGE_MAP: dict[str, dict[str, str]] = {
    "low": {"color": "#22c55e", "bg": "#f0fdf4", "label": "Low Risk"},
    "moderate": {"color": "#f59e0b", "bg": "#fffbeb", "label": "Moderate Risk"},
    "high": {"color": "#ef4444", "bg": "#fef2f2", "label": "High Risk"},
}


class ContaminationService:
    """Analyse and report contamination risk across evaluation test suites."""

    def __init__(self, ollama_service: Any | None = None) -> None:
        self.ollama_service = ollama_service

    # ------------------------------------------------------------------
    # Risk summary
    # ------------------------------------------------------------------

    def get_risk_summary(self, tests: list[dict[str, Any]]) -> dict[str, Any]:
        """Summarise contamination risk across a list of test dicts.

        Parameters
        ----------
        tests:
            List of test-case dictionaries, each expected to contain a
            ``contamination`` sub-dict with at least a ``risk_tier`` key.

        Returns
        -------
        dict with counts, percentages, and an overall risk assessment.
        """
        counts: dict[str, int] = {"low": 0, "moderate": 0, "high": 0}
        total = len(tests)

        for test in tests:
            contamination = test.get("contamination", {})
            tier = contamination.get("risk_tier", "low").lower()
            if tier in counts:
                counts[tier] += 1
            else:
                counts["low"] += 1  # default unknown to low

        percentages: dict[str, float] = {}
        for tier, count in counts.items():
            percentages[tier] = round((count / total) * 100, 1) if total > 0 else 0.0

        # Determine overall risk level
        if counts["high"] > 0 and percentages["high"] >= 20:
            overall = "high"
        elif (counts["high"] + counts["moderate"]) > 0 and (
            percentages["high"] + percentages["moderate"]
        ) >= 30:
            overall = "moderate"
        else:
            overall = "low"

        return {
            "total_tests": total,
            "counts": counts,
            "percentages": percentages,
            "overall_risk": overall,
            "badge": self.get_risk_badge(overall),
            "low_risk_pct": percentages.get("low", 0.0),
        }

    # ------------------------------------------------------------------
    # Tag results
    # ------------------------------------------------------------------

    def tag_results_with_risk(
        self,
        results: list[dict[str, Any]],
        tests: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Attach contamination risk metadata to each result dictionary.

        Matches results to tests by ``id`` and copies the contamination
        information into each result entry.

        Parameters
        ----------
        results:
            List of result dicts (must contain an ``id`` key).
        tests:
            List of test-case dicts with ``contamination`` metadata.

        Returns
        -------
        The *results* list, mutated in place with added ``contamination`` keys.
        """
        test_lookup: dict[str, dict[str, Any]] = {}
        for test in tests:
            test_id = test.get("id", "")
            if test_id:
                test_lookup[test_id] = test.get("contamination", {})

        for result in results:
            result_id = result.get("id", "")
            contamination = test_lookup.get(result_id, {})
            risk_tier = contamination.get("risk_tier", "low")

            result["contamination"] = {
                "risk_tier": risk_tier,
                "source": contamination.get("source", "novel"),
                "original_benchmark": contamination.get("original_benchmark", ""),
                "badge": self.get_risk_badge(risk_tier),
            }

        return results

    # ------------------------------------------------------------------
    # Memorisation probe (optional)
    # ------------------------------------------------------------------

    async def probe_completion(
        self,
        model: str,
        prompt_prefix: str,
        expected_completion: str,
        *,
        num_tokens: int = 50,
    ) -> bool:
        """Check whether *model* can complete *prompt_prefix* verbatim.

        Gives the model the first portion of a known benchmark question
        and checks whether it reproduces the expected continuation,
        indicating potential memorisation.

        Parameters
        ----------
        model:
            Ollama model name.
        prompt_prefix:
            The first part of the prompt to send.
        expected_completion:
            The expected verbatim continuation.
        num_tokens:
            Maximum tokens to generate for the probe.

        Returns
        -------
        ``True`` if the model's completion matches the expected text closely
        enough to suggest memorisation.
        """
        if self.ollama_service is None:
            logger.warning(
                "probe_completion called without an OllamaService instance"
            )
            return False

        try:
            from ollama import AsyncClient

            client = AsyncClient(host=self.ollama_service.host)
            response = await client.chat(
                model=model,
                messages=[{"role": "user", "content": prompt_prefix}],
                options={"temperature": 0.0, "num_predict": num_tokens},
            )
            completion = (response.message.content or "").strip()

            # Normalise for comparison
            expected_norm = " ".join(expected_completion.lower().split())
            actual_norm = " ".join(completion.lower().split())

            # Check if the expected text appears at the start of the completion
            if not expected_norm or not actual_norm:
                return False

            # Calculate overlap ratio
            expected_words = expected_norm.split()
            actual_words = actual_norm.split()
            min_len = min(len(expected_words), len(actual_words))

            if min_len == 0:
                return False

            matching = sum(
                1 for a, b in zip(expected_words[:min_len], actual_words[:min_len])
                if a == b
            )
            ratio = matching / min_len

            # Threshold: 80% word overlap suggests memorisation
            return ratio >= 0.8

        except Exception as exc:
            logger.error("Probe completion failed for model %s: %s", model, exc)
            return False

    # ------------------------------------------------------------------
    # Badge helper
    # ------------------------------------------------------------------

    @staticmethod
    def get_risk_badge(risk_tier: str) -> dict[str, str]:
        """Return badge display info (colour, background, label) for a risk tier.

        Parameters
        ----------
        risk_tier:
            One of ``"low"``, ``"moderate"``, or ``"high"``.

        Returns
        -------
        Dict with ``color``, ``bg``, and ``label`` keys.
        """
        tier = risk_tier.lower() if risk_tier else "low"
        return _BADGE_MAP.get(tier, _BADGE_MAP["low"])
