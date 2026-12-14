"""Deterministic safety and red-flag escalation router for AURORA."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ..schemas.screening import GuidanceMessage, SymptomInput


@dataclass(frozen=True)
class SafetyRouteResult:
    """Result of evaluating deterministic red-flag symptom rules."""

    urgent_bypass: bool
    outcome: str | None = None
    triggered_rules: tuple[str, ...] = ()
    guidance: GuidanceMessage | None = None


def _normalize_str(value: Any) -> str:
    return str(value).strip().lower() if value is not None else ""


def _match_clause(symptoms: SymptomInput, clause: dict[str, Any]) -> bool:
    field_name = str(clause.get("field", ""))
    raw_value = getattr(symptoms, field_name, None)

    if "equals" in clause:
        target = _normalize_str(clause["equals"])
        return _normalize_str(raw_value) == target

    if "contains" in clause:
        target = _normalize_str(clause["contains"])
        if isinstance(raw_value, (list, tuple, set)):
            return any(_normalize_str(item) == target for item in raw_value)
        return target in _normalize_str(raw_value)

    return False


def _match_condition(symptoms: SymptomInput, condition: dict[str, Any]) -> bool:
    if "all_of" in condition:
        clauses = condition["all_of"]
        return bool(clauses) and all(_match_clause(symptoms, c) for c in clauses)
    if "any_of" in condition:
        clauses = condition["any_of"]
        return any(_match_clause(symptoms, c) for c in clauses)
    return _match_clause(symptoms, condition)


class SafetyRouter:
    """Loads ``configs/safety_rules.yaml`` and evaluates urgent red-flag rules first."""

    def __init__(self, rules_path: Path | str = Path("configs/safety_rules.yaml")) -> None:
        self.rules_path = Path(rules_path)
        self._rules: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        """Load and validate externalized safety rules YAML."""
        if not self.rules_path.exists():
            raise FileNotFoundError(f"Safety rules file not found: {self.rules_path}")
        with self.rules_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle) or {}
        if not isinstance(loaded, dict):
            raise TypeError("Safety rules YAML must be a mapping.")
        self._rules = loaded

    @property
    def is_loaded(self) -> bool:
        return bool(self._rules)

    @property
    def version(self) -> str:
        return str(self._rules.get("version", "0.1.0-draft"))

    @property
    def status(self) -> str:
        return str(self._rules.get("status", "DRAFT_FOR_CLINICAL_REVIEW"))

    def non_diagnostic_notice(self, language: str = "en") -> str:
        notices = self._rules.get("non_diagnostic_notice", {})
        lang = language if language in notices else "en"
        return str(
            notices.get(
                lang,
                "AURORA is a non-diagnostic research prototype and is not clinically validated.",
            )
        )

    def get_guidance(self, key: str, language: str = "en") -> GuidanceMessage:
        messages = self._rules.get("messages", {}).get(key, {})
        lang = language if language in messages else "en"
        block = messages.get(lang, {})
        return GuidanceMessage(
            title=str(block.get("title", key)),
            summary=str(block.get("summary", "")),
            do_not_delay_note=block.get("do_not_delay_note"),
            provider_type=block.get("provider_type"),
            emergency_guidance=block.get("emergency_guidance"),
            retake_guidance=block.get("retake_guidance"),
            next_step=block.get("next_step"),
        )

    def evaluate_symptoms(
        self,
        symptoms: SymptomInput,
        language: str = "en",
    ) -> SafetyRouteResult:
        """Check urgent red-flag triggers FIRST; return RED escalation on any match."""
        triggered: list[str] = []
        for rule in self._rules.get("urgent_red_flags", []):
            rule_id = str(rule.get("id", "unknown_rule"))
            condition = rule.get("condition", {})
            if isinstance(condition, dict) and _match_condition(symptoms, condition):
                triggered.append(rule_id)

        if triggered:
            return SafetyRouteResult(
                urgent_bypass=True,
                outcome="RED",
                triggered_rules=tuple(triggered),
                guidance=self.get_guidance("urgent_red", language=language),
            )

        return SafetyRouteResult(
            urgent_bypass=False,
            outcome=None,
            triggered_rules=(),
            guidance=None,
        )
