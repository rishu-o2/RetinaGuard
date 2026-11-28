"""Tests for guideline source ledgering, clinical consistency, and abstention band."""

from __future__ import annotations

import pytest
from pathlib import Path
import tempfile
import json
from uuid import uuid4

from retinaguard.core.models import (
    CameraType,
    EyeSide,
    ICDRGrade,
    ImageMetadata,
    InferenceOutput,
    PatientContext,
    ReferralDecision,
    Urgency,
)
from retinaguard.core.consent import DPDPProcessingConsent
from retinaguard.agents.guideline_agent import GuidelineAgent, GuidelineValidator
from retinaguard.agents.voice_agent import VoiceAgent
from retinaguard.agents.audit_agent import AuditAgent
from retinaguard.services.audit import AuditLedger
from retinaguard.rules.engine import ClinicalRulesEngine, RulesEvaluationResult
from retinaguard.core.config import load_clinical_rules


def _make_context(pseudo_id: str = "TEST-01") -> PatientContext:
    consent = DPDPProcessingConsent(patient_identifier_hash="hash123")
    return PatientContext(patient_pseudonym_id=pseudo_id, age=50, consent=consent)


def test_guideline_sources_empty_directory(tmp_path: Path):
    """When docs/guidelines is empty, ledger and result must show 'Standard templates (no guideline documents indexed)'."""
    agent = GuidelineAgent(guidelines_dir=tmp_path)
    state = {
        "is_uncertain": False,
        "referral_decision": RulesEvaluationResult(
            referral=ReferralDecision.NON_REFERABLE,
            urgency=Urgency.ROUTINE,
            follow_up_interval_months=12,
        ),
        "inference_output": InferenceOutput(
            predicted_grade=ICDRGrade.NO_DR,
            confidence=0.92,
            raw_probabilities={0: 0.92, 1: 0.08, 2: 0.0, 3: 0.0, 4: 0.0},
        ),
        "language_requested": "en",
    }
    res = agent(state)
    assert res["guideline_sources"] == ["Standard templates (no guideline documents indexed)"]
    assert "no guideline documents indexed" in res["guideline_source_note"]

    # Check AuditAgent ledger entry
    ledger_file = tmp_path / "audit.jsonl"
    ledger = AuditLedger(ledger_path=ledger_file)
    audit_agent = AuditAgent(ledger=ledger)
    audit_state = {
        "patient_context": _make_context("TEST-PSEUDO-01"),
        "image_metadata": ImageMetadata(
            camera_type=CameraType.TABLETOP,
            eye_side=EyeSide.RIGHT_OD,
            image_sha256="dummyhash123",
            width=512,
            height=512,
        ),
        "referral_decision": state["referral_decision"],
        "inference_output": state["inference_output"],
        "is_uncertain": False,
        "guideline_sources": res["guideline_sources"],
    }
    audit_agent(audit_state)

    entries = ledger.tail(10)
    assert len(entries) == 1
    assert entries[0].extra["guideline_sources"] == ["Standard templates (no guideline documents indexed)"]


def test_guideline_sources_with_documents(tmp_path: Path):
    """When guideline docs are indexed and retrieved, their names must appear in guideline_sources."""
    doc_path = tmp_path / "AIOS_DR_2020.txt"
    doc_path.write_text("Source: AIOS 2020\nYear: 2020\nGrades: 2, 3\nModerate NPDR requires referral within 3 months.", encoding="utf-8")

    agent = GuidelineAgent(guidelines_dir=tmp_path)
    state = {
        "is_uncertain": False,
        "referral_decision": RulesEvaluationResult(
            referral=ReferralDecision.REFERABLE,
            urgency=Urgency.PRIORITY,
            follow_up_interval_months=3,
        ),
        "inference_output": InferenceOutput(
            predicted_grade=ICDRGrade.MODERATE_NPDR,
            confidence=0.88,
            raw_probabilities={0: 0.02, 1: 0.05, 2: 0.88, 3: 0.03, 4: 0.02},
        ),
        "language_requested": "en",
    }
    res = agent(state)
    assert "AIOS 2020" in res["guideline_sources"]


def test_guideline_validator_catches_routine_on_referable_or_urgent():
    """Validator must reject candidate explanation containing 'routine' for referable or urgent results."""
    validator = GuidelineValidator()

    # Referable grade 2 with urgent urgency
    decision_referable = RulesEvaluationResult(
        referral=ReferralDecision.REFERABLE,
        urgency=Urgency.PRIORITY,
        follow_up_interval_months=3,
    )
    is_valid, reason = validator.validate(
        "Screening complete. Routine screening advised in 3 months.",
        decision_referable,
        ICDRGrade.MODERATE_NPDR,
    )
    assert not is_valid
    assert "routine" in reason.lower()

    # Emergency urgency
    decision_emerg = RulesEvaluationResult(
        referral=ReferralDecision.REFERABLE,
        urgency=Urgency.EMERGENCY,
        follow_up_interval_months=0,
    )
    is_valid, reason = validator.validate(
        "Screening complete. Routine rescreening advised.",
        decision_emerg,
        ICDRGrade.PROLIFERATIVE_DR,
    )
    assert not is_valid


@pytest.mark.parametrize(
    "grade,referral,urgency,interval",
    [
        (ICDRGrade.NO_DR, ReferralDecision.NON_REFERABLE, Urgency.ROUTINE, 12),
        (ICDRGrade.MILD_NPDR, ReferralDecision.NON_REFERABLE, Urgency.ROUTINE, 12),
        (ICDRGrade.MODERATE_NPDR, ReferralDecision.REFERABLE, Urgency.PRIORITY, 3),
        (ICDRGrade.SEVERE_NPDR, ReferralDecision.REFERABLE, Urgency.URGENT, 1),
        (ICDRGrade.PROLIFERATIVE_DR, ReferralDecision.REFERABLE, Urgency.EMERGENCY, 0),
    ],
)
def test_all_grade_and_urgency_consistency_table_driven(grade, referral, urgency, interval):
    """Table-driven test checking every grade & urgency combination for card/voice/validator consistency."""
    voice_agent = VoiceAgent()
    decision = RulesEvaluationResult(
        referral=referral,
        urgency=urgency,
        follow_up_interval_months=interval,
    )
    state = {
        "referral_decision": decision,
        "inference_output": InferenceOutput(
            predicted_grade=grade,
            confidence=0.85,
            raw_probabilities={grade.value: 0.85},
        ),
        "language_requested": "en",
        "is_uncertain": False,
    }
    voice_text = voice_agent.generate_spoken_text(state)

    if referral == ReferralDecision.REFERABLE or urgency != Urgency.ROUTINE:
        assert "routine" not in voice_text.lower(), f"Referable grade {grade} must not say routine in voice: {voice_text}"
        assert (
            "referral" in voice_text.lower() or "eye specialist" in voice_text.lower()
        ), f"Referable grade {grade} must mention referral or eye specialist in voice: {voice_text}"
    else:
        assert (
            "routine" in voice_text.lower() or "book your next eye check" in voice_text.lower()
        ), f"Non-referable grade {grade} must advise routine/next eye check: {voice_text}"
        assert (
            "no referral required" in voice_text.lower()
            or "see an eye specialist" not in voice_text.lower()
        )

    # Check grammar
    if interval == 1:
        assert "1 month" in voice_text
    elif interval > 1:
        assert f"{interval} months" in voice_text


def test_abstention_band_p_ref_64_5_percent_is_uncertain():
    """P(referable)=64.5% is in [0.30, 0.70] abstention band and MUST return UNCERTAIN."""
    engine = ClinicalRulesEngine()
    context = _make_context("BAND-TEST-001")

    # Raw probabilities with int keys: P(referable) = 0.645
    inf_int = InferenceOutput(
        predicted_grade=ICDRGrade.MODERATE_NPDR,
        confidence=0.645,
        raw_probabilities={0: 0.155, 1: 0.20, 2: 0.645, 3: 0.0, 4: 0.0},
    )
    res_int = engine.evaluate(inference=inf_int, context=context)
    assert res_int.is_uncertain is True
    assert res_int.referral == ReferralDecision.UNCERTAIN
    assert "uncertainty band" in res_int.uncertainty_reasons[0].lower()

    # Raw probabilities with string keys (common when parsed from JSON/API payload)
    inf_str = InferenceOutput(
        predicted_grade=ICDRGrade.MODERATE_NPDR,
        confidence=0.645,
        raw_probabilities={"0": 0.155, "1": 0.20, "2": 0.645, "3": 0.0, "4": 0.0},
    )
    res_str = engine.evaluate(inference=inf_str, context=context)
    assert res_str.is_uncertain is True
    assert res_str.referral == ReferralDecision.UNCERTAIN
    assert "uncertainty band" in res_str.uncertainty_reasons[0].lower()


def test_escalation_does_not_override_uncertain():
    """Escalation rules must never override or clear an UNCERTAIN result."""
    engine = ClinicalRulesEngine()
    context = _make_context("ESC-TEST-001")

    # If quality check failed, result is UNCERTAIN regardless of escalation
    res = engine.evaluate(
        inference=InferenceOutput(
            predicted_grade=ICDRGrade.SEVERE_NPDR,
            confidence=0.85,
            raw_probabilities={3: 0.85, 4: 0.05},
        ),
        context=context,
        quality_passed=False,
    )
    assert res.is_uncertain is True
    assert res.referral == ReferralDecision.UNCERTAIN
