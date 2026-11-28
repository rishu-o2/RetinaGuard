"""Regression tests for the VisionAgent confidence-gate removal fix.

Bug: VisionAgent was short-circuiting to UNCERTAIN when per-grade softmax peak
(inference.confidence) was below 0.50, even when P(referable) = 94.1%.
Root cause: The agent had its own confidence gate that ran before the clinical
rules engine, using the wrong metric (per-grade peak instead of P(referable)).
Fix: Removed the per-grade confidence gate from VisionAgent; the ClinicalRulesEngine
Gate 2 (referable_band) is the sole arbiter of confidence-based uncertainty.
"""

from __future__ import annotations

import numpy as np
import pytest

from retinaguard.agents.vision_agent import VisionAgent
from retinaguard.core.models import (
    CameraType,
    EyeSide,
    ICDRGrade,
    ImageMetadata,
    InferenceOutput,
    ReferralDecision,
)
from retinaguard.agents.state import ScreeningAgentState
from retinaguard.agents.safety_agent import SafetyAgent
from retinaguard.core.consent import DPDPProcessingConsent
from retinaguard.core.models import DiabetesType, PatientContext
import hashlib


def _make_fundus_rgb(size: int = 400) -> np.ndarray:
    """Synthetic fundus image that passes quality and OOD gates."""
    import cv2  # type: ignore

    img = np.zeros((size, size, 3), dtype=np.uint8)
    center = (size // 2, size // 2)
    radius = size // 2 - 15
    # Retinal optical signature: R > G > B
    cv2.circle(img, center, radius, (190, 75, 40), -1)
    noise = np.random.randint(0, 20, (size, size, 3), dtype=np.uint8)
    return np.clip(img.astype(np.int32) + noise, 0, 255).astype(np.uint8)


def _make_metadata(img: np.ndarray) -> ImageMetadata:
    h, w = img.shape[:2]
    return ImageMetadata(
        image_sha256=hashlib.sha256(img.tobytes()).hexdigest(),
        camera_type=CameraType.TABLETOP,
        eye_side=EyeSide.RIGHT_OD,
        width=w,
        height=h,
    )


def _make_ctx() -> PatientContext:
    pseudo = "PAT-REGR-BUG-FIX-001"
    return PatientContext(
        patient_pseudonym_id=pseudo,
        age=55,
        diabetes_type=DiabetesType.TYPE_2,
        consent=DPDPProcessingConsent(
            patient_identifier_hash=hashlib.sha256(pseudo.encode()).hexdigest(),
            purpose="DIABETIC_RETINOPATHY_SCREENING",
            notice_version="1.0-IN",
        ),
    )


def _make_low_peak_high_referable_inference() -> InferenceOutput:
    """
    Simulates the failing case:
    - Per-grade softmax peak = 0.47 (grade 2 is top class, but spread distribution)
    - P(referable) = P(grade2) + P(grade3) + P(grade4) = 0.47 + 0.30 + 0.17 = 0.94
    Previously this triggered UNCERTAIN via VisionAgent's 0.50 threshold gate.
    After the fix it correctly proceeds to the rules engine and returns REFERABLE.
    """
    return InferenceOutput(
        predicted_grade=ICDRGrade.MODERATE_NPDR,  # grade 2
        confidence=0.47,  # <0.50: was triggering old gate
        raw_probabilities={
            0: 0.03,
            1: 0.03,
            2: 0.47,  # peak for grade 2
            3: 0.30,
            4: 0.17,
        },
    )


class TestVisionAgentNoConfidenceGate:
    """VisionAgent must not gate on per-grade confidence after the fix."""

    def test_vision_agent_no_longer_has_min_confidence_threshold_attr(self) -> None:
        """After fix: VisionAgent must not hold a min_confidence_threshold attribute."""
        agent = VisionAgent()
        assert not hasattr(agent, "min_confidence_threshold"), (
            "min_confidence_threshold attribute was re-added to VisionAgent — revert the fix."
        )

    def test_vision_agent_does_not_shortcircuit_on_low_per_grade_confidence(self) -> None:
        """VisionAgent must pass through when per-grade confidence < 0.50 but image is valid."""
        from unittest.mock import MagicMock

        fundus = _make_fundus_rgb(512)
        meta = _make_metadata(fundus)
        inference = _make_low_peak_high_referable_inference()

        # Mock the inference service so we control the output
        mock_inf_svc = MagicMock()
        mock_inf_svc.predict.return_value = inference

        agent = VisionAgent(inference_service=mock_inf_svc)
        state: ScreeningAgentState = {
            "image_rgb": fundus,
            "image_metadata": meta,
            "patient_context": _make_ctx(),
        }
        out = agent(state)

        # Must NOT short-circuit to UNCERTAIN; inference_output must be passed through
        assert out.get("early_exit") is False, (
            f"VisionAgent early-exited with reasons: {out.get('uncertainty_reasons')}"
        )
        assert out.get("is_uncertain") is False
        assert out.get("inference_output") is inference


class TestEndToEndHighPReferableNotUncertain:
    """Integration: high P(referable) with low per-grade peak → REFERABLE, not UNCERTAIN."""

    def test_safety_agent_returns_referable_for_high_p_referable_low_peak(self) -> None:
        """
        When P(referable) = 0.94 and confidence = 0.47:
        - Gate 2 band check: p_ref=0.94 > upper_threshold=0.70 → NOT in band → passes
        - Safety constraint: p_ref=0.94 >= 0.30 AND grade=2 (not 0) → no constraint fires
        - Clinical decision: grade 2 → REFERABLE / PRIORITY / 3 months
        """
        agent = SafetyAgent()
        inference = _make_low_peak_high_referable_inference()
        state: ScreeningAgentState = {
            "image_rgb": np.zeros((64, 64, 3), dtype=np.uint8),
            "image_metadata": _make_metadata(np.zeros((64, 64, 3), dtype=np.uint8)),
            "patient_context": _make_ctx(),
            "inference_output": inference,
            "is_uncertain": False,
        }
        out = agent(state)
        decision = out["referral_decision"]
        assert decision.referral == ReferralDecision.REFERABLE, (
            f"Expected REFERABLE but got {decision.referral}. "
            f"Uncertainty reasons: {decision.uncertainty_reasons}"
        )
        assert decision.is_uncertain is False
