"""Pytest fixtures for RetinaGuard tests."""

import os

# Default to allowing anonymous screening and unreviewed demo locales for test suites
os.environ.setdefault("ALLOW_ANONYMOUS_SCREENING", "true")
os.environ.setdefault("ALLOW_UNREVIEWED_LOCALES", "true")
# Test-only signing key; the app refuses to start without one.
os.environ.setdefault("JWT_SECRET_KEY", "pytest-only-secret-key-not-for-production-use")

import pytest
from retinaguard.core.consent import ConsentPurpose, DPDPProcessingConsent
from retinaguard.core.models import (
    CameraType,
    DiabetesType,
    EyeSide,
    ImageMetadata,
    PatientContext,
)


def _real_model_present() -> bool:
    from retinaguard.services.inference import ONNXInferenceService

    try:
        return ONNXInferenceService().is_available
    except Exception:
        return False


_REAL_MODEL_PRESENT = _real_model_present()


@pytest.fixture(autouse=True)
def _endpoint_model_gate_open(monkeypatch):
    """Let /screen past its 503 model gate when the ONNX file is absent.

    The model weights are not stored in git (nor in CI), so without this every
    endpoint test would stop at the 503 check. The pipeline itself still runs
    for real: its vision agent finds no model and falls back to UNCERTAIN.
    Tests that exercise the 503 path patch ``_get_inference`` themselves, which
    overrides this fixture. With the real model present, nothing is patched.
    """
    if _REAL_MODEL_PRESENT:
        yield
        return
    from unittest.mock import MagicMock

    stub = MagicMock()
    stub.is_available = True
    stub.predict.return_value = None
    monkeypatch.setattr("retinaguard.api.screen._get_inference", lambda: stub)
    yield


@pytest.fixture
def valid_dpdp_consent() -> DPDPProcessingConsent:
    """Fixture providing a valid unrevoked DPDP consent artefact."""
    return DPDPProcessingConsent(
        patient_identifier_hash="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        purpose=ConsentPurpose.RETINOPATHY_SCREENING,
        notice_version="1.0-IN",
        consent_language="hi",
    )


@pytest.fixture
def sample_patient_context(valid_dpdp_consent: DPDPProcessingConsent) -> PatientContext:
    """Fixture providing standard Indian diabetic patient context."""
    return PatientContext(
        patient_pseudonym_id="PAT-DEL-2026-0042",
        age=54,
        diabetes_type=DiabetesType.TYPE_2,
        diabetes_duration_years=11.5,
        hba1c=8.4,
        is_pregnant=False,
        abha_id="91-2345-6789-0123",
        abha_address="patient54@abdm",
        consent=valid_dpdp_consent,
    )


@pytest.fixture
def sample_image_metadata() -> ImageMetadata:
    """Fixture providing fundus image metadata from a portable camera."""
    return ImageMetadata(
        image_sha256="2c26b46b68ffc68ff99b453c1d30413413422d706483bfa0f98a5e886266e7ae",
        camera_type=CameraType.SMARTPHONE_PORTABLE,
        camera_make_model="Remidio NM-FOP",
        eye_side=EyeSide.RIGHT_OD,
        width=1920,
        height=1080,
    )

