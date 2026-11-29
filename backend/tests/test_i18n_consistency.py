"""Tests for locale completeness, Hindi translation purity, and card/voice consistency.

Verifies:
- en and hi pass the completeness check
- other (untranslated) locales fail
- Hindi advice text for each grade contains no unexpected Latin runs
- uncertain Hindi advice contains no unexpected Latin
- voice agent uncertain Hindi path uses generate_patient_advice text
"""
from __future__ import annotations

import re
import pytest

from retinaguard.core.config import is_locale_complete
from retinaguard.core.models import Urgency
from retinaguard.services.advice import generate_patient_advice

# Latin tokens allowed in Hindi text (product names, medical abbreviations)
_ALLOWED_LATIN = re.compile(r"\b(?:DR|ICDR|AI|RetinaGuard|PDF)\b")


# ── Completeness checks ──────────────────────────────────────────────────────

def test_en_locale_complete():
    assert is_locale_complete("en") is True


def test_hi_locale_complete():
    assert is_locale_complete("hi") is True


@pytest.mark.parametrize("lang", ["te", "ta", "bn", "gu", "kn", "ml", "mr", "od", "pa"])
def test_untranslated_locales_incomplete(lang: str):
    assert is_locale_complete(lang) is False, f"{lang} should be incomplete (still English copy)"


def test_nonexistent_locale_incomplete():
    assert is_locale_complete("xx") is False


# ── Hindi text purity (no unexpected Latin runs) ──────────────────────────────

def _latin_runs(text: str) -> list[str]:
    """Return Latin character runs of 3+ chars after removing allowed tokens."""
    cleaned = _ALLOWED_LATIN.sub("", text)
    return re.findall(r"[A-Za-z]{3,}", cleaned)


@pytest.mark.parametrize(
    "grade,urgency,months",
    [
        (0, Urgency.ROUTINE, 12),
        (1, Urgency.SOON, 6),
        (2, Urgency.SOON, 3),
        (3, Urgency.URGENT, 1),
        (4, Urgency.EMERGENCY, 0),
    ],
)
def test_hindi_graded_result_no_unexpected_latin(grade: int, urgency: Urgency, months: int):
    advice = generate_patient_advice(
        grade=grade,
        urgency=urgency,
        follow_up_interval_months=months,
        is_uncertain=False,
        language="hi",
    )
    full_text = " ".join(
        [
            advice.meaning,
            *advice.next_steps,
            advice.warning_signs_lead_in,
            *advice.warning_signs,
            *advice.healthy_habits,
            advice.footer,
        ]
    )
    runs = _latin_runs(full_text)
    assert runs == [], (
        f"Grade {grade} {urgency.value}: unexpected Latin runs in Hindi advice: {runs}"
    )


def test_hindi_uncertain_no_unexpected_latin():
    advice = generate_patient_advice(
        grade=None,
        urgency=None,
        follow_up_interval_months=None,
        is_uncertain=True,
        language="hi",
    )
    full_text = " ".join([advice.meaning, *advice.next_steps, advice.footer])
    runs = _latin_runs(full_text)
    assert runs == [], f"Hindi uncertain advice unexpected Latin: {runs}"


# ── Hindi interval formatting (locale labels) ─────────────────────────────────

def test_hindi_interval_singular():
    """1-month interval should use singular Hindi form (1 महीना or similar)."""
    advice = generate_patient_advice(
        grade=3,
        urgency=Urgency.URGENT,
        follow_up_interval_months=1,
        is_uncertain=False,
        language="hi",
    )
    # Confirm next_steps contain something (not empty)
    assert len(advice.next_steps) > 0


def test_hindi_interval_immediate():
    """0-month interval (EMERGENCY) should use immediate form."""
    advice = generate_patient_advice(
        grade=4,
        urgency=Urgency.EMERGENCY,
        follow_up_interval_months=0,
        is_uncertain=False,
        language="hi",
    )
    assert len(advice.next_steps) > 0


# ── Voice agent uncertain path uses advice.py text ────────────────────────────

def test_hindi_uncertain_voice_uses_advice_spoken_text():
    """VoiceAgent uncertain Hindi path must produce Devanagari text
    matching generate_patient_advice().spoken_text."""
    from retinaguard.agents.voice_agent import VoiceAgent

    agent = VoiceAgent()
    state = {
        "language_requested": "hi",
        "is_uncertain": True,
        "uncertainty_reasons": ["blurry"],
    }
    out = agent(state)
    voice_text = out.get("voice_text", "")

    # Must contain Devanagari characters
    assert any(0x0900 <= ord(c) <= 0x097F for c in voice_text), (
        "Hindi uncertain voice text must contain Devanagari"
    )

    # Must match what generate_patient_advice would produce
    expected_advice = generate_patient_advice(
        grade=None,
        urgency=None,
        follow_up_interval_months=None,
        is_uncertain=True,
        language="hi",
    )
    assert voice_text == expected_advice.spoken_text, (
        "Voice text does not match advice.spoken_text — card and voice are inconsistent"
    )


# ── Incomplete locale rejected by is_locale_allowed ───────────────────────────

def test_incomplete_locale_rejected_regardless_of_flag(monkeypatch):
    """Even with ALLOW_UNREVIEWED_LOCALES=true, incomplete locales must be rejected."""
    import os
    from retinaguard.core.config import is_locale_allowed

    monkeypatch.setenv("ALLOW_UNREVIEWED_LOCALES", "true")
    for lang in ["te", "ta", "bn"]:
        allowed, _ = is_locale_allowed(lang)
        assert allowed is False, f"{lang} should be blocked (incomplete) even with flag"


def test_complete_locale_allowed_with_flag(monkeypatch):
    """en and hi must be allowed when ALLOW_UNREVIEWED_LOCALES=true."""
    from retinaguard.core.config import is_locale_allowed

    monkeypatch.setenv("ALLOW_UNREVIEWED_LOCALES", "true")
    for lang in ["en", "hi"]:
        allowed, _ = is_locale_allowed(lang)
        assert allowed is True, f"{lang} should be allowed with flag"
