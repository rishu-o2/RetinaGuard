"""Patient Advice Service for RetinaGuard.

Generates accessible, verified plain-language clinical advice for the result screen,
voice guidance, and PDF reports directly from locale templates.

Regulatory & Clinical Safety Rules:
- No drug names, doses, or treatments anywhere in the advice text.
- The SAME text feeds the card, voice, and PDF.
- A referable or urgent result must never say "routine".
- Healthy habits are only shown for non-emergency results.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from retinaguard.core.config import _find_repo_root
from retinaguard.core.logging import get_logger
from retinaguard.core.models import Urgency

logger = get_logger("retinaguard.services.advice")

_LOCALES_CACHE: dict[str, dict[str, Any]] = {}


class PatientAdvice(BaseModel):
    """Structured patient-facing advice object."""

    meaning: str = Field(..., description="What the screening photo findings mean")
    next_steps: list[str] = Field(..., description="Actionable next steps for the patient")
    warning_signs_lead_in: str = Field(..., description="Lead-in sentence for red-flag symptoms")
    warning_signs: list[str] = Field(..., description="List of urgent symptoms requiring same-day care")
    healthy_habits: list[str] = Field(default_factory=list, description="General health maintenance steps (non-emergency only)")
    footer: str = Field(..., description="Regulatory advice disclaimer")
    spoken_text: str = Field(..., description="Exact unified text for speech synthesis")
    content_reviewed: bool = False
    review_note: str = "NEEDS CLINICAL REVIEW"


def _format_interval(months: Optional[int], labels: Optional[dict[str, Any]] = None) -> str:
    """Format follow-up interval using locale templates (handles 0, 1, plural)."""
    if labels:
        if months == 0:
            return str(labels.get("interval_immediate", "immediate"))
        val = 12 if months is None else months
        tpl = labels.get("interval_singular", "{n} month") if val == 1 else labels.get("interval_plural", "{n} months")
        return str(tpl).replace("{n}", str(val))
    if months == 0:
        return "immediate"
    if months is None:
        return "12 months"
    if months == 1:
        return "1 month"
    return f"{months} months"


def get_locale_full_dict(lang: str = "en") -> dict[str, Any]:
    """Retrieve full locale dictionary from configs/locales/<lang>.json."""
    clean_lang = lang.lower().strip()
    if clean_lang in _LOCALES_CACHE:
        return _LOCALES_CACHE[clean_lang]

    repo_root = _find_repo_root()
    locale_file = repo_root / "configs" / "locales" / f"{clean_lang}.json"
    if not locale_file.exists():
        locale_file = repo_root / "configs" / "locales" / "en.json"

    try:
        data = json.loads(locale_file.read_text(encoding="utf-8"))
        _LOCALES_CACHE[clean_lang] = data
        return data
    except Exception as exc:
        logger.error("Failed to load locale file for %s: %s", clean_lang, exc)
        return {}


def get_locale_advice_template(lang: str = "en") -> dict[str, Any]:
    """Retrieve patient advice section from locale configuration."""
    return get_locale_full_dict(lang).get("patient_advice", {})


def generate_patient_advice(
    grade: Optional[int] = None,
    urgency: Optional[Urgency | str] = None,
    follow_up_interval_months: Optional[int] = None,
    is_uncertain: bool = False,
    language: str = "en",
) -> PatientAdvice:
    """Generate structured patient-facing advice using configured locale templates."""
    full_locale = get_locale_full_dict(language)
    advice_tpl = full_locale.get("patient_advice", {})
    if not advice_tpl:
        full_locale = get_locale_full_dict("en")
        advice_tpl = full_locale.get("patient_advice", {})

    interval_str = _format_interval(follow_up_interval_months, full_locale.get("labels"))

    # 1. Meaning
    meanings = advice_tpl.get("meaning", {})
    if is_uncertain or grade is None:
        meaning_text = meanings.get("uncertain", "This photo could not be assessed reliably.")
    else:
        meaning_text = meanings.get(
            str(grade),
            "No signs of diabetic retinopathy were seen in this photo."
        )

    # 2. Next Steps
    next_steps_map = advice_tpl.get("next_steps", {})
    if is_uncertain:
        steps_raw = next_steps_map.get("UNCERTAIN", [
            "Retake the photo in good light with the eye centred, if possible.",
            "A clinician will review this case.",
            "Do not rely on this result."
        ])
    else:
        urg_val = (getattr(urgency, "value", str(urgency)) if urgency else "ROUTINE").upper()
        if urg_val == "PRIORITY" and "PRIORITY" not in next_steps_map:
            urg_val = "SOON"
        steps_raw = next_steps_map.get(urg_val, next_steps_map.get("ROUTINE", []))

    interpolated_steps = [s.replace("{interval}", interval_str) for s in steps_raw]

    # 3. Warning Signs
    ws_block = advice_tpl.get("warning_signs", {})
    lead_in = ws_block.get(
        "lead_in",
        "If you notice any of these, get eye care the same day, whatever this result says."
    )
    signs = ws_block.get("signs", [
        "Sudden loss or blurring of vision.",
        "Many new floating spots or dark strings.",
        "Flashes of light.",
        "A dark curtain or shadow over part of your vision."
    ])

    # 4. Healthy Habits (Non-emergency only)
    urg_str = (getattr(urgency, "value", str(urgency)) if urgency else "ROUTINE").upper()
    if urg_str == "EMERGENCY" or grade == 4:
        healthy_habits = []
    else:
        healthy_habits = list(advice_tpl.get("healthy_habits", [
            "Keep blood sugar, blood pressure and cholesterol under control as your doctor advises.",
            "Do not smoke.",
            "Keep attending regular eye checks."
        ]))

    # 5. Footer
    footer = advice_tpl.get(
        "footer",
        "General advice. This tool supports a clinician and is not a diagnosis."
    )

    # 6. Spoken Text (Unified: Meaning + Steps + Warning signs lead-in; no habits)
    spoken_text = f"{meaning_text} {' '.join(interpolated_steps)} {lead_in}"

    return PatientAdvice(
        meaning=meaning_text,
        next_steps=interpolated_steps,
        warning_signs_lead_in=lead_in,
        warning_signs=signs,
        healthy_habits=healthy_habits,
        footer=footer,
        spoken_text=spoken_text,
        content_reviewed=advice_tpl.get("content_reviewed", False),
        review_note=advice_tpl.get("review_note", "NEEDS CLINICAL REVIEW"),
    )
