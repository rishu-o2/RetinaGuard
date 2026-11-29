"""Configuration loader for clinical rules and quality gate parameters.

Ensures that all clinical numbers are validated and loaded directly from YAML
with documented audit trails and citations.
"""

from pathlib import Path
from typing import Any, Optional
import yaml
from pydantic import BaseModel, Field

from retinaguard.core.models import CameraType, ICDRGrade, Urgency


class ICDRGradeRule(BaseModel):
    name: str
    referable: bool
    base_urgency: Urgency
    base_interval_months: int
    description: str


class PregnancyModifier(BaseModel):
    applies_to_female_only: bool = True
    min_urgency: Urgency
    max_interval_months: int
    notes: str


class HighRiskGlycemicModifier(BaseModel):
    hba1c_threshold_percent: float
    max_interval_months: int
    upgrade_urgency_if_grade_ge: int


class LongStandingDiabetesModifier(BaseModel):
    duration_years_threshold: float
    max_interval_months: int
    upgrade_urgency_if_grade_ge: int


class SightThreateningEscalationModifier(BaseModel):
    enabled: bool = True
    threshold_soon: float = Field(default=0.05, ge=0.0, le=1.0)
    target_urgency_soon: Urgency = Urgency.SOON
    max_interval_months_soon: int = 3
    threshold_urgent: float = Field(default=0.30, ge=0.0, le=1.0)
    target_urgency_urgent: Urgency = Urgency.URGENT
    max_interval_months_urgent: int = 1
    probability_threshold: Optional[float] = None
    target_urgency: Optional[Urgency] = None
    max_interval_months: Optional[int] = None
    notes: Optional[str] = None


class ModifiersConfig(BaseModel):
    pregnancy: PregnancyModifier
    high_risk_glycemic_control: HighRiskGlycemicModifier
    long_standing_diabetes: LongStandingDiabetesModifier
    sight_threatening_escalation: Optional[SightThreateningEscalationModifier] = None


class ReferableBandAbstentionConfig(BaseModel):
    enabled: bool = True
    referral_cutoff: float = Field(default=0.50, ge=0.0, le=1.0)
    lower_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    upper_threshold: float = Field(default=0.70, ge=0.0, le=1.0)
    notes: Optional[str] = None


class ConfidenceThresholdsConfig(BaseModel):
    min_acceptable_confidence: float = Field(..., ge=0.0, le=1.0)
    low_confidence_action: str
    referable_band: Optional[ReferableBandAbstentionConfig] = None


class ClinicalRulesConfig(BaseModel):
    metadata: dict[str, Any]
    icdr_grades: dict[int, ICDRGradeRule]
    modifiers: ModifiersConfig
    confidence_thresholds: ConfidenceThresholdsConfig


class CameraQualityProfile(BaseModel):
    name: str
    description: str
    min_resolution_width: int
    min_resolution_height: int
    blur_variance_threshold: float
    fov_min_area_ratio: float = 0.30
    fov_min_circularity: float = 0.60
    mean_luminance_min: float
    mean_luminance_max: float
    p5_luminance_min: float = 10.0
    p95_luminance_max: float = 245.0
    underexposure_max_ratio: float = 0.15
    overexposure_max_ratio: float = 0.08
    # Backward compatibility aliases
    underexposure_threshold: Optional[float] = None
    overexposure_threshold: Optional[float] = None
    glare_area_max_ratio: Optional[float] = None


class QualityThresholdsConfig(BaseModel):
    version: str
    profiles: dict[str, CameraQualityProfile]
    failure_messages: Optional[dict[str, Any]] = None
    rejection_behavior: Optional[dict[str, Any]] = None

    def get_profile_for_camera(self, camera_type: CameraType) -> CameraQualityProfile:
        """Fetch corresponding quality profile for tabletop vs smartphone/portable."""
        if camera_type == CameraType.SMARTPHONE_PORTABLE:
            return self.profiles["smartphone_portable"]
        return self.profiles["tabletop"]


def _find_repo_root() -> Path:
    """Locate the root of the RetinaGuard repository containing 'configs'."""
    current = Path(__file__).resolve()
    for parent in [current] + list(current.parents):
        if (parent / "configs" / "clinical_rules.yaml").exists():
            return parent
    return Path.cwd()


def load_clinical_rules(config_path: Path | str | None = None) -> ClinicalRulesConfig:
    """Load and validate clinical_rules.yaml."""
    if config_path is None:
        config_path = _find_repo_root() / "configs" / "clinical_rules.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Clinical rules config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return ClinicalRulesConfig.model_validate(data)


def load_quality_thresholds(config_path: Path | str | None = None) -> QualityThresholdsConfig:
    """Load and validate quality_thresholds.yaml."""
    if config_path is None:
        config_path = _find_repo_root() / "configs" / "quality_thresholds.yaml"
    else:
        config_path = Path(config_path)

    if not config_path.exists():
        raise FileNotFoundError(f"Quality thresholds config file not found: {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    return QualityThresholdsConfig.model_validate(data)


# ---------------------------------------------------------------------------
# Locales & Clinical Translation Review Helpers
# ---------------------------------------------------------------------------

_ALLOWED_SHARED_TOKENS = {"DR", "ICDR", "AI", "RetinaGuard", "PDF", "ID", "3D", "n/a"}


def _strip_allowed_tokens(text: str) -> str:
    """Strip placeholders, numbers, allowed technical tokens, and punctuation for completeness check."""
    import re
    cleaned = re.sub(r"\{[^}]+\}", "", text)
    cleaned = re.sub(r"\b(?:" + "|".join(re.escape(t) for t in _ALLOWED_SHARED_TOKENS) + r")\b", "", cleaned)
    cleaned = re.sub(r"[0-9\s.,:;!?()\-—–/]+", "", cleaned)
    return cleaned


def _compare_locale_tree(en_node: Any, loc_node: Any) -> bool:
    """Return True if every key in en_node exists in loc_node and differs from English."""
    if isinstance(en_node, dict):
        if not isinstance(loc_node, dict):
            return False
        for k, v in en_node.items():
            if k not in loc_node:
                return False
            if not _compare_locale_tree(v, loc_node[k]):
                return False
        return True
    if isinstance(en_node, list):
        if not isinstance(loc_node, list) or len(loc_node) == 0:
            return False
        if len(loc_node) != len(en_node):
            return False
        return all(_compare_locale_tree(e_item, l_item) for e_item, l_item in zip(en_node, loc_node))
    if isinstance(en_node, str):
        if not isinstance(loc_node, str) or not loc_node.strip():
            return False
        return _strip_allowed_tokens(loc_node) != _strip_allowed_tokens(en_node)
    return True


_TRANSLATABLE_SECTIONS = (
    "grades",
    "urgency",
    "urgency_labels",
    "urgency_headlines",
    "referral",
    "follow_up",
    "warnings",
    "headings",
    "labels",
    "ui",
)


def is_locale_complete(lang: str) -> bool:
    """Check if a locale has every key present and translated (different from English)."""
    import json
    lang_clean = lang.lower().strip()
    locales_dir = _find_repo_root() / "configs" / "locales"
    en_file = locales_dir / "en.json"
    loc_file = locales_dir / f"{lang_clean}.json"
    if not en_file.exists() or not loc_file.exists():
        return False
    try:
        en_data = json.loads(en_file.read_text(encoding="utf-8"))
        loc_data = json.loads(loc_file.read_text(encoding="utf-8"))
    except Exception:
        return False

    if lang_clean == "en":
        return all(sec in loc_data for sec in _TRANSLATABLE_SECTIONS) and "patient_advice" in loc_data

    for sec in _TRANSLATABLE_SECTIONS:
        if sec not in loc_data or not _compare_locale_tree(en_data.get(sec), loc_data.get(sec)):
            return False

    en_adv = en_data.get("patient_advice", {})
    loc_adv = loc_data.get("patient_advice", {})
    for sub in ("meaning", "next_steps", "warning_signs", "healthy_habits", "footer"):
        if sub not in loc_adv or not _compare_locale_tree(en_adv.get(sub), loc_adv.get(sub)):
            return False

    return True


def load_locale_data(lang: str) -> dict[str, Any] | None:
    """Load full locale JSON dict if it exists."""
    import json
    locale_file = _find_repo_root() / "configs" / "locales" / f"{lang.lower().strip()}.json"
    if not locale_file.exists():
        return None
    try:
        return json.loads(locale_file.read_text(encoding="utf-8"))
    except Exception:
        return None


def is_locale_reviewed(lang: str) -> bool:
    """Check if a locale file has been explicitly reviewed and signed off by a human."""
    locale_file = _find_repo_root() / "configs" / "locales" / f"{lang.lower().strip()}.json"
    if not locale_file.exists():
        return False
    try:
        import json
        data = json.loads(locale_file.read_text(encoding="utf-8"))
        return bool(
            data.get("reviewed") is True
            and data.get("reviewed_by")
            and data.get("reviewed_on")
        )
    except Exception:
        return False


def is_locale_allowed(lang: str) -> tuple[bool, bool]:
    """Determine whether a locale is allowed and whether it requires an unreviewed banner.

    A locale is accepted only when translation_complete is True AND
    (reviewed is True OR ALLOW_UNREVIEWED_LOCALES/ALLOWED_LOCALES allows it).
    """
    import os
    lang_clean = lang.lower().strip()
    if not is_locale_complete(lang_clean):
        return False, False

    reviewed = is_locale_reviewed(lang_clean)
    if reviewed:
        return True, False

    allowed_custom = os.environ.get("ALLOWED_LOCALES")
    if allowed_custom:
        custom_clean = allowed_custom.strip().lower()
        if custom_clean in ("all", "*"):
            return True, True
        custom_set = {x.strip().lower() for x in allowed_custom.split(",") if x.strip()}
        if lang_clean in custom_set:
            return True, True

    allow_unreviewed = os.environ.get("ALLOW_UNREVIEWED_LOCALES", "false").lower() in ("true", "1", "yes")
    if allow_unreviewed:
        return True, True

    return False, False


def get_allowed_locales() -> list[dict[str, Any]]:
    """Return list of allowed locale descriptors (must be translation_complete and permitted by review policy)."""
    import json
    import os
    allowed_custom = os.environ.get("ALLOWED_LOCALES")
    allow_all_custom = bool(allowed_custom and allowed_custom.strip().lower() in ("all", "*"))
    custom_set = {x.strip().lower() for x in allowed_custom.split(",") if x.strip()} if allowed_custom else set()
    allow_unreviewed = os.environ.get("ALLOW_UNREVIEWED_LOCALES", "false").lower() in ("true", "1", "yes")
    locales_dir = _find_repo_root() / "configs" / "locales"
    results = []

    if not locales_dir.exists():
        return results

    for p in sorted(locales_dir.glob("*.json")):
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            code = data.get("language", p.stem)
            name = data.get("language_name", code)
            complete = is_locale_complete(code)
            if not complete:
                continue
            reviewed = bool(
                data.get("reviewed") is True
                and data.get("reviewed_by")
                and data.get("reviewed_on")
            )
            if reviewed:
                results.append({"code": code, "name": name, "reviewed": True, "translation_complete": True})
            elif allow_all_custom or (custom_set and code in custom_set):
                results.append({"code": code, "name": name, "reviewed": False, "unreviewed": True, "translation_complete": True})
            elif allow_unreviewed:
                results.append({"code": code, "name": name, "reviewed": False, "unreviewed": True, "translation_complete": True})
        except Exception:
            continue

    return results
