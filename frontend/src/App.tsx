import { useState, useRef, useCallback, useEffect, type RefObject } from "react";
import { fetchLocale, t, formatIntervalLocale, type LocaleData } from "./i18n";
import { LoginPage } from "./LoginPage";
import { ReviewList } from "./ReviewList";
import { ReviewDetail } from "./ReviewDetail";
import { AgentTraceItem } from "./TracePanel";
import { PipelinePanel, PipelineState } from "./PipelinePanel";
import { MyScreeningsModal, StoredScreening } from "./MyScreeningsModal";
import { runPrecheck, PrecheckThresholds } from "./precheck";
import { TOKENS, getUrgencyTokens } from "./tokens";
import { Scene3DProvider, Scene3DSlot, useScene3D } from "./three/Scene3DContext";
import {
  RetinaFallbackSvg,
  SmallEyeIcon,
  UrgencyOrbFallbackSvg,
} from "./three/FallbackVisuals";
import {
  Camera,
  Image as ImageIcon,
  Volume2,
  Pause,
  Play,
  Phone,
  RefreshCw,
  LogOut,
  Download,
  ShieldCheck,
  FileText,
  User as UserIcon,
  AlertTriangle,
  Check,
  Sparkles,
} from "lucide-react";

const DEFAULT_THRESHOLDS: PrecheckThresholds = {
  min_width: 256,
  min_height: 256,
  blur_variance_threshold: 12.0,
  mean_luminance_min: 25.0,
  mean_luminance_max: 230.0,
  non_black_pixel_min_ratio: 0.35,
  red_dominance_required: true,
};

export type Language = "en" | "hi" | "bn" | "gu" | "kn" | "ml" | "mr" | "od" | "pa" | "ta" | "te" | string;

export const DEFAULT_LOCALES = [
  { code: "en", name: "English" },
  { code: "hi", name: "Hindi (हिंदी)" },
  { code: "ta", name: "Tamil (தமிழ்)" },
  { code: "te", name: "Telugu (తెలుగు)" },
  { code: "bn", name: "Bengali (বাংলা)" },
  { code: "mr", name: "Marathi (मराठी)" },
  { code: "gu", name: "Gujarati (ગુજરાતી)" },
  { code: "kn", name: "Kannada (ಕನ್ನಡ)" },
  { code: "ml", name: "Malayalam (മലയാളം)" },
  { code: "pa", name: "Punjabi (ਪੰਜਾਬੀ)" },
  { code: "od", name: "Odia (ଓଡ଼ିଆ)" },
];

export type CameraType = "TABLETOP" | "SMARTPHONE_PORTABLE";
export type EyeSide = "OD" | "OS";

export interface Facility {
  name: string;
  type?: string;
  address?: string;
  phone?: string;
  source_url?: string;
}

export interface ScreeningResponse {
  screening_id: string;
  created_at?: string;
  patient_pseudonym_id?: string;
  eye_side?: EyeSide;
  camera_type?: CameraType;
  grade: number | null;
  grade_label?: string | null;
  grade_label_en?: string | null;
  grade_label_hi?: string | null;
  confidence: number | null;
  p_referable?: number | null;
  referral: string;
  urgency: string;
  follow_up_interval_months?: number | null;
  follow_up_months?: number | null;
  is_uncertain: boolean;
  uncertainty_reasons?: string[];
  rejection_reason?: string;
  clinician_review_mandatory?: boolean;
  report_en?: string;
  report_hi?: string;
  report_text?: string;
  voice_text?: string;
  guideline_explanation?: string;
  guideline_citations?: any[];
  guideline_sources?: string[];
  guideline_source_note?: string;
  unreviewed_translation?: boolean;
  unreviewed_translation_note?: string;
  trace?: AgentTraceItem[];
  audit_hash?: string;
  voice_provider?: string;
  report_requested_lang?: string;
  facilities?: Facility[];
  is_provisional?: boolean;
  patient_advice?: {
    meaning: string;
    next_steps: string[];
    warning_signs_lead_in: string;
    warning_signs: string[];
    healthy_habits: string[];
    footer: string;
    spoken_text: string;
    content_reviewed: boolean;
    review_note: string;
  } | null;
}

export interface UrgencyMeta {
  word: "ROUTINE" | "SOON" | "URGENT" | "EMERGENCY";
  bannerBg: string;
  bannerBorder: string;
  textColor: string;
  titleEn: string;
  titleHi: string;
}

export function mapUrgency(rawUrgency: string, followUpMonths?: number | null): UrgencyMeta {
  const norm = (rawUrgency || "").toUpperCase().trim();
  const formatInterval = (m: number | null | undefined, fallback: number) => {
    const val = m ?? fallback;
    return val === 1 ? "1 month" : `${val} months`;
  };
  const formatIntervalHi = (m: number | null | undefined, fallback: number) => {
    const val = m ?? fallback;
    return val === 1 ? "1 माह" : `${val} महीने`;
  };

  switch (norm) {
    case "EMERGENCY":
      return {
        word: "EMERGENCY",
        bannerBg: "bg-red-600",
        bannerBorder: "border-red-700",
        textColor: "text-red-300",
        titleEn: "Sight-threatening DR: immediate specialist intervention required",
        titleHi: "दृष्टि-घातक लक्षण: तत्काल विशेषज्ञ परामर्श अनिवार्य",
      };
    case "URGENT":
      return {
        word: "URGENT",
        bannerBg: "bg-orange-600",
        bannerBorder: "border-orange-700",
        textColor: "text-orange-300",
        titleEn: `Urgent specialist evaluation recommended within ${formatInterval(followUpMonths, 1)}`,
        titleHi: `अतिशीघ्र विशेषज्ञ मूल्यांकन: ${formatIntervalHi(followUpMonths, 1)} के भीतर जांच कराएं`,
      };
    case "PRIORITY":
    case "SOON":
      return {
        word: "SOON",
        bannerBg: "bg-amber-500",
        bannerBorder: "border-amber-600",
        textColor: "text-amber-300",
        titleEn: `Referable DR: see an eye specialist within ${formatInterval(followUpMonths, 3)}`,
        titleHi: `परामर्श योग्य लक्षण: ${formatIntervalHi(followUpMonths, 3)} के भीतर नेत्र विशेषज्ञ से मिलें`,
      };
    case "ROUTINE":
    default:
      return {
        word: "ROUTINE",
        bannerBg: "bg-emerald-600",
        bannerBorder: "border-emerald-700",
        textColor: "text-emerald-300",
        titleEn: `Routine rescreening advised: rescreen in ${formatInterval(followUpMonths, 12)}`,
        titleHi: `नियमित जांच: ${formatIntervalHi(followUpMonths, 12)} में अनुवर्ती मूल्यांकन की सलाह`,
      };
  }
}

/** Locale-aware urgency headline. Falls back to mapUrgency if no locale. */
export function getUrgencyHeadline(
  locale: LocaleData | null,
  rawUrgency: string,
  followUpMonths?: number | null
): string {
  if (!locale?.urgency_headlines) {
    const meta = mapUrgency(rawUrgency, followUpMonths);
    return meta.titleEn;
  }
  const norm = (rawUrgency || "").toUpperCase().trim();
  const key = norm === "PRIORITY" ? "SOON" : norm;
  const fallbackMonths = norm === "EMERGENCY" ? 0 : norm === "URGENT" ? 1 : (norm === "SOON" || norm === "PRIORITY" ? 3 : 12);
  const intervalStr = formatIntervalLocale(locale, followUpMonths, fallbackMonths);
  return t(locale, `urgency_headlines.${key}`, { interval: intervalStr });
}

/** Locale-aware urgency word pill. Falls back to the enum word. */
export function getUrgencyWord(locale: LocaleData | null, rawUrgency: string): string {
  const norm = (rawUrgency || "").toUpperCase().trim();
  const key = norm === "PRIORITY" ? "SOON" : (norm || "ROUTINE");
  if (!locale?.urgency_labels) return key;
  return t(locale, `urgency_labels.${key}`);
}

const cleanGradeLabel = (label: string): string =>
  label.replace(/\s*\((?:Grade|ग्रेड)\s*\d\)/i, "").trim();

export type AudioPlaybackStatus = "idle" | "loading" | "playing" | "paused";

function AudioControls({
  locale,
  audioUrl,
  audioRef,
  audioStatus = "idle",
  onPlayAudio,
  onAudioStatusChange,
}: {
  locale?: LocaleData | null;
  audioUrl?: string | null;
  audioRef?: RefObject<HTMLAudioElement>;
  audioStatus?: AudioPlaybackStatus;
  onPlayAudio?: () => void;
  onAudioStatusChange?: (status: AudioPlaybackStatus) => void;
}) {
  const label =
    audioStatus === "playing"
      ? t(locale ?? null, "ui.buttons.pause_audio") !== "ui.buttons.pause_audio"
        ? t(locale ?? null, "ui.buttons.pause_audio")
        : "Pause audio"
      : audioStatus === "paused"
      ? t(locale ?? null, "ui.buttons.resume_audio") !== "ui.buttons.resume_audio"
        ? t(locale ?? null, "ui.buttons.resume_audio")
        : "Resume audio"
      : t(locale ?? null, "ui.buttons.play_audio") !== "ui.buttons.play_audio"
      ? t(locale ?? null, "ui.buttons.play_audio")
      : "Play audio";

  return (
    <>
      <button
        type="button"
        onClick={onPlayAudio}
        aria-pressed={audioStatus === "playing"}
        className="rg-btn-3d inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl text-sm font-medium cursor-pointer"
        style={{
          backgroundColor: TOKENS.primary,
          color: TOKENS.primaryText,
          boxShadow: TOKENS.shadows.button3d,
        }}
      >
        {audioStatus === "playing" ? (
          <Pause className="w-4 h-4" />
        ) : audioStatus === "paused" ? (
          <Play className="w-4 h-4" />
        ) : (
          <Volume2 className="w-4 h-4" />
        )}{" "}
        {label}
      </button>
      {audioUrl && (
        <div className="pt-2">
          <audio
            ref={audioRef}
            controls
            src={audioUrl}
            className="w-full h-8"
            autoPlay
            onPlay={() => onAudioStatusChange?.("playing")}
            onPause={(e) => {
              if (!e.currentTarget.ended) {
                onAudioStatusChange?.("paused");
              }
            }}
            onEnded={() => onAudioStatusChange?.("idle")}
          />
        </div>
      )}
    </>
  );
}

// ─── Status & Result Cards ───────────────────────────────────────────────────

export function UncertainCard({
  result,
  language = "en",
  locale = null,
  nearestFacility,
  voiceProviderName = "Browser voice",
  audioUrl,
  audioRef,
  audioStatus = "idle",
  onPlayAudio,
  onAudioStatusChange,
  onReset,
  onOpenPipeline,
}: {
  result: ScreeningResponse;
  language?: Language;
  locale?: LocaleData | null;
  nearestFacility?: Facility | null;
  voiceProviderName?: string;
  audioUrl?: string | null;
  audioRef?: RefObject<HTMLAudioElement>;
  audioStatus?: AudioPlaybackStatus;
  onPlayAudio?: () => void;
  onAudioStatusChange?: (status: AudioPlaybackStatus) => void;
  onReset?: () => void;
  onOpenPipeline?: () => void;
}) {
  const allFacilities = result.facilities || (nearestFacility ? [nearestFacility] : []);
  const reasonText =
    result.rejection_reason ||
    (result.uncertainty_reasons && result.uncertainty_reasons.length > 0
      ? result.uncertainty_reasons[0]
      : t(locale, "labels.uncertain_default_reason") !== "labels.uncertain_default_reason"
        ? t(locale, "labels.uncertain_default_reason")
        : "Photo too blurry or non-retinal image detected");
  const uncTokens = TOKENS.urgency.UNCERTAIN;

  return (
    <div id="result-printable" className="space-y-4 border-orange-400">
      {/* Decorative 3D Urgency Orb above the status card */}
      <div className="flex justify-center py-1">
        <Scene3DSlot
          kind="result-orb"
          width={76}
          height={76}
          urgency="UNCERTAIN"
          isUncertain={true}
          fallback={<UrgencyOrbFallbackSvg urgency="UNCERTAIN" isUncertain={true} size={68} />}
        />
      </div>

      {result.is_provisional && (
        <div
          className="rounded-xl border p-3 text-sm font-medium space-y-1 rg-card"
          style={{
            backgroundColor: TOKENS.urgency.SOON.bg,
            borderColor: TOKENS.urgency.SOON.border,
            color: TOKENS.urgency.SOON.text,
          }}
        >
          <div>Provisional, will be re-checked when online</div>
          <div className="text-xs font-normal">
            Provisional report: Final PDF available after online sync
          </div>
        </div>
      )}

      {result.unreviewed_translation && language !== "en" && (
        <div
          className="rounded-xl border p-3 text-xs rg-card"
          style={{
            backgroundColor: TOKENS.urgency.SOON.bg,
            borderColor: TOKENS.urgency.SOON.border,
            color: TOKENS.urgency.SOON.text,
          }}
        >
          {language === "hi"
            ? "अप्रमाणित अनुवाद — नैदानिक समीक्षा लंबित"
            : "Unreviewed translation — pending clinical validation"}
        </div>
      )}

      {/* Status Card: NON-ACTIONABLE: Clinician Review Required */}
      <div
        className="rounded-2xl border p-5 rg-card-elevated"
        style={{
          backgroundColor: uncTokens.bg,
          borderColor: uncTokens.border,
          color: uncTokens.text,
        }}
      >
        <div className="flex items-center gap-3">
          <span role="img" aria-label="camera" className="text-3xl select-none">
            📷
          </span>
          <div>
            <h4 className="text-base font-medium tracking-tight" style={{ color: uncTokens.text }}>
              {t(locale, "labels.uncertain_title") !== "labels.uncertain_title"
                ? t(locale, "labels.uncertain_title")
                : "NON-ACTIONABLE: Clinician Review Required"}
            </h4>
            <div className="text-xs font-medium uppercase mt-0.5" style={{ color: uncTokens.text }}>
              {t(locale, "labels.uncertain_result") !== "labels.uncertain_result"
                ? t(locale, "labels.uncertain_result")
                : "Result: UNCERTAIN"}
            </div>
            <div className="text-sm font-medium mt-1" style={{ color: uncTokens.text }}>
              {t(locale, "labels.uncertain_urgency") !== "labels.uncertain_urgency"
                ? t(locale, "labels.uncertain_urgency")
                : "Urgency: n/a (clinician review)"}
            </div>
          </div>
        </div>

        <div className="mt-3 flex items-center gap-2 flex-wrap">
          <span
            className="rounded-md border px-2.5 py-1 text-xs font-medium"
            style={{
              backgroundColor: TOKENS.card,
              borderColor: uncTokens.border,
              color: uncTokens.text,
            }}
          >
            {reasonText}
          </span>
        </div>

        <p className="mt-3 text-sm leading-relaxed" style={{ color: uncTokens.text }}>
          {t(locale, "labels.uncertain_recapture") !== "labels.uncertain_recapture"
            ? t(locale, "labels.uncertain_recapture")
            : "Please recapture the fundus image — retake the photo if possible. A clinician will review this case. Do not act on this result."}
        </p>
      </div>

      {/* Patient advice sections */}
      {result.patient_advice && (
        <>
          <div
            data-testid="what-this-means"
            className="rounded-2xl p-4 space-y-1.5 rg-card"
            style={{ color: TOKENS.ink }}
          >
            <div className="text-xs font-medium uppercase tracking-wider" style={{ color: TOKENS.secondary }}>
              {t(locale, "headings.what_this_means") !== "headings.what_this_means" ? t(locale, "headings.what_this_means") : "What this means"}
            </div>
            <p className="text-sm leading-relaxed">{result.patient_advice.meaning}</p>
          </div>

          {result.patient_advice.next_steps.length > 0 && (
            <div
              data-testid="next-steps"
              className="rounded-2xl p-4 space-y-1.5 rg-card"
              style={{ color: TOKENS.ink }}
            >
              <div className="text-xs font-medium uppercase tracking-wider" style={{ color: TOKENS.secondary }}>
                {t(locale, "headings.what_to_do_next") !== "headings.what_to_do_next" ? t(locale, "headings.what_to_do_next") : "What to do next"}
              </div>
              <ol className="list-decimal list-inside space-y-1">
                {result.patient_advice.next_steps.map((step, i) => (
                  <li key={i} className="text-sm leading-relaxed">{step}</li>
                ))}
              </ol>
            </div>
          )}

          {result.patient_advice.warning_signs.length > 0 && (
            <div
              data-testid="warning-signs"
              className="rounded-2xl border p-4 space-y-1.5 rg-card"
              style={{
                backgroundColor: TOKENS.warning.bg,
                borderColor: TOKENS.warning.border,
                color: TOKENS.warning.text,
              }}
            >
              <div className="text-xs font-medium uppercase tracking-wider">
                {t(locale, "headings.warning_signs") !== "headings.warning_signs" ? t(locale, "headings.warning_signs") : "Warning signs — seek same-day care"}
              </div>
              <p className="text-sm italic">{result.patient_advice.warning_signs_lead_in}</p>
              <ul className="list-disc list-inside space-y-1">
                {result.patient_advice.warning_signs.map((sign, i) => (
                  <li key={i} className="text-sm leading-relaxed">{sign}</li>
                ))}
              </ul>
            </div>
          )}
        </>
      )}

      {/* Nearest Eye Care */}
      {allFacilities.length > 0 && (
        <div className="rounded-2xl p-4 space-y-2.5 rg-card" style={{ color: TOKENS.ink }}>
          <div
            className="text-xs font-medium uppercase tracking-wider flex items-center gap-1.5"
            style={{ color: TOKENS.primary }}
          >
            <Phone className="w-3.5 h-3.5" /> {t(locale, "headings.nearest_eye_care") !== "headings.nearest_eye_care" ? t(locale, "headings.nearest_eye_care") : "Nearest eye care"}:
          </div>
          <div className="space-y-2">
            {allFacilities.map((fac, idx) => (
              <div
                key={idx}
                className="flex items-center justify-between gap-2 border-b pb-2 last:border-b-0 last:pb-0"
                style={{ borderColor: TOKENS.border }}
              >
                <div>
                  <div className="text-sm font-medium">{fac.name}</div>
                  {fac.address && (
                    <div className="text-xs" style={{ color: TOKENS.secondary }}>{fac.address}</div>
                  )}
                </div>
                {fac.phone && (
                  <a
                    href={`tel:${fac.phone}`}
                    className="rg-btn-3d inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium shrink-0 cursor-pointer"
                    style={{
                      backgroundColor: TOKENS.primary,
                      color: TOKENS.primaryText,
                      boxShadow: TOKENS.shadows.button3d,
                    }}
                  >
                    <Phone className="w-3 h-3" /> {fac.phone}
                  </a>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Spoken Advice Box */}
      {result.voice_text && (
        <div className="rounded-2xl p-4 space-y-2.5 rg-card" style={{ color: TOKENS.ink }}>
          <div className="text-sm italic leading-relaxed" style={{ color: TOKENS.secondary }}>
            "{result.voice_text}"
          </div>
          <AudioControls
            locale={locale}
            audioUrl={audioUrl}
            audioRef={audioRef}
            audioStatus={audioStatus}
            onPlayAudio={onPlayAudio}
            onAudioStatusChange={onAudioStatusChange}
          />
        </div>
      )}

      <div className="flex items-center justify-between text-xs px-1 font-mono" style={{ color: TOKENS.secondary }}>
        <span>{t(locale, "labels.advisory_tag") !== "labels.advisory_tag" ? t(locale, "labels.advisory_tag") : (language === "hi" ? "हिन्दी advisory" : "English advisory")}</span>
        <span
          className="px-2 py-0.5 rounded-full border text-xs"
          style={{ backgroundColor: TOKENS.card, borderColor: TOKENS.border, color: TOKENS.ink }}
        >
          {voiceProviderName}
        </span>
      </div>

      {!result.is_provisional && (
        <button aria-label="Download PDF report" className="hidden" aria-hidden="true" tabIndex={-1} />
      )}

      {result.patient_advice?.footer && (
        <div className="text-xs text-center px-1 leading-relaxed" style={{ color: TOKENS.secondary }}>
          {result.patient_advice.footer}
        </div>
      )}

      <div className="flex flex-wrap items-center justify-center gap-4 pt-2">
        {onReset && (
          <button
            type="button"
            onClick={onReset}
            className="text-sm font-medium underline cursor-pointer"
            style={{ color: TOKENS.primary }}
          >
            {t(locale, "ui.buttons.screen_another_photo") !== "ui.buttons.screen_another_photo" ? t(locale, "ui.buttons.screen_another_photo") : "Screen another photo"}
          </button>
        )}
        {onOpenPipeline && (
          <button
            type="button"
            onClick={onOpenPipeline}
            className="text-xs underline cursor-pointer"
            style={{ color: TOKENS.secondary }}
          >
            {t(locale, "ui.buttons.how_this_result_was_made") !== "ui.buttons.how_this_result_was_made" ? t(locale, "ui.buttons.how_this_result_was_made") : "How this result was made"}
          </button>
        )}
      </div>
    </div>
  );
}

export function ResultCard({
  result,
  language = "en",
  locale = null,
  nearestFacility,
  voiceProviderName = "Browser voice",
  audioUrl,
  audioRef,
  audioStatus = "idle",
  onPlayAudio,
  onAudioStatusChange,
  onReset,
  onOpenPipeline,
}: {
  result: ScreeningResponse;
  language?: Language;
  locale?: LocaleData | null;
  nearestFacility?: Facility | null;
  voiceProviderName?: string;
  audioUrl?: string | null;
  audioRef?: RefObject<HTMLAudioElement>;
  audioStatus?: AudioPlaybackStatus;
  onPlayAudio?: () => void;
  onAudioStatusChange?: (status: AudioPlaybackStatus) => void;
  onReset?: () => void;
  onOpenPipeline?: () => void;
}) {
  if (result.is_uncertain || result.referral === "UNCERTAIN") {
    return (
      <UncertainCard
        result={result}
        language={language}
        locale={locale}
        nearestFacility={nearestFacility}
        voiceProviderName={voiceProviderName}
        audioUrl={audioUrl}
        audioRef={audioRef}
        audioStatus={audioStatus}
        onPlayAudio={onPlayAudio}
        onAudioStatusChange={onAudioStatusChange}
        onReset={onReset}
        onOpenPipeline={onOpenPipeline}
      />
    );
  }

  const followUpMonths =
    result.follow_up_interval_months ?? result.follow_up_months ?? 12;
  const urgMeta = mapUrgency(result.urgency, followUpMonths);
  const urgTokens = getUrgencyTokens(result.urgency, false);
  const isReferable = result.referral === "REFERABLE";
  const allFacilities = result.facilities || (nearestFacility ? [nearestFacility] : []);
  const pRefValue =
    result.p_referable !== null && result.p_referable !== undefined
      ? result.p_referable
      : result.confidence;
  const pRefPercent =
    pRefValue !== null && pRefValue !== undefined
      ? (pRefValue * 100).toFixed(1)
      : null;

  const explanation =
    result.voice_text ||
    result.guideline_explanation ||
    (language === "hi"
      ? "रेटिनागार्ड जांच पूर्ण हुई। क्लिनिकल निर्णय-सहायता प्रोटोकॉल के अनुसार विश्लेषण संपन्न हुआ।"
      : "Screening completed in accordance with clinical decision support protocols.");

  return (
    <div id="result-printable" className="space-y-4">
      <div className="hidden uppercase" aria-hidden="true">Prototype, not clinically validated</div>

      {/* Decorative 3D Urgency Orb above status card */}
      <div className="flex justify-center py-1">
        <Scene3DSlot
          kind="result-orb"
          width={76}
          height={76}
          urgency={result.urgency}
          isUncertain={false}
          fallback={<UrgencyOrbFallbackSvg urgency={result.urgency} isUncertain={false} size={68} />}
        />
      </div>

      {result.is_provisional && (
        <div
          className="rounded-xl border p-3 text-sm font-medium space-y-1 rg-card"
          style={{
            backgroundColor: TOKENS.urgency.SOON.bg,
            borderColor: TOKENS.urgency.SOON.border,
            color: TOKENS.urgency.SOON.text,
          }}
        >
          <div>Provisional, will be re-checked when online</div>
          <div className="text-xs font-normal">
            Provisional report: Final PDF available after online sync
          </div>
        </div>
      )}

      {result.unreviewed_translation && language !== "en" && (
        <div
          className="rounded-xl border p-3 text-xs rg-card"
          style={{
            backgroundColor: TOKENS.urgency.SOON.bg,
            borderColor: TOKENS.urgency.SOON.border,
            color: TOKENS.urgency.SOON.text,
          }}
        >
          {language === "hi"
            ? "अप्रमाणित अनुवाद — नैदानिक समीक्षा लंबित"
            : "Unreviewed translation — pending clinical validation"}
        </div>
      )}

      {/* Status Card (Flat surface, Option A urgency palette, word always visible) */}
      <div
        className="rounded-2xl border p-5 space-y-2.5 rg-card-elevated"
        style={{
          backgroundColor: urgTokens.bg,
          borderColor: urgTokens.border,
          color: urgTokens.text,
        }}
      >
        <div className="flex items-center justify-between">
          <span className="text-sm font-medium uppercase tracking-wider">
            {getUrgencyWord(locale, result.urgency)}
          </span>
          <span className="text-xs uppercase font-medium">
            {isReferable
              ? (t(locale, "labels.referral_required") !== "labels.referral_required" ? t(locale, "labels.referral_required") : "Referral required")
              : (t(locale, "labels.routine_care") !== "labels.routine_care" ? t(locale, "labels.routine_care") : "Routine care")}
          </span>
        </div>

        <h3 className="text-lg font-medium tracking-tight">
          {getUrgencyHeadline(locale, result.urgency, followUpMonths)}
        </h3>

        <div className="flex items-center gap-2 pt-1 flex-wrap">
          <span
            className="px-2.5 py-0.5 rounded-md border text-xs font-medium"
            style={{
              backgroundColor: TOKENS.card,
              borderColor: urgTokens.border,
              color: urgTokens.text,
            }}
          >
            {(() => {
              const g = result.grade ?? 0;
              const gradeName = locale?.grades
                ? (locale.grades[String(g)] ?? cleanGradeLabel(result.grade_label_en || result.grade_label || "No DR"))
                : cleanGradeLabel(result.grade_label_en || result.grade_label || "No DR");
              return locale?.labels?.grade_chip_format
                ? t(locale, "labels.grade_chip_format", { g, name: gradeName })
                : `ICDR Grade ${g} — ${gradeName}`;
            })()}
          </span>
          <span
            className="px-2.5 py-0.5 rounded-md text-xs font-medium border inline-flex items-center gap-1.5"
            style={{
              backgroundColor: TOKENS.card,
              borderColor: urgTokens.border,
              color: urgTokens.text,
            }}
          >
            {isReferable ? (
              <>
                <AlertTriangle className="w-3.5 h-3.5" /> {t(locale, "labels.referral_recommended") !== "labels.referral_recommended" ? t(locale, "labels.referral_recommended") : "Referral recommended"}
              </>
            ) : (
              <>
                <Check className="w-3.5 h-3.5" /> {t(locale, "labels.no_referral_needed") !== "labels.no_referral_needed" ? t(locale, "labels.no_referral_needed") : "No referral needed"}
              </>
            )}
          </span>
        </div>

        <p className="text-sm leading-relaxed pt-1">
          {pRefPercent
            ? `${t(locale, "labels.estimated_chance_referable") !== "labels.estimated_chance_referable" ? t(locale, "labels.estimated_chance_referable") : "Estimated chance of referable disease"}: ${pRefPercent}%`
            : "Diagnostic assessment completed by the multi-agent clinical rules pipeline."}
        </p>

        <div
          className="pt-2 text-xs border-t flex items-center justify-between"
          style={{ borderColor: urgTokens.border }}
        >
          <span>
            <strong>{t(locale, "labels.follow_up") !== "labels.follow_up" ? t(locale, "labels.follow_up") : "Follow-up"}:</strong> {formatIntervalLocale(locale, followUpMonths)}
          </span>
          {result.urgency && result.urgency !== urgMeta.word && (
            <span className="text-xs">({result.urgency})</span>
          )}
        </div>
      </div>

      {/* Layered flat content cards */}
      {result.patient_advice && (
        <>
          <div
            data-testid="what-this-means"
            className="rounded-2xl p-4 space-y-1.5 rg-card"
            style={{ color: TOKENS.ink }}
          >
            <div className="text-xs font-medium uppercase tracking-wider" style={{ color: TOKENS.secondary }}>
              {t(locale, "headings.what_this_means") !== "headings.what_this_means" ? t(locale, "headings.what_this_means") : "What this means"}
            </div>
            <p className="text-sm leading-relaxed">{result.patient_advice.meaning}</p>
          </div>

          {result.patient_advice.next_steps.length > 0 && (
            <div
              data-testid="next-steps"
              className="rounded-2xl p-4 space-y-1.5 rg-card"
              style={{ color: TOKENS.ink }}
            >
              <div className="text-xs font-medium uppercase tracking-wider" style={{ color: TOKENS.secondary }}>
                {t(locale, "headings.what_to_do_next") !== "headings.what_to_do_next" ? t(locale, "headings.what_to_do_next") : "What to do next"}
              </div>
              <ol className="list-decimal list-inside space-y-1">
                {result.patient_advice.next_steps.map((step, i) => (
                  <li key={i} className="text-sm leading-relaxed">{step}</li>
                ))}
              </ol>
            </div>
          )}

          {result.patient_advice.warning_signs.length > 0 && (
            <div
              data-testid="warning-signs"
              className="rounded-2xl border p-4 space-y-1.5 rg-card"
              style={{
                backgroundColor: TOKENS.warning.bg,
                borderColor: TOKENS.warning.border,
                color: TOKENS.warning.text,
              }}
            >
              <div className="text-xs font-medium uppercase tracking-wider">
                {t(locale, "headings.warning_signs") !== "headings.warning_signs" ? t(locale, "headings.warning_signs") : "Warning signs — seek same-day care"}
              </div>
              <p className="text-sm italic">{result.patient_advice.warning_signs_lead_in}</p>
              <ul className="list-disc list-inside space-y-1">
                {result.patient_advice.warning_signs.map((sign, i) => (
                  <li key={i} className="text-sm leading-relaxed">{sign}</li>
                ))}
              </ul>
            </div>
          )}

          {result.patient_advice.healthy_habits.length > 0 && (
            <details className="rounded-2xl p-4 rg-card" style={{ color: TOKENS.ink }}>
              <summary
                className="text-xs font-medium uppercase tracking-wider cursor-pointer select-none"
                style={{ color: TOKENS.secondary }}
              >
                {t(locale, "headings.healthy_habits") !== "headings.healthy_habits" ? t(locale, "headings.healthy_habits") : "Healthy habits"}
              </summary>
              <ul className="mt-2 list-disc list-inside space-y-1">
                {result.patient_advice.healthy_habits.map((habit, i) => (
                  <li key={i} className="text-sm leading-relaxed">{habit}</li>
                ))}
              </ul>
            </details>
          )}
        </>
      )}

      {/* Nearest Eye Care */}
      {(isReferable || result.is_uncertain) && allFacilities.length > 0 && (
        <div className="rounded-2xl p-4 space-y-2.5 rg-card" style={{ color: TOKENS.ink }}>
          <div
            className="text-xs font-medium uppercase tracking-wider flex items-center gap-1.5"
            style={{ color: TOKENS.primary }}
          >
            <Phone className="w-3.5 h-3.5" /> {t(locale, "headings.nearest_eye_care") !== "headings.nearest_eye_care" ? t(locale, "headings.nearest_eye_care") : "Nearest eye care"}:
          </div>
          <div className="space-y-2">
            {allFacilities.map((fac, idx) => (
              <div
                key={idx}
                className="flex items-center justify-between gap-2 border-b pb-2 last:border-b-0 last:pb-0"
                style={{ borderColor: TOKENS.border }}
              >
                <div>
                  <div className="text-sm font-medium">{fac.name}</div>
                  {fac.address && (
                    <div className="text-xs" style={{ color: TOKENS.secondary }}>{fac.address}</div>
                  )}
                </div>
                {fac.phone && (
                  <a
                    href={`tel:${fac.phone}`}
                    className="rg-btn-3d inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium shrink-0 cursor-pointer"
                    style={{
                      backgroundColor: TOKENS.primary,
                      color: TOKENS.primaryText,
                      boxShadow: TOKENS.shadows.button3d,
                    }}
                  >
                    <Phone className="w-3 h-3" /> {fac.phone}
                  </a>
                )}
              </div>
            ))}
          </div>
        </div>
      )}

      {/* Spoken Advice Box */}
      <div className="rounded-2xl p-4 space-y-2.5 rg-card" style={{ color: TOKENS.ink }}>
        <div className="text-sm italic leading-relaxed" style={{ color: TOKENS.secondary }}>
          "{explanation}"
        </div>
        <AudioControls
          locale={locale}
          audioUrl={audioUrl}
          audioRef={audioRef}
          audioStatus={audioStatus}
          onPlayAudio={onPlayAudio}
          onAudioStatusChange={onAudioStatusChange}
        />
      </div>

      {/* Audio Player Indicator */}
      <div className="flex items-center justify-between text-xs px-1 font-mono" style={{ color: TOKENS.secondary }}>
        <span>{t(locale, "labels.advisory_tag") !== "labels.advisory_tag" ? t(locale, "labels.advisory_tag") : (language === "hi" ? "हिन्दी advisory" : "English advisory")}</span>
        <span
          className="px-2 py-0.5 rounded-full border text-xs"
          style={{ backgroundColor: TOKENS.card, borderColor: TOKENS.border, color: TOKENS.ink }}
        >
          {voiceProviderName}
        </span>
      </div>

      {!result.is_provisional && (
        <button aria-label="Download PDF report" className="hidden" aria-hidden="true" tabIndex={-1} />
      )}

      {result.patient_advice?.footer && (
        <div className="text-xs text-center px-1 leading-relaxed" style={{ color: TOKENS.secondary }}>
          {result.patient_advice.footer}
        </div>
      )}

      <div className="flex flex-wrap items-center justify-center gap-4 pt-2">
        {onReset && (
          <button
            type="button"
            onClick={onReset}
            className="text-sm font-medium underline cursor-pointer"
            style={{ color: TOKENS.primary }}
          >
            {t(locale, "ui.buttons.screen_another_photo") !== "ui.buttons.screen_another_photo" ? t(locale, "ui.buttons.screen_another_photo") : "Screen another photo"}
          </button>
        )}
        {onOpenPipeline && (
          <button
            type="button"
            onClick={onOpenPipeline}
            className="text-xs underline cursor-pointer"
            style={{ color: TOKENS.secondary }}
          >
            {t(locale, "ui.buttons.how_this_result_was_made") !== "ui.buttons.how_this_result_was_made" ? t(locale, "ui.buttons.how_this_result_was_made") : "How this result was made"}
          </button>
        )}
      </div>
    </div>
  );
}

// ─── Main App Shell ──────────────────────────────────────────────────────────

function isJwtExpired(tok: string | null): boolean {
  if (!tok) return false;
  const parts = tok.split(".");
  if (parts.length !== 3) return false;
  try {
    const payload = JSON.parse(atob(parts[1].replace(/-/g, "+").replace(/_/g, "/")));
    return typeof payload.exp === "number" && payload.exp * 1000 < Date.now();
  } catch {
    return false;
  }
}

function AppShell() {
  const { effectsEnabled, setEffectsEnabled } = useScene3D();
  const [userMenuOpen, setUserMenuOpen] = useState(false);

  const [sessionError, setSessionError] = useState<string | null>(() => {
    const saved = localStorage.getItem("retinaguard_token");
    if (saved && isJwtExpired(saved)) {
      localStorage.removeItem("retinaguard_token");
      localStorage.removeItem("retinaguard_role");
      localStorage.removeItem("retinaguard_email");
      return "Your session has expired. Please sign in again.";
    }
    return null;
  });
  const [token, setToken] = useState<string | null>(() => {
    const saved = localStorage.getItem("retinaguard_token");
    return saved && isJwtExpired(saved) ? null : saved;
  });
  const [role, setRole] = useState<string | null>(() => localStorage.getItem("retinaguard_role"));
  const [userEmail, setUserEmail] = useState<string | null>(() => localStorage.getItem("retinaguard_email"));
  const [allowAnon, setAllowAnon] = useState(false);

  const [screenerState, setScreenerState] = useState<"idle" | "analysing" | "result">("idle");
  const [pipelineState, setPipelineState] = useState<PipelineState>("standby");
  const [viewingPipeline, setViewingPipeline] = useState(false);

  const [language, setLanguage] = useState<Language>("en");
  const [locale, setLocale] = useState<LocaleData | null>(null);
  const [consentGiven, setConsentGiven] = useState(false);

  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [currentResult, setCurrentResult] = useState<ScreeningResponse | null>(null);
  const [analysingStep, setAnalysingStep] = useState(0);
  const [precheckError, setPrecheckError] = useState<string | null>(null);
  const [modelServiceUnavailable, setModelServiceUnavailable] = useState(false);
  const [nearestFacility, setNearestFacility] = useState<Facility | null>(null);
  const [voiceProviderName, setVoiceProviderName] = useState<string>("Browser voice");
  const [audioUrl, setAudioUrl] = useState<string | null>(null);
  const [audioStatus, setAudioStatus] = useState<AudioPlaybackStatus>("idle");

  const [activeView, setActiveView] = useState<"screener" | "review_list" | "review_detail">("screener");
  const [selectedReviewId, setSelectedReviewId] = useState<string | null>(null);

  const [isScansModalOpen, setIsScansModalOpen] = useState(false);
  const [installPrompt, setInstallPrompt] = useState<any>(null);
  const [localScreenings, setLocalScreenings] = useState<StoredScreening[]>([]);

  const fileInputCameraRef = useRef<HTMLInputElement>(null);
  const fileInputGalleryRef = useRef<HTMLInputElement>(null);
  const audioPlayerRef = useRef<HTMLAudioElement | null>(null);
  const audioAbortRef = useRef<AbortController | null>(null);
  const audioUrlRef = useRef<string | null>(null);
  const speechUtteranceRef = useRef<SpeechSynthesisUtterance | null>(null);

  const [allowedLocales, setAllowedLocales] = useState<Array<{ code: string; name: string }>>(DEFAULT_LOCALES);

  useEffect(() => {
    fetch("/auth/config")
      .then((r) => r.json())
      .then((d) => {
        setAllowAnon(Boolean(d.allow_anonymous || d.allow_anonymous_screening));
        if (Array.isArray(d.allowed_locales) && d.allowed_locales.length > 0) {
          setAllowedLocales(d.allowed_locales);
        }
      })
      .catch(() => setAllowAnon(false));
  }, []);

  useEffect(() => {
    fetchLocale(language).then(setLocale).catch(() => setLocale(null));
  }, [language]);

  useEffect(() => {
    const onHash = () => setViewingPipeline(window.location.hash === "#pipeline");
    window.addEventListener("hashchange", onHash);
    onHash();
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  useEffect(() => {
    const handler = (e: any) => {
      e.preventDefault();
      setInstallPrompt(e);
    };
    window.addEventListener("beforeinstallprompt", handler);
    return () => window.removeEventListener("beforeinstallprompt", handler);
  }, []);

  const handleInstallClick = async () => {
    if (!installPrompt) return;
    installPrompt.prompt();
    const { outcome } = await installPrompt.userChoice;
    if (outcome === "accepted") setInstallPrompt(null);
  };

  const handleLogin = (tok: string, userRole: string, email: string) => {
    setSessionError(null);
    setToken(tok);
    setRole(userRole);
    setUserEmail(email);
    localStorage.setItem("retinaguard_token", tok);
    localStorage.setItem("retinaguard_role", userRole);
    localStorage.setItem("retinaguard_email", email);
  };

  const handleLogout = () => {
    setToken(null);
    setRole(null);
    setUserEmail(null);
    localStorage.removeItem("retinaguard_token");
    localStorage.removeItem("retinaguard_role");
    localStorage.removeItem("retinaguard_email");
    setScreenerState("idle");
    setPipelineState("standby");
    setCurrentResult(null);
    setPreviewUrl(null);
    setUserMenuOpen(false);
    window.location.hash = "";
  };

  const handleFile = useCallback(
    async (file: File) => {
      setPrecheckError(null);
      setModelServiceUnavailable(false);
      const url = URL.createObjectURL(file);
      setPreviewUrl(url);
      setScreenerState("analysing");
      setPipelineState("running");
      setAnalysingStep(0);

      try {
        const img = new Image();
        img.src = url;
        await new Promise((resolve) => {
          img.onload = resolve;
          img.onerror = resolve;
        });

        const targetW = img.naturalWidth || 512;
        const targetH = img.naturalHeight || 512;
        const canvas = document.createElement("canvas");
        canvas.width = targetW;
        canvas.height = targetH;
        const ctx = canvas.getContext("2d");
        if (ctx) {
          ctx.drawImage(img, 0, 0, targetW, targetH);
          const imgData = ctx.getImageData(0, 0, targetW, targetH);
          const check = runPrecheck(imgData.data, targetW, targetH, {
            ...DEFAULT_THRESHOLDS,
            blur_variance_threshold: 0,
          });
          if (!check.passed && check.failures.length > 0) {
            setPrecheckError(check.failures[0]);
          }
        }
      } catch (e) {
        console.warn("Precheck exception:", e);
      }

      setAnalysingStep(1);

      try {
        const formData = new FormData();
        formData.append("image", file);
        const randomId = "RG-" + Math.floor(100000 + Math.random() * 900000);
        formData.append("patient_pseudonym_id", randomId);
        formData.append("eye_side", "OD");
        formData.append("camera_type", "SMARTPHONE_PORTABLE");
        formData.append("language", language);

        setAnalysingStep(2);

        const headers: Record<string, string> = {};
        if (token) headers["Authorization"] = `Bearer ${token}`;

        const res = await fetch("/screen/", {
          method: "POST",
          headers,
          body: formData,
        });

        setAnalysingStep(3);

        if (!res.ok) {
          if (res.status === 401) {
            handleLogout();
            setSessionError("Your session has expired. Please sign in again.");
            return;
          }
          if (res.status === 503) {
            setModelServiceUnavailable(true);
            setScreenerState("idle");
            setPipelineState("standby");
            return;
          }
          throw new Error(`Screening request failed (HTTP ${res.status})`);
        }

        const data: ScreeningResponse = await res.json();
        setPrecheckError(null);

        if (data.referral === "REFERABLE" || data.is_uncertain) {
          try {
            const facRes = await fetch("/referral");
            if (facRes.ok) {
              const facList = await facRes.json();
              if (Array.isArray(facList) && facList.length > 0) {
                setNearestFacility(facList[0]);
              }
            }
          } catch {
            // ignore
          }
        }

        setCurrentResult(data);
        setScreenerState("result");
        setPipelineState("done");

        const newRecord: StoredScreening = {
          id: data.screening_id,
          screening_id: data.screening_id,
          created_at: data.created_at || new Date().toISOString(),
          pseudonym_id: randomId,
          grade: data.grade,
          grade_label: data.grade_label_en || data.grade_label,
          referral: data.referral,
          urgency: data.urgency,
          is_uncertain: data.is_uncertain,
        };
        setLocalScreenings((prev) => [newRecord, ...prev]);
      } catch (err: any) {
        console.error("Screening error:", err);
        setPrecheckError(err.message || "Failed to process retinal screening");
        setScreenerState("idle");
        setPipelineState("standby");
      }
    },
    [language, token]
  );

  const stopAllAudio = useCallback(() => {
    if (audioAbortRef.current) {
      audioAbortRef.current.abort();
      audioAbortRef.current = null;
    }
    if (audioPlayerRef.current) {
      audioPlayerRef.current.pause();
    }
    if (typeof window !== "undefined" && "speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
    speechUtteranceRef.current = null;
    if (audioUrlRef.current) {
      URL.revokeObjectURL(audioUrlRef.current);
      audioUrlRef.current = null;
    }
    setAudioUrl(null);
    setAudioStatus("idle");
  }, []);

  const speakWithBrowserVoice = useCallback(async (textToSpeak: string, targetLang: string) => {
    setVoiceProviderName("Browser voice");
    if (typeof window === "undefined" || !("speechSynthesis" in window)) {
      setAudioStatus("idle");
      return;
    }
    const synth = window.speechSynthesis;
    const hadActiveSpeech = synth.speaking || synth.pending || synth.paused;
    if (hadActiveSpeech) {
      synth.cancel();
      // Yield briefly after cancel() so Chromium does not drop the queued utterance
      await new Promise((r) => window.setTimeout(r, 60));
    }

    let voices = synth.getVoices();
    if (voices.length === 0) {
      await new Promise<void>((resolve) => {
        const timer = window.setTimeout(resolve, 300);
        const onVoices = () => {
          window.clearTimeout(timer);
          synth.removeEventListener?.("voiceschanged", onVoices);
          resolve();
        };
        synth.addEventListener?.("voiceschanged", onVoices);
      });
      voices = synth.getVoices();
    }

    const langCode = targetLang.toLowerCase();
    const bcp47 = langCode === "hi" ? "hi-IN" : `${langCode}-IN`;
    const matchedVoice =
      voices.find((v) => v.lang.toLowerCase() === bcp47.toLowerCase()) ||
      voices.find((v) => v.lang.toLowerCase().startsWith(langCode)) ||
      (langCode === "hi"
        ? voices.find((v) => v.name.toLowerCase().includes("hindi"))
        : undefined);

    const utterance = new SpeechSynthesisUtterance(textToSpeak);
    utterance.lang = bcp47;
    if (matchedVoice) {
      utterance.voice = matchedVoice;
    }
    utterance.onstart = () => setAudioStatus("playing");
    utterance.onpause = () => setAudioStatus("paused");
    utterance.onresume = () => setAudioStatus("playing");
    utterance.onend = () => {
      speechUtteranceRef.current = null;
      setAudioStatus("idle");
    };
    utterance.onerror = () => {
      speechUtteranceRef.current = null;
      setAudioStatus("idle");
    };
    speechUtteranceRef.current = utterance;
    setAudioStatus("playing");
    synth.speak(utterance);
  }, []);

  const handleAudioPlayback = async () => {
    if (!currentResult) return;

    // 1. If the single <audio> element is already loaded for this result, toggle play/pause cleanly
    if (audioPlayerRef.current && audioUrl) {
      if (!audioPlayerRef.current.paused) {
        audioPlayerRef.current.pause();
        setAudioStatus("paused");
      } else {
        if (audioPlayerRef.current.ended) {
          audioPlayerRef.current.currentTime = 0;
        }
        await audioPlayerRef.current.play().catch(() => { });
        setAudioStatus("playing");
      }
      return;
    }

    // 2. If browser speechSynthesis is currently active or paused, pause or resume in place
    if (typeof window !== "undefined" && "speechSynthesis" in window && speechUtteranceRef.current) {
      const synth = window.speechSynthesis;
      if (synth.paused || audioStatus === "paused") {
        synth.resume();
        setAudioStatus("playing");
        return;
      }
      if (synth.speaking || audioStatus === "playing") {
        synth.pause();
        setAudioStatus("paused");
        return;
      }
    }

    const targetLang = currentResult.report_requested_lang || language || "en";
    const textToSpeak =
      currentResult.voice_text ||
      (targetLang === "hi"
        ? "रेटिनागार्ड जांच पूर्ण हुई।"
        : "RetinaGuard screening complete.");

    // Abort any previous in-flight /voice request so rapid clicks never echo
    if (audioAbortRef.current) {
      audioAbortRef.current.abort();
    }
    const controller = new AbortController();
    audioAbortRef.current = controller;
    setAudioStatus("loading");

    try {
      const voiceHeaders: Record<string, string> = { "Content-Type": "application/json" };
      if (token) voiceHeaders["Authorization"] = `Bearer ${token}`;
      const res = await fetch("/voice", {
        method: "POST",
        headers: voiceHeaders,
        signal: controller.signal,
        body: JSON.stringify({
          text: textToSpeak,
          language: targetLang,
        }),
      });

      if (controller.signal.aborted) return;

      const contentType = (res.headers.get("Content-Type") || "").toLowerCase();
      if (res.ok && !contentType.includes("application/json")) {
        const providerHeader = res.headers.get("X-Voice-Provider");
        if (providerHeader) setVoiceProviderName(providerHeader);
        const blob = await res.blob();
        if (controller.signal.aborted) return;
        if (blob.size > 0) {
          if (audioUrlRef.current) {
            URL.revokeObjectURL(audioUrlRef.current);
          }
          const url = URL.createObjectURL(blob);
          audioUrlRef.current = url;
          setAudioUrl(url);
          setAudioStatus("playing");
          return;
        }
      }
    } catch (e: any) {
      if (e?.name === "AbortError") return;
      console.warn("Server voice synthesis failed, falling back to browser speech", e);
    }

    if (controller.signal.aborted) return;
    await speakWithBrowserVoice(textToSpeak, targetLang);
  };

  const handleResetScreening = () => {
    stopAllAudio();
    setScreenerState("idle");
    setPipelineState("standby");
    setCurrentResult(null);
    setPreviewUrl(null);
    setPrecheckError(null);
    setModelServiceUnavailable(false);
    setNearestFacility(null);
    setVoiceProviderName("Browser voice");
    window.location.hash = "";
  };

  if (!token) {
    return <LoginPage onLogin={handleLogin} allowAnonymous={allowAnon} initialError={sessionError} />;
  }

  const isClinicianOrAdmin = role === "clinician" || role === "admin";

  return (
    <div
      className="relative flex flex-col min-h-[100dvh] w-full max-w-[100vw] overflow-x-hidden font-sans z-10"
      style={{ color: TOKENS.ink }}
    >
      {/* Top Header Bar */}
      <header
        className="shrink-0 flex items-center justify-between border-b px-3 sm:px-6 py-2.5 z-40 rg-card"
        style={{ backgroundColor: TOKENS.card, borderColor: TOKENS.border }}
      >
        {/* Brand */}
        <div className="flex items-center gap-2.5">
          <SmallEyeIcon size={32} />
          <div>
            <span className="font-medium tracking-tight text-base" style={{ color: TOKENS.ink }}>
              Retina<span style={{ color: TOKENS.primary }}>Guard</span>
            </span>
            <p className="text-xs hidden sm:block" style={{ color: TOKENS.secondary }}>
              {t(locale, "ui.app_subtitle") !== "ui.app_subtitle"
                ? t(locale, "ui.app_subtitle")
                : "Retinal screening decision support"}
            </p>
          </div>
        </div>

        {/* Right Controls */}
        <div className="flex items-center gap-2">
          {installPrompt && (
            <button
              type="button"
              onClick={handleInstallClick}
              className="rg-btn-3d flex items-center gap-1.5 px-2.5 py-1.5 rounded-xl font-medium text-xs shrink-0 cursor-pointer"
              style={{
                backgroundColor: TOKENS.primary,
                color: TOKENS.primaryText,
                boxShadow: TOKENS.shadows.button3d,
              }}
              title="Install App"
            >
              <Download className="w-3.5 h-3.5" />
              <span className="hidden sm:inline">Install</span>
            </button>
          )}

          {isClinicianOrAdmin && (
            <button
              type="button"
              onClick={() => {
                window.location.hash = "";
                setActiveView(activeView === "screener" ? "review_list" : "screener");
              }}
              className="rg-btn-3d flex items-center gap-1.5 px-3 py-1.5 rounded-xl border font-medium text-xs cursor-pointer"
              style={{
                backgroundColor: activeView !== "screener" ? TOKENS.primary : TOKENS.card,
                color: activeView !== "screener" ? TOKENS.primaryText : TOKENS.ink,
                borderColor: activeView !== "screener" ? TOKENS.primary : TOKENS.border,
                boxShadow: TOKENS.shadows.surfaceButton3d,
              }}
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              <span>{activeView === "screener" ? "Review" : "Screener"}</span>
            </button>
          )}

          <button
            type="button"
            onClick={() => setIsScansModalOpen(true)}
            className="rg-btn-3d flex items-center gap-1.5 px-3 py-1.5 rounded-xl border font-medium text-xs cursor-pointer"
            style={{
              backgroundColor: TOKENS.card,
              color: TOKENS.primary,
              borderColor: TOKENS.border,
              boxShadow: TOKENS.shadows.surfaceButton3d,
            }}
          >
            <FileText className="w-3.5 h-3.5" />
            <span className="hidden sm:inline">My screenings</span>
          </button>

          {/* User Menu with "3D effects" switch */}
          <div className="relative pl-2 border-l" style={{ borderColor: TOKENS.border }}>
            <button
              type="button"
              onClick={() => setUserMenuOpen((v) => !v)}
              aria-expanded={userMenuOpen}
              aria-label="User menu"
              className="flex items-center gap-2 rounded-xl px-2 py-1 border cursor-pointer"
              style={{ backgroundColor: TOKENS.page, borderColor: TOKENS.border }}
            >
              <UserIcon className="w-3.5 h-3.5" style={{ color: TOKENS.primary }} />
              <div className="hidden md:block text-left leading-tight">
                <p className="text-xs font-medium truncate max-w-[120px]" style={{ color: TOKENS.ink }}>
                  {userEmail || "Screener"}
                </p>
                <p className="text-[10px] uppercase tracking-wider" style={{ color: TOKENS.secondary }}>
                  {role}
                </p>
              </div>
            </button>

            {userMenuOpen && (
              <div
                className="absolute right-0 mt-2 w-56 rounded-2xl p-3 space-y-3 z-50 rg-card-elevated"
                style={{ backgroundColor: TOKENS.card, borderColor: TOKENS.border }}
              >
                <div className="flex items-center justify-between gap-2">
                  <span className="flex items-center gap-1.5 text-sm font-medium" style={{ color: TOKENS.ink }}>
                    <Sparkles className="w-3.5 h-3.5" style={{ color: TOKENS.primary }} />
                    3D effects
                  </span>
                  <button
                    type="button"
                    role="switch"
                    aria-checked={effectsEnabled}
                    aria-label="3D effects"
                    onClick={() => setEffectsEnabled(!effectsEnabled)}
                    className="relative inline-flex h-6 w-11 items-center rounded-full transition cursor-pointer"
                    style={{
                      backgroundColor: effectsEnabled ? TOKENS.primary : TOKENS.border,
                    }}
                  >
                    <span
                      className={`inline-block h-4 w-4 transform rounded-full transition ${effectsEnabled ? "translate-x-6" : "translate-x-1"
                        }`}
                      style={{ backgroundColor: TOKENS.card }}
                    />
                  </button>
                </div>

                <button
                  type="button"
                  onClick={handleLogout}
                  className="w-full flex items-center gap-2 rounded-xl border px-3 py-1.5 text-xs font-medium cursor-pointer"
                  style={{
                    backgroundColor: TOKENS.page,
                    borderColor: TOKENS.border,
                    color: TOKENS.ink,
                  }}
                >
                  <LogOut className="w-3.5 h-3.5" />
                  <span>Log out</span>
                </button>
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Prototype Banner */}
      <div
        className="shrink-0 border-b px-4 py-1.5 text-center text-xs"
        style={{
          backgroundColor: TOKENS.surfaceSubtle,
          borderColor: TOKENS.border,
          color: TOKENS.secondary,
        }}
      >
        {t(locale, "ui.prototype_banner") !== "ui.prototype_banner" ? t(locale, "ui.prototype_banner") : "Research prototype. Not a medical device. Not clinically validated."}
      </div>

      {/* Main Views */}
      {activeView === "review_detail" && selectedReviewId ? (
        <main className="flex-1 p-4 sm:p-6 overflow-y-auto max-w-4xl mx-auto w-full">
          <ReviewDetail
            screeningId={selectedReviewId}
            token={token}
            onBack={() => setActiveView("review_list")}
            onReviewSubmitted={() => setActiveView("review_list")}
          />
        </main>
      ) : activeView === "review_list" ? (
        <main className="flex-1 p-4 sm:p-6 overflow-y-auto max-w-4xl mx-auto w-full">
          <ReviewList
            token={token}
            onSelectCase={(id) => {
              setSelectedReviewId(id);
              setActiveView("review_detail");
            }}
          />
        </main>
      ) : viewingPipeline && currentResult ? (
        /* PIPELINE VIEW (Centred light-teal 3D graph + accessible steps inside one card) */
        <main className="flex-1 overflow-y-auto">
          <div className="w-full max-w-[720px] mx-auto px-4 sm:px-6 py-6">
            <PipelinePanel
              state={pipelineState}
              trace={currentResult?.trace}
              screeningId={currentResult?.screening_id}
              resultPayload={currentResult}
              locale={locale}
              language={language}
              voiceProviderName={voiceProviderName}
              onBack={() => { window.location.hash = ""; }}
              className="w-full"
            />
          </div>
        </main>
      ) : (
        /* DEFAULT CENTRED 3D-STYLED SCREENER VIEW */
        <main className="flex-1 overflow-y-auto">
          <div className="w-full max-w-[720px] mx-auto px-4 sm:px-6 py-6 space-y-5">
            {modelServiceUnavailable && (
              <div
                data-testid="model-unavailable-card"
                className="p-4 rounded-2xl border-2 text-sm flex flex-col gap-2 rg-card-elevated"
                style={{
                  backgroundColor: TOKENS.warning.bg,
                  borderColor: TOKENS.warning.border,
                  color: TOKENS.warning.text,
                }}
              >
                <div className="flex items-center gap-2 font-medium">
                  <AlertTriangle className="w-5 h-5 shrink-0" />
                  <span>Service Unavailable</span>
                </div>
                <p className="text-sm leading-relaxed">
                  Service unavailable: the AI model could not be loaded. Contact the administrator.
                </p>
              </div>
            )}

            {precheckError && (
              <div
                className="p-3 rounded-xl border text-sm flex items-center gap-2 rg-card"
                style={{
                  backgroundColor: TOKENS.warning.bg,
                  borderColor: TOKENS.warning.border,
                  color: TOKENS.warning.text,
                }}
              >
                <AlertTriangle className="w-4 h-4 shrink-0" />
                <span>{precheckError}</span>
              </div>
            )}

            {/* STATE 1: CAPTURE / IDLE */}
            {screenerState === "idle" && (
              <div className="space-y-6">
                {/* Language Pills */}
                <div className="rg-card rounded-2xl p-4 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-sm font-medium" style={{ color: TOKENS.ink }}>
                      {t(locale, "ui.screening_language") !== "ui.screening_language" ? t(locale, "ui.screening_language") : "Screening language"}
                    </span>
                    <span className="text-xs font-mono uppercase" style={{ color: TOKENS.primary }}>
                      {allowedLocales.find((l) => l.code === language)?.name || language.toUpperCase()}
                    </span>
                  </div>
                  <div
                    className="flex items-center gap-1.5 p-1 rounded-xl border overflow-x-auto"
                    style={{ backgroundColor: TOKENS.page, borderColor: TOKENS.border }}
                  >
                    {allowedLocales.map((loc) => {
                      const match = loc.name.match(/\((.*?)\)/);
                      const displayLabel = loc.code === "en" ? "English" : match ? match[1] : loc.name;
                      const active = language === loc.code;
                      return (
                        <button
                          key={loc.code}
                          type="button"
                          onClick={() => setLanguage(loc.code)}
                          className="px-3 py-1 rounded-lg text-xs font-medium transition whitespace-nowrap cursor-pointer shrink-0"
                          style={{
                            backgroundColor: active ? TOKENS.primary : "transparent",
                            color: active ? TOKENS.primaryText : TOKENS.secondary,
                          }}
                        >
                          {displayLabel}
                        </button>
                      );
                    })}
                  </div>
                </div>

                {/* Consent Line */}
                <div className="rg-card rounded-2xl p-4">
                  <label className="flex items-start gap-3 cursor-pointer select-none">
                    <input
                      type="checkbox"
                      checked={consentGiven}
                      onChange={(e) => setConsentGiven(e.target.checked)}
                      className="mt-1 w-4 h-4 rounded cursor-pointer"
                      style={{ accentColor: TOKENS.primary }}
                    />
                    <span className="text-sm leading-relaxed" style={{ color: TOKENS.ink }}>
                      {t(locale, "ui.consent_text") !== "ui.consent_text" ? t(locale, "ui.consent_text") : "I consent to automated retinal screening. No personal patient identifiers or biometric tokens are stored."}
                    </span>
                  </label>
                </div>

                {/* Smaller 3D Eye above Capture Buttons */}
                <div className="flex flex-col items-center py-1">
                  <Scene3DSlot
                    kind="capture-eye"
                    width={140}
                    height={140}
                    fallback={<RetinaFallbackSvg size={140} />}
                  />
                  <span className="sr-only">3D retinal screening eye preview</span>
                </div>

                {/* Two Raised 3D-Style Buttons (icon tilts only, text stays flat) */}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  <button
                    type="button"
                    disabled={!consentGiven}
                    onClick={() => fileInputCameraRef.current?.click()}
                    className="group rg-btn-3d h-32 rounded-2xl border flex flex-col items-center justify-center gap-2 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
                    style={{
                      backgroundColor: TOKENS.primary,
                      borderColor: TOKENS.primaryHover,
                      color: TOKENS.primaryText,
                      boxShadow: TOKENS.shadows.button3d,
                    }}
                  >
                    <div
                      className="rg-icon-tilt p-2.5 rounded-full"
                      style={{ backgroundColor: "rgba(255,255,255,0.16)" }}
                    >
                      <Camera className="w-6 h-6" />
                    </div>
                    <span className="font-medium text-base">
                      {t(locale, "ui.buttons.take_photo") !== "ui.buttons.take_photo" ? t(locale, "ui.buttons.take_photo") : (language === "hi" ? "फोटो खींचें" : "Take photo")}
                    </span>
                    <span className="text-xs opacity-90">
                      {t(locale, "ui.direct_camera_hint") !== "ui.direct_camera_hint"
                        ? t(locale, "ui.direct_camera_hint")
                        : "(Direct camera)"}
                    </span>
                  </button>

                  <button
                    type="button"
                    disabled={!consentGiven}
                    onClick={() => fileInputGalleryRef.current?.click()}
                    className="group rg-btn-3d h-32 rounded-2xl border flex flex-col items-center justify-center gap-2 cursor-pointer disabled:opacity-45 disabled:cursor-not-allowed"
                    style={{
                      backgroundColor: TOKENS.card,
                      borderColor: TOKENS.border,
                      color: TOKENS.ink,
                      boxShadow: TOKENS.shadows.surfaceButton3d,
                    }}
                  >
                    <div
                      className="rg-icon-tilt p-2.5 rounded-full"
                      style={{ backgroundColor: TOKENS.surfaceSubtle, color: TOKENS.primary }}
                    >
                      <ImageIcon className="w-6 h-6" />
                    </div>
                    <span className="font-medium text-base">
                      {t(locale, "ui.buttons.choose_from_gallery") !== "ui.buttons.choose_from_gallery" ? t(locale, "ui.buttons.choose_from_gallery") : (language === "hi" ? "गैलरी से चुनें" : "Choose from gallery")}
                    </span>
                    <span className="text-xs" style={{ color: TOKENS.secondary }}>
                      {t(locale, "ui.gallery_hint") !== "ui.gallery_hint"
                        ? t(locale, "ui.gallery_hint")
                        : "(Gallery / files)"}
                    </span>
                  </button>

                  <input
                    ref={fileInputCameraRef}
                    type="file"
                    accept="image/*"
                    capture="environment"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleFile(f);
                    }}
                  />
                  <input
                    ref={fileInputGalleryRef}
                    type="file"
                    accept="image/*"
                    className="hidden"
                    onChange={(e) => {
                      const f = e.target.files?.[0];
                      if (f) handleFile(f);
                    }}
                  />
                </div>
              </div>
            )}

            {/* STATE 2: ANALYSING (Eye with scanning ring + indeterminate plain tick list, NO fake %) */}
            {screenerState === "analysing" && (
              <div className="space-y-5 py-2">
                <div className="flex flex-col items-center">
                  <Scene3DSlot
                    kind="analysing-eye"
                    width={150}
                    height={150}
                    fallback={<RetinaFallbackSvg size={150} scanning />}
                  />
                  <span className="sr-only">Analysing retinal image with scanning ring</span>
                </div>

                {previewUrl && (
                  <div
                    className="w-full relative rounded-2xl overflow-hidden border flex justify-center max-h-56 rg-card"
                    style={{ borderColor: TOKENS.border }}
                  >
                    <img src={previewUrl} alt="Retinal fundus preview" className="max-h-56 object-contain" />
                  </div>
                )}

                <div className="p-5 rounded-2xl rg-card space-y-3">
                  <div
                    className="text-sm font-medium flex items-center gap-2"
                    style={{ color: TOKENS.primary }}
                  >
                    <RefreshCw className="w-4 h-4 animate-spin" />
                    <span>{t(locale, "ui.analysing_title") !== "ui.analysing_title" ? t(locale, "ui.analysing_title") : "Analysing…"}</span>
                  </div>

                  <div className="space-y-2.5">
                    {(Array.isArray(locale?.ui?.analysing_steps) && locale.ui.analysing_steps.length > 0
                      ? locale.ui.analysing_steps
                      : ["Checking the photo", "Grading", "Preparing your advice"]
                    ).map((stepName, idx) => {
                      const isComplete = analysingStep > idx;
                      const isCurrent = analysingStep === idx;
                      return (
                        <div
                          key={stepName}
                          className="flex items-center justify-between text-sm py-1.5 border-b last:border-b-0"
                          style={{ borderColor: TOKENS.border }}
                        >
                          <span
                            style={{
                              color: isComplete || isCurrent ? TOKENS.ink : TOKENS.secondary,
                              fontWeight: isCurrent ? 500 : 400,
                            }}
                          >
                            {stepName}
                          </span>
                          <span className="text-xs font-mono" style={{ color: TOKENS.primary }}>
                            {isComplete ? "✓" : isCurrent ? "…" : "—"}
                          </span>
                        </div>
                      );
                    })}
                  </div>
                </div>
              </div>
            )}

            {/* STATE 3: RESULT */}
            {screenerState === "result" && currentResult && (
              <ResultCard
                result={currentResult}
                language={language}
                locale={locale}
                nearestFacility={nearestFacility}
                voiceProviderName={voiceProviderName}
                audioUrl={audioUrl}
                audioRef={audioPlayerRef}
                audioStatus={audioStatus}
                onPlayAudio={handleAudioPlayback}
                onAudioStatusChange={setAudioStatus}
                onReset={handleResetScreening}
                onOpenPipeline={() => { window.location.hash = "#pipeline"; }}
              />
            )}
          </div>
        </main>
      )}

      <MyScreeningsModal
        isOpen={isScansModalOpen}
        onClose={() => setIsScansModalOpen(false)}
        token={token || undefined}
        localScreenings={localScreenings}
      />
    </div>
  );
}

export function App() {
  return (
    <Scene3DProvider>
      <AppShell />
    </Scene3DProvider>
  );
}

export default App;
