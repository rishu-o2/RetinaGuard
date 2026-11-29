import { useEffect, useState } from "react";
import { TracePanel } from "./TracePanel";
import { PipelinePanel } from "./PipelinePanel";
import { TOKENS, getUrgencyTokens } from "./tokens";

interface ReviewDetailProps {
  screeningId: string;
  token: string;
  onBack: () => void;
  onReviewSubmitted: () => void;
}

export function ReviewDetail({
  screeningId,
  token,
  onBack,
  onReviewSubmitted,
}: ReviewDetailProps) {
  const [data, setData] = useState<any>(null);
  const [loading, setLoading] = useState(true);
  const [submitting, setSubmitting] = useState(false);
  const [showOverride, setShowOverride] = useState(false);
  const [overrideGrade, setOverrideGrade] = useState<number>(2);
  const [overrideNote, setOverrideNote] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [showPipelineInDetail, setShowPipelineInDetail] = useState(false);

  useEffect(() => {
    async function fetchDetail() {
      try {
        const res = await fetch(`/screenings/${screeningId}`, {
          headers: token ? { Authorization: `Bearer ${token}` } : {},
        });
        if (!res.ok) throw new Error("Could not fetch case details");
        const json = await res.json();
        setData(json);
      } catch (err: any) {
        setError(err.message || "Failed to load case");
      } finally {
        setLoading(false);
      }
    }
    fetchDetail();
  }, [screeningId, token]);

  async function handleConfirm() {
    setSubmitting(true);
    setError(null);
    try {
      const res = await fetch(`/screenings/${screeningId}/review`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({ decision: "confirmed" }),
      });
      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || "Confirmation failed");
      }
      onReviewSubmitted();
    } catch (err: any) {
      setError(err.message || "Review submission failed");
      setSubmitting(false);
    }
  }

  async function handleOverride() {
    setSubmitting(true);
    setError(null);
    try {
      const res = await fetch(`/screenings/${screeningId}/review`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          ...(token ? { Authorization: `Bearer ${token}` } : {}),
        },
        body: JSON.stringify({
          decision: "overridden",
          final_grade: overrideGrade,
          note: overrideNote || undefined,
        }),
      });
      if (!res.ok) {
        const errJson = await res.json().catch(() => ({}));
        throw new Error(errJson.detail || "Override failed");
      }
      onReviewSubmitted();
    } catch (err: any) {
      setError(err.message || "Review submission failed");
      setSubmitting(false);
    }
  }

  function downloadPdf(lang: "en" | "hi" = "en") {
    const url = `/screenings/${screeningId}/report.pdf?lang=${lang}`;
    window.open(url, "_blank");
  }

  if (loading) {
    return (
      <div className="text-center py-12" style={{ color: TOKENS.secondary }}>
        Loading case details...
      </div>
    );
  }

  if (error && !data) {
    return (
      <div
        className="p-4 rounded-2xl border"
        style={{
          backgroundColor: TOKENS.warning.bg,
          color: TOKENS.warning.text,
          borderColor: TOKENS.warning.border,
        }}
      >
        {error}
        <button onClick={onBack} className="block mt-2 text-sm underline">
          ← Back to queue
        </button>
      </div>
    );
  }

  const result = data?.result || {};
  const u = getUrgencyTokens(result.urgency, result.is_uncertain);

  const eyeSideRaw = String(result?.eye_side || data?.eye_side || "").toUpperCase();
  const eyeSideDisplay =
    eyeSideRaw === "OD"
      ? "Right eye (OD)"
      : eyeSideRaw === "OS"
      ? "Left eye (OS)"
      : result?.eye_side || data?.eye_side || "Right eye (OD)";

  const cameraRaw = String(result?.camera_type || data?.camera_type || "").toUpperCase();
  const cameraTypeDisplay =
    cameraRaw === "TABLETOP"
      ? "Tabletop"
      : cameraRaw === "SMARTPHONE_PORTABLE"
      ? "Handheld / Smartphone"
      : result?.camera_type || data?.camera_type || "Tabletop";

  const months = result.follow_up_interval_months ?? result.follow_up_months;

  return (
    <div className="rg-card-elevated rounded-2xl p-6 space-y-6">
      {/* Top bar */}
      <div
        className="flex flex-wrap items-center justify-between gap-3 border-b pb-4"
        style={{ borderColor: TOKENS.border }}
      >
        <div>
          <button
            onClick={onBack}
            className="text-xs font-medium mb-1 hover:underline cursor-pointer"
            style={{ color: TOKENS.primary }}
          >
            ← Back to queue
          </button>
          <h2 className="text-lg font-medium" style={{ color: TOKENS.ink }}>
            Case: {data.pseudonym_id ? data.pseudonym_id.slice(0, 16) : screeningId}…
          </h2>
          <p className="text-xs mt-0.5" style={{ color: TOKENS.secondary }}>
            Eye: <span className="font-medium">{eyeSideDisplay}</span> · Modality:{" "}
            <span className="font-medium">{cameraTypeDisplay}</span> · Model:{" "}
            <span className="font-mono">{data.model_version || "v1.0.0"}</span> · Status:{" "}
            <span className="font-medium uppercase">{data.status}</span>
          </p>
        </div>

        <div className="flex space-x-2">
          <button
            onClick={() => downloadPdf("en")}
            className="rg-btn-3d border px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
            style={{
              backgroundColor: TOKENS.card,
              color: TOKENS.ink,
              borderColor: TOKENS.border,
              boxShadow: TOKENS.shadows.surfaceButton3d,
            }}
          >
            Download PDF (EN)
          </button>
          <button
            onClick={() => downloadPdf("hi")}
            className="rg-btn-3d border px-3 py-1.5 rounded-lg text-xs font-medium cursor-pointer"
            style={{
              backgroundColor: TOKENS.card,
              color: TOKENS.ink,
              borderColor: TOKENS.border,
              boxShadow: TOKENS.shadows.surfaceButton3d,
            }}
          >
            Download PDF (HI)
          </button>
        </div>
      </div>

      {/* Prototype Banner */}
      <div
        className="rounded-xl border px-3 py-1.5 text-xs font-medium tracking-wide text-center uppercase"
        style={{
          backgroundColor: TOKENS.urgency.SOON.bg,
          borderColor: TOKENS.urgency.SOON.border,
          color: TOKENS.urgency.SOON.text,
        }}
      >
        Prototype, not clinically validated · For clinician review only
      </div>

      {error && (
        <div
          className="p-3 text-sm rounded-xl border"
          style={{
            backgroundColor: TOKENS.warning.bg,
            color: TOKENS.warning.text,
            borderColor: TOKENS.warning.border,
          }}
        >
          {error}
        </div>
      )}

      {/* Findings Summary */}
      <div
        className="grid grid-cols-2 sm:grid-cols-4 gap-4 p-4 rounded-2xl border"
        style={{ backgroundColor: TOKENS.page, borderColor: TOKENS.border }}
      >
        <div>
          <div className="text-xs" style={{ color: TOKENS.secondary }}>
            Predicted grade
          </div>
          <div className="text-base font-medium" style={{ color: TOKENS.ink }}>
            {result.grade !== null && result.grade !== undefined
              ? `Grade ${result.grade}`
              : "UNCERTAIN"}
          </div>
          <div className="text-xs" style={{ color: TOKENS.secondary }}>
            {result.grade_label_en || result.grade_label || ""}
          </div>
        </div>

        <div>
          <div className="text-xs" style={{ color: TOKENS.secondary }}>
            Urgency
          </div>
          <span
            className="inline-block mt-1 px-2.5 py-0.5 rounded-full text-xs font-medium border"
            style={{ backgroundColor: u.bg, color: u.text, borderColor: u.border }}
          >
            {result.is_uncertain ? "n/a (clinician review)" : result.urgency || "N/A"}
          </span>
        </div>

        <div>
          <div className="text-xs" style={{ color: TOKENS.secondary }}>
            Referral
          </div>
          <div className="text-base font-medium" style={{ color: TOKENS.ink }}>
            {result.referral || "N/A"}
          </div>
        </div>

        <div>
          <div className="text-xs" style={{ color: TOKENS.secondary }}>
            Follow-up interval
          </div>
          <div className="text-base font-medium" style={{ color: TOKENS.ink }}>
            {result.is_uncertain
              ? "n/a"
              : months === 1
              ? "1 month"
              : months
              ? `${months} months`
              : "Immediate"}
          </div>
        </div>
      </div>

      {result.guideline_explanation && (
        <div
          className="p-4 rounded-2xl border text-xs space-y-1"
          style={{
            backgroundColor: TOKENS.surfaceSubtle,
            borderColor: TOKENS.border,
            color: TOKENS.ink,
          }}
        >
          <div className="font-medium">Clinical decision rationale:</div>
          <p className="leading-relaxed">{result.guideline_explanation}</p>
          {result.guideline_citations && result.guideline_citations.length > 0 && (
            <div className="text-xs pt-1" style={{ color: TOKENS.primary }}>
              Guidelines: {result.guideline_citations.join(", ")}
            </div>
          )}
        </div>
      )}

      {result.report_text && (
        <details
          className="border rounded-2xl p-3 text-xs"
          style={{ backgroundColor: TOKENS.page, borderColor: TOKENS.border }}
        >
          <summary className="font-medium cursor-pointer select-none" style={{ color: TOKENS.ink }}>
            Full report text
          </summary>
          <div
            className="mt-2 font-mono whitespace-pre-wrap max-h-48 overflow-y-auto p-2 rounded-xl border"
            style={{
              backgroundColor: TOKENS.card,
              borderColor: TOKENS.border,
              color: TOKENS.ink,
            }}
          >
            {result.report_text}
          </div>
        </details>
      )}

      {/* Pipeline View Toggle */}
      {showPipelineInDetail ? (
        <div className="space-y-3">
          <button
            type="button"
            onClick={() => setShowPipelineInDetail(false)}
            className="text-xs font-medium underline cursor-pointer"
            style={{ color: TOKENS.primary }}
          >
            ← Back to result
          </button>
          <PipelinePanel
            state="done"
            trace={result?.trace}
            screeningId={screeningId}
            resultPayload={result}
            className="w-full min-h-[420px]"
          />
        </div>
      ) : (
        <>
          <TracePanel trace={result?.trace} />
          <div className="text-center pt-1">
            <button
              type="button"
              onClick={() => setShowPipelineInDetail(true)}
              className="text-xs underline cursor-pointer"
              style={{ color: TOKENS.primary }}
            >
              How this result was made
            </button>
          </div>
        </>
      )}

      {/* Clinician Action */}
      <div className="border-t pt-4 space-y-4" style={{ borderColor: TOKENS.border }}>
        <h3 className="text-sm font-medium" style={{ color: TOKENS.ink }}>
          Clinician action
        </h3>

        {!showOverride ? (
          <div className="grid grid-cols-2 gap-4">
            <button
              onClick={handleConfirm}
              disabled={submitting}
              className="rg-btn-3d py-3 px-4 font-medium rounded-2xl transition disabled:opacity-50 text-center cursor-pointer"
              style={{
                backgroundColor: TOKENS.primary,
                color: TOKENS.primaryText,
                boxShadow: TOKENS.shadows.button3d,
              }}
            >
              {submitting ? "Submitting..." : "✓ Confirm AI Assessment"}
            </button>

            <button
              onClick={() => setShowOverride(true)}
              disabled={submitting}
              className="rg-btn-3d py-3 px-4 font-medium rounded-2xl transition disabled:opacity-50 text-center border-2 cursor-pointer"
              style={{
                color: TOKENS.urgency.URGENT.text,
                borderColor: TOKENS.urgency.URGENT.border,
                backgroundColor: TOKENS.urgency.URGENT.bg,
              }}
            >
              ✗ Override Assessment
            </button>
          </div>
        ) : (
          <div
            className="p-4 rounded-2xl border space-y-3"
            style={{
              backgroundColor: TOKENS.urgency.URGENT.bg,
              borderColor: TOKENS.urgency.URGENT.border,
              color: TOKENS.urgency.URGENT.text,
            }}
          >
            <h4 className="text-xs font-medium uppercase">Override details</h4>
            <div>
              <label className="block text-xs font-medium mb-1">
                Final clinician grade (0–4)
              </label>
              <select
                value={overrideGrade}
                onChange={(e) => setOverrideGrade(Number(e.target.value))}
                className="block w-full rounded-lg border px-3 py-1.5 text-sm"
                style={{
                  backgroundColor: TOKENS.card,
                  borderColor: TOKENS.border,
                  color: TOKENS.ink,
                }}
              >
                <option value={0}>0 — No Apparent DR</option>
                <option value={1}>1 — Mild NPDR</option>
                <option value={2}>2 — Moderate NPDR</option>
                <option value={3}>3 — Severe NPDR</option>
                <option value={4}>4 — Proliferative DR (PDR)</option>
              </select>
            </div>

            <div>
              <label className="block text-xs font-medium mb-1">
                Clinical note (reason for override)
              </label>
              <textarea
                value={overrideNote}
                onChange={(e) => setOverrideNote(e.target.value)}
                placeholder="Observed neovascularization not captured by model..."
                className="block w-full rounded-lg border px-3 py-1.5 text-sm"
                style={{
                  backgroundColor: TOKENS.card,
                  borderColor: TOKENS.border,
                  color: TOKENS.ink,
                }}
                rows={2}
              />
            </div>

            <div className="flex space-x-3 pt-2">
              <button
                onClick={handleOverride}
                disabled={submitting}
                className="py-2 px-4 font-medium rounded-xl text-xs disabled:opacity-50 cursor-pointer"
                style={{
                  backgroundColor: TOKENS.primary,
                  color: TOKENS.primaryText,
                }}
              >
                {submitting ? "Submitting..." : "Submit Override"}
              </button>
              <button
                type="button"
                onClick={() => setShowOverride(false)}
                className="py-2 px-3 border rounded-lg text-xs cursor-pointer"
                style={{
                  backgroundColor: TOKENS.card,
                  borderColor: TOKENS.border,
                  color: TOKENS.ink,
                }}
              >
                Cancel
              </button>
            </div>
          </div>
        )}
      </div>
    </div>
  );
}
