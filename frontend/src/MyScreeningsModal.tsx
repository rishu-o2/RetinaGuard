import { useState, useEffect } from "react";
import { X, Download, AlertCircle, Clock } from "lucide-react";
import { TOKENS, getUrgencyTokens } from "./tokens";
import { SmallEyeIcon } from "./three/FallbackVisuals";

export interface StoredScreening {
  id: string;
  screening_id: string;
  created_at: string;
  pseudonym_id?: string;
  patient_pseudonym_id?: string;
  grade?: number | null;
  grade_label?: string | null;
  referral: string;
  urgency: string;
  status?: string;
  is_uncertain?: boolean;
}

interface MyScreeningsModalProps {
  isOpen: boolean;
  onClose: () => void;
  token?: string;
  localScreenings?: StoredScreening[];
}

export function MyScreeningsModal({
  isOpen,
  onClose,
  token,
  localScreenings = [],
}: MyScreeningsModalProps) {
  const [screenings, setScreenings] = useState<StoredScreening[]>([]);
  const [loading, setLoading] = useState(false);
  const [downloadingId, setDownloadingId] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  useEffect(() => {
    if (!isOpen) return;
    setDownloadError(null);

    const loadScreenings = async () => {
      setLoading(true);
      let list: StoredScreening[] = [...localScreenings];

      if (token) {
        try {
          const res = await fetch("/screenings?limit=50", {
            headers: { Authorization: `Bearer ${token}` },
          });
          if (res.ok) {
            const serverList = await res.json();
            const existingIds = new Set(list.map((s) => s.screening_id || s.id));
            serverList.forEach((s: any) => {
              if (!existingIds.has(s.id)) {
                list.push({
                  id: s.id,
                  screening_id: s.id,
                  created_at: s.created_at,
                  pseudonym_id: s.pseudonym_id,
                  grade: s.grade,
                  grade_label: s.grade !== null ? `Grade ${s.grade}` : "Uncertain",
                  referral: s.referral,
                  urgency: s.urgency,
                  status: s.status,
                  is_uncertain: s.is_uncertain,
                });
              }
            });
          }
        } catch (e) {
          console.warn("Could not fetch remote screenings:", e);
        }
      }

      list.sort((a, b) => new Date(b.created_at).getTime() - new Date(a.created_at).getTime());
      setScreenings(list);
      setLoading(false);
    };

    loadScreenings();
  }, [isOpen, token, localScreenings]);

  if (!isOpen) return null;

  const handleDownloadPdf = async (screeningId: string, lang: "en" | "hi") => {
    setDownloadingId(`${screeningId}-${lang}`);
    setDownloadError(null);
    try {
      const headers: Record<string, string> = {};
      if (token) headers["Authorization"] = `Bearer ${token}`;

      const res = await fetch(`/screenings/${screeningId}/report.pdf?lang=${lang}`, {
        headers,
      });

      if (!res.ok) {
        throw new Error(`PDF download failed (HTTP ${res.status})`);
      }

      const blob = await res.blob();
      const url = window.URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `RetinaGuard_${screeningId.slice(0, 8)}_${lang}.pdf`;
      document.body.appendChild(a);
      a.click();
      window.URL.revokeObjectURL(url);
      a.remove();
    } catch (err: any) {
      setDownloadError(err.message || "Failed to download PDF report");
    } finally {
      setDownloadingId(null);
    }
  };

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center p-4 backdrop-blur-sm"
      style={{ backgroundColor: "rgba(16, 36, 47, 0.45)" }}
    >
      <div
        className="relative w-full max-w-2xl rounded-2xl rg-card-elevated flex flex-col max-h-[85vh] overflow-hidden"
        style={{ backgroundColor: TOKENS.card, color: TOKENS.ink, borderColor: TOKENS.border }}
      >
        {/* Modal Header */}
        <div
          className="flex items-center justify-between px-5 py-4 border-b"
          style={{ backgroundColor: TOKENS.page, borderColor: TOKENS.border }}
        >
          <div className="flex items-center gap-3">
            <SmallEyeIcon size={32} />
            <div>
              <h3 className="text-base font-medium" style={{ color: TOKENS.ink }}>
                My screenings
              </h3>
              <p className="text-xs" style={{ color: TOKENS.secondary }}>
                Past retinal screening assessments
              </p>
            </div>
          </div>

          <button
            type="button"
            onClick={onClose}
            className="p-1.5 rounded-lg transition cursor-pointer"
            style={{ color: TOKENS.secondary }}
            title="Close"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Error Alert */}
        {downloadError && (
          <div
            className="px-5 py-2.5 border-b text-xs flex items-center gap-2"
            style={{
              backgroundColor: TOKENS.warning.bg,
              borderColor: TOKENS.warning.border,
              color: TOKENS.warning.text,
            }}
          >
            <AlertCircle className="w-4 h-4 shrink-0" />
            <span>{downloadError}</span>
          </div>
        )}

        {/* List Body */}
        <div className="flex-1 overflow-y-auto p-5 space-y-3">
          {loading ? (
            <div className="py-12 text-center text-sm flex flex-col items-center gap-2" style={{ color: TOKENS.secondary }}>
              <div
                className="w-6 h-6 rounded-full border-2 border-t-transparent animate-spin"
                style={{ borderColor: TOKENS.primary, borderTopColor: "transparent" }}
              />
              <span>Loading screenings...</span>
            </div>
          ) : screenings.length === 0 ? (
            <div className="py-12 text-center text-sm italic" style={{ color: TOKENS.secondary }}>
              No screenings found. Complete a screening to see it recorded here.
            </div>
          ) : (
            screenings.map((s) => {
              const sid = s.screening_id || s.id;
              const dateStr = s.created_at ? new Date(s.created_at).toLocaleDateString() : "Recent";
              const isDownloadingEn = downloadingId === `${sid}-en`;
              const isDownloadingHi = downloadingId === `${sid}-hi`;
              const isUnc = Boolean(s.is_uncertain || s.referral === "UNCERTAIN");
              const u = getUrgencyTokens(s.urgency, isUnc);

              return (
                <div
                  key={sid}
                  className="p-4 rounded-xl rg-card flex flex-col sm:flex-row sm:items-center justify-between gap-3 transition"
                >
                  <div className="flex items-start gap-3">
                    <SmallEyeIcon size={30} />
                    <div className="space-y-1">
                      <div className="flex items-center gap-2 flex-wrap">
                        <span
                          className="font-mono text-xs font-medium"
                          style={{ color: TOKENS.primary }}
                        >
                          {s.pseudonym_id ? `RG-${s.pseudonym_id.slice(0, 6)}` : `RG-${sid.slice(0, 6)}`}
                        </span>
                        <span
                          className="text-xs font-medium px-2 py-0.5 rounded-full border"
                          style={{
                            backgroundColor: u.bg,
                            color: u.text,
                            borderColor: u.border,
                          }}
                        >
                          {isUnc ? "UNCERTAIN" : s.urgency || s.referral || "ROUTINE"}
                        </span>
                      </div>
                      <div className="flex items-center gap-3 text-xs" style={{ color: TOKENS.secondary }}>
                        <span className="flex items-center gap-1">
                          <Clock className="w-3 h-3" />
                          {dateStr}
                        </span>
                        {s.grade !== null && s.grade !== undefined && (
                          <span>Grade {s.grade}</span>
                        )}
                        {s.status && (
                          <span className="capitalize">
                            Status: {s.status.replace("_", " ")}
                          </span>
                        )}
                      </div>
                    </div>
                  </div>

                  {/* Download PDF Actions */}
                  <div className="flex items-center gap-2 shrink-0">
                    <button
                      type="button"
                      disabled={isDownloadingEn}
                      onClick={() => handleDownloadPdf(sid, "en")}
                      className="rg-btn-3d px-3 py-1.5 rounded-lg text-xs font-medium flex items-center gap-1 cursor-pointer disabled:opacity-50"
                      style={{
                        backgroundColor: TOKENS.primary,
                        color: TOKENS.primaryText,
                        boxShadow: TOKENS.shadows.button3d,
                      }}
                      title="Download English PDF Report"
                    >
                      <Download className="w-3 h-3" />
                      <span>{isDownloadingEn ? "..." : "PDF (EN)"}</span>
                    </button>

                    <button
                      type="button"
                      disabled={isDownloadingHi}
                      onClick={() => handleDownloadPdf(sid, "hi")}
                      className="rg-btn-3d px-3 py-1.5 rounded-lg border text-xs font-medium flex items-center gap-1 cursor-pointer disabled:opacity-50"
                      style={{
                        backgroundColor: TOKENS.card,
                        color: TOKENS.ink,
                        borderColor: TOKENS.border,
                        boxShadow: TOKENS.shadows.surfaceButton3d,
                      }}
                      title="Download Hindi PDF Report"
                    >
                      <Download className="w-3 h-3" />
                      <span>{isDownloadingHi ? "..." : "PDF (HI)"}</span>
                    </button>
                  </div>
                </div>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}

export default MyScreeningsModal;
