import { useEffect, useState } from "react";
import { TOKENS, getUrgencyTokens } from "./tokens";
import { SmallEyeIcon } from "./three/FallbackVisuals";

export interface ScreeningItem {
  id: string;
  pseudonym_id: string;
  status: string;
  created_at: string;
  grade: number | null;
  grade_label: string | null;
  urgency: string | null;
  referral: string | null;
  is_uncertain: boolean;
  flag?: string | null;
}

interface ReviewListProps {
  token: string;
  onSelectCase: (screeningId: string) => void;
}

export function ReviewList({ token, onSelectCase }: ReviewListProps) {
  const [screenings, setScreenings] = useState<ScreeningItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  async function fetchQueue() {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch("/screenings?status=pending_review", {
        headers: token ? { Authorization: `Bearer ${token}` } : {},
      });
      if (!res.ok) {
        throw new Error(`Failed to load queue (status ${res.status})`);
      }
      const data = await res.json();
      setScreenings(data);
    } catch (err: any) {
      setError(err.message || "Failed to load review queue");
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    fetchQueue();
  }, [token]);

  return (
    <div className="space-y-4">
      <div className="flex items-center justify-between">
        <div>
          <h2 className="text-xl font-medium" style={{ color: TOKENS.ink }}>
            Clinician review queue
          </h2>
          <p className="text-xs mt-0.5" style={{ color: TOKENS.secondary }}>
            Cases pending ophthalmologist sign-off (clinician review mandatory)
          </p>
        </div>
        <button
          onClick={fetchQueue}
          className="rg-btn-3d text-xs font-medium px-3.5 py-2 rounded-xl cursor-pointer"
          style={{
            backgroundColor: TOKENS.primary,
            color: TOKENS.primaryText,
            boxShadow: TOKENS.shadows.button3d,
          }}
        >
          Refresh queue
        </button>
      </div>

      {loading && (
        <div className="text-center py-10 text-sm" style={{ color: TOKENS.secondary }}>
          Loading pending cases...
        </div>
      )}

      {error && (
        <div
          className="p-3 text-sm rounded-2xl border"
          style={{
            backgroundColor: TOKENS.warning.bg,
            color: TOKENS.warning.text,
            borderColor: TOKENS.warning.border,
          }}
        >
          {error}
        </div>
      )}

      {!loading && !error && screenings.length === 0 && (
        <div
          className="rg-card rounded-2xl p-8 text-center text-sm"
          style={{ color: TOKENS.secondary }}
        >
          No cases currently pending review.
        </div>
      )}

      <div className="space-y-3">
        {screenings.map((sc) => {
          const u = getUrgencyTokens(sc.urgency, sc.is_uncertain);
          return (
            <div
              key={sc.id}
              onClick={() => onSelectCase(sc.id)}
              className="rg-card rounded-2xl p-4 cursor-pointer transition flex items-center justify-between gap-4 hover:translate-y-[-1px]"
            >
              <div className="flex items-center gap-3.5">
                <SmallEyeIcon size={32} />
                <div className="space-y-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className="font-mono text-xs px-2 py-0.5 rounded"
                      style={{
                        backgroundColor: TOKENS.surfaceSubtle,
                        color: TOKENS.ink,
                      }}
                    >
                      {sc.pseudonym_id.slice(0, 12)}…
                    </span>

                    {sc.is_uncertain ? (
                      <span
                        className="text-xs px-2 py-0.5 rounded font-medium border"
                        style={{
                          backgroundColor: TOKENS.urgency.UNCERTAIN.bg,
                          color: TOKENS.urgency.UNCERTAIN.text,
                          borderColor: TOKENS.urgency.UNCERTAIN.border,
                        }}
                      >
                        {sc.flag || "UNCERTAIN — needs review"}
                      </span>
                    ) : (
                      <span
                        className="text-xs px-2 py-0.5 rounded font-medium"
                        style={{
                          backgroundColor: TOKENS.surfaceSubtle,
                          color: TOKENS.ink,
                        }}
                      >
                        {sc.grade_label || `Grade ${sc.grade}`}
                      </span>
                    )}

                    {sc.urgency && (
                      <span
                        className="text-xs px-2 py-0.5 rounded font-medium border"
                        style={{
                          backgroundColor: u.bg,
                          color: u.text,
                          borderColor: u.border,
                        }}
                      >
                        {sc.urgency}
                      </span>
                    )}
                  </div>

                  <p className="text-xs" style={{ color: TOKENS.secondary }}>
                    Created: {new Date(sc.created_at).toLocaleString()}
                  </p>
                </div>
              </div>

              <div
                className="text-sm font-medium ml-4 whitespace-nowrap"
                style={{ color: TOKENS.primary }}
              >
                Review case →
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
