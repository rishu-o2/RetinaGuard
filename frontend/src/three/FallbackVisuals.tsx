/**
 * Flat SVG Fallbacks for 3D Scenes & Small 3D-Styled Eye Icons
 * Used when WebGL is unavailable, prefers-reduced-motion is set, saveData is true,
 * hardwareConcurrency <= 2, or "3D effects" is switched off.
 * All colours come from tokens.ts.
 */
import { TOKENS, getUrgencyTokens } from "../tokens";

export function RetinaFallbackSvg({
  size = 180,
  scanning = false,
  className = "",
}: {
  size?: number;
  scanning?: boolean;
  className?: string;
}) {
  return (
    <div
      data-testid="retina-fallback-svg"
      className={`relative inline-flex items-center justify-center select-none ${className}`}
      style={{ width: size, height: size }}
      aria-hidden="true"
    >
      <svg viewBox="0 0 200 200" width={size} height={size} fill="none">
        <defs>
          <radialGradient id="rg-fallback-fundus" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stopColor={TOKENS.eye.fundusBase} />
            <stop offset="72%" stopColor={TOKENS.eye.fundusEdge} />
            <stop offset="100%" stopColor={TOKENS.eye.irisOuter} />
          </radialGradient>
          <radialGradient id="rg-fallback-glass" cx="35%" cy="30%" r="65%">
            <stop offset="0%" stopColor={TOKENS.card} stopOpacity="0.45" />
            <stop offset="55%" stopColor={TOKENS.eye.irisInner} stopOpacity="0.1" />
            <stop offset="100%" stopColor={TOKENS.eye.irisOuter} stopOpacity="0.35" />
          </radialGradient>
        </defs>

        {/* Outer sclera / iris ring */}
        <circle
          cx="100"
          cy="100"
          r="94"
          fill={TOKENS.eye.sclera}
          stroke={TOKENS.border}
          strokeWidth="3"
        />
        <circle cx="100" cy="100" r="84" fill="url(#rg-fallback-fundus)" />

        {/* Optic disc & cup */}
        <circle cx="68" cy="100" r="16" fill={TOKENS.eye.opticDisc} opacity="0.92" />
        <circle cx="68" cy="100" r="7" fill={TOKENS.eye.opticCup} opacity="0.95" />

        {/* Macula & fovea */}
        <circle cx="128" cy="102" r="15" fill={TOKENS.eye.macula} opacity="0.65" />
        <circle cx="128" cy="102" r="4" fill={TOKENS.eye.fovea} opacity="0.9" />

        {/* Retinal vascular arcades */}
        <path
          d="M68 94 C78 68, 102 48, 134 45 C154 43, 174 56, 180 68"
          stroke={TOKENS.eye.vessels}
          strokeWidth="3"
          strokeLinecap="round"
        />
        <path
          d="M68 106 C78 132, 102 152, 136 155 C156 157, 174 144, 180 132"
          stroke={TOKENS.eye.vessels}
          strokeWidth="3"
          strokeLinecap="round"
        />
        <path
          d="M68 97 C88 84, 112 81, 146 86"
          stroke={TOKENS.eye.vesselsLight}
          strokeWidth="1.8"
          strokeLinecap="round"
        />
        <path
          d="M68 103 C88 116, 112 119, 146 114"
          stroke={TOKENS.eye.vesselsLight}
          strokeWidth="1.8"
          strokeLinecap="round"
        />
        <path
          d="M60 98 Q44 92 26 95"
          stroke={TOKENS.eye.vessels}
          strokeWidth="1.8"
          strokeLinecap="round"
        />
        <path
          d="M60 103 Q44 110 28 108"
          stroke={TOKENS.eye.vessels}
          strokeWidth="1.6"
          strokeLinecap="round"
        />

        {/* Glass cornea highlight */}
        <circle cx="100" cy="100" r="84" fill="url(#rg-fallback-glass)" />

        {/* Static scan ring indicator when analysing */}
        {scanning && (
          <circle
            cx="100"
            cy="100"
            r="90"
            stroke={TOKENS.eye.scanRing}
            strokeWidth="3"
            strokeDasharray="10 6"
          />
        )}
      </svg>
    </div>
  );
}

export function UrgencyOrbFallbackSvg({
  urgency,
  isUncertain,
  size = 64,
}: {
  urgency?: string | null;
  isUncertain?: boolean;
  size?: number;
}) {
  const u = getUrgencyTokens(urgency, isUncertain);
  return (
    <div
      data-testid="urgency-orb-fallback"
      className="inline-flex items-center justify-center select-none"
      style={{ width: size, height: size }}
      aria-hidden="true"
    >
      <svg viewBox="0 0 80 80" width={size} height={size} fill="none">
        <defs>
          <radialGradient id={`orb-${u.orb.replace("#", "")}`} cx="35%" cy="30%" r="65%">
            <stop offset="0%" stopColor={TOKENS.card} stopOpacity="0.85" />
            <stop offset="45%" stopColor={u.orb} />
            <stop offset="100%" stopColor={u.orbEmissive} />
          </radialGradient>
        </defs>
        <circle
          cx="40"
          cy="40"
          r="30"
          fill={`url(#orb-${u.orb.replace("#", "")})`}
          stroke={u.border}
          strokeWidth="2"
        />
      </svg>
    </div>
  );
}

/** Small 3D-styled SVG eye icon for Review / My Screenings rows (no WebGL per row) */
export function SmallEyeIcon({ size = 28 }: { size?: number }) {
  return (
    <svg
      viewBox="0 0 36 36"
      width={size}
      height={size}
      fill="none"
      aria-hidden="true"
      className="shrink-0"
    >
      <defs>
        <radialGradient id="rg-mini-eye" cx="35%" cy="30%" r="70%">
          <stop offset="0%" stopColor={TOKENS.card} />
          <stop offset="55%" stopColor={TOKENS.surfaceSubtle} />
          <stop offset="100%" stopColor={TOKENS.border} />
        </radialGradient>
        <radialGradient id="rg-mini-iris" cx="38%" cy="32%" r="68%">
          <stop offset="0%" stopColor={TOKENS.eye.irisInner} />
          <stop offset="100%" stopColor={TOKENS.eye.irisOuter} />
        </radialGradient>
      </defs>
      <circle cx="18" cy="18" r="16" fill="url(#rg-mini-eye)" stroke={TOKENS.border} strokeWidth="1.5" />
      <circle cx="18" cy="18" r="9.5" fill="url(#rg-mini-iris)" />
      <circle cx="18" cy="18" r="4" fill={TOKENS.ink} />
      <circle cx="15" cy="15" r="2" fill={TOKENS.card} opacity="0.85" />
    </svg>
  );
}
