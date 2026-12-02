/**
 * RetinaGuard Design Tokens — Option A (Light Teal Palette)
 * Single source of truth for all colours, shadows, and typography.
 * No hard-coded hex colours should appear outside this file.
 */

export const TOKENS = {
  // Core surfaces & ink
  page: "#F4F7F8",
  card: "#FFFFFF",
  ink: "#10242F",
  secondary: "#4A5F69",
  primary: "#0F6B6F",
  primaryHover: "#0B5356",
  primaryText: "#FFFFFF",
  border: "#D5E0E3",
  surfaceSubtle: "#EBF1F3",

  // Urgency tokens (always paired with the urgency word)
  urgency: {
    ROUTINE: {
      bg: "#E3F4EA",
      text: "#14532D",
      border: "#A7DFBE",
      orb: "#16A34A",
      orbEmissive: "#0D5C2B",
    },
    SOON: {
      bg: "#FFF3CD",
      text: "#664D03",
      border: "#F0D27A",
      orb: "#D97706",
      orbEmissive: "#7A4202",
    },
    URGENT: {
      bg: "#FDEBDD",
      text: "#7A3300",
      border: "#E8A56A",
      orb: "#EA580C",
      orbEmissive: "#7A2D05",
    },
    EMERGENCY: {
      bg: "#FCE0E0",
      text: "#7A1212",
      border: "#E99B9B",
      orb: "#DC2626",
      orbEmissive: "#7A1212",
    },
    UNCERTAIN: {
      bg: "#E4EAF2",
      text: "#2F3E55",
      border: "#B8C7DA",
      orb: "#64748B",
      orbEmissive: "#334155",
    },
  },

  // Warning signs box
  warning: {
    bg: "#FCEAEA",
    text: "#7A1F1F",
    border: "#E7A3A3",
  },

  // 3D Eye procedural retina palette
  eye: {
    sclera: "#EEF5F6",
    irisOuter: "#0F6B6F",
    irisInner: "#1C8F94",
    fundusBase: "#9E3B2B",
    fundusEdge: "#4A1812",
    opticDisc: "#FDE68A",
    opticCup: "#FFFBEB",
    macula: "#5E1E14",
    fovea: "#3B100A",
    vessels: "#C81E1E",
    vesselsLight: "#EF4444",
    ambientSphere: "#0F6B6F",
    ambientSphereLight: "#2A9D9F",
    scanRing: "#14B8A6",
  },

  // Light-teal pipeline view (opened only via "How this result was made")
  pipeline: {
    bg: "#FFFFFF",
    stage: "#E4F0F1",
    headerBg: "#FFFFFF",
    ledgerBg: "#F4F7F8",
    border: "#D5E0E3",
    text: "#10242F",
    textMuted: "#4A5F69",
    accent: "#0F6B6F",
    doneChipBg: "#E3F4EA",
    doneChipText: "#14532D",
    earlyExit: "#D97706",
    earlyExitBg: "#FFF3CD",
    earlyExitText: "#664D03",
    skipped: "#94A3B8",
    nodeBg: "#FFFFFF",
    nodeRing: "#0F6B6F",
    highlightBg: "#E4F0F1",
    nodes: {
      vision: "#0F6B6F",
      guideline: "#0F6B6F",
      safety: "#0F6B6F",
      audit: "#0F6B6F",
      voice: "#0F6B6F",
    },
  },

  // Soft two-layer depth shadows
  shadows: {
    card: "0 2px 6px rgba(16, 36, 47, 0.05), 0 12px 28px -6px rgba(16, 36, 47, 0.10)",
    cardElevated: "0 4px 10px rgba(16, 36, 47, 0.06), 0 20px 40px -10px rgba(16, 36, 47, 0.14)",
    button3d: "0 4px 0 #0A4A4D, 0 8px 18px -4px rgba(15, 107, 111, 0.30)",
    button3dPressed: "0 1px 0 #0A4A4D, 0 3px 8px -2px rgba(15, 107, 111, 0.25)",
    surfaceButton3d: "0 4px 0 #C4D3D7, 0 8px 18px -4px rgba(16, 36, 47, 0.10)",
    surfaceButton3dPressed: "0 1px 0 #C4D3D7, 0 3px 8px -2px rgba(16, 36, 47, 0.08)",
  },

  typography: {
    fontFamily:
      'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif',
    baseSize: "16px",
  },
} as const;

export type UrgencyKey = keyof typeof TOKENS.urgency;

export function getUrgencyTokens(rawUrgency?: string | null, isUncertain?: boolean) {
  if (isUncertain) return TOKENS.urgency.UNCERTAIN;
  const norm = (rawUrgency || "").toUpperCase().trim();
  if (norm === "EMERGENCY") return TOKENS.urgency.EMERGENCY;
  if (norm === "URGENT") return TOKENS.urgency.URGENT;
  if (norm === "SOON" || norm === "PRIORITY") return TOKENS.urgency.SOON;
  if (norm === "UNCERTAIN") return TOKENS.urgency.UNCERTAIN;
  return TOKENS.urgency.ROUTINE;
}
