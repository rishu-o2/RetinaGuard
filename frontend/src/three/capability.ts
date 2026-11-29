/**
 * 3D Capability & Safety Detection
 * Checks WebGL availability, prefers-reduced-motion, navigator.connection.saveData,
 * hardwareConcurrency <= 2, and the user's "3D effects" localStorage toggle.
 */

export const EFFECTS_STORAGE_KEY = "retinaguard_3d_enabled";

export type FallbackReason =
  | "none"
  | "disabled_by_user"
  | "reduced_motion"
  | "save_data"
  | "low_concurrency"
  | "no_webgl";

export function read3DEffectsPreference(): boolean {
  try {
    if (typeof localStorage === "undefined") return true;
    const raw = localStorage.getItem(EFFECTS_STORAGE_KEY);
    if (raw === null) return true; // default on
    return raw !== "false";
  } catch {
    return true;
  }
}

export function write3DEffectsPreference(enabled: boolean): void {
  try {
    if (typeof localStorage !== "undefined") {
      localStorage.setItem(EFFECTS_STORAGE_KEY, enabled ? "true" : "false");
    }
  } catch {
    // ignore storage errors
  }
}

export function detectWebGLSupport(): boolean {
  if (typeof document === "undefined") return false;
  try {
    const canvas = document.createElement("canvas");
    const gl =
      canvas.getContext("webgl2", { failIfMajorPerformanceCaveat: false }) ||
      canvas.getContext("webgl", { failIfMajorPerformanceCaveat: false }) ||
      canvas.getContext("experimental-webgl");
    return Boolean(gl);
  } catch {
    return false;
  }
}

export function detectFallbackReason(effectsEnabled: boolean): FallbackReason {
  if (!effectsEnabled) return "disabled_by_user";

  if (typeof window !== "undefined" && typeof window.matchMedia === "function") {
    try {
      if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
        return "reduced_motion";
      }
    } catch {
      // ignore
    }
  }

  if (typeof navigator !== "undefined") {
    const conn = (navigator as any).connection;
    if (conn && conn.saveData === true) {
      return "save_data";
    }
    if (typeof navigator.hardwareConcurrency === "number" && navigator.hardwareConcurrency <= 2) {
      return "low_concurrency";
    }
  }

  if (!detectWebGLSupport()) {
    return "no_webgl";
  }

  return "none";
}

export function isMobileDevice(): boolean {
  if (typeof window === "undefined") return false;
  return window.innerWidth < 768;
}
