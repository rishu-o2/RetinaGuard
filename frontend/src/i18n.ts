/**
 * i18n helper for RetinaGuard frontend.
 *
 * Fetches locale JSON from /config/locale/<lang> and caches it in memory.
 * Falls back to 'en' only for the 'en' locale itself; for other locales,
 * if the fetch fails, shows the key path as placeholder (never silently English).
 */

export interface LocaleLabels {
  referral_required?: string;
  routine_care?: string;
  referral_recommended?: string;
  no_referral_needed?: string;
  estimated_chance_referable?: string;
  follow_up?: string;
  interval_singular?: string;
  interval_plural?: string;
  interval_immediate?: string;
  grade_chip_format?: string;
  uncertain_title?: string;
  uncertain_result?: string;
  uncertain_urgency?: string;
  uncertain_recapture?: string;
  uncertain_default_reason?: string;
  advisory_tag?: string;
  screening_details?: string;
  [key: string]: string | undefined;
}

export interface LocaleHeadings {
  what_this_means?: string;
  what_to_do_next?: string;
  warning_signs?: string;
  healthy_habits?: string;
  nearest_eye_care?: string;
  [key: string]: string | undefined;
}

export interface LocaleUi {
  app_subtitle?: string;
  prototype_banner?: string;
  screening_language?: string;
  consent_text?: string;
  direct_camera_hint?: string;
  gallery_hint?: string;
  analysing_title?: string;
  analysing_steps?: string[];
  unreviewed_banner?: string;
  buttons?: {
    take_photo?: string;
    choose_from_gallery?: string;
    play_audio?: string;
    screen_another_photo?: string;
    how_this_result_was_made?: string;
    [key: string]: string | undefined;
  };
  [key: string]: unknown;
}

export interface LocaleUrgencyLabels {
  ROUTINE?: string;
  SOON?: string;
  PRIORITY?: string;
  URGENT?: string;
  EMERGENCY?: string;
  UNCERTAIN?: string;
  [key: string]: string | undefined;
}

export interface LocaleUrgencyHeadlines {
  ROUTINE?: string;
  SOON?: string;
  PRIORITY?: string;
  URGENT?: string;
  EMERGENCY?: string;
  [key: string]: string | undefined;
}

export interface LocaleGrades {
  "0"?: string;
  "1"?: string;
  "2"?: string;
  "3"?: string;
  "4"?: string;
  [key: string]: string | undefined;
}

export interface LocaleData {
  language?: string;
  language_name?: string;
  reviewed?: boolean;
  grades?: LocaleGrades;
  urgency_labels?: LocaleUrgencyLabels;
  urgency_headlines?: LocaleUrgencyHeadlines;
  headings?: LocaleHeadings;
  labels?: LocaleLabels;
  ui?: LocaleUi;
  [key: string]: unknown;
}

const _cache: Record<string, LocaleData | null> = {};

const isDev = Boolean((import.meta as unknown as { env?: { DEV?: boolean } }).env?.DEV);

export async function fetchLocale(lang: string): Promise<LocaleData | null> {
  const key = lang.toLowerCase().trim();
  if (key in _cache) return _cache[key];

  try {
    const res = await fetch(`/config/locale/${key}`);
    if (!res.ok) throw new Error(`locale ${key} unavailable (${res.status})`);
    const data: LocaleData = await res.json();
    _cache[key] = data;
    return data;
  } catch (err) {
    if (isDev) {
      console.warn(`[i18n] locale '${key}' not available:`, err);
    }
    if (key !== "en") {
      // Try English as fallback only for 'en'
      _cache[key] = null;
      return null;
    }
    _cache[key] = null;
    return null;
  }
}

/**
 * Translate a dot-path key with optional variable substitution.
 * Returns key path as placeholder if key is missing (never silently English).
 */
export function t(
  locale: LocaleData | null,
  path: string,
  vars: Record<string, string | number> = {}
): string {
  if (!locale) {
    if (isDev) console.warn(`[i18n] no locale loaded for key: ${path}`);
    return path;
  }
  const parts = path.split(".");
  let cur: unknown = locale;
  for (const p of parts) {
    if (cur == null || typeof cur !== "object") {
      if (isDev) console.warn(`[i18n] missing key: ${path}`);
      return path;
    }
    cur = (cur as Record<string, unknown>)[p];
  }
  if (typeof cur !== "string") {
    if (isDev) console.warn(`[i18n] key not a string: ${path} (got ${typeof cur})`);
    return path;
  }
  return cur.replace(/\{(\w+)\}/g, (_, k) => String(vars[k] ?? `{${k}}`));
}

/** Format a follow-up interval using locale templates. */
export function formatIntervalLocale(
  locale: LocaleData | null,
  months: number | null | undefined,
  fallback = 12
): string {
  if (!locale?.labels) {
    // Plain English fallback
    const val = months ?? fallback;
    if (val === 0) return "immediate";
    return val === 1 ? "1 month" : `${val} months`;
  }
  if (months === 0) return t(locale, "labels.interval_immediate");
  const val = months ?? fallback;
  if (val === 1) return t(locale, "labels.interval_singular", { n: 1 });
  return t(locale, "labels.interval_plural", { n: val });
}
