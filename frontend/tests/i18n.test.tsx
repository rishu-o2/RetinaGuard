import test from "node:test";
import assert from "node:assert";
import fs from "node:fs";
import path from "node:path";
import React from "react";
import { render, cleanup, waitFor } from "@testing-library/react";

import { ResultCard, App } from "../src/App";
import type { LocaleData } from "../src/i18n";

const hiLocalePath = path.resolve(process.cwd(), "../configs/locales/hi.json");
const hiLocale = JSON.parse(fs.readFileSync(hiLocalePath, "utf-8")) as LocaleData & {
  patient_advice: {
    meaning: Record<string, string>;
    next_steps: Record<string, string[]>;
    warning_signs: { lead_in: string; signs: string[] };
    healthy_habits: string[];
    footer: string;
  };
};

const ALLOWED_LATIN = /\b(?:DR|ICDR|AI|RetinaGuard|PDF|Browser|voice|OD|OS)\b/g;

function buildHindiAdvice(grade: number | null, urgency: string, isUncertain: boolean, months: number | null) {
  const pa = hiLocale.patient_advice;
  const meaningKey = isUncertain || grade === null ? "uncertain" : String(grade);
  const nextKey = isUncertain ? "UNCERTAIN" : urgency;
  const intervalStr =
    months === 0
      ? (hiLocale.labels?.interval_immediate ?? "तुरंत")
      : (hiLocale.labels?.interval_plural ?? "{n} महीने").replace("{n}", String(months ?? 12));

  const nextSteps = (pa.next_steps[nextKey] || []).map((s) => s.replace("{interval}", intervalStr));
  return {
    meaning: pa.meaning[meaningKey] || "",
    next_steps: nextSteps,
    warning_signs_lead_in: pa.warning_signs.lead_in,
    warning_signs: pa.warning_signs.signs,
    healthy_habits: urgency === "EMERGENCY" || isUncertain ? [] : pa.healthy_habits,
    footer: pa.footer,
    spoken_text: `${pa.meaning[meaningKey] || ""} ${nextSteps.join(" ")}`,
    content_reviewed: false,
    review_note: "NEEDS NATIVE-SPEAKER REVIEW",
  };
}

const CASES: Array<{ grade: number | null; urgency: string; referral: string; months: number | null; uncertain: boolean }> = [
  { grade: 0, urgency: "ROUTINE", referral: "NON_REFERABLE", months: 12, uncertain: false },
  { grade: 1, urgency: "SOON", referral: "REFERABLE", months: 6, uncertain: false },
  { grade: 2, urgency: "SOON", referral: "REFERABLE", months: 3, uncertain: false },
  { grade: 3, urgency: "URGENT", referral: "REFERABLE", months: 1, uncertain: false },
  { grade: 4, urgency: "EMERGENCY", referral: "REFERABLE", months: 0, uncertain: false },
  { grade: null, urgency: "UNCERTAIN", referral: "UNCERTAIN", months: null, uncertain: true },
];

for (const c of CASES) {
  test(`i18n Hindi purity: Grade ${c.grade ?? "uncertain"} (${c.urgency}) has no unexpected Latin text`, () => {
    cleanup();
    const advice = buildHindiAdvice(c.grade, c.urgency, c.uncertain, c.months);
    const mockResult = {
      screening_id: `scr-hi-${c.urgency}`,
      grade: c.grade,
      grade_label: c.grade !== null ? hiLocale.grades?.[String(c.grade)] : null,
      confidence: 0.91,
      p_referable: c.uncertain ? null : 0.45,
      referral: c.referral,
      urgency: c.urgency,
      follow_up_interval_months: c.months,
      is_uncertain: c.uncertain,
      uncertainty_reasons: c.uncertain ? ["फोटो धुंधली है"] : undefined,
      voice_text: advice.spoken_text,
      patient_advice: advice,
      unreviewed_translation: true,
    };

    const { container } = render(
      <ResultCard
        result={mockResult}
        language="hi"
        locale={hiLocale}
        voiceProviderName="Browser voice"
        onPlayAudio={() => {}}
      />
    );

    // Clone and remove hidden aria-hidden prototype banner (sr/print only)
    const visibleText = (container.textContent || "")
      .replace("Prototype, not clinically validated", "")
      .replace(ALLOWED_LATIN, "");

    const latinRuns = visibleText.match(/[A-Za-z]{3,}/g) || [];
    assert.deepStrictEqual(
      latinRuns,
      [],
      `Unexpected Latin runs in Hindi UI for ${c.urgency}: ${JSON.stringify(latinRuns)}`
    );
  });
}

test("i18n Switcher: incomplete locales are hidden when /auth/config returns only complete locales", async () => {
  cleanup();
  const origFetch = globalThis.fetch;
  const origStorage = globalThis.localStorage;

  const store: Record<string, string> = {
    retinaguard_token: "test-token",
    retinaguard_role: "screener",
    retinaguard_email: "demo@retinaguard.local",
  };
  Object.defineProperty(globalThis, "localStorage", {
    value: {
      getItem: (k: string) => store[k] ?? null,
      setItem: (k: string, v: string) => { store[k] = v; },
      removeItem: (k: string) => { delete store[k]; },
    },
    configurable: true,
  });

  globalThis.fetch = (async (input: RequestInfo | URL) => {
    const url = typeof input === "string" ? input : input.toString();
    if (url.includes("/auth/config")) {
      return new Response(
        JSON.stringify({
          allow_anonymous: true,
          allowed_locales: [
            { code: "en", name: "English" },
            { code: "hi", name: "Hindi (हिन्दी)" },
          ],
        }),
        { status: 200, headers: { "Content-Type": "application/json" } }
      );
    }
    if (url.includes("/config/locale/en")) {
      const enPath = path.resolve(process.cwd(), "../configs/locales/en.json");
      return new Response(fs.readFileSync(enPath, "utf-8"), { status: 200 });
    }
    return new Response("{}", { status: 404 });
  }) as typeof fetch;

  try {
    const { container } = render(<App />);
    await waitFor(() => {
      const text = container.textContent || "";
      assert.ok(text.includes("English"), "English pill should be visible");
      assert.ok(text.includes("हिन्दी"), "Hindi pill should be visible");
    });
    const text = container.textContent || "";
    assert.ok(!text.includes("Telugu") && !text.includes("తెలుగు"), "Incomplete Telugu locale must not appear");
    assert.ok(!text.includes("Tamil") && !text.includes("தமிழ்"), "Incomplete Tamil locale must not appear");
  } finally {
    globalThis.fetch = origFetch;
    Object.defineProperty(globalThis, "localStorage", { value: origStorage, configurable: true });
    cleanup();
  }
});

test("i18n Voice box: Hindi result displays Devanagari voice_text", () => {
  cleanup();
  const advice = buildHindiAdvice(0, "ROUTINE", false, 12);
  const { container } = render(
    <ResultCard
      result={{
        screening_id: "scr-voice-hi",
        grade: 0,
        confidence: 0.96,
        referral: "NON_REFERABLE",
        urgency: "ROUTINE",
        follow_up_interval_months: 12,
        is_uncertain: false,
        voice_text: advice.spoken_text,
        patient_advice: advice,
      }}
      language="hi"
      locale={hiLocale}
    />
  );
  const text = container.textContent || "";
  assert.ok(/[\u0900-\u097F]/.test(text), "Voice box and card must render Devanagari text");
  assert.ok(text.includes(advice.meaning), "Card must display Hindi meaning from patient_advice");
});
