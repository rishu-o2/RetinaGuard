/**
 * Playwright screenshots for RetinaGuard Light Pipeline View (#pipeline) at 1280px & 390px:
 *   pipeline_normal, pipeline_uncertain, pipeline_hindi, pipeline_fallback (reducedMotion: "reduce")
 * Saved to reports/screens/ (git-ignored).
 */
import { test, Page } from "@playwright/test";
import path from "path";
import fs from "fs";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SCREENS_DIR = path.resolve(__dirname, "../../reports/screens");
fs.mkdirSync(SCREENS_DIR, { recursive: true });

const LOCALES_DIR = path.resolve(__dirname, "../../configs/locales");
const HI_LOCALE = JSON.parse(fs.readFileSync(path.join(LOCALES_DIR, "hi.json"), "utf-8"));
const EN_LOCALE = JSON.parse(fs.readFileSync(path.join(LOCALES_DIR, "en.json"), "utf-8"));

const SAMPLE_FUNDUS = path.resolve(__dirname, "../../data/processed/cache_256/aptos/000c1434d8d7.png");

function getSampleImageBuffer(): Buffer {
  if (fs.existsSync(SAMPLE_FUNDUS)) {
    return fs.readFileSync(SAMPLE_FUNDUS);
  }
  return Buffer.from(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwADhQGAWjR9awAAAABJRU5ErkJggg==",
    "base64"
  );
}

const MOCK_NORMAL_RESULT = {
  screening_id: "scr-pipe-normal-001",
  created_at: "2026-12-02T09:00:00Z",
  patient_pseudonym_id: "RG-102030",
  eye_side: "OD",
  camera_type: "TABLETOP",
  grade: 2,
  grade_label: "Moderate Non-Proliferative Diabetic Retinopathy",
  confidence: 0.912,
  p_referable: 0.412,
  referral: "REFERABLE",
  urgency: "URGENT",
  follow_up_interval_months: 1,
  is_uncertain: false,
  guideline_sources: ["AIOS 2020", "RSSDI 2022"],
  audit_record_number: 7,
  audit_chain_intact: true,
  voice_provider: "Sarvam AI",
  voice_text: "Moderate diabetic retinopathy detected. Please see an eye specialist within 1 month.",
  patient_advice: EN_LOCALE.patient_advice
    ? {
        meaning: EN_LOCALE.patient_advice.meaning["2"],
        next_steps: EN_LOCALE.patient_advice.next_steps.URGENT.map((s: string) => s.replace("{interval}", "1 month")),
        warning_signs_lead_in: EN_LOCALE.patient_advice.warning_signs.lead_in,
        warning_signs: EN_LOCALE.patient_advice.warning_signs.signs,
        healthy_habits: EN_LOCALE.patient_advice.healthy_habits,
        footer: EN_LOCALE.patient_advice.footer,
        spoken_text: "Moderate diabetic retinopathy detected.",
        content_reviewed: true,
        review_note: "",
      }
    : undefined,
  trace: [
    { agent: "vision", status: "passed", duration_ms: 384.2, note: "Grade 2" },
    { agent: "guideline", status: "passed", duration_ms: 12.4, note: "AIOS 2020 / RSSDI 2022" },
    { agent: "safety", status: "passed", duration_ms: 3.1, note: "Deterministic rules" },
    { agent: "audit", status: "passed", duration_ms: 14.8, note: "Chain intact" },
    { agent: "voice", status: "passed", duration_ms: 18.0, note: "Audio ready" },
  ],
  audit_hash: "a1b2c3d4e5f60718293a4b5c6d7e8f90",
};

const MOCK_UNCERTAIN_RESULT = {
  screening_id: "scr-pipe-unc-002",
  created_at: "2026-12-02T09:10:00Z",
  patient_pseudonym_id: "RG-405060",
  eye_side: "OS",
  camera_type: "SMARTPHONE_PORTABLE",
  grade: null,
  grade_label: null,
  confidence: null,
  p_referable: null,
  referral: "UNCERTAIN",
  urgency: "n/a",
  follow_up_interval_months: null,
  is_uncertain: true,
  rejection_reason: "image is too blurry for reliable grading",
  uncertainty_reasons: ["image is too blurry for reliable grading"],
  audit_record_number: 8,
  audit_chain_intact: true,
  voice_provider: "Browser voice",
  voice_text: "This photo could not be assessed reliably.",
  patient_advice: {
    meaning: EN_LOCALE.patient_advice.meaning.uncertain,
    next_steps: EN_LOCALE.patient_advice.next_steps.UNCERTAIN,
    warning_signs_lead_in: EN_LOCALE.patient_advice.warning_signs.lead_in,
    warning_signs: EN_LOCALE.patient_advice.warning_signs.signs,
    healthy_habits: [],
    footer: EN_LOCALE.patient_advice.footer,
    spoken_text: "This photo could not be assessed reliably.",
    content_reviewed: true,
    review_note: "",
  },
  trace: [
    { agent: "vision", status: "early_exit", duration_ms: 48.5, note: "Blur quality check failed" },
    { agent: "guideline", status: "skipped", duration_ms: 0.0, note: "Skipped on early exit" },
    { agent: "safety", status: "passed", duration_ms: 2.0, note: "Routed to clinician review" },
    { agent: "audit", status: "passed", duration_ms: 11.2, note: "Chain intact" },
    { agent: "voice", status: "passed", duration_ms: 14.0, note: "Recapture advisory ready" },
  ],
  audit_hash: "3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f",
};

const HI_PA = HI_LOCALE.patient_advice;
const MOCK_HINDI_RESULT = {
  screening_id: "scr-pipe-hi-003",
  created_at: "2026-12-02T09:20:00Z",
  patient_pseudonym_id: "RG-708090",
  eye_side: "OD",
  camera_type: "TABLETOP",
  grade: 3,
  grade_label: HI_LOCALE.grades["3"],
  confidence: 0.914,
  p_referable: 0.892,
  referral: "REFERABLE",
  urgency: "URGENT",
  follow_up_interval_months: 1,
  is_uncertain: false,
  unreviewed_translation: true,
  report_requested_lang: "hi",
  audit_record_number: 12,
  audit_chain_intact: true,
  voice_provider: "gTTS",
  voice_text: `${HI_PA.meaning["3"]} ${HI_PA.next_steps.URGENT[0].replace("{interval}", "1 महीने")}`,
  patient_advice: {
    meaning: HI_PA.meaning["3"],
    next_steps: HI_PA.next_steps.URGENT.map((s: string) => s.replace("{interval}", "1 महीने")),
    warning_signs_lead_in: HI_PA.warning_signs.lead_in,
    warning_signs: HI_PA.warning_signs.signs,
    healthy_habits: HI_PA.healthy_habits,
    footer: HI_PA.footer,
    spoken_text: `${HI_PA.meaning["3"]}`,
    content_reviewed: false,
    review_note: "NEEDS NATIVE-SPEAKER REVIEW",
  },
  trace: [
    { agent: "vision", status: "passed", duration_ms: 412.0, note: "Grade 3" },
    { agent: "guideline", status: "passed", duration_ms: 14.5, note: "Standard templates" },
    { agent: "safety", status: "passed", duration_ms: 3.5, note: "Deterministic rules" },
    { agent: "audit", status: "passed", duration_ms: 15.0, note: "Chain intact" },
    { agent: "voice", status: "passed", duration_ms: 210.0, note: "gTTS hi-IN" },
  ],
  audit_hash: "9f8e7d6c5b4a3210fedcba9876543210",
};

async function setupRoutes(page: Page, payload: any, effectsEnabled = true) {
  await page.addInitScript((enabled: boolean) => {
    localStorage.setItem("retinaguard_token", "demo-jwt-token");
    localStorage.setItem("retinaguard_role", "clinician");
    localStorage.setItem("retinaguard_email", "clinician@hospital.in");
    localStorage.setItem("retinaguard_3d_enabled", enabled ? "true" : "false");
  }, effectsEnabled);

  await page.route("**/auth/config", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        allow_anonymous_screening: true,
        allow_unreviewed_locales: true,
        show_pipeline_view: true,
        allowed_locales: [
          { code: "en", name: "English" },
          { code: "hi", name: "Hindi (हिन्दी)" },
        ],
      }),
    });
  });

  await page.route("**/config/locale/en", async (route) => {
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(EN_LOCALE) });
  });

  await page.route("**/config/locale/hi", async (route) => {
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(HI_LOCALE) });
  });

  await page.route("**/referral", async (route) => {
    await route.fulfill({ status: 200, contentType: "application/json", body: "[]" });
  });

  await page.route("**/screen/", async (route) => {
    await route.fulfill({ status: 200, contentType: "application/json", body: JSON.stringify(payload) });
  });
}

async function openPipelineForPayload(page: Page, hindi = false) {
  await page.goto("/");
  if (hindi) {
    await page.waitForSelector('button:has-text("हिन्दी")', { timeout: 10000 });
    await page.getByRole("button", { name: "हिन्दी" }).click();
    await page.waitForTimeout(300);
  }
  const checkbox = page.locator('input[type="checkbox"]').first();
  if (!(await checkbox.isChecked())) {
    await checkbox.check();
  }
  const fileInputs = page.locator('input[type="file"]');
  await fileInputs.nth(1).setInputFiles({
    name: "fundus.png",
    mimeType: "image/png",
    buffer: getSampleImageBuffer(),
  });
  await page.waitForSelector("#result-printable", { timeout: 15000 });
  const btnText = hindi ? "यह परिणाम कैसे बना" : "How this result was made";
  await page.getByRole("button", { name: btnText }).click();
  await page.waitForSelector('[data-testid="pipeline-panel"]', { timeout: 10000 });
  await page.waitForTimeout(700);
}

for (const vp of [
  { name: "1280", width: 1280, height: 800 },
  { name: "390", width: 390, height: 844 },
]) {
  test(`Pipeline screenshots (${vp.name}px)`, async ({ browser }) => {
    // 1. Normal trace (3D light stage)
    {
      const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
      const page = await context.newPage();
      await setupRoutes(page, MOCK_NORMAL_RESULT, true);
      await openPipelineForPayload(page, false);
      await page.screenshot({ path: path.join(SCREENS_DIR, `pipeline_normal_${vp.name}.png`), fullPage: true });
      await context.close();
    }

    // 2. UNCERTAIN early-exit trace
    {
      const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
      const page = await context.newPage();
      await setupRoutes(page, MOCK_UNCERTAIN_RESULT, true);
      await openPipelineForPayload(page, false);
      await page.screenshot({ path: path.join(SCREENS_DIR, `pipeline_uncertain_${vp.name}.png`), fullPage: true });
      await context.close();
    }

    // 3. Hindi trace
    {
      const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
      const page = await context.newPage();
      await setupRoutes(page, MOCK_HINDI_RESULT, true);
      await openPipelineForPayload(page, true);
      await page.screenshot({ path: path.join(SCREENS_DIR, `pipeline_hindi_${vp.name}.png`), fullPage: true });
      await context.close();
    }

    // 4. Fallback with reduced motion
    {
      const context = await browser.newContext({
        viewport: { width: vp.width, height: vp.height },
        reducedMotion: "reduce",
      });
      const page = await context.newPage();
      await setupRoutes(page, MOCK_NORMAL_RESULT, true);
      await openPipelineForPayload(page, false);
      await page.screenshot({ path: path.join(SCREENS_DIR, `pipeline_fallback_${vp.name}.png`), fullPage: true });
      await context.close();
    }
  });
}
