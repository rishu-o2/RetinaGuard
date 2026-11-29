/**
 * Playwright screenshots for RetinaGuard Hindi i18n (1280px & 390px):
 *   hindi_switcher, hindi_urgent, hindi_routine, hindi_uncertain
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

const MOCK_TRACE = [
  { agent: "vision", status: "passed", duration_ms: 384.2, note: "Quality: PASS" },
  { agent: "guideline", status: "passed", duration_ms: 12.4, note: "AIOS 2020 / RSSDI 2022" },
  { agent: "safety", status: "passed", duration_ms: 3.1, note: "Deterministic rules applied" },
  { agent: "audit", status: "passed", duration_ms: 14.8, note: "SHA-256 hash chained" },
  { agent: "voice", status: "passed", duration_ms: 18.0, note: "Hindi advisory ready" },
];

const HI_PA = HI_LOCALE.patient_advice;

const MOCK_HINDI_ROUTINE = {
  screening_id: "scr-hi-routine-001",
  created_at: "2026-11-29T09:30:00Z",
  patient_pseudonym_id: "RG-112233",
  eye_side: "OD",
  camera_type: "SMARTPHONE_PORTABLE",
  grade: 0,
  grade_label: HI_LOCALE.grades["0"],
  confidence: 0.962,
  p_referable: 0.038,
  referral: "NON_REFERABLE",
  urgency: "ROUTINE",
  follow_up_interval_months: 12,
  is_uncertain: false,
  clinician_review_mandatory: false,
  unreviewed_translation: true,
  voice_text: `${HI_PA.meaning["0"]} ${HI_PA.next_steps.ROUTINE[0].replace("{interval}", "12 महीने")}`,
  patient_advice: {
    meaning: HI_PA.meaning["0"],
    next_steps: HI_PA.next_steps.ROUTINE.map((s: string) => s.replace("{interval}", "12 महीने")),
    warning_signs_lead_in: HI_PA.warning_signs.lead_in,
    warning_signs: HI_PA.warning_signs.signs,
    healthy_habits: HI_PA.healthy_habits,
    footer: HI_PA.footer,
    spoken_text: `${HI_PA.meaning["0"]} ${HI_PA.next_steps.ROUTINE[0].replace("{interval}", "12 महीने")}`,
    content_reviewed: false,
    review_note: "NEEDS NATIVE-SPEAKER REVIEW",
  },
  trace: MOCK_TRACE,
  audit_hash: "a1b2c3d4e5f60718293a4b5c6d7e8f90",
};

const MOCK_HINDI_URGENT = {
  screening_id: "scr-hi-urgent-002",
  created_at: "2026-11-29T09:45:00Z",
  patient_pseudonym_id: "RG-445566",
  eye_side: "OS",
  camera_type: "TABLETOP",
  grade: 3,
  grade_label: HI_LOCALE.grades["3"],
  confidence: 0.914,
  p_referable: 0.892,
  referral: "REFERABLE",
  urgency: "URGENT",
  follow_up_interval_months: 1,
  is_uncertain: false,
  clinician_review_mandatory: true,
  unreviewed_translation: true,
  voice_text: `${HI_PA.meaning["3"]} ${HI_PA.next_steps.URGENT[0].replace("{interval}", "1 महीने")}`,
  facilities: [
    {
      name: "डॉ. राजेंद्र प्रसाद नेत्र विज्ञान केंद्र, एम्स",
      type: "Tertiary Eye Hospital",
      address: "अंसारी नगर, नई दिल्ली",
      phone: "+91-11-26593101",
    },
  ],
  patient_advice: {
    meaning: HI_PA.meaning["3"],
    next_steps: HI_PA.next_steps.URGENT.map((s: string) => s.replace("{interval}", "1 महीने")),
    warning_signs_lead_in: HI_PA.warning_signs.lead_in,
    warning_signs: HI_PA.warning_signs.signs,
    healthy_habits: HI_PA.healthy_habits,
    footer: HI_PA.footer,
    spoken_text: `${HI_PA.meaning["3"]} ${HI_PA.next_steps.URGENT[0].replace("{interval}", "1 महीने")}`,
    content_reviewed: false,
    review_note: "NEEDS NATIVE-SPEAKER REVIEW",
  },
  trace: MOCK_TRACE,
  audit_hash: "9f8e7d6c5b4a3210fedcba9876543210",
};

const MOCK_HINDI_UNCERTAIN = {
  screening_id: "scr-hi-uncertain-003",
  created_at: "2026-11-29T10:00:00Z",
  patient_pseudonym_id: "RG-778899",
  eye_side: "OD",
  camera_type: "SMARTPHONE_PORTABLE",
  grade: null,
  grade_label: null,
  confidence: null,
  p_referable: null,
  referral: "UNCERTAIN",
  urgency: "n/a",
  follow_up_interval_months: null,
  is_uncertain: true,
  uncertainty_reasons: ["तस्वीर धुंधली है या कम रोशनी में ली गई है"],
  clinician_review_mandatory: true,
  unreviewed_translation: true,
  voice_text: `${HI_PA.meaning.uncertain} ${HI_PA.next_steps.UNCERTAIN.join(" ")}`,
  patient_advice: {
    meaning: HI_PA.meaning.uncertain,
    next_steps: HI_PA.next_steps.UNCERTAIN,
    warning_signs_lead_in: HI_PA.warning_signs.lead_in,
    warning_signs: HI_PA.warning_signs.signs,
    healthy_habits: [],
    footer: HI_PA.footer,
    spoken_text: `${HI_PA.meaning.uncertain} ${HI_PA.next_steps.UNCERTAIN.join(" ")}`,
    content_reviewed: false,
    review_note: "NEEDS NATIVE-SPEAKER REVIEW",
  },
  trace: MOCK_TRACE,
  audit_hash: "3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f",
};

async function setupHindiRoutes(page: Page, screenPayload: any) {
  await page.addInitScript(() => {
    localStorage.setItem("retinaguard_token", "demo-jwt-token");
    localStorage.setItem("retinaguard_role", "clinician");
    localStorage.setItem("retinaguard_email", "clinician@hospital.in");
    localStorage.setItem("retinaguard_3d_enabled", "false");
  });

  await page.route("**/auth/config", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        allow_anonymous_screening: true,
        allow_unreviewed_locales: true,
        allowed_locales: [
          { code: "en", name: "English" },
          { code: "hi", name: "Hindi (हिन्दी)" },
        ],
      }),
    });
  });

  await page.route("**/config/locale/hi", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(HI_LOCALE),
    });
  });

  await page.route("**/config/locale/en", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(EN_LOCALE),
    });
  });

  await page.route("**/referral", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(MOCK_HINDI_URGENT.facilities),
    });
  });

  await page.route("**/screen/", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(screenPayload),
    });
  });
}

async function selectHindiAndUpload(page: Page) {
  await page.goto("/");
  await page.waitForSelector('button:has-text("हिन्दी")', { timeout: 10000 });
  await page.getByRole("button", { name: "हिन्दी" }).click();
  await page.waitForTimeout(300);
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
  await page.waitForTimeout(400);
}

for (const vp of [
  { name: "1280", width: 1280, height: 800 },
  { name: "390", width: 390, height: 844 },
]) {
  test(`Hindi screenshots (${vp.name}px)`, async ({ browser }) => {
    // 1. Switcher / Idle in Hindi
    {
      const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
      const page = await context.newPage();
      await setupHindiRoutes(page, MOCK_HINDI_ROUTINE);
      await page.goto("/");
      await page.waitForSelector('button:has-text("हिन्दी")', { timeout: 10000 });
      await page.getByRole("button", { name: "हिन्दी" }).click();
      await page.waitForTimeout(400);
      await page.screenshot({ path: path.join(SCREENS_DIR, `hindi_switcher_${vp.name}.png`), fullPage: true });
      await context.close();
    }

    // 2. Hindi URGENT
    {
      const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
      const page = await context.newPage();
      await setupHindiRoutes(page, MOCK_HINDI_URGENT);
      await selectHindiAndUpload(page);
      await page.screenshot({ path: path.join(SCREENS_DIR, `hindi_urgent_${vp.name}.png`), fullPage: true });
      await context.close();
    }

    // 3. Hindi ROUTINE
    {
      const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
      const page = await context.newPage();
      await setupHindiRoutes(page, MOCK_HINDI_ROUTINE);
      await selectHindiAndUpload(page);
      await page.screenshot({ path: path.join(SCREENS_DIR, `hindi_routine_${vp.name}.png`), fullPage: true });
      await context.close();
    }

    // 4. Hindi UNCERTAIN
    {
      const context = await browser.newContext({ viewport: { width: vp.width, height: vp.height } });
      const page = await context.newPage();
      await setupHindiRoutes(page, MOCK_HINDI_UNCERTAIN);
      await selectHindiAndUpload(page);
      await page.screenshot({ path: path.join(SCREENS_DIR, `hindi_uncertain_${vp.name}.png`), fullPage: true });
      await context.close();
    }
  });
}
