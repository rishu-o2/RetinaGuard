/**
 * Playwright screenshots + login FPS measurement for RetinaGuard 3D Option A.
 * Captures 1280px and 390px views to reports/screens/ (git-ignored):
 *   login, idle, analysing, result_routine, result_urgent, result_uncertain,
 *   review_list, pipeline, fallback (reducedMotion: "reduce").
 */
import { test, Page } from "@playwright/test";
import path from "path";
import fs from "fs";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const SCREENS_DIR = path.resolve(__dirname, "../../reports/screens");
fs.mkdirSync(SCREENS_DIR, { recursive: true });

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
  { agent: "vision", status: "passed", duration_ms: 384.2, note: "Quality: PASS | Grade: 2" },
  { agent: "guideline", status: "passed", duration_ms: 12.4, note: "AIOS 2020 / RSSDI 2022" },
  { agent: "safety", status: "passed", duration_ms: 3.1, note: "Deterministic rules applied" },
  { agent: "audit", status: "passed", duration_ms: 14.8, note: "SHA-256 hash chained" },
  { agent: "voice", status: "passed", duration_ms: 18.0, note: "English advisory ready" },
];

const MOCK_ROUTINE_RESULT = {
  screening_id: "scr-routine-001",
  created_at: "2026-11-29T09:30:00Z",
  patient_pseudonym_id: "RG-112233",
  eye_side: "OD",
  camera_type: "SMARTPHONE_PORTABLE",
  grade: 0,
  grade_label: "No Diabetic Retinopathy (Grade 0)",
  grade_label_en: "No Diabetic Retinopathy (Grade 0)",
  confidence: 0.962,
  p_referable: 0.038,
  referral: "NON_REFERABLE",
  urgency: "ROUTINE",
  follow_up_interval_months: 12,
  is_uncertain: false,
  clinician_review_mandatory: true,
  voice_text: "No signs of diabetic retinopathy were found. Please return for routine screening in 12 months.",
  patient_advice: {
    meaning: "This screening photo looks normal with no visible signs of diabetic retinopathy.",
    next_steps: [
      "Return for your routine eye check in 12 months.",
      "Keep managing your blood sugar and blood pressure.",
    ],
    warning_signs_lead_in: "If you notice any of these, get eye care the same day, whatever this result says.",
    warning_signs: [
      "Sudden loss or blurring of vision.",
      "Many new floating spots or dark strings.",
      "Flashes of light.",
      "A dark curtain or shadow over part of your vision.",
    ],
    healthy_habits: [
      "Keep blood sugar, blood pressure, and cholesterol within your target range.",
      "Avoid smoking and stay active.",
    ],
    footer: "Research prototype. Not a medical device. Not clinically validated.",
    spoken_text: "No signs of diabetic retinopathy were found.",
    content_reviewed: true,
    review_note: "",
  },
  trace: MOCK_TRACE,
  audit_hash: "a1b2c3d4e5f60718293a4b5c6d7e8f90",
};

const MOCK_URGENT_RESULT = {
  screening_id: "scr-urgent-002",
  created_at: "2026-11-29T09:35:00Z",
  patient_pseudonym_id: "RG-482910",
  eye_side: "OD",
  camera_type: "SMARTPHONE_PORTABLE",
  grade: 3,
  grade_label: "Severe Non-Proliferative DR (Grade 3)",
  grade_label_en: "Severe Non-Proliferative DR (Grade 3)",
  confidence: 0.914,
  p_referable: 0.914,
  referral: "REFERABLE",
  urgency: "URGENT",
  follow_up_interval_months: 1,
  is_uncertain: false,
  clinician_review_mandatory: true,
  voice_text: "Severe diabetic retinopathy signs detected. Please see an eye specialist within 1 month.",
  facilities: [
    {
      name: "District Eye Care Centre",
      address: "Civil Hospital Road, Ward 4",
      phone: "+91-11-23456789",
    },
  ],
  patient_advice: {
    meaning: "This screening photo shows signs of severe diabetic retinopathy that need prompt specialist attention.",
    next_steps: [
      "Book an appointment with an eye specialist within 1 month.",
      "Bring this screening summary to your appointment.",
    ],
    warning_signs_lead_in: "If you notice any of these, get eye care the same day, whatever this result says.",
    warning_signs: [
      "Sudden loss or blurring of vision.",
      "Many new floating spots or dark strings.",
      "Flashes of light.",
      "A dark curtain or shadow over part of your vision.",
    ],
    healthy_habits: [
      "Continue prescribed diabetes and blood pressure medicines.",
    ],
    footer: "Research prototype. Not a medical device. Not clinically validated.",
    spoken_text: "Severe diabetic retinopathy signs detected.",
    content_reviewed: true,
    review_note: "",
  },
  trace: MOCK_TRACE,
  audit_hash: "9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c",
};

const MOCK_UNCERTAIN_RESULT = {
  screening_id: "scr-uncertain-003",
  created_at: "2026-11-29T09:40:00Z",
  patient_pseudonym_id: "RG-193847",
  eye_side: "OD",
  camera_type: "SMARTPHONE_PORTABLE",
  grade: null,
  grade_label: "UNCERTAIN",
  confidence: null,
  referral: "UNCERTAIN",
  urgency: "n/a",
  follow_up_interval_months: null,
  is_uncertain: true,
  uncertainty_reasons: ["Image failed blur quality check (Laplacian variance 7.2 < 12.2 threshold)"],
  rejection_reason: "Image failed blur quality check (Laplacian variance 7.2 < 12.2 threshold)",
  clinician_review_mandatory: true,
  voice_text: "The photo was not clear enough to check safely. Please retake the photo in good light.",
  patient_advice: {
    meaning: "This photo could not be assessed reliably.",
    next_steps: [
      "Retake the photo in good light with the eye centred, if possible.",
      "A clinician will review this case.",
      "Do not rely on this result.",
    ],
    warning_signs_lead_in: "If you notice any of these, get eye care the same day, whatever this result says.",
    warning_signs: [
      "Sudden loss or blurring of vision.",
      "Many new floating spots or dark strings.",
      "Flashes of light.",
      "A dark curtain or shadow over part of your vision.",
    ],
    healthy_habits: [],
    footer: "Research prototype. Not a medical device. Not clinically validated.",
    spoken_text: "The photo was not clear enough to check safely.",
    content_reviewed: true,
    review_note: "",
  },
  trace: [
    { agent: "vision", status: "early_exit", duration_ms: 48.5, note: "Blur quality check failed" },
    { agent: "guideline", status: "skipped", duration_ms: 0.0, note: "Skipped on uncertain path" },
    { agent: "safety", status: "passed", duration_ms: 1.9, note: "Routed to clinician review" },
    { agent: "audit", status: "passed", duration_ms: 11.2, note: "SHA-256 hash chained" },
    { agent: "voice", status: "passed", duration_ms: 14.0, note: "Recapture advisory ready" },
  ],
  audit_hash: "3c4d5e6f7a8b9c0d1e2f3a4b5c6d7e8f",
};

const MOCK_REVIEW_LIST = [
  {
    id: "rev-001",
    pseudonym_id: "7f83b1657ff1fc53b92d",
    status: "pending_review",
    created_at: "2026-11-29T09:10:00Z",
    grade: 3,
    grade_label: "Severe NPDR (Grade 3)",
    urgency: "URGENT",
    referral: "REFERABLE",
    is_uncertain: false,
  },
  {
    id: "rev-002",
    pseudonym_id: "9a4c2d118b7e3f015a6c",
    status: "pending_review",
    created_at: "2026-11-29T08:45:00Z",
    grade: null,
    grade_label: null,
    urgency: "n/a",
    referral: "UNCERTAIN",
    is_uncertain: true,
    flag: "Blurry capture — clinician review",
  },
];

async function setupRoutes(
  page: Page,
  options: {
    authenticated?: boolean;
    screenPayload?: any;
    screenDelayMs?: number;
  } = {}
) {
  const { authenticated = true, screenPayload = MOCK_ROUTINE_RESULT, screenDelayMs = 0 } = options;

  if (authenticated) {
    await page.addInitScript(() => {
      localStorage.setItem("retinaguard_token", "demo-jwt-token");
      localStorage.setItem("retinaguard_role", "clinician");
      localStorage.setItem("retinaguard_email", "clinician@hospital.in");
      localStorage.setItem("retinaguard_3d_enabled", "true");
    });
  } else {
    await page.addInitScript(() => {
      localStorage.removeItem("retinaguard_token");
      localStorage.setItem("retinaguard_3d_enabled", "true");
    });
  }

  await page.route("**/auth/config", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify({
        allow_anonymous_screening: true,
        allow_unreviewed_locales: true,
        allowed_locales: [
          { code: "en", name: "English" },
          { code: "hi", name: "Hindi (हिंदी)" },
        ],
      }),
    });
  });

  await page.route("**/referral*", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(MOCK_URGENT_RESULT.facilities),
    });
  });

  await page.route("**/screenings*", async (route) => {
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(MOCK_REVIEW_LIST),
    });
  });

  await page.route("**/screen/", async (route) => {
    if (screenDelayMs > 0) {
      await new Promise((r) => setTimeout(r, screenDelayMs));
    }
    await route.fulfill({
      status: 200,
      contentType: "application/json",
      body: JSON.stringify(screenPayload),
    });
  });
}

async function openIdleAndConsent(page: Page) {
  await page.goto("/");
  await page.waitForSelector("text=Take photo", { timeout: 10000 });
  const checkbox = page.locator("input[type='checkbox']").first();
  if (!(await checkbox.isChecked())) {
    await checkbox.click();
  }
}

const WIDTHS = [1280, 390];

for (const width of WIDTHS) {
  test(`login_${width}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 820 });
    await setupRoutes(page, { authenticated: false });
    await page.goto("/");
    await page.waitForSelector("text=Welcome back", { timeout: 10000 });
    await page.waitForTimeout(800); // allow lazy 3D chunk to mount and render

    if (width === 1280) {
      const avgFps = await page.evaluate(async () => {
        return await new Promise<number>((resolve) => {
          let frames = 0;
          const start = performance.now();
          const step = () => {
            frames++;
            if (performance.now() - start >= 1500) {
              resolve(Math.round((frames * 1000) / (performance.now() - start)));
            } else {
              requestAnimationFrame(step);
            }
          };
          requestAnimationFrame(step);
        });
      });
      console.log(`LOGIN_SCENE_AVG_FPS_1280=${avgFps}`);
    }

    await page.screenshot({ path: path.join(SCREENS_DIR, `login_${width}.png`), fullPage: false });
  });

  test(`idle_${width}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 820 });
    await setupRoutes(page);
    await openIdleAndConsent(page);
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(SCREENS_DIR, `idle_${width}.png`), fullPage: false });
  });

  test(`analysing_${width}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 820 });
    await setupRoutes(page, { screenDelayMs: 4000 });
    await openIdleAndConsent(page);

    const fileInput = page.locator("input[type='file']").first();
    await fileInput.setInputFiles({
      name: "fundus.png",
      mimeType: "image/png",
      buffer: getSampleImageBuffer(),
    });

    await page.waitForSelector("text=Checking the photo", { timeout: 10000 });
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(SCREENS_DIR, `analysing_${width}.png`), fullPage: false });
  });

  test(`result_routine_${width}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await setupRoutes(page, { screenPayload: MOCK_ROUTINE_RESULT });
    await openIdleAndConsent(page);

    const fileInput = page.locator("input[type='file']").first();
    await fileInput.setInputFiles({
      name: "fundus.png",
      mimeType: "image/png",
      buffer: getSampleImageBuffer(),
    });

    await page.waitForSelector("#result-printable", { timeout: 10000 });
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(SCREENS_DIR, `result_routine_${width}.png`), fullPage: true });
  });

  test(`result_urgent_${width}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await setupRoutes(page, { screenPayload: MOCK_URGENT_RESULT });
    await openIdleAndConsent(page);

    const fileInput = page.locator("input[type='file']").first();
    await fileInput.setInputFiles({
      name: "fundus.png",
      mimeType: "image/png",
      buffer: getSampleImageBuffer(),
    });

    await page.waitForSelector("#result-printable", { timeout: 10000 });
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(SCREENS_DIR, `result_urgent_${width}.png`), fullPage: true });
  });

  test(`result_uncertain_${width}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await setupRoutes(page, { screenPayload: MOCK_UNCERTAIN_RESULT });
    await openIdleAndConsent(page);

    const fileInput = page.locator("input[type='file']").first();
    await fileInput.setInputFiles({
      name: "blurry.png",
      mimeType: "image/png",
      buffer: getSampleImageBuffer(),
    });

    await page.waitForSelector("text=Result: UNCERTAIN", { timeout: 10000 });
    await page.waitForTimeout(500);
    await page.screenshot({ path: path.join(SCREENS_DIR, `result_uncertain_${width}.png`), fullPage: true });
  });

  test(`review_list_${width}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 820 });
    await setupRoutes(page);
    await openIdleAndConsent(page);
    await page.getByRole("button", { name: /^Review$/i }).click();
    await page.waitForSelector("text=Clinician review queue", { timeout: 10000 });
    await page.waitForTimeout(400);
    await page.screenshot({ path: path.join(SCREENS_DIR, `review_list_${width}.png`), fullPage: false });
  });

  test(`pipeline_${width}`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await setupRoutes(page, { screenPayload: MOCK_URGENT_RESULT });
    await openIdleAndConsent(page);

    const fileInput = page.locator("input[type='file']").first();
    await fileInput.setInputFiles({
      name: "fundus.png",
      mimeType: "image/png",
      buffer: getSampleImageBuffer(),
    });

    await page.waitForSelector("#result-printable", { timeout: 10000 });
    await page.getByText(/How this result was made/i).click();
    await page.waitForSelector("text=← Back to result", { timeout: 5000 });
    await page.waitForTimeout(700);
    await page.screenshot({ path: path.join(SCREENS_DIR, `pipeline_${width}.png`), fullPage: true });
  });

  test(`fallback_${width}`, async ({ page }) => {
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.setViewportSize({ width, height: 820 });
    await setupRoutes(page, { authenticated: false });
    await page.goto("/");
    await page.waitForSelector("[data-testid='retina-fallback-svg']", { timeout: 10000 });
    await page.screenshot({ path: path.join(SCREENS_DIR, `fallback_${width}.png`), fullPage: false });
  });
}
