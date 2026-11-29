import test from "node:test";
import assert from "node:assert/strict";
import React from "react";
import { render, screen, fireEvent, cleanup, waitFor } from "@testing-library/react";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { App, ResultCard } from "../src/App";
import { LoginPage } from "../src/LoginPage";
import { Scene3DProvider } from "../src/three/Scene3DContext";
import { EFFECTS_STORAGE_KEY } from "../src/three/capability";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const SAMPLE_RESULT = {
  screening_id: "scr-3d-001",
  grade: 2,
  grade_label: "Moderate Non-Proliferative DR (Grade 2)",
  grade_label_en: "Moderate Non-Proliferative DR (Grade 2)",
  confidence: 0.91,
  p_referable: 0.91,
  referral: "REFERABLE",
  urgency: "URGENT",
  follow_up_interval_months: 1,
  is_uncertain: false,
  clinician_review_mandatory: true,
  voice_text: "Moderate diabetic retinopathy detected. Please see an eye doctor within 1 month.",
  patient_advice: {
    meaning: "This screening photo shows signs of moderate diabetic retinopathy.",
    next_steps: ["Book an eye specialist appointment within 1 month."],
    warning_signs_lead_in: "Seek same-day care if you notice:",
    warning_signs: ["Sudden loss of vision"],
    healthy_habits: ["Manage blood sugar regularly"],
    footer: "Research prototype. Not a medical device.",
    spoken_text: "Moderate diabetic retinopathy detected.",
    content_reviewed: true,
    review_note: "",
  },
};

test("3D Test 1: Flat SVG fallback renders when WebGL is unavailable", () => {
  cleanup();
  // JSDOM has no WebGL context by default -> fallback must render
  const { container } = render(
    <Scene3DProvider>
      <LoginPage onLogin={() => {}} allowAnonymous={true} />
    </Scene3DProvider>
  );

  const fallbackEye = container.querySelector("[data-testid='retina-fallback-svg']");
  assert.ok(fallbackEye, "RetinaFallbackSvg must render when WebGL is unavailable");
  assert.strictEqual(
    container.querySelector("[data-testid='shared-3d-canvas']"),
    null,
    "WebGL canvas must not mount when WebGL is unavailable"
  );

  // ResultCard also renders static orb fallback when WebGL is missing
  cleanup();
  const { container: resContainer } = render(
    <Scene3DProvider>
      <ResultCard result={SAMPLE_RESULT} language="en" onPlayAudio={() => {}} />
    </Scene3DProvider>
  );
  const orbFallback = resContainer.querySelector("[data-testid='urgency-orb-fallback']");
  assert.ok(orbFallback, "UrgencyOrbFallbackSvg must render when WebGL is unavailable");
});

test("3D Test 2: No element containing text has a rotating transform on the result screen", () => {
  cleanup();
  const { container } = render(
    <Scene3DProvider>
      <ResultCard result={SAMPLE_RESULT} language="en" onPlayAudio={() => {}} />
    </Scene3DProvider>
  );

  const allElements = container.querySelectorAll("*");
  const rotateRegex = /rotate|matrix3d/i;

  for (const el of allElements) {
    const text = (el.textContent || "").trim();
    if (!text) continue;
    const inlineTransform = (el as HTMLElement).style?.transform || "";
    const className = typeof (el as HTMLElement).className === "string" ? (el as HTMLElement).className : "";
    assert.ok(
      !rotateRegex.test(inlineTransform),
      `Element with text "${text.slice(0, 30)}" has rotating inline transform: ${inlineTransform}`
    );
    assert.ok(
      !/\b-?rotate-/.test(className),
      `Element with text "${text.slice(0, 30)}" has rotating Tailwind class: ${className}`
    );
  }
});

test("3D Test 3: Result screen text renders immediately before any 3D chunk loads", () => {
  cleanup();
  // Synchronous render without waiting for any async dynamic import()
  render(
    <Scene3DProvider>
      <ResultCard result={SAMPLE_RESULT} language="en" onPlayAudio={() => {}} />
    </Scene3DProvider>
  );

  assert.ok(screen.getByText(/URGENT/), "Urgency word must render immediately");
  assert.ok(
    screen.getByText(/This screening photo shows signs of moderate diabetic retinopathy/i),
    "What this means text must render immediately"
  );
  assert.ok(
    screen.getByText(/Book an eye specialist appointment within 1 month/i),
    "Next steps text must render immediately"
  );
  assert.ok(
    screen.getByText(/Sudden loss of vision/i),
    "Warning signs text must render immediately"
  );
});

test("3D Test 4: '3D effects' switch in user menu toggles localStorage preference", async () => {
  cleanup();
  const store: Record<string, string> = {
    retinaguard_token: "mock-token",
    retinaguard_role: "screener",
    retinaguard_email: "screener@clinic.in",
  };
  (globalThis as any).localStorage = {
    getItem: (k: string) => (k in store ? store[k] : null),
    setItem: (k: string, v: string) => { store[k] = String(v); },
    removeItem: (k: string) => { delete store[k]; },
    clear: () => { for (const k of Object.keys(store)) delete store[k]; },
  };
  if (typeof window !== "undefined") {
    Object.defineProperty(window, "localStorage", { value: (globalThis as any).localStorage, configurable: true });
  }
  (globalThis as any).fetch = async (url: string) => {
    if (String(url).includes("/auth/config")) {
      return { ok: true, json: async () => ({ allow_anonymous_screening: true }) };
    }
    return { ok: true, json: async () => ({}) };
  };

  render(<App />);

  // Open user menu
  const menuBtn = await waitFor(() => screen.getByRole("button", { name: /User menu/i }));
  fireEvent.click(menuBtn);

  const switchBtn = await waitFor(() => screen.getByRole("switch", { name: /3D effects/i }));
  assert.strictEqual(switchBtn.getAttribute("aria-checked"), "true", "3D effects must default to on");

  fireEvent.click(switchBtn);
  assert.strictEqual(switchBtn.getAttribute("aria-checked"), "false", "Switch must toggle off");
  assert.strictEqual(store[EFFECTS_STORAGE_KEY], "false", "Preference must persist to localStorage");

  fireEvent.click(switchBtn);
  assert.strictEqual(switchBtn.getAttribute("aria-checked"), "true", "Switch must toggle back on");
  assert.strictEqual(store[EFFECTS_STORAGE_KEY], "true", "Preference must persist to localStorage");
});

test("3D Test 5: Three.js is not statically imported in main entry or App", () => {
  const appSrc = fs.readFileSync(path.resolve(__dirname, "../src/App.tsx"), "utf8");
  const ctxSrc = fs.readFileSync(path.resolve(__dirname, "../src/three/Scene3DContext.tsx"), "utf8");
  assert.ok(!/from\s+["']three["']/.test(appSrc), "App.tsx must not statically import three");
  assert.ok(!/from\s+["']three["']/.test(ctxSrc), "Scene3DContext.tsx must not statically import three");
  assert.ok(/import\(\s*["']\.\/scene3dEngine["']\s*\)/.test(ctxSrc), "Scene3DContext must dynamically import scene3dEngine");
});
