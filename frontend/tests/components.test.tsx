import test from "node:test";
import assert from "node:assert";
import React from "react";
import { render, screen, fireEvent, cleanup, waitFor } from "@testing-library/react";

import { ResultCard, UncertainCard, App } from "../src/App";
import { LoginPage } from "../src/LoginPage";
import { ReviewDetail } from "../src/ReviewDetail";
import { PipelinePanel } from "../src/PipelinePanel";

test("DOM Test 1: ResultCard renders normal referable finding with Grade, Urgency, Follow-up and PDF download", () => {
  cleanup();
  const mockResult = {
    screening_id: "scr-test-uuid-001",
    grade: 2,
    grade_label: "Moderate Non-Proliferative DR",
    confidence: 0.942,
    referral: "REFERABLE",
    urgency: "PRIORITY",
    follow_up_months: 3,
    is_uncertain: false,
    clinician_review_mandatory: true,
    report_text: "Findings indicate moderate NPDR with microaneurysms.",
    voice_text: "Moderate NPDR detected. Referral to ophthalmologist within 3 months.",
    guideline_explanation: "RSSDI and AIOS 2020 guidelines recommend referral within 1-3 months for Moderate NPDR.",
    guideline_citations: ["AIOS 2020 Section 4", "RSSDI 2022 Table 3"],
  };

  const { container } = render(
    <ResultCard
      result={mockResult}
      language="en"
      onPlayAudio={() => {}}
    />
  );

  // 1. Prototype warning banner present in DOM
  const banner = container.querySelector(".uppercase");
  assert.ok(banner, "Prototype warning banner must be in DOM");
  assert.match(banner.textContent || "", /Prototype, not clinically validated/i);

  // 2. Grade and Referral in DOM
  assert.ok(screen.getByText(/ICDR Grade/i), "Must render ICDR Grade");
  assert.ok(screen.getByText(/Referral recommended/i), "Must render Referral recommended badge");

  // 3. Urgency and follow-up
  assert.ok(screen.getByText(/PRIORITY/i), "Must render PRIORITY urgency");
  assert.ok(screen.getByText(/Follow-up:/i), "Must render Follow-up label");
  assert.ok(screen.getAllByText(/months/i).length >= 1, "Must render months follow-up");

  // 4. Download PDF button
  const pdfBtn = container.querySelector("button[aria-label='Download PDF report']");
  assert.ok(pdfBtn, "Must render server-side Download PDF button");
});

test("DOM Test 2: UncertainCard renders distinct warning style, UNCERTAIN heading and recapture advice", () => {
  cleanup();
  const mockUncertainResult = {
    screening_id: "scr-uncertain-002",
    grade: null,
    grade_label: "UNCERTAIN",
    confidence: null,
    referral: "UNCERTAIN",
    urgency: "PRIORITY",
    follow_up_months: null,
    is_uncertain: true,
    clinician_review_mandatory: true,
    rejection_reason: "Image failed blur quality check (Laplacian variance 8.4 < 12.21 threshold)",
  };

  const { container } = render(
    <UncertainCard
      result={mockUncertainResult}
      language="en"
    />
  );

  // 1. Distinct UNCERTAIN heading & Urgency n/a (clinician review) with no Follow-up
  assert.ok(screen.getByText(/Result: UNCERTAIN/i), "Must render Result: UNCERTAIN");
  assert.ok(screen.getByText(/Urgency: n\/a \(clinician review\)/i), "Must render Urgency: n/a (clinician review)");
  assert.strictEqual(screen.queryByText(/Follow-up:/i), null, "Must NOT render Follow-up on UNCERTAIN card");

  // 2. Rejection reason displayed
  assert.ok(screen.getByText(/Image failed blur quality check/i), "Must render rejection reason");

  // 3. Recapture guidance advice
  assert.ok(screen.getByText(/Please recapture/i), "Must instruct clinician/screener to recapture image");

  // 4. Warning styles
  const cardDiv = container.querySelector("#result-printable");
  assert.ok(cardDiv?.className.includes("border-orange-400"), "Must have orange warning border");
});

test("DOM Test 3: LoginPage renders email, password inputs, sign-in button and prototype disclaimer", () => {
  cleanup();
  let loggedInWith: any = null;
  const { container } = render(
    <LoginPage
      allowAnonymous={true}
      onLogin={(token, role, email) => {
        loggedInWith = { token, role, email };
      }}
    />
  );

  // 1. Heading and disclaimer
  assert.ok(screen.getByText("RetinaGuard"), "Must render RetinaGuard header");
  assert.ok(screen.getByText(/Prototype, not clinically validated/i), "Must render prototype disclaimer");

  // 2. Email and Password input elements in DOM
  const emailInput = container.querySelector("input[type='email']") as HTMLInputElement;
  const passwordInput = container.querySelector("input[type='password']") as HTMLInputElement;
  const submitBtn = container.querySelector("button[type='submit']") as HTMLButtonElement;

  assert.ok(emailInput, "Must render email input");
  assert.ok(passwordInput, "Must render password input");
  assert.ok(submitBtn, "Must render submit button");
  assert.match(submitBtn.textContent || "", /Sign in/i);

  // 3. Screener guest button in DOM
  const guestBtn = screen.getByText(/Continue as PHC Screener/i);
  assert.ok(guestBtn, "Must render guest screener option");

  // Fire guest click
  fireEvent.click(guestBtn);
  assert.deepStrictEqual(loggedInWith, {
    token: "",
    role: "screener",
    email: "screener@local.phc",
  });

  // Verify guest button does NOT render when allowAnonymous is false
  cleanup();
  render(
    <LoginPage
      allowAnonymous={false}
      onLogin={() => {}}
    />
  );
  assert.strictEqual(screen.queryByText(/Continue as PHC Screener/i), null);
});

test("DOM Test 4: ReviewDetail renders case data and Confirm/Override buttons, revealing override controls on click", async () => {
  cleanup();
  const mockScreeningData = {
    id: "case-rev-101",
    pseudonym_id: "7f83b1657ff1fc53b92dc18148a1d65dfc2d4b1fa3d677284addd200126d9069",
    status: "pending_review",
    model_version: "v1.0.0",
    created_at: "2026-11-05T12:00:00Z",
    result: {
      grade: 3,
      grade_label_en: "Severe Non-Proliferative DR",
      urgency: "URGENT",
      referral: "REFERABLE",
      follow_up_interval_months: 1,
      report_text: "4:2:1 rule met. Prompt ophthalmology referral needed.",
    },
  };

  // Mock global fetch
  (globalThis as any).fetch = async (url: string) => {
    return {
      ok: true,
      json: async () => mockScreeningData,
    };
  };

  const { container } = render(
    <ReviewDetail
      screeningId="case-rev-101"
      token="mock-token-xyz"
      onBack={() => {}}
      onReviewSubmitted={() => {}}
    />
  );

  // 1. Wait for case details to load
  const confirmBtn = await waitFor(() => screen.getByText(/Confirm AI Assessment/i));
  const overrideBtn = screen.getByText(/Override Assessment/i);
  assert.ok(confirmBtn, "Confirm button must be rendered in DOM");
  assert.ok(overrideBtn, "Override button must be rendered in DOM");

  // 2. Before clicking override, grade dropdown is not visible
  assert.strictEqual(container.querySelector("select"), null);

  // 3. Click Override -> reveals grade dropdown and clinical note textarea
  fireEvent.click(overrideBtn);

  const gradeSelect = container.querySelector("select");
  const noteTextarea = container.querySelector("textarea");
  const submitOverrideBtn = screen.getByText(/Submit Override/i);

  assert.ok(gradeSelect, "Grade select dropdown must appear after clicking Override");
  assert.ok(noteTextarea, "Clinical note textarea must appear after clicking Override");
  assert.ok(submitOverrideBtn, "Submit Override button must appear");
});

test("DOM Test 5: ResultCard and UncertainCard render visible unreviewed translation warning when flag is true for non-English", () => {
  cleanup();
  const mockResultWithUnreviewed = {
    screening_id: "scr-unreviewed-001",
    grade: 1,
    grade_label: "Mild NPDR",
    confidence: 0.88,
    referral: "NON_REFERABLE",
    urgency: "ROUTINE",
    follow_up_months: 12,
    is_uncertain: false,
    unreviewed_translation: true,
    unreviewed_translation_note: "Translation has not undergone certified medical review (ALLOW_UNREVIEWED_LOCALES=true)",
  };

  // 1. English ResultCard must NOT show unreviewed warning (spec: exclude English)
  const { container } = render(
    <ResultCard
      result={mockResultWithUnreviewed}
      language="en"
      onPlayAudio={() => {}}
    />
  );
  assert.strictEqual(
    screen.queryByText(/Unreviewed translation — pending clinical validation/i),
    null,
    "Must NOT render unreviewed warning banner for English language"
  );

  // 2. Hindi unreviewed warning IS shown
  cleanup();
  render(
    <ResultCard
      result={mockResultWithUnreviewed}
      language="hi"
      onPlayAudio={() => {}}
    />
  );
  assert.ok(screen.getByText(/अप्रमाणित अनुवाद/i), "Must render unreviewed warning in Hindi");

  // 3. UncertainCard also renders unreviewed warning banner for non-English
  cleanup();
  const mockUncertainWithUnreviewed = {
    screening_id: "scr-uncertain-unreviewed-002",
    grade: null,
    grade_label: "UNCERTAIN",
    confidence: null,
    referral: "UNCERTAIN",
    urgency: "PRIORITY",
    follow_up_months: null,
    is_uncertain: true,
    unreviewed_translation: true,
  };
  render(
    <UncertainCard
      result={mockUncertainWithUnreviewed}
      language="hi"
    />
  );
  assert.ok(screen.getByText(/अप्रमाणित अनुवाद/i), "UncertainCard must render unreviewed warning in Hindi");
});

test("DOM Test 6: PipelinePanel ledger shows Urgency: n/a (clinician review) and no Follow-up for UNCERTAIN", () => {
  cleanup();
  render(
    <PipelinePanel
      state="done"
      screeningId="scr-ledger-uncertain"
      resultPayload={{
        is_uncertain: true,
        referral: "UNCERTAIN",
        urgency: "PRIORITY",
        follow_up_interval_months: 0,
      }}
    />
  );
  assert.ok(
    screen.getByText(/Urgency: n\/a \(clinician review\)/i),
    "Ledger must render Urgency: n/a (clinician review) for UNCERTAIN"
  );
  assert.strictEqual(
    screen.queryByText(/Follow-up:/i),
    null,
    "Ledger must NOT render Follow-up for UNCERTAIN"
  );
});

test("DOM Test 7: App renders distinct service unavailable card on HTTP 503", async () => {
  cleanup();
  // Pre-seed authenticated screener session in localStorage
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
    if (String(url).includes("/config/")) {
      return { ok: true, json: async () => ({ allow_unreviewed_locales: true, supported_languages: ["en", "hi"] }) };
    }
    if (String(url).includes("/screen")) {
      return {
        ok: false,
        status: 503,
        json: async () => ({
          detail: "Service unavailable: the AI model could not be loaded. Contact the administrator.",
        }),
      };
    }
    return { ok: true, json: async () => ({}) };
  };

  const { container } = render(<App />);

  // Stub URL.createObjectURL and Image so JSDOM resolves image load/error immediately
  (globalThis as any).URL.createObjectURL = () => "blob:mock-fundus";
  const OrigImage = (globalThis as any).Image;
  (globalThis as any).Image = class MockImage {
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    set src(_v: string) {
      setTimeout(() => this.onerror?.(), 0);
    }
  };

  try {
    // Wait for screener view & file input, check consent, and trigger file upload
    const fileInput = await waitFor(() => {
      const el = container.querySelector("input[type='file']") as HTMLInputElement | null;
      if (!el) throw new Error("file input not yet rendered");
      return el;
    });
    const consentCheckbox = container.querySelector("input[type='checkbox']") as HTMLInputElement | null;
    if (consentCheckbox && !consentCheckbox.checked) {
      fireEvent.click(consentCheckbox);
    }
    const file = new File([new Uint8Array([137, 80, 78, 71])], "fundus.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [file] } });

    const card = await waitFor(() => screen.getByTestId("model-unavailable-card"));
    assert.ok(card, "Must render model-unavailable-card on 503");
    assert.ok(
      card.textContent?.includes("Service unavailable: the AI model could not be loaded. Contact the administrator."),
      "503 card must show exact administrator message"
    );
  } finally {
    (globalThis as any).Image = OrigImage;
  }
});

test("DOM Test 9: Play audio uses single <audio> element, avoids duplicate new Audio(), and toggles pause/play", async () => {
  cleanup();
  const store: Record<string, string> = {
    retinaguard_token: "valid-token",
    retinaguard_role: "screener",
    retinaguard_email: "screener@example.org",
  };
  (globalThis as any).localStorage = {
    getItem: (k: string) => store[k] ?? null,
    setItem: (k: string, v: string) => { store[k] = String(v); },
    removeItem: (k: string) => { delete store[k]; },
  };

  let voiceFetchCount = 0;
  let newAudioConstructedCount = 0;
  const OrigAudio = (globalThis as any).Audio;
  (globalThis as any).Audio = class MockDetachedAudio {
    constructor() {
      newAudioConstructedCount += 1;
    }
  };
  (globalThis as any).URL.createObjectURL = () => "blob:mock-audio-1";
  (globalThis as any).URL.revokeObjectURL = () => {};

  const OrigImage = (globalThis as any).Image;
  (globalThis as any).Image = class MockImage {
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    set src(_v: string) {
      setTimeout(() => this.onerror?.(), 0);
    }
  };

  (globalThis as any).fetch = async (url: string) => {
    const u = String(url);
    if (u.includes("/auth/config")) {
      return { ok: true, json: async () => ({ allow_anonymous: false, allowed_locales: [{ code: "en", name: "English" }] }) };
    }
    if (u.includes("/config/locale/")) {
      return { ok: false, status: 404, json: async () => ({}) };
    }
    if (u.includes("/screen")) {
      return {
        ok: true,
        json: async () => ({
          screening_id: "scr-audio-test",
          grade: 0,
          grade_label: "No DR",
          confidence: 0.95,
          referral: "NON_REFERABLE",
          urgency: "ROUTINE",
          follow_up_interval_months: 12,
          is_uncertain: false,
          voice_text: "No diabetic retinopathy detected.",
        }),
      };
    }
    if (u.includes("/voice")) {
      voiceFetchCount += 1;
      return {
        ok: true,
        headers: { get: () => "gTTS" },
        blob: async () => new Blob(["mock-mp3"], { type: "audio/mpeg" }),
      };
    }
    return { ok: true, json: async () => ({}) };
  };

  const { container } = render(<App />);

  try {
    const fileInput = await waitFor(() => {
      const el = container.querySelector("input[type='file']") as HTMLInputElement | null;
      if (!el) throw new Error("file input not yet rendered");
      return el;
    });
    fireEvent.change(fileInput, {
      target: { files: [new File([new Uint8Array([137, 80, 78, 71])], "fundus.png", { type: "image/png" })] },
    });

    const playBtn = await waitFor(() => screen.getByRole("button", { name: /Play audio/i }));
    fireEvent.click(playBtn);

    const audioEl = await waitFor(() => {
      const el = container.querySelector("audio") as HTMLAudioElement | null;
      if (!el) throw new Error("<audio> not yet rendered");
      return el;
    });

    assert.strictEqual(voiceFetchCount, 1, "Must fetch /voice once");
    assert.strictEqual(newAudioConstructedCount, 0, "Must NOT spawn a detached new Audio() alongside <audio>");

    // Simulate playing state on the single <audio> element
    let pausedState = false;
    let pauseCalls = 0;
    let playCalls = 0;
    Object.defineProperty(audioEl, "paused", { get: () => pausedState, configurable: true });
    audioEl.pause = () => { pausedState = true; pauseCalls += 1; };
    audioEl.play = async () => { pausedState = false; playCalls += 1; };

    // Clicking Play audio while playing must pause the single element instead of re-fetching/echoing
    fireEvent.click(playBtn);
    assert.strictEqual(pauseCalls, 1, "Clicking Play audio while playing must pause");
    assert.strictEqual(voiceFetchCount, 1, "Must not re-fetch /voice on toggle");

    // Clicking again while paused must resume the same element
    fireEvent.click(playBtn);
    assert.strictEqual(playCalls, 1, "Clicking Play audio while paused must resume");
    assert.strictEqual(voiceFetchCount, 1, "Must still not re-fetch /voice");
  } finally {
    (globalThis as any).Audio = OrigAudio;
    (globalThis as any).Image = OrigImage;
  }
});

test("DOM Test 9: Play audio uses single <audio> element, avoids duplicate new Audio(), and toggles pause/play", async () => {
  cleanup();
  const store: Record<string, string> = {
    retinaguard_token: "valid-token",
    retinaguard_role: "screener",
    retinaguard_email: "screener@example.org",
  };
  (globalThis as any).localStorage = {
    getItem: (k: string) => store[k] ?? null,
    setItem: (k: string, v: string) => { store[k] = String(v); },
    removeItem: (k: string) => { delete store[k]; },
  };

  let voiceFetchCount = 0;
  let newAudioConstructedCount = 0;
  const OrigAudio = (globalThis as any).Audio;
  (globalThis as any).Audio = class MockDetachedAudio {
    constructor() {
      newAudioConstructedCount += 1;
    }
  };
  (globalThis as any).URL.createObjectURL = () => "blob:mock-audio-1";
  (globalThis as any).URL.revokeObjectURL = () => {};

  const OrigImage = (globalThis as any).Image;
  (globalThis as any).Image = class MockImage {
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    set src(_v: string) {
      setTimeout(() => this.onerror?.(), 0);
    }
  };

  (globalThis as any).fetch = async (url: string) => {
    const u = String(url);
    if (u.includes("/auth/config")) {
      return { ok: true, json: async () => ({ allow_anonymous: false, allowed_locales: [{ code: "en", name: "English" }] }) };
    }
    if (u.includes("/config/locale/")) {
      return { ok: false, status: 404, json: async () => ({}) };
    }
    if (u.includes("/screen")) {
      return {
        ok: true,
        json: async () => ({
          screening_id: "scr-audio-test",
          grade: 0,
          grade_label: "No DR",
          confidence: 0.95,
          referral: "NON_REFERABLE",
          urgency: "ROUTINE",
          follow_up_interval_months: 12,
          is_uncertain: false,
          voice_text: "No diabetic retinopathy detected.",
        }),
      };
    }
    if (u.includes("/voice")) {
      voiceFetchCount += 1;
      return {
        ok: true,
        headers: { get: () => "gTTS" },
        blob: async () => new Blob(["mock-mp3"], { type: "audio/mpeg" }),
      };
    }
    return { ok: true, json: async () => ({}) };
  };

  const { container } = render(<App />);

  try {
    const fileInput = await waitFor(() => {
      const el = container.querySelector("input[type='file']") as HTMLInputElement | null;
      if (!el) throw new Error("file input not yet rendered");
      return el;
    });
    fireEvent.change(fileInput, {
      target: { files: [new File([new Uint8Array([137, 80, 78, 71])], "fundus.png", { type: "image/png" })] },
    });

    const playBtn = await waitFor(() => screen.getByRole("button", { name: /Play audio/i }));
    fireEvent.click(playBtn);

    const audioEl = await waitFor(() => {
      const el = container.querySelector("audio") as HTMLAudioElement | null;
      if (!el) throw new Error("<audio> not yet rendered");
      return el;
    });

    assert.strictEqual(voiceFetchCount, 1, "Must fetch /voice once");
    assert.strictEqual(newAudioConstructedCount, 0, "Must NOT spawn a detached new Audio() alongside <audio>");

    // Simulate playing state on the single <audio> element
    let pausedState = false;
    let pauseCalls = 0;
    let playCalls = 0;
    Object.defineProperty(audioEl, "paused", { get: () => pausedState, configurable: true });
    audioEl.pause = () => { pausedState = true; pauseCalls += 1; };
    audioEl.play = async () => { pausedState = false; playCalls += 1; };

    // Clicking Play audio while playing must pause the single element instead of re-fetching/echoing
    fireEvent.click(playBtn);
    assert.strictEqual(pauseCalls, 1, "Clicking Play audio while playing must pause");
    assert.strictEqual(voiceFetchCount, 1, "Must not re-fetch /voice on toggle");

    // Clicking again while paused must resume the same element
    fireEvent.click(playBtn);
    assert.strictEqual(playCalls, 1, "Clicking Play audio while paused must resume");
    assert.strictEqual(voiceFetchCount, 1, "Must still not re-fetch /voice");
  } finally {
    (globalThis as any).Audio = OrigAudio;
    (globalThis as any).Image = OrigImage;
  }
});

test("DOM Test 8: App clears expired session and redirects to LoginPage on HTTP 401", async () => {
  cleanup();
  const store: Record<string, string> = {
    retinaguard_token: "stale-token",
    retinaguard_role: "admin",
    retinaguard_email: "admin@hospital.in",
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
      return { ok: true, json: async () => ({ allow_anonymous_screening: false }) };
    }
    if (String(url).includes("/screen")) {
      return { ok: false, status: 401, json: async () => ({ detail: "Authentication required" }) };
    }
    return { ok: true, json: async () => ({}) };
  };

  const { container } = render(<App />);
  (globalThis as any).URL.createObjectURL = () => "blob:mock-fundus";
  const OrigImage = (globalThis as any).Image;
  (globalThis as any).Image = class MockImage {
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    set src(_v: string) {
      setTimeout(() => this.onerror?.(), 0);
    }
  };

  try {
    const fileInput = await waitFor(() => {
      const el = container.querySelector("input[type='file']") as HTMLInputElement | null;
      if (!el) throw new Error("file input not yet rendered");
      return el;
    });
    const file = new File([new Uint8Array([137, 80, 78, 71])], "fundus.png", { type: "image/png" });
    fireEvent.change(fileInput, { target: { files: [file] } });

    const expiredMsg = await waitFor(() =>
      screen.getByText(/Your session has expired\. Please sign in again\./i)
    );
    assert.ok(expiredMsg, "Must redirect to LoginPage with session expired message on 401");
    assert.strictEqual(store.retinaguard_token, undefined, "Must clear stale token from localStorage");
  } finally {
    (globalThis as any).Image = OrigImage;
  }
});

test("DOM Test 9: Play audio uses single <audio> element, avoids duplicate new Audio(), and toggles pause/play", async () => {
  cleanup();
  const store: Record<string, string> = {
    retinaguard_token: "valid-token",
    retinaguard_role: "screener",
    retinaguard_email: "screener@example.org",
  };
  (globalThis as any).localStorage = {
    getItem: (k: string) => store[k] ?? null,
    setItem: (k: string, v: string) => { store[k] = String(v); },
    removeItem: (k: string) => { delete store[k]; },
  };

  let voiceFetchCount = 0;
  let newAudioConstructedCount = 0;
  const OrigAudio = (globalThis as any).Audio;
  (globalThis as any).Audio = class MockDetachedAudio {
    constructor() {
      newAudioConstructedCount += 1;
    }
  };
  (globalThis as any).URL.createObjectURL = () => "blob:mock-audio-1";
  (globalThis as any).URL.revokeObjectURL = () => {};

  const OrigImage = (globalThis as any).Image;
  (globalThis as any).Image = class MockImage {
    onload: (() => void) | null = null;
    onerror: (() => void) | null = null;
    set src(_v: string) {
      setTimeout(() => this.onerror?.(), 0);
    }
  };

  (globalThis as any).fetch = async (url: string) => {
    const u = String(url);
    if (u.includes("/auth/config")) {
      return { ok: true, json: async () => ({ allow_anonymous: false, allowed_locales: [{ code: "en", name: "English" }] }) };
    }
    if (u.includes("/config/locale/")) {
      return { ok: false, status: 404, json: async () => ({}) };
    }
    if (u.includes("/screen")) {
      return {
        ok: true,
        json: async () => ({
          screening_id: "scr-audio-test",
          grade: 0,
          grade_label: "No DR",
          confidence: 0.95,
          referral: "NON_REFERABLE",
          urgency: "ROUTINE",
          follow_up_interval_months: 12,
          is_uncertain: false,
          voice_text: "No diabetic retinopathy detected.",
        }),
      };
    }
    if (u.includes("/voice")) {
      voiceFetchCount += 1;
      return {
        ok: true,
        headers: { get: () => "gTTS" },
        blob: async () => new Blob(["mock-mp3"], { type: "audio/mpeg" }),
      };
    }
    return { ok: true, json: async () => ({}) };
  };

  const { container } = render(<App />);

  try {
    const fileInput = await waitFor(() => {
      const el = container.querySelector("input[type='file']") as HTMLInputElement | null;
      if (!el) throw new Error("file input not yet rendered");
      return el;
    });
    fireEvent.change(fileInput, {
      target: { files: [new File([new Uint8Array([137, 80, 78, 71])], "fundus.png", { type: "image/png" })] },
    });

    const playBtn = await waitFor(() => screen.getByRole("button", { name: /Play audio/i }));
    fireEvent.click(playBtn);

    const audioEl = await waitFor(() => {
      const el = container.querySelector("audio") as HTMLAudioElement | null;
      if (!el) throw new Error("<audio> not yet rendered");
      return el;
    });

    assert.strictEqual(voiceFetchCount, 1, "Must fetch /voice once");
    assert.strictEqual(newAudioConstructedCount, 0, "Must NOT spawn a detached new Audio() alongside <audio>");

    // Simulate playing state on the single <audio> element
    let pausedState = false;
    let pauseCalls = 0;
    let playCalls = 0;
    Object.defineProperty(audioEl, "paused", { get: () => pausedState, configurable: true });
    audioEl.pause = () => { pausedState = true; pauseCalls += 1; };
    audioEl.play = async () => { pausedState = false; playCalls += 1; };

    // Clicking Play audio while playing must pause the single element instead of re-fetching/echoing
    fireEvent.click(playBtn);
    assert.strictEqual(pauseCalls, 1, "Clicking Play audio while playing must pause");
    assert.strictEqual(voiceFetchCount, 1, "Must not re-fetch /voice on toggle");

    // Clicking again while paused must resume the same element
    fireEvent.click(playBtn);
    assert.strictEqual(playCalls, 1, "Clicking Play audio while paused must resume");
    assert.strictEqual(voiceFetchCount, 1, "Must still not re-fetch /voice");
  } finally {
    (globalThis as any).Audio = OrigAudio;
    (globalThis as any).Image = OrigImage;
  }
});
