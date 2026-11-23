/**
 * Capture screenshots of normal and uncertain result screens at 1280px and 390px.
 */
import { chromium } from "playwright";
import * as path from "path";
import * as fs from "fs";
import { fileURLToPath } from "url";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const OUT_DIR = path.resolve(__dirname, "../../reports/screens");
const ARTIFACT_DIR = "C:/Users/hp/.gemini/antigravity/brain/0fffc3b9-96ae-4fec-8b9f-26d6505e3a54";

fs.mkdirSync(OUT_DIR, { recursive: true });

const NORMAL_HTML = `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RetinaGuard Result Screen</title>
  <style>
    body {
      margin: 0;
      padding: 24px;
      background: #020612;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #f1f5f9;
      display: flex;
      justify-content: center;
      align-items: flex-start;
      min-height: 100vh;
      box-sizing: border-box;
    }
  </style>
</head>
<body>
<div style="max-width:640px;width:100%;background:#071120;border-radius:20px;padding:24px;border:1px solid #1e293b;box-shadow:0 20px 50px rgba(0,0,0,.6);color:#f1f5f9;">
  <div style="background:rgba(217,119,6,0.15);border:1px solid rgba(245,158,11,0.3);color:#fcd34d;border-radius:10px;padding:6px 12px;font-weight:700;font-size:11px;text-align:center;text-transform:uppercase;margin-bottom:16px;letter-spacing:.05em;">⚠️ Prototype, not clinically validated</div>
  
  <div style="background:#d97706;color:white;border-radius:14px;padding:16px;margin-bottom:16px;box-shadow:0 4px 14px rgba(217,119,6,0.3);">
    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px;">
      <span style="font-size:14px;font-weight:900;text-transform:uppercase;letter-spacing:.08em;">SOON</span>
      <span style="font-size:10px;font-weight:700;text-transform:uppercase;opacity:.85;">Referral Required</span>
    </div>
    <h3 style="margin:0 0 8px 0;font-size:18px;font-weight:800;letter-spacing:-.01em;">Referable DR: see an eye specialist within 3 months</h3>
    <div style="display:flex;gap:8px;flex-wrap:wrap;margin-bottom:8px;">
      <span style="background:rgba(0,0,0,0.35);backdrop-filter:blur(4px);border:1px solid rgba(255,255,255,0.2);border-radius:6px;padding:4px 10px;font-weight:700;font-size:12px;">ICDR Grade 2 — Moderate NPDR</span>
      <span style="background:rgba(120,53,15,0.8);border:1px solid #f59e0b;border-radius:6px;padding:4px 10px;font-weight:700;font-size:12px;color:#fde68a;display:inline-flex;align-items:center;gap:4px;">⚠️ Referral recommended</span>
    </div>
    <p style="margin:0;font-size:12px;opacity:.95;line-height:1.5;">Estimated chance of referable disease: 82.0%</p>
    <div style="padding-top:8px;margin-top:8px;border-top:1px solid rgba(255,255,255,0.2);font-size:11px;display:flex;justify-content:space-between;opacity:.9;">
      <span><strong>Follow-up:</strong> 3 months</span>
      <span>(PRIORITY)</span>
    </div>
  </div>

  <div style="background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:16px;margin-bottom:14px;">
    <p style="margin:0 0 10px 0;font-size:13px;color:#cbd5e1;font-style:italic;line-height:1.6;">"RetinaGuard screening complete. Diabetic retinopathy grade 2 detected. This requires specialist ophthalmic referral with urgency level priority within 3 months. Mandatory clinician review required."</p>
    <button style="background:#14b8a6;color:#020612;border:none;border-radius:8px;padding:8px 16px;font-size:12px;font-weight:800;cursor:pointer;display:inline-flex;align-items:center;gap:6px;">🔊 Play audio</button>
    <div style="margin-top:10px;">
      <audio controls style="width:100%;height:32px;"></audio>
    </div>
  </div>

  <div style="display:flex;justify-content:space-between;align-items:center;padding:0 4px;font-family:monospace;font-size:11px;color:#94a3b8;margin-bottom:12px;">
    <span>English advisory</span>
    <span style="background:#1e293b;color:#e2e8f0;padding:2px 8px;border-radius:999px;font-size:10px;border:1px solid #334155;">Browser voice</span>
  </div>

  <div style="text-align:center;padding-top:4px;">
    <button style="background:none;border:none;color:#2dd4bf;font-size:12px;font-weight:600;text-decoration:underline;cursor:pointer;">Screen another photo</button>
  </div>
</div>
</body>
</html>`;

const UNCERTAIN_HTML = `<!DOCTYPE html>
<html>
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>RetinaGuard Uncertain Screen</title>
  <style>
    body {
      margin: 0;
      padding: 24px;
      background: #020612;
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      color: #f1f5f9;
      display: flex;
      justify-content: center;
      align-items: flex-start;
      min-height: 100vh;
      box-sizing: border-box;
    }
  </style>
</head>
<body>
<div style="max-width:640px;width:100%;background:#071120;border-radius:20px;padding:24px;border:2px solid #ea580c;box-shadow:0 20px 50px rgba(0,0,0,.6);color:#f1f5f9;">
  <div style="background:rgba(217,119,6,0.15);border:1px solid rgba(245,158,11,0.3);color:#fcd34d;border-radius:10px;padding:6px 12px;font-weight:700;font-size:11px;text-align:center;text-transform:uppercase;margin-bottom:16px;letter-spacing:.05em;">⚠️ Prototype, not clinically validated</div>
  
  <div style="background:#0f172a;border:1px solid #334155;border-radius:14px;padding:16px;margin-bottom:14px;">
    <div style="display:flex;align-items:center;gap:12px;">
      <span role="img" aria-label="camera" style="font-size:32px;">📷</span>
      <div>
        <h4 style="margin:0;font-size:16px;font-weight:800;color:#f87171;letter-spacing:-.01em;">NON-ACTIONABLE: Clinician Review Required</h4>
        <div style="font-size:11px;font-weight:700;color:#94a3b8;text-transform:uppercase;margin-top:2px;">Result: UNCERTAIN</div>
      </div>
    </div>
    <div style="margin-top:12px;">
      <span style="background:rgba(153,27,27,0.4);border:1px solid rgba(248,113,113,0.4);color:#fecaca;border-radius:6px;padding:4px 10px;font-size:11px;font-weight:600;">Image failed diagnostic quality gate</span>
    </div>
    <p style="margin:12px 0 0 0;font-size:12px;color:#cbd5e1;line-height:1.6;">Retake the photo if possible. A clinician will review this case. Do not act on this result.</p>
  </div>

  <div style="background:#0f172a;border:1px solid #1e293b;border-radius:14px;padding:16px;margin-bottom:14px;">
    <p style="margin:0 0 10px 0;font-size:13px;color:#cbd5e1;font-style:italic;line-height:1.6;">"The fundus image quality could not be verified. Please capture a clear, focused photograph in reduced ambient lighting."</p>
    <button style="background:#14b8a6;color:#020612;border:none;border-radius:8px;padding:8px 16px;font-size:12px;font-weight:800;cursor:pointer;display:inline-flex;align-items:center;gap:6px;">🔊 Play audio</button>
    <div style="margin-top:10px;">
      <audio controls style="width:100%;height:32px;"></audio>
    </div>
  </div>

  <div style="display:flex;justify-content:space-between;align-items:center;padding:0 4px;font-family:monospace;font-size:11px;color:#94a3b8;margin-bottom:12px;">
    <span>English advisory</span>
    <span style="background:#1e293b;color:#e2e8f0;padding:2px 8px;border-radius:999px;font-size:10px;border:1px solid #334155;">Browser voice</span>
  </div>

  <div style="text-align:center;padding-top:4px;">
    <button style="background:none;border:none;color:#2dd4bf;font-size:12px;font-weight:600;text-decoration:underline;cursor:pointer;">Screen another photo</button>
  </div>
</div>
</body>
</html>`;

async function main() {
  const browser = await chromium.launch({ headless: true });
  const viewports = [
    { name: "1280", width: 1280, height: 800 },
    { name: "390", width: 390, height: 844 },
  ];

  for (const vp of viewports) {
    const page = await browser.newPage({ viewport: { width: vp.width, height: vp.height } });

    // Normal Result Screen
    await page.setContent(NORMAL_HTML);
    await page.waitForTimeout(300);
    const normalPath = path.join(OUT_DIR, `result_normal_${vp.name}.png`);
    await page.screenshot({ path: normalPath });
    console.log(`Saved: ${normalPath}`);
    if (fs.existsSync(ARTIFACT_DIR)) {
      fs.copyFileSync(normalPath, path.join(ARTIFACT_DIR, `result_normal_${vp.name}.png`));
    }

    // Uncertain Result Screen
    await page.setContent(UNCERTAIN_HTML);
    await page.waitForTimeout(300);
    const uncertainPath = path.join(OUT_DIR, `result_uncertain_${vp.name}.png`);
    await page.screenshot({ path: uncertainPath });
    console.log(`Saved: ${uncertainPath}`);
    if (fs.existsSync(ARTIFACT_DIR)) {
      fs.copyFileSync(uncertainPath, path.join(ARTIFACT_DIR, `result_uncertain_${vp.name}.png`));
    }

    await page.close();
  }

  await browser.close();
  console.log("All screenshots captured successfully.");
}

main().catch((err) => {
  console.error("Error capturing screenshots:", err);
  process.exit(1);
});
