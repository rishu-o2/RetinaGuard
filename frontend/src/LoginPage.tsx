import { useState } from "react";
import { Mail, Lock, Eye, EyeOff } from "lucide-react";
import { TOKENS } from "./tokens";
import { Scene3DSlot } from "./three/Scene3DContext";
import { RetinaFallbackSvg } from "./three/FallbackVisuals";

interface LoginPageProps {
  onLogin: (token: string, role: string, email: string) => void;
  allowAnonymous?: boolean;
  initialError?: string | null;
}

export function LoginPage({
  onLogin,
  allowAnonymous = false,
  initialError = null,
}: LoginPageProps) {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [showPassword, setShowPassword] = useState(false);
  const [rememberMe, setRememberMe] = useState(false);
  const [error, setError] = useState(initialError || "");
  const [isSubmitting, setIsSubmitting] = useState(false);

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    setError("");

    if (!email.trim() || !password.trim()) {
      setError("Please enter both email and password.");
      return;
    }

    setIsSubmitting(true);
    try {
      const params = new URLSearchParams();
      params.append("username", email.trim());
      params.append("password", password);

      const res = await fetch("/auth/login", {
        method: "POST",
        headers: { "Content-Type": "application/x-www-form-urlencoded" },
        body: params.toString(),
      });

      if (!res.ok) {
        if (res.status === 401) {
          setError("Incorrect email or password");
        } else if (res.status === 429) {
          setError("Too many login attempts. Please wait a minute.");
        } else {
          setError("Login failed. Please check credentials or contact administrator.");
        }
        return;
      }

      const data = await res.json();
      onLogin(data.access_token, data.role || "screener", email.trim());
    } catch {
      setError("Unable to connect to the authentication service. Check server status.");
    } finally {
      setIsSubmitting(false);
    }
  };

  const handleGuestScreener = () => {
    onLogin("", "screener", "screener@local.phc");
  };

  return (
    <main
      className="relative min-h-[100dvh] w-full flex items-center justify-center p-4 sm:p-8 z-10"
      style={{ color: TOKENS.ink }}
    >
      <div className="w-full max-w-[920px] grid grid-cols-1 md:grid-cols-12 gap-6 items-center">
        {/* LEFT COLUMN: 3D Rotating Eye Visual (transparent slot over shared WebGL canvas) */}
        <div className="md:col-span-5 flex flex-col items-center text-center space-y-4 py-4">
          <div className="flex items-center gap-2">
            <span
              className="w-2.5 h-2.5 rounded-full"
              style={{ backgroundColor: TOKENS.primary }}
            />
            <span
              className="text-xs font-medium uppercase tracking-wider"
              style={{ color: TOKENS.primary }}
            >
              Clinical AI platform
            </span>
          </div>

          <h1
            className="text-3xl font-medium tracking-tight"
            style={{ color: TOKENS.ink }}
          >
            RetinaGuard
          </h1>
          <p className="text-sm" style={{ color: TOKENS.secondary }}>
            Retinal screening decision support
          </p>

          {/* 3D Rotating Eye with procedural retina texture + SVG fallback */}
          <div className="py-2 flex items-center justify-center">
            <Scene3DSlot
              kind="login-eye"
              width={220}
              height={220}
              fallback={<RetinaFallbackSvg size={210} />}
            />
            <span className="sr-only">
              Interactive 3D retinal eye illustration showing optic disc, macula, and blood vessels
            </span>
          </div>

          <p
            className="text-xs uppercase tracking-wider"
            style={{ color: TOKENS.secondary }}
          >
            Prototype, not clinically validated
          </p>
        </div>

        {/* RIGHT COLUMN: Floating Flat Card */}
        <div
          className="md:col-span-7 rg-card-elevated rounded-3xl p-7 sm:p-10"
          style={{
            backgroundColor: TOKENS.card,
            borderColor: TOKENS.border,
          }}
        >
          <div className="mb-6">
            <h2
              className="text-2xl font-medium tracking-tight"
              style={{ color: TOKENS.ink }}
            >
              Welcome back
            </h2>
            <p className="text-sm mt-1" style={{ color: TOKENS.secondary }}>
              Please enter your details to continue.
            </p>
          </div>

          {error && (
            <div
              role="alert"
              className="mb-5 p-3 rounded-xl text-sm flex items-center gap-2 border"
              style={{
                backgroundColor: TOKENS.warning.bg,
                borderColor: TOKENS.warning.border,
                color: TOKENS.warning.text,
              }}
            >
              <span
                className="w-2 h-2 rounded-full shrink-0"
                style={{ backgroundColor: TOKENS.warning.text }}
              />
              <span>{error}</span>
            </div>
          )}

          <form onSubmit={handleSubmit} className="space-y-4">
            <div>
              <label
                htmlFor="login-email"
                className="block text-sm font-medium mb-1.5"
                style={{ color: TOKENS.ink }}
              >
                Email address
              </label>
              <div className="relative">
                <div
                  className="absolute inset-y-0 left-0 pl-3.5 flex items-center pointer-events-none"
                  style={{ color: TOKENS.secondary }}
                >
                  <Mail className="w-4 h-4" />
                </div>
                <input
                  id="login-email"
                  type="email"
                  autoComplete="username"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="admin@hospital.in"
                  className="w-full pl-10 pr-3.5 py-2.5 rounded-xl text-base border focus:outline-none focus:ring-2 transition"
                  style={{
                    backgroundColor: TOKENS.page,
                    borderColor: TOKENS.border,
                    color: TOKENS.ink,
                  }}
                />
              </div>
            </div>

            <div>
              <label
                htmlFor="login-password"
                className="block text-sm font-medium mb-1.5"
                style={{ color: TOKENS.ink }}
              >
                Password
              </label>
              <div className="relative">
                <div
                  className="absolute inset-y-0 left-0 pl-3.5 flex items-center pointer-events-none"
                  style={{ color: TOKENS.secondary }}
                >
                  <Lock className="w-4 h-4" />
                </div>
                <input
                  id="login-password"
                  type={showPassword ? "text" : "password"}
                  autoComplete="current-password"
                  required
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="Enter your password"
                  className="w-full pl-10 pr-10 py-2.5 rounded-xl text-base border focus:outline-none focus:ring-2 transition"
                  style={{
                    backgroundColor: TOKENS.page,
                    borderColor: TOKENS.border,
                    color: TOKENS.ink,
                  }}
                />
                <button
                  type="button"
                  onClick={() => setShowPassword(!showPassword)}
                  className="absolute inset-y-0 right-0 pr-3.5 flex items-center focus:outline-none cursor-pointer"
                  style={{ color: TOKENS.secondary }}
                  title={showPassword ? "Hide password" : "Show password"}
                >
                  {showPassword ? <EyeOff className="w-4 h-4" /> : <Eye className="w-4 h-4" />}
                </button>
              </div>
            </div>

            <div className="flex items-center justify-between pt-1">
              <label className="flex items-center gap-2 cursor-pointer select-none">
                <input
                  type="checkbox"
                  checked={rememberMe}
                  onChange={(e) => setRememberMe(e.target.checked)}
                  className="w-4 h-4 rounded cursor-pointer"
                  style={{ accentColor: TOKENS.primary }}
                />
                <span className="text-sm" style={{ color: TOKENS.secondary }}>
                  Remember me
                </span>
              </label>
            </div>

            <button
              type="submit"
              disabled={isSubmitting}
              className="rg-btn-3d w-full mt-2 py-3 px-4 rounded-xl font-medium text-base cursor-pointer disabled:opacity-50 flex items-center justify-center gap-2"
              style={{
                backgroundColor: TOKENS.primary,
                color: TOKENS.primaryText,
                boxShadow: TOKENS.shadows.button3d,
              }}
            >
              {isSubmitting ? (
                <>
                  <div
                    className="w-4 h-4 rounded-full border-2 border-t-transparent animate-spin"
                    style={{ borderColor: TOKENS.primaryText, borderTopColor: "transparent" }}
                  />
                  <span>Please wait...</span>
                </>
              ) : (
                <>
                  <span>Login</span>
                  <span className="sr-only">Sign in</span>
                </>
              )}
            </button>
          </form>

          <div
            className="mt-5 pt-4 border-t text-center"
            style={{ borderColor: TOKENS.border }}
          >
            <p className="text-xs" style={{ color: TOKENS.secondary }}>
              Accounts are created by your administrator.
            </p>
          </div>

          {allowAnonymous && (
            <div className="mt-3 text-center">
              <button
                type="button"
                onClick={handleGuestScreener}
                className="text-sm underline font-medium cursor-pointer"
                style={{ color: TOKENS.primary }}
              >
                Continue as PHC Screener
              </button>
            </div>
          )}
        </div>
      </div>
    </main>
  );
}

export default LoginPage;
