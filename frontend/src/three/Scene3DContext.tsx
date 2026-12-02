/**
 * Scene3DContext — Shared 3D Provider for RetinaGuard
 * - Owns the single <canvas aria-hidden="true"> for the entire app
 * - Dynamically imports ./scene3dEngine ONLY when 3D is supported & enabled
 *   so Three.js is never in the main JS bundle
 * - Exposes "3D effects" toggle persisted in localStorage (default on)
 * - Falls back cleanly to flat SVG visuals when WebGL is missing, reduced-motion is set,
 *   saveData is true, hardwareConcurrency <= 2, or user disables 3D effects
 */
import React, {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useRef,
  useState,
} from "react";
import {
  detectFallbackReason,
  FallbackReason,
  read3DEffectsPreference,
  write3DEffectsPreference,
} from "./capability";
import type {
  ProjectedNode2D,
  SceneSlotKind,
  SharedScene3DEngine,
} from "./scene3dEngine";
import type { AgentTraceItem } from "../TracePanel";

export type { SceneSlotKind, ProjectedNode2D };

interface Scene3DContextValue {
  effectsEnabled: boolean;
  setEffectsEnabled: (enabled: boolean) => void;
  canUse3D: boolean;
  fallbackReason: FallbackReason;
  engineReady: boolean;
  registerSlot: (
    kind: SceneSlotKind,
    el: HTMLElement | null,
    opts?: {
      urgency?: string | null;
      isUncertain?: boolean;
      trace?: AgentTraceItem[];
      pipelineState?: "standby" | "running" | "done";
      orbitEl?: HTMLElement | null;
      onProjectNodes?: (nodes: ProjectedNode2D[]) => void;
    }
  ) => void;
  setSlotVisible: (kind: SceneSlotKind, visible: boolean) => void;
  unregisterSlot: (kind: SceneSlotKind) => void;
  replayPipeline: () => void;
}

const Scene3DContext = createContext<Scene3DContextValue>({
  effectsEnabled: true,
  setEffectsEnabled: () => {},
  canUse3D: false,
  fallbackReason: "no_webgl",
  engineReady: false,
  registerSlot: () => {},
  setSlotVisible: () => {},
  unregisterSlot: () => {},
  replayPipeline: () => {},
});

export function Scene3DProvider({ children }: { children: React.ReactNode }) {
  const [effectsEnabled, setEffectsEnabledState] = useState<boolean>(() =>
    read3DEffectsPreference()
  );
  const [fallbackReason, setFallbackReason] = useState<FallbackReason>(() =>
    detectFallbackReason(read3DEffectsPreference())
  );
  const [engineReady, setEngineReady] = useState(false);

  const canvasRef = useRef<HTMLCanvasElement | null>(null);
  const engineRef = useRef<SharedScene3DEngine | null>(null);
  const slotElRef = useRef<HTMLElement | null>(null);
  const slotMetaRef = useRef<{
    kind: SceneSlotKind;
    urgency?: string | null;
    isUncertain?: boolean;
    trace?: AgentTraceItem[];
    pipelineState?: "standby" | "running" | "done";
  } | null>(null);
  const isSlotOnScreenRef = useRef(true);
  const projectCallbackRef = useRef<((nodes: ProjectedNode2D[]) => void) | undefined>(undefined);

  const canUse3D = fallbackReason === "none";

  const setEffectsEnabled = useCallback((enabled: boolean) => {
    write3DEffectsPreference(enabled);
    setEffectsEnabledState(enabled);
    setFallbackReason(detectFallbackReason(enabled));
  }, []);

  // Listen to prefers-reduced-motion changes
  useEffect(() => {
    if (typeof window === "undefined" || typeof window.matchMedia !== "function") return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = () => setFallbackReason(detectFallbackReason(effectsEnabled));
    mq.addEventListener?.("change", onChange);
    return () => mq.removeEventListener?.("change", onChange);
  }, [effectsEnabled]);

  const syncSlotToEngine = useCallback(() => {
    const engine = engineRef.current;
    if (!engine) return;
    const el = slotElRef.current;
    const meta = slotMetaRef.current;
    if (!el || !meta) {
      engine.setSlot(null);
      return;
    }
    engine.setSlot({
      kind: meta.kind,
      rect: el.getBoundingClientRect(),
      visible: isSlotOnScreenRef.current,
      urgency: meta.urgency,
      isUncertain: meta.isUncertain,
      trace: meta.trace,
      pipelineState: meta.pipelineState,
    });
  }, []);

  // Dynamically import Three.js engine ONLY when 3D is active and canvas is mounted
  useEffect(() => {
    if (!canUse3D || !canvasRef.current) {
      if (engineRef.current) {
        engineRef.current.dispose();
        engineRef.current = null;
        setEngineReady(false);
      }
      return;
    }

    let cancelled = false;
    import("./scene3dEngine")
      .then(({ SharedScene3DEngine }) => {
        if (cancelled || !canvasRef.current) return;
        const engine = new SharedScene3DEngine(
          canvasRef.current,
          null,
          (nodes) => projectCallbackRef.current?.(nodes)
        );
        engineRef.current = engine;
        setEngineReady(true);
        syncSlotToEngine();
      })
      .catch(() => {
        if (!cancelled) {
          setFallbackReason("no_webgl");
          setEngineReady(false);
        }
      });

    return () => {
      cancelled = true;
      if (engineRef.current) {
        engineRef.current.dispose();
        engineRef.current = null;
        setEngineReady(false);
      }
    };
  }, [canUse3D, syncSlotToEngine]);

  // Keep slot bounding rect synced on scroll & resize
  useEffect(() => {
    if (!canUse3D) return;
    const onScrollOrResize = () => syncSlotToEngine();
    window.addEventListener("scroll", onScrollOrResize, { passive: true, capture: true });
    window.addEventListener("resize", onScrollOrResize, { passive: true });
    return () => {
      window.removeEventListener("scroll", onScrollOrResize, { capture: true } as any);
      window.removeEventListener("resize", onScrollOrResize);
    };
  }, [canUse3D, syncSlotToEngine]);

  const registerSlot = useCallback(
    (
      kind: SceneSlotKind,
      el: HTMLElement | null,
      opts?: {
        urgency?: string | null;
        isUncertain?: boolean;
        trace?: AgentTraceItem[];
        pipelineState?: "standby" | "running" | "done";
        orbitEl?: HTMLElement | null;
        onProjectNodes?: (nodes: ProjectedNode2D[]) => void;
      }
    ) => {
      slotElRef.current = el;
      slotMetaRef.current = el
        ? {
            kind,
            urgency: opts?.urgency,
            isUncertain: opts?.isUncertain,
            trace: opts?.trace,
            pipelineState: opts?.pipelineState,
          }
        : null;
      projectCallbackRef.current = opts?.onProjectNodes;
      isSlotOnScreenRef.current = true;
      if (engineRef.current && opts?.orbitEl !== undefined) {
        engineRef.current.attachOrbitTarget(opts.orbitEl);
      }
      syncSlotToEngine();
    },
    [syncSlotToEngine]
  );

  const setSlotVisible = useCallback(
    (kind: SceneSlotKind, visible: boolean) => {
      if (slotMetaRef.current?.kind === kind) {
        isSlotOnScreenRef.current = visible;
        syncSlotToEngine();
      }
    },
    [syncSlotToEngine]
  );

  const unregisterSlot = useCallback((kind: SceneSlotKind) => {
    if (slotMetaRef.current?.kind === kind) {
      slotElRef.current = null;
      slotMetaRef.current = null;
      projectCallbackRef.current = undefined;
      engineRef.current?.attachOrbitTarget(null);
      engineRef.current?.setSlot(null);
    }
  }, []);

  const replayPipeline = useCallback(() => {
    engineRef.current?.replayPipeline();
  }, []);

  return (
    <Scene3DContext.Provider
      value={{
        effectsEnabled,
        setEffectsEnabled,
        canUse3D,
        fallbackReason,
        engineReady,
        registerSlot,
        setSlotVisible,
        unregisterSlot,
        replayPipeline,
      }}
    >
      {/* Single shared WebGL canvas behind cards (aria-hidden), sized by container ResizeObserver */}
      {canUse3D && (
        <div className="fixed inset-0 overflow-hidden pointer-events-none z-0">
          <canvas
            ref={canvasRef}
            data-testid="shared-3d-canvas"
            aria-hidden="true"
            className="block w-full h-full pointer-events-none"
          />
        </div>
      )}
      {children}
    </Scene3DContext.Provider>
  );
}

export function useScene3D() {
  return useContext(Scene3DContext);
}

/**
 * Scene3DSlot — Reserves layout space for the active 3D scene and renders the
 * flat SVG fallback whenever WebGL is unavailable, reduced-motion is set,
 * saveData is true, hardwareConcurrency <= 2, or 3D effects are switched off.
 */
export function Scene3DSlot({
  kind,
  width = 180,
  height = 180,
  urgency,
  isUncertain,
  trace,
  pipelineState,
  fallback,
  orbitEl,
  onProjectNodes,
  className = "",
}: {
  kind: SceneSlotKind;
  width?: number | string;
  height?: number | string;
  urgency?: string | null;
  isUncertain?: boolean;
  trace?: AgentTraceItem[];
  pipelineState?: "standby" | "running" | "done";
  fallback: React.ReactNode;
  orbitEl?: HTMLElement | null;
  onProjectNodes?: (nodes: ProjectedNode2D[]) => void;
  className?: string;
}) {
  const { canUse3D, engineReady, registerSlot, setSlotVisible, unregisterSlot } = useScene3D();
  const slotRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!canUse3D || !engineReady || !slotRef.current) return;
    registerSlot(kind, slotRef.current, {
      urgency,
      isUncertain,
      trace,
      pipelineState,
      orbitEl,
      onProjectNodes,
    });
  }, [
    canUse3D,
    engineReady,
    kind,
    urgency,
    isUncertain,
    trace,
    pipelineState,
    orbitEl,
    onProjectNodes,
    registerSlot,
  ]);

  useEffect(() => {
    if (!canUse3D || !engineReady || !slotRef.current || typeof IntersectionObserver === "undefined") {
      return;
    }
    const obs = new IntersectionObserver(
      (entries) => {
        for (const entry of entries) {
          setSlotVisible(kind, entry.isIntersecting);
        }
      },
      { threshold: 0.01 }
    );
    obs.observe(slotRef.current);
    return () => obs.disconnect();
  }, [canUse3D, engineReady, kind, setSlotVisible]);

  useEffect(() => {
    return () => unregisterSlot(kind);
  }, [kind, unregisterSlot]);

  if (!canUse3D || !engineReady) {
    return (
      <div
        className={`inline-flex items-center justify-center ${className}`}
        style={{ width, height }}
      >
        {fallback}
      </div>
    );
  }

  return (
    <div
      ref={slotRef}
      data-testid={`scene3d-slot-${kind}`}
      aria-hidden="true"
      className={`relative ${className}`}
      style={{ width, height }}
    />
  );
}
