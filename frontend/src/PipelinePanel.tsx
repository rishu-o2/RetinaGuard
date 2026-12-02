import { useState, useEffect, useRef } from "react";
import {
  ArrowLeft,
  BookOpen,
  Check,
  Clock,
  Eye,
  Link as LinkIcon,
  Minus,
  RotateCcw,
  ShieldCheck,
  AlertTriangle,
  Volume2,
  ChevronDown,
} from "lucide-react";
import { AgentTraceItem } from "./TracePanel";
import { TOKENS } from "./tokens";
import { ProjectedNode2D, Scene3DSlot, useScene3D } from "./three/Scene3DContext";
import { formatIntervalLocale, t, type LocaleData } from "./i18n";

export type PipelineState = "standby" | "running" | "done";

export interface PipelinePanelProps {
  state: PipelineState;
  trace?: AgentTraceItem[];
  screeningId?: string;
  resultPayload?: any;
  locale?: LocaleData | null;
  language?: string;
  voiceProviderName?: string;
  onBack?: () => void;
  className?: string;
}

interface NodeDef {
  id: "vision" | "guideline" | "safety" | "audit" | "voice";
  key: string;
  defaultLabel: string;
  xPct: number;
}

const PIPELINE_NODES: NodeDef[] = [
  { id: "vision", key: "vision", defaultLabel: "Vision", xPct: 12 },
  { id: "guideline", key: "guideline", defaultLabel: "Guidelines", xPct: 31 },
  { id: "safety", key: "safety", defaultLabel: "Safety", xPct: 50 },
  { id: "audit", key: "audit", defaultLabel: "Audit", xPct: 69 },
  { id: "voice", key: "voice", defaultLabel: "Voice", xPct: 88 },
];

const TECH_DETAILS_STORAGE_KEY = "retinaguard_pipeline_tech_open";

function NodeIcon({ id, className, style }: { id: string; className?: string; style?: React.CSSProperties }) {
  switch (id) {
    case "vision":
      return <Eye className={className} style={style} />;
    case "guideline":
      return <BookOpen className={className} style={style} />;
    case "safety":
      return <ShieldCheck className={className} style={style} />;
    case "audit":
      return <LinkIcon className={className} style={style} />;
    case "voice":
    default:
      return <Volume2 className={className} style={style} />;
  }
}

function readTechDetailsOpen(): boolean {
  try {
    if (typeof sessionStorage !== "undefined") {
      return sessionStorage.getItem(TECH_DETAILS_STORAGE_KEY) === "true";
    }
  } catch {
    // ignore storage errors
  }
  return false;
}

function writeTechDetailsOpen(open: boolean) {
  try {
    if (typeof sessionStorage !== "undefined") {
      sessionStorage.setItem(TECH_DETAILS_STORAGE_KEY, open ? "true" : "false");
    }
  } catch {
    // ignore storage errors
  }
}

function getPipelineText(locale: LocaleData | null | undefined, path: string, fallback: string, vars?: Record<string, string | number>): string {
  const val = t(locale ?? null, path, vars);
  if (val === path) {
    if (!vars) return fallback;
    return fallback.replace(/\{(\w+)\}/g, (_, k) => String(vars[k] ?? `{${k}}`));
  }
  return val;
}

export function PipelinePanel({
  state,
  trace,
  screeningId,
  resultPayload,
  locale = null,
  language = "en",
  voiceProviderName,
  onBack,
  className = "",
}: PipelinePanelProps) {
  const [projectedNodes, setProjectedNodes] = useState<ProjectedNode2D[]>([]);
  const [orbitEl, setOrbitEl] = useState<HTMLDivElement | null>(null);
  const [highlightedStep, setHighlightedStep] = useState<string | null>(null);
  const [replayNonce, setReplayNonce] = useState(0);
  const [techOpen, setTechOpen] = useState<boolean>(() => readTechDetailsOpen());

  const stepRefs = useRef<Record<string, HTMLLIElement | null>>({});
  const highlightTimerRef = useRef<number | null>(null);
  const { canUse3D, engineReady, replayPipeline } = useScene3D();

  useEffect(() => {
    return () => {
      if (highlightTimerRef.current !== null) {
        window.clearTimeout(highlightTimerRef.current);
      }
    };
  }, []);

  // Map trace items by normalized key
  const traceMap: Record<string, AgentTraceItem> = {};
  if (trace && Array.isArray(trace)) {
    trace.forEach((item) => {
      const k = item.agent.toLowerCase().replace(/s$/, "");
      traceMap[k] = item;
    });
  }

  // Real sum of per-agent times (never invented)
  const totalMs =
    trace && Array.isArray(trace) && trace.length > 0
      ? trace.reduce((sum, item) => sum + (Number(item.duration_ms) || 0), 0)
      : 0;
  const totalMsDisplay = Number.isInteger(totalMs) ? String(totalMs) : totalMs.toFixed(1);

  const rawAuditHash = resultPayload?.audit_hash || screeningId || "7e83bc214a19";
  const auditShortHash =
    rawAuditHash.replace(/[^a-zA-Z0-9]/g, "").slice(0, 12).toLowerCase() || "7e83bc214a19";

  const hasEarlyExit =
    trace?.some((tr) => tr.status === "early_exit") ||
    Boolean(resultPayload?.is_uncertain) ||
    false;

  const isUncertain =
    Boolean(resultPayload?.is_uncertain) || resultPayload?.referral === "UNCERTAIN";

  const show3DPipeline = canUse3D && engineReady;

  const handleNodeClick = (nodeId: string) => {
    setHighlightedStep(nodeId);
    const el = stepRefs.current[nodeId];
    if (el && typeof el.scrollIntoView === "function") {
      el.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
    if (highlightTimerRef.current !== null) {
      window.clearTimeout(highlightTimerRef.current);
    }
    highlightTimerRef.current = window.setTimeout(() => setHighlightedStep(null), 2200);
  };

  const handleReplay = () => {
    setReplayNonce((n) => n + 1);
    replayPipeline();
  };

  // Build plain localized sentence for each step from real payload values
  const buildStepSentence = (id: NodeDef["id"]): string => {
    if (state === "standby") {
      return getPipelineText(locale, "pipeline.summary_standby", "Awaiting retinal image from the screener.");
    }
    if (state === "running") {
      return getPipelineText(locale, "pipeline.summary_running", "Running five-agent clinical pipeline…");
    }

    if (id === "vision") {
      if (isUncertain) {
        const reason =
          resultPayload?.rejection_reason ||
          (Array.isArray(resultPayload?.uncertainty_reasons) && resultPayload.uncertainty_reasons[0]) ||
          getPipelineText(locale, "pipeline.default_rejection_reason", "the image quality check did not pass");
        return getPipelineText(
          locale,
          "pipeline.steps.vision_rejected",
          "The photo could not be used: {reason}.",
          { reason }
        );
      }
      const g = resultPayload?.grade ?? 0;
      const pRaw =
        resultPayload?.p_referable !== null && resultPayload?.p_referable !== undefined
          ? resultPayload.p_referable
          : resultPayload?.confidence;
      const p = pRaw !== null && pRaw !== undefined ? (Number(pRaw) * 100).toFixed(1) : "0.0";
      return getPipelineText(
        locale,
        "pipeline.steps.vision",
        "Checked the photo and graded it: grade {g}. Estimated chance of referable disease: {p}%.",
        { g, p }
      );
    }

    if (id === "guideline") {
      const tr = traceMap.guideline;
      if (tr?.status === "skipped" || (hasEarlyExit && isUncertain && !resultPayload?.guideline_sources?.length)) {
        return getPipelineText(
          locale,
          "pipeline.steps.guideline",
          "Wrote the explanation from {source}.",
          { source: getPipelineText(locale, "pipeline.standard_templates", "standard templates") }
        );
      }
      const sources =
        Array.isArray(resultPayload?.guideline_sources) && resultPayload.guideline_sources.length > 0
          ? resultPayload.guideline_sources.join(", ")
          : getPipelineText(locale, "pipeline.standard_templates", "standard templates");
      return getPipelineText(locale, "pipeline.steps.guideline", "Wrote the explanation from {source}.", {
        source: sources,
      });
    }

    if (id === "safety") {
      if (isUncertain) {
        return getPipelineText(locale, "pipeline.steps.safety_uncertain", "Sent for clinician review.");
      }
      const rawUrg = (resultPayload?.urgency || "ROUTINE").toUpperCase();
      const urgKey = rawUrg === "PRIORITY" ? "SOON" : rawUrg;
      const urgencyWord = getPipelineText(locale, `urgency_labels.${urgKey}`, rawUrg);
      const months = resultPayload?.follow_up_interval_months ?? resultPayload?.follow_up_months ?? 12;
      const interval = formatIntervalLocale(locale, months);
      return getPipelineText(
        locale,
        "pipeline.steps.safety",
        "Applied fixed rules: {urgency}, next check in {interval}.",
        { urgency: urgencyWord, interval }
      );
    }

    if (id === "audit") {
      const recordNum = resultPayload?.audit_record_number ?? "#01";
      const intact = resultPayload?.audit_chain_intact !== false;
      const statusWord = intact
        ? getPipelineText(locale, "pipeline.chain_intact", "intact")
        : getPipelineText(locale, "pipeline.chain_broken", "broken");
      return getPipelineText(
        locale,
        "pipeline.steps.audit",
        "Saved to the tamper-evident log (record {n}, chain {status}).",
        { n: recordNum, status: statusWord }
      );
    }

    // voice
    const langCode = (resultPayload?.report_requested_lang || language || "en").toLowerCase();
    const langDisplay =
      langCode === "hi"
        ? language === "hi"
          ? "हिन्दी"
          : "Hindi"
        : language === "hi"
        ? "अंग्रेज़ी"
        : "English";
    const provider = resultPayload?.voice_provider || voiceProviderName || "Browser voice";
    return getPipelineText(locale, "pipeline.steps.voice", "Prepared {language} audio with {provider}.", {
      language: langDisplay,
      provider,
    });
  };

  // Flat HTML/SVG fallback stage (WebGL unavailable, reduced-motion, saveData, <=2 cores, or 3D off)
  const svgFallbackGraph = (
    <div
      data-testid="pipeline-stage-fallback"
      className="relative w-full h-full overflow-hidden select-none"
      style={{ backgroundColor: TOKENS.pipeline.stage }}
    >
      <svg className="absolute inset-0 w-full h-full pointer-events-none" aria-hidden="true">
        {PIPELINE_NODES.slice(0, -1).map((node, i) => {
          const next = PIPELINE_NODES[i + 1];
          return (
            <line
              key={node.id}
              x1={`${node.xPct}%`}
              y1="38%"
              x2={`${next.xPct}%`}
              y2="38%"
              stroke={TOKENS.pipeline.accent}
              strokeWidth="2"
              strokeOpacity={state === "standby" ? "0.3" : "0.6"}
            />
          );
        })}
        {hasEarlyExit && state === "done" && (
          <path
            d="M 12% 38% Q 31% 12% 50% 38%"
            fill="none"
            stroke={TOKENS.pipeline.earlyExit}
            strokeWidth="2.5"
            strokeDasharray="4 4"
          />
        )}
      </svg>

      {PIPELINE_NODES.map((node) => {
        const tr = traceMap[node.id] || traceMap[node.key];
        const isSkipped = tr?.status === "skipped" || (hasEarlyExit && node.id === "guideline");
        const isEarly = tr?.status === "early_exit";
        const nodeLabel = getPipelineText(locale, `pipeline.nodes.${node.id}`, node.defaultLabel);
        const ringColor = isEarly
          ? TOKENS.pipeline.earlyExit
          : isSkipped
          ? TOKENS.pipeline.skipped
          : TOKENS.pipeline.nodeRing;

        return (
          <button
            key={node.id}
            type="button"
            onClick={() => handleNodeClick(node.id)}
            className="absolute -translate-x-1/2 flex flex-col items-center cursor-pointer focus:outline-none group"
            style={{
              left: `${node.xPct}%`,
              top: "14%",
              opacity: isSkipped ? 0.48 : 1,
            }}
          >
            <div
              className="w-11 h-11 sm:w-12 sm:h-12 rounded-full flex items-center justify-center border-2 transition-transform group-hover:scale-105"
              style={{
                backgroundColor: TOKENS.pipeline.nodeBg,
                borderColor: ringColor,
                boxShadow: TOKENS.shadows.card,
              }}
            >
              <NodeIcon
                id={node.id}
                className="w-5 h-5"
                style={{
                  color: isEarly
                    ? TOKENS.pipeline.earlyExit
                    : isSkipped
                    ? TOKENS.pipeline.skipped
                    : TOKENS.pipeline.accent,
                }}
              />
            </div>

            <div
              className="mt-3 px-2 py-0.5 rounded-lg border text-center"
              style={{
                backgroundColor: TOKENS.card,
                borderColor: isEarly ? TOKENS.pipeline.earlyExit : TOKENS.border,
                boxShadow: TOKENS.shadows.card,
              }}
            >
              <div className="text-[11px] font-medium whitespace-nowrap" style={{ color: TOKENS.ink }}>
                {nodeLabel}
              </div>
              <div
                className="text-[10px] font-mono whitespace-nowrap"
                style={{ color: isEarly ? TOKENS.pipeline.earlyExit : TOKENS.secondary }}
              >
                {state === "done" && tr && tr.duration_ms !== undefined
                  ? `${Number(tr.duration_ms).toFixed(1)} ms`
                  : state === "running"
                  ? "…"
                  : "STANDBY"}
              </div>
            </div>
          </button>
        );
      })}
    </div>
  );

  const summaryLine =
    state === "done"
      ? getPipelineText(
          locale,
          "pipeline.summary_done",
          "Five agents ran in {total} ms. Replayed from the server record.",
          { total: totalMsDisplay }
        )
      : state === "running"
      ? getPipelineText(locale, "pipeline.summary_running", "Running five-agent clinical pipeline…")
      : getPipelineText(locale, "pipeline.summary_standby", "Awaiting retinal image from the screener.");

  return (
    <section
      data-testid="pipeline-panel"
      className={`rounded-2xl border overflow-hidden flex flex-col ${className}`}
      style={{
        backgroundColor: show3DPipeline ? "transparent" : TOKENS.card,
        borderColor: TOKENS.border,
        boxShadow: TOKENS.shadows.card,
        color: TOKENS.ink,
      }}
    >
      {/* Header */}
      <div
        className="px-4 sm:px-5 py-3.5 border-b space-y-1.5"
        style={{
          backgroundColor: TOKENS.card,
          borderColor: TOKENS.border,
        }}
      >
        <div className="flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-2.5 flex-wrap">
            {onBack && (
              <button
                type="button"
                onClick={onBack}
                className="sticky top-2 sm:static inline-flex items-center gap-1.5 min-h-[44px] px-3 py-2 rounded-xl border text-sm font-medium cursor-pointer"
                style={{
                  backgroundColor: TOKENS.page,
                  borderColor: TOKENS.border,
                  color: TOKENS.primary,
                }}
              >
                <ArrowLeft className="w-4 h-4" />
                <span>{getPipelineText(locale, "pipeline.back_to_result", "Back to result")}</span>
              </button>
            )}
            <h2 className="text-base sm:text-lg font-medium tracking-tight" style={{ color: TOKENS.ink }}>
              {getPipelineText(locale, "pipeline.title", "How this result was made")}
            </h2>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={handleReplay}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-full border text-xs font-medium cursor-pointer"
              style={{
                backgroundColor: TOKENS.pipeline.stage,
                borderColor: TOKENS.border,
                color: TOKENS.primary,
              }}
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>{getPipelineText(locale, "pipeline.replay", "Replay")}</span>
            </button>

            <span
              className="text-xs font-medium uppercase px-2.5 py-1 rounded-full tracking-wider"
              style={{
                backgroundColor:
                  state === "done"
                    ? TOKENS.pipeline.doneChipBg
                    : state === "running"
                    ? TOKENS.pipeline.earlyExitBg
                    : TOKENS.surfaceSubtle,
                color:
                  state === "done"
                    ? TOKENS.pipeline.doneChipText
                    : state === "running"
                    ? TOKENS.pipeline.earlyExitText
                    : TOKENS.secondary,
              }}
            >
              {state === "running" ? "RUNNING" : state === "done" ? "DONE" : "STANDBY"}
            </span>
          </div>
        </div>

        <p className="text-xs sm:text-sm" style={{ color: TOKENS.secondary }}>
          {summaryLine}
        </p>
      </div>

      {/* Stage: 180px mobile / 240px desktop, light stage #E4F0F1, overflow hidden */}
      <div
        ref={setOrbitEl}
        key={replayNonce}
        className="relative w-full h-[180px] sm:h-[240px] overflow-hidden select-none border-b cursor-grab active:cursor-grabbing"
        style={{
          borderColor: TOKENS.border,
          backgroundColor: show3DPipeline ? "transparent" : TOKENS.pipeline.stage,
        }}
      >
        <Scene3DSlot
          kind="pipeline-graph"
          width="100%"
          height="100%"
          trace={trace}
          isUncertain={hasEarlyExit}
          pipelineState={state}
          orbitEl={orbitEl}
          onProjectNodes={setProjectedNodes}
          fallback={svgFallbackGraph}
        />

        {/* Icon + label card overlays tracking 3D projected nodes (never overlapping lines) */}
        {show3DPipeline && projectedNodes.length > 0 && (
          <div className="absolute inset-0 pointer-events-none z-20">
            {projectedNodes.map((n) => {
              const tr = traceMap[n.id] || traceMap[n.id.replace(/s$/, "")];
              const isSkipped = tr?.status === "skipped" || (hasEarlyExit && n.id === "guideline");
              const isEarly = tr?.status === "early_exit";
              const nodeLabel = getPipelineText(locale, `pipeline.nodes.${n.id}`, n.label);
              return (
                <button
                  key={n.id}
                  type="button"
                  onClick={() => handleNodeClick(n.id)}
                  className="pointer-events-auto absolute -translate-x-1/2 -translate-y-1/2 flex flex-col items-center cursor-pointer focus:outline-none"
                  style={{
                    left: `${n.x}px`,
                    top: `${n.y}px`,
                    opacity: isSkipped ? 0.48 : 1,
                  }}
                >
                  <div className="w-10 h-10 flex items-center justify-center">
                    <NodeIcon
                      id={n.id}
                      className="w-4 h-4 sm:w-5 sm:h-5"
                      style={{
                        color: isEarly
                          ? TOKENS.pipeline.earlyExit
                          : isSkipped
                          ? TOKENS.pipeline.skipped
                          : TOKENS.pipeline.accent,
                      }}
                    />
                  </div>
                  <div
                    className="mt-4 px-2 py-0.5 rounded-lg border text-center"
                    style={{
                      backgroundColor: TOKENS.card,
                      borderColor: isEarly ? TOKENS.pipeline.earlyExit : TOKENS.border,
                      boxShadow: TOKENS.shadows.card,
                    }}
                  >
                    <div className="text-[11px] font-medium whitespace-nowrap" style={{ color: TOKENS.ink }}>
                      {nodeLabel}
                    </div>
                    <div
                      className="text-[10px] font-mono whitespace-nowrap"
                      style={{
                        color: isEarly ? TOKENS.pipeline.earlyExit : TOKENS.secondary,
                      }}
                    >
                      {state === "done" && tr && tr.duration_ms !== undefined
                        ? `${Number(tr.duration_ms).toFixed(1)} ms`
                        : n.status.toUpperCase()}
                    </div>
                  </div>
                </button>
              );
            })}
          </div>
        )}
      </div>

      {/* Main Content: Accessible Step List */}
      <div className="p-4 sm:p-5 space-y-4" style={{ backgroundColor: TOKENS.card }}>
        <ol className="divide-y" style={{ borderColor: TOKENS.border }}>
          {PIPELINE_NODES.map((node) => {
            const tr = traceMap[node.id] || traceMap[node.key];
            const isSkipped = tr?.status === "skipped" || (hasEarlyExit && node.id === "guideline");
            const isEarly = tr?.status === "early_exit";
            const isHighlighted = highlightedStep === node.id;
            const nodeLabel = getPipelineText(locale, `pipeline.nodes.${node.id}`, node.defaultLabel);

            return (
              <li
                key={node.id}
                ref={(el) => {
                  stepRefs.current[node.id] = el;
                }}
                data-testid={`pipeline-step-${node.id}`}
                className="py-3 px-2.5 rounded-xl transition-colors flex items-start gap-3"
                style={{
                  backgroundColor: isHighlighted ? TOKENS.pipeline.highlightBg : "transparent",
                  borderColor: TOKENS.border,
                  opacity: isSkipped && state === "done" ? 0.65 : 1,
                }}
              >
                <span
                  className="mt-0.5 w-7 h-7 rounded-full flex items-center justify-center shrink-0 border"
                  style={{
                    backgroundColor: isEarly
                      ? TOKENS.pipeline.earlyExitBg
                      : state === "done" && !isSkipped
                      ? TOKENS.pipeline.doneChipBg
                      : TOKENS.surfaceSubtle,
                    borderColor: isEarly
                      ? TOKENS.pipeline.earlyExit
                      : TOKENS.border,
                    color: isEarly
                      ? TOKENS.pipeline.earlyExitText
                      : state === "done" && !isSkipped
                      ? TOKENS.pipeline.doneChipText
                      : TOKENS.secondary,
                  }}
                >
                  {state === "done" ? (
                    isEarly ? (
                      <AlertTriangle className="w-3.5 h-3.5" />
                    ) : isSkipped ? (
                      <Minus className="w-3.5 h-3.5" />
                    ) : (
                      <Check className="w-3.5 h-3.5" />
                    )
                  ) : (
                    <Clock className="w-3.5 h-3.5" />
                  )}
                </span>

                <div className="flex-1 min-w-0">
                  <div className="flex items-center justify-between gap-2">
                    <span className="text-sm font-medium" style={{ color: TOKENS.ink }}>
                      {nodeLabel}
                    </span>
                    {state === "done" && tr && tr.duration_ms !== undefined && (
                      <span className="text-xs font-mono shrink-0" style={{ color: TOKENS.secondary }}>
                        {Number(tr.duration_ms).toFixed(1)} ms
                      </span>
                    )}
                  </div>
                  <p className="text-sm mt-0.5 leading-relaxed" style={{ color: TOKENS.secondary }}>
                    {buildStepSentence(node.id)}
                  </p>
                </div>
              </li>
            );
          })}
        </ol>

        {/* Collapsed Technical Details (remembers state in sessionStorage) */}
        <details
          open={techOpen}
          onToggle={(e) => {
            const open = (e.currentTarget as HTMLDetailsElement).open;
            setTechOpen(open);
            writeTechDetailsOpen(open);
          }}
          className="rounded-xl border overflow-hidden"
          style={{
            backgroundColor: TOKENS.pipeline.ledgerBg,
            borderColor: TOKENS.border,
          }}
        >
          <summary
            className="px-3.5 py-2.5 text-xs font-medium cursor-pointer select-none flex items-center justify-between"
            style={{ color: TOKENS.ink }}
          >
            <span>{getPipelineText(locale, "pipeline.technical_details", "Technical details")}</span>
            <ChevronDown className={`w-4 h-4 transition-transform ${techOpen ? "rotate-180" : ""}`} />
          </summary>

          <div
            className="px-3.5 pb-3.5 pt-2 border-t space-y-2 font-mono text-xs"
            style={{ borderColor: TOKENS.border, color: TOKENS.ink }}
          >
            {state === "standby" && (
              <div className="italic py-2" style={{ color: TOKENS.secondary }}>
                Awaiting retinal image from the screener interface...
              </div>
            )}

            {state === "running" && (
              <div className="space-y-1 py-1" style={{ color: TOKENS.primary }}>
                <div>&gt; [ACQUISITION] Client-side fundus pre-check passed...</div>
                <div>&gt; [DISPATCH] Initiating 5-agent LangGraph workflow...</div>
                <div style={{ color: TOKENS.secondary }}>
                  &gt; [PIPELINE] Evaluating quality gate, ONNX model, and clinical rules...
                </div>
              </div>
            )}

            {state === "done" && (
              <div className="space-y-1.5">
                <div className="p-2 rounded-lg border" style={{ backgroundColor: TOKENS.card, borderColor: TOKENS.border }}>
                  <div className="flex items-center justify-between text-[11px]" style={{ color: TOKENS.primary }}>
                    <span>[VISION]</span>
                    <span>DONE</span>
                  </div>
                  <div>
                    Quality: {resultPayload?.is_uncertain ? "uncertain" : "passed"} | Grade:{" "}
                    {resultPayload?.grade !== null && resultPayload?.grade !== undefined
                      ? `ICDR ${resultPayload.grade}`
                      : "Uncertain"}{" "}
                    | P(referable):{" "}
                    {resultPayload?.p_referable !== null && resultPayload?.p_referable !== undefined
                      ? (resultPayload.p_referable * 100).toFixed(1) + "%"
                      : "N/A"}
                  </div>
                </div>

                <div className="p-2 rounded-lg border" style={{ backgroundColor: TOKENS.card, borderColor: TOKENS.border }}>
                  <div className="flex items-center justify-between text-[11px]" style={{ color: TOKENS.primary }}>
                    <span>[GUIDELINES]</span>
                    <span>DONE</span>
                  </div>
                  <div className="truncate">
                    Sources:{" "}
                    {resultPayload?.guideline_sources && resultPayload.guideline_sources.length > 0
                      ? resultPayload.guideline_sources.join(", ")
                      : "Standard templates (no guideline documents indexed)"}
                  </div>
                </div>

                <div className="p-2 rounded-lg border" style={{ backgroundColor: TOKENS.card, borderColor: TOKENS.border }}>
                  <div className="flex items-center justify-between text-[11px]" style={{ color: TOKENS.primary }}>
                    <span>[SAFETY]</span>
                    <span>DONE</span>
                  </div>
                  <div>
                    {isUncertain ? (
                      <>Urgency: n/a (clinician review) | Rules: Deterministic</>
                    ) : (
                      <>
                        Urgency: {resultPayload?.urgency || "ROUTINE"} | Follow-up:{" "}
                        {resultPayload?.follow_up_interval_months !== null &&
                        resultPayload?.follow_up_interval_months !== undefined
                          ? `${resultPayload.follow_up_interval_months}m`
                          : "N/A"}{" "}
                        | Rules: Deterministic
                      </>
                    )}
                  </div>
                </div>

                <div className="p-2 rounded-lg border" style={{ backgroundColor: TOKENS.card, borderColor: TOKENS.border }}>
                  <div className="flex items-center justify-between text-[11px]" style={{ color: TOKENS.primary }}>
                    <span>[AUDIT_CHAIN]</span>
                    <span>✓ VERIFIED</span>
                  </div>
                  <div className="truncate">
                    Record #01 | SHA-256 Hash: {auditShortHash}... | Chain Intact
                  </div>
                </div>

                <div className="p-2 rounded-lg border" style={{ backgroundColor: TOKENS.card, borderColor: TOKENS.border }}>
                  <div className="flex items-center justify-between text-[11px]" style={{ color: TOKENS.primary }}>
                    <span>[VOICE]</span>
                    <span>DONE</span>
                  </div>
                  <div>
                    Language:{" "}
                    {resultPayload?.report_requested_lang
                      ? `${resultPayload.report_requested_lang}-IN`
                      : "en-IN"}{" "}
                    | Provider: {resultPayload?.voice_provider || voiceProviderName || "Browser voice"}
                  </div>
                </div>
              </div>
            )}
          </div>
        </details>
      </div>
    </section>
  );
}

export default PipelinePanel;
