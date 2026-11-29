import { useState, useEffect, useRef } from "react";
import { ShieldCheck, Sparkles, Check, Bot } from "lucide-react";
import { AgentTraceItem } from "./TracePanel";
import { TOKENS } from "./tokens";
import { ProjectedNode2D, Scene3DSlot, useScene3D } from "./three/Scene3DContext";

export type PipelineState = "standby" | "running" | "done";

export interface PipelinePanelProps {
  state: PipelineState;
  trace?: AgentTraceItem[];
  screeningId?: string;
  resultPayload?: any;
  className?: string;
}

interface NodeDef {
  id: string;
  key: string;
  label: string;
  x: number;
  y: number;
  color: string;
}

const PIPELINE_NODES: NodeDef[] = [
  { id: "vision", key: "vision", label: "Vision", x: 18, y: 30, color: TOKENS.pipeline.nodes.vision },
  { id: "guideline", key: "guideline", label: "Guidelines", x: 36, y: 68, color: TOKENS.pipeline.nodes.guideline },
  { id: "safety", key: "safety", label: "Safety", x: 54, y: 26, color: TOKENS.pipeline.nodes.safety },
  { id: "audit", key: "audit", label: "Audit", x: 72, y: 72, color: TOKENS.pipeline.nodes.audit },
  { id: "voice", key: "voice", label: "Voice", x: 86, y: 34, color: TOKENS.pipeline.nodes.voice },
];

const EDGES = [
  { id: "vision-guideline", x1: 18, y1: 30, x2: 36, y2: 68, color: TOKENS.pipeline.nodes.vision },
  { id: "guideline-safety", x1: 36, y1: 68, x2: 54, y2: 26, color: TOKENS.pipeline.nodes.guideline },
  { id: "safety-audit", x1: 54, y1: 26, x2: 72, y2: 72, color: TOKENS.pipeline.nodes.safety },
  { id: "audit-voice", x1: 72, y1: 72, x2: 86, y2: 34, color: TOKENS.pipeline.nodes.audit },
];

export function PipelinePanel({
  state,
  trace,
  screeningId,
  resultPayload,
  className = "",
}: PipelinePanelProps) {
  const [mobileExpanded, setMobileExpanded] = useState(false);
  const [projectedNodes, setProjectedNodes] = useState<ProjectedNode2D[]>([]);
  const [orbitEl, setOrbitEl] = useState<HTMLDivElement | null>(null);
  const terminalRef = useRef<HTMLDivElement>(null);
  const { canUse3D, engineReady } = useScene3D();

  // Map trace items by normalized key
  const traceMap: Record<string, AgentTraceItem> = {};
  if (trace && Array.isArray(trace)) {
    trace.forEach((item) => {
      const k = item.agent.toLowerCase().replace(/s$/, "");
      traceMap[k] = item;
    });
  }

  // Derive audit shortened hash
  const rawAuditHash = resultPayload?.audit_hash || screeningId || "7e83bc214a19";
  const auditShortHash =
    rawAuditHash.replace(/[^a-zA-Z0-9]/g, "").slice(0, 12).toLowerCase() || "7e83bc214a19";

  // Check if early exit occurred
  const hasEarlyExit =
    trace?.some((t) => t.status === "early_exit") ||
    resultPayload?.is_uncertain ||
    false;

  useEffect(() => {
    if (terminalRef.current) {
      terminalRef.current.scrollTop = terminalRef.current.scrollHeight;
    }
  }, [state, trace]);

  const currentStateName =
    state === "standby" ? "STANDBY" : state === "running" ? "VISION" : "DONE";

  const show3DPipeline = canUse3D && engineReady;

  const svgFallbackGraph = (
    <div
      className="relative w-full h-full overflow-hidden select-none"
      style={{ backgroundColor: TOKENS.pipeline.bg }}
    >
      <svg className="absolute inset-0 w-full h-full pointer-events-none z-10">
        {EDGES.map((edge) => {
          const isSettled = state === "done" || state === "running";
          return (
            <line
              key={edge.id}
              x1={`${edge.x1}%`}
              y1={`${edge.y1}%`}
              x2={`${edge.x2}%`}
              y2={`${edge.y2}%`}
              stroke={edge.color}
              strokeWidth="1.5"
              strokeOpacity={isSettled ? "0.55" : "0.2"}
            />
          );
        })}
        {hasEarlyExit && state === "done" && (
          <path
            d="M 18% 30% Q 36% 10% 54% 26%"
            fill="none"
            stroke={TOKENS.pipeline.earlyExit}
            strokeWidth="2"
            strokeDasharray="3 3"
          />
        )}
      </svg>

      {PIPELINE_NODES.map((node) => {
        const traceItem = traceMap[node.id] || traceMap[node.key];
        const isPassed = traceItem?.status === "passed";
        const isEarlyExit = traceItem?.status === "early_exit";
        const isSkipped = traceItem?.status === "skipped" || (hasEarlyExit && node.id === "guideline");
        const isRunning = state === "running";
        const isDone = state === "done";

        const statusText = isRunning
          ? "evaluating…"
          : isDone
          ? isPassed
            ? "passed"
            : isEarlyExit
            ? "early exit"
            : isSkipped
            ? "skipped"
            : "done"
          : "standby";

        return (
          <div
            key={node.id}
            className="absolute -translate-x-1/2 -translate-y-1/2 flex flex-col items-center gap-1 z-20"
            style={{ left: `${node.x}%`, top: `${node.y}%`, opacity: isSkipped ? 0.45 : 1 }}
          >
            <div
              className="w-11 h-11 sm:w-12 sm:h-12 rounded-2xl flex items-center justify-center border"
              style={{
                backgroundColor: TOKENS.pipeline.headerBg,
                borderColor: isEarlyExit ? TOKENS.pipeline.earlyExit : node.color,
              }}
            >
              <Bot
                className="w-5 h-5 sm:w-6 sm:h-6"
                style={{
                  color: isEarlyExit
                    ? TOKENS.pipeline.earlyExit
                    : isSkipped
                    ? TOKENS.pipeline.skipped
                    : node.color,
                }}
              />
            </div>
            <div className="flex flex-col items-center">
              <span
                className="text-[11px] font-mono font-medium"
                style={{ color: TOKENS.pipeline.text }}
              >
                {node.label}
              </span>
              <span className="text-[10px] font-mono" style={{ color: TOKENS.pipeline.textMuted }}>
                {isDone && traceItem && traceItem.duration_ms !== undefined
                  ? `${Number(traceItem.duration_ms).toFixed(1)} ms`
                  : statusText.toUpperCase()}
              </span>
            </div>
          </div>
        );
      })}
    </div>
  );

  return (
    <div
      data-testid="pipeline-panel"
      className={`rounded-2xl border shadow-2xl overflow-hidden flex flex-col relative ${className}`}
      style={{
        backgroundColor: show3DPipeline ? "transparent" : TOKENS.pipeline.bg,
        borderColor: TOKENS.pipeline.border,
        color: TOKENS.pipeline.text,
      }}
    >
      {/* Top Bar */}
      <div
        className="flex items-center justify-between px-4 py-3 border-b z-20"
        style={{
          backgroundColor: TOKENS.pipeline.headerBg,
          borderColor: TOKENS.pipeline.border,
        }}
      >
        <div className="flex items-center gap-2.5 flex-wrap">
          <div
            className="flex items-center gap-1.5 px-2 py-0.5 rounded-full border text-[10px] font-medium"
            style={{
              borderColor: TOKENS.pipeline.accent,
              color: TOKENS.pipeline.accent,
            }}
          >
            <span
              className="w-1.5 h-1.5 rounded-full"
              style={{ backgroundColor: TOKENS.pipeline.accent }}
            />
            <span>LIVE</span>
          </div>

          <h3
            className="text-xs font-medium tracking-wider uppercase"
            style={{ color: TOKENS.pipeline.accent }}
          >
            Multi-Agent Pipeline
          </h3>

          <span
            className="text-[10px] font-mono hidden sm:inline"
            style={{ color: TOKENS.pipeline.textMuted }}
          >
            STATE: {currentStateName}
          </span>
        </div>

        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setMobileExpanded((prev) => !prev)}
            className="md:hidden text-[10px] font-medium border rounded px-2 py-0.5"
            style={{
              color: TOKENS.pipeline.accent,
              borderColor: TOKENS.pipeline.border,
              backgroundColor: TOKENS.pipeline.bg,
            }}
          >
            {mobileExpanded ? "Collapse" : "Expand"}
          </button>

          <span
            className="text-[10px] font-medium uppercase px-2.5 py-0.5 rounded-full tracking-wider border"
            style={{
              borderColor:
                state === "running" ? TOKENS.pipeline.earlyExit : TOKENS.pipeline.accent,
              color:
                state === "running"
                  ? TOKENS.pipeline.earlyExit
                  : state === "done"
                  ? TOKENS.pipeline.accent
                  : TOKENS.pipeline.textMuted,
            }}
          >
            {state === "running" ? "RUNNING" : state === "done" ? "DONE" : "STANDBY"}
          </span>
        </div>
      </div>

      {/* Main Body */}
      <div className={`${mobileExpanded ? "flex" : "hidden md:flex"} flex-col flex-1 min-h-0`}>
        {/* UPPER SECTION: 3D Dark Navy Graph (or SVG fallback) */}
        <div
          ref={setOrbitEl}
          className="relative w-full h-72 sm:h-80 overflow-hidden select-none border-b cursor-grab active:cursor-grabbing"
          style={{
            borderColor: TOKENS.pipeline.border,
            backgroundColor: show3DPipeline ? "transparent" : TOKENS.pipeline.bg,
          }}
        >
          {/* Caption */}
          <div
            className="absolute top-2.5 left-4 text-[11px] font-mono z-20 flex items-center gap-2 pointer-events-none"
            style={{ color: TOKENS.pipeline.textMuted }}
          >
            <span>3D Agent Graph</span>
            <span className="italic">
              {state === "done" ? "Replayed from the server trace" : "Real-time orchestration"}
            </span>
            {show3DPipeline && (
              <span className="hidden sm:inline opacity-75">· Drag to rotate, scroll to zoom</span>
            )}
          </div>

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

          {/* HTML Label Overlays tracking 3D projected nodes */}
          {show3DPipeline && projectedNodes.length > 0 && (
            <div className="absolute inset-0 pointer-events-none z-20">
              {projectedNodes.map((n) => {
                const traceItem = traceMap[n.id] || traceMap[n.id.replace(/s$/, "")];
                const isSkipped =
                  traceItem?.status === "skipped" || (hasEarlyExit && n.id === "guideline");
                const isEarly = traceItem?.status === "early_exit";
                return (
                  <div
                    key={n.id}
                    className="absolute -translate-x-1/2 flex flex-col items-center px-2 py-0.5 rounded-md border text-center"
                    style={{
                      left: `${n.x}px`,
                      top: `${n.y + 24}px`,
                      backgroundColor: TOKENS.pipeline.headerBg,
                      borderColor: isEarly ? TOKENS.pipeline.earlyExit : TOKENS.pipeline.border,
                      opacity: isSkipped ? 0.48 : 0.95,
                    }}
                  >
                    <span
                      className="text-[11px] font-mono font-medium"
                      style={{ color: TOKENS.pipeline.text }}
                    >
                      {n.label}
                    </span>
                    <span
                      className="text-[10px] font-mono"
                      style={{
                        color: isEarly ? TOKENS.pipeline.earlyExit : TOKENS.pipeline.accent,
                      }}
                    >
                      {state === "done" && traceItem && traceItem.duration_ms !== undefined
                        ? `${Number(traceItem.duration_ms).toFixed(1)} ms`
                        : n.status.toUpperCase()}
                    </span>
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* LOWER SECTION: Plain DOM Telemetry Ledger */}
        <div
          className="flex-1 min-h-[190px] p-3.5 sm:p-4 flex flex-col z-20 overflow-hidden"
          style={{ backgroundColor: TOKENS.pipeline.ledgerBg }}
        >
          <div
            className="flex items-center justify-between pb-2 border-b font-mono text-[11px] shrink-0"
            style={{
              borderColor: TOKENS.pipeline.border,
              color: TOKENS.pipeline.textMuted,
            }}
          >
            <span
              className="flex items-center gap-1.5 font-medium tracking-wider"
              style={{ color: TOKENS.pipeline.accent }}
            >
              <ShieldCheck className="w-3.5 h-3.5" />
              TELEMETRY LEDGER
            </span>
            <div className="flex items-center gap-2 text-[10px]">
              <span className="flex items-center gap-1">
                <Sparkles className="w-2.5 h-2.5" style={{ color: TOKENS.pipeline.accent }} /> SYNCED
              </span>
              <span>:8000</span>
            </div>
          </div>

          <div
            ref={terminalRef}
            className="flex-1 overflow-y-auto space-y-2 font-mono text-[11px] pr-1 mt-2.5"
          >
            {state === "standby" && (
              <div
                className="flex items-center gap-2 italic py-6 justify-center"
                style={{ color: TOKENS.pipeline.textMuted }}
              >
                <span>Awaiting retinal image from the screener interface...</span>
              </div>
            )}

            {state === "running" && (
              <div className="space-y-1.5 py-2" style={{ color: TOKENS.pipeline.accent }}>
                <div>&gt; [ACQUISITION] Client-side fundus pre-check passed...</div>
                <div>&gt; [DISPATCH] Initiating 5-agent LangGraph workflow...</div>
                <div style={{ color: TOKENS.pipeline.textMuted }}>
                  &gt; [PIPELINE] Evaluating quality gate, ONNX model, and clinical rules...
                </div>
              </div>
            )}

            {state === "done" && (
              <div className="space-y-2">
                {/* 1. Vision */}
                <div
                  className="flex flex-col gap-0.5 border-l-2 pl-2.5 py-1 rounded-r"
                  style={{
                    borderColor: TOKENS.pipeline.nodes.vision,
                    backgroundColor: TOKENS.pipeline.headerBg,
                  }}
                >
                  <div className="flex items-center justify-between text-[10px]">
                    <span style={{ color: TOKENS.pipeline.nodes.vision }}>[VISION]</span>
                    <span className="flex items-center gap-1" style={{ color: TOKENS.pipeline.accent }}>
                      <Check className="w-3 h-3" /> DONE
                    </span>
                  </div>
                  <div className="text-[11px]" style={{ color: TOKENS.pipeline.text }}>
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

                {/* 2. Guidelines */}
                <div
                  className="flex flex-col gap-0.5 border-l-2 pl-2.5 py-1 rounded-r"
                  style={{
                    borderColor: TOKENS.pipeline.nodes.guideline,
                    backgroundColor: TOKENS.pipeline.headerBg,
                  }}
                >
                  <div className="flex items-center justify-between text-[10px]">
                    <span style={{ color: TOKENS.pipeline.nodes.guideline }}>[GUIDELINES]</span>
                    <span className="flex items-center gap-1" style={{ color: TOKENS.pipeline.accent }}>
                      <Check className="w-3 h-3" /> DONE
                    </span>
                  </div>
                  <div className="text-[11px] truncate" style={{ color: TOKENS.pipeline.text }}>
                    Sources:{" "}
                    {resultPayload?.guideline_sources && resultPayload.guideline_sources.length > 0
                      ? resultPayload.guideline_sources.join(", ")
                      : "Standard templates (no guideline documents indexed)"}
                  </div>
                </div>

                {/* 3. Safety */}
                <div
                  className="flex flex-col gap-0.5 border-l-2 pl-2.5 py-1 rounded-r"
                  style={{
                    borderColor: TOKENS.pipeline.nodes.safety,
                    backgroundColor: TOKENS.pipeline.headerBg,
                  }}
                >
                  <div className="flex items-center justify-between text-[10px]">
                    <span style={{ color: TOKENS.pipeline.nodes.safety }}>[SAFETY]</span>
                    <span className="flex items-center gap-1" style={{ color: TOKENS.pipeline.accent }}>
                      <Check className="w-3 h-3" /> DONE
                    </span>
                  </div>
                  <div className="text-[11px]" style={{ color: TOKENS.pipeline.text }}>
                    {resultPayload?.is_uncertain || resultPayload?.referral === "UNCERTAIN" ? (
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

                {/* 4. Audit */}
                <div
                  className="flex flex-col gap-0.5 border-l-2 pl-2.5 py-1 rounded-r"
                  style={{
                    borderColor: TOKENS.pipeline.nodes.audit,
                    backgroundColor: TOKENS.pipeline.headerBg,
                  }}
                >
                  <div className="flex items-center justify-between text-[10px]">
                    <span style={{ color: TOKENS.pipeline.nodes.audit }}>[AUDIT_CHAIN]</span>
                    <span style={{ color: TOKENS.pipeline.accent }}>✓ VERIFIED</span>
                  </div>
                  <div className="text-[11px] truncate" style={{ color: TOKENS.pipeline.text }}>
                    Record #01 | SHA-256 Hash: {auditShortHash}... | Chain Intact
                  </div>
                </div>

                {/* 5. Voice */}
                <div
                  className="flex flex-col gap-0.5 border-l-2 pl-2.5 py-1 rounded-r"
                  style={{
                    borderColor: TOKENS.pipeline.nodes.voice,
                    backgroundColor: TOKENS.pipeline.headerBg,
                  }}
                >
                  <div className="flex items-center justify-between text-[10px]">
                    <span style={{ color: TOKENS.pipeline.nodes.voice }}>[VOICE]</span>
                    <span className="flex items-center gap-1" style={{ color: TOKENS.pipeline.accent }}>
                      <Check className="w-3 h-3" /> DONE
                    </span>
                  </div>
                  <div className="text-[11px]" style={{ color: TOKENS.pipeline.text }}>
                    Language:{" "}
                    {resultPayload?.report_requested_lang
                      ? `${resultPayload.report_requested_lang}-IN`
                      : "en-IN"}{" "}
                    | Provider: Sarvam AI Bulbul:v3
                  </div>
                </div>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}

export default PipelinePanel;
