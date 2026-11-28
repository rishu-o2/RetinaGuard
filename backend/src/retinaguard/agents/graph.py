"""RetinaGuard 5-Agent Screening Graph (LangGraph implementation).

Orchestrates:
  1. vision_agent    (Quality gate -> OOD check -> ONNX model)
  2. safety_agent    (Deterministic ClinicalRulesEngine)
  3. guideline_agent (RAG retrieval with safety validator)
  4. audit_agent     (Hash-chained tamper-evident AuditLedger)
  5. voice_agent     (Multilingual speech narrative generator)

Conditional Routing:
  - Normal path: vision -> safety -> guideline -> audit -> voice -> finalize -> END
  - Early-exit path (quality fail / OOD / low confidence):
    vision -> safety -> audit -> voice -> finalize -> END (skips guideline agent)
"""

from __future__ import annotations

import time
from typing import Any, Callable, Optional
from uuid import uuid4

try:
    from langgraph.graph import END, StateGraph
    _HAVE_LANGGRAPH = True
except ImportError:
    _HAVE_LANGGRAPH = False
    END = "__END__"

    class StateGraph:
        """Lightweight pure-Python fallback for LangGraph on environments lacking wheels."""
        def __init__(self, state_schema: Any):
            self.nodes: dict[str, Callable] = {}
            self.edges: dict[str, str] = {}
            self.conditional_edges: dict[str, tuple[Callable, dict[str, str]]] = {}
            self.entry_point: str = "vision"

        def add_node(self, name: str, fn: Callable):
            self.nodes[name] = fn

        def set_entry_point(self, name: str):
            self.entry_point = name

        def add_edge(self, start: str, end: str):
            self.edges[start] = end

        def add_conditional_edges(self, source: str, path: Callable, path_map: dict[str, str]):
            self.conditional_edges[source] = (path, path_map)

        def compile(self):
            class CompiledWorkflow:
                def __init__(self, parent: StateGraph):
                    self.parent = parent

                def invoke(self, initial_state: dict[str, Any]) -> dict[str, Any]:
                    state = dict(initial_state)
                    current_node = self.parent.entry_point
                    while current_node and current_node != END:
                        fn = self.parent.nodes[current_node]
                        updates = fn(state)
                        if isinstance(updates, dict):
                            state.update(updates)

                        if current_node in self.parent.conditional_edges:
                            path_fn, path_map = self.parent.conditional_edges[current_node]
                            next_key = path_fn(state)
                            current_node = path_map.get(next_key, END)
                        elif current_node in self.parent.edges:
                            current_node = self.parent.edges[current_node]
                        else:
                            break
                    return state
            return CompiledWorkflow(self)

from retinaguard.agents.audit_agent import AuditAgent
from retinaguard.agents.guideline_agent import GuidelineAgent
from retinaguard.agents.safety_agent import SafetyAgent
from retinaguard.agents.state import ScreeningAgentState
from retinaguard.agents.vision_agent import VisionAgent
from retinaguard.agents.voice_agent import VoiceAgent
from retinaguard.core.logging import get_logger
from retinaguard.core.models import (
    EyeSide,
    ICDRGrade,
    ImageMetadata,
    PatientContext,
    ReferralDecision,
    ScreeningResult,
    Urgency,
)

logger = get_logger("retinaguard.agents.graph")


def finalize_node(state: ScreeningAgentState) -> dict:
    """Assembles the final backward-compatible ScreeningResult model."""
    metadata = state["image_metadata"]
    context = state["patient_context"]
    decision = state.get("referral_decision")
    inference_out = state.get("inference_output")
    is_uncertain = state.get("is_uncertain", False)
    uncertainty_reasons = state.get("uncertainty_reasons", [])

    grade = inference_out.predicted_grade if (inference_out and not is_uncertain) else None
    confidence = inference_out.confidence if (inference_out and not is_uncertain) else None

    # Fallback decision if safety agent somehow didn't populate
    if decision is None:
        referral_enum = ReferralDecision.UNCERTAIN
        urgency_enum = Urgency.ROUTINE
        interval = 0
    else:
        referral_enum = decision.referral
        urgency_enum = decision.urgency
        interval = decision.follow_up_interval_months

    # Ensure all 5 agents are represented in order: vision, safety, guideline, audit, voice
    raw_trace = list(state.get("trace") or [])
    agents_order = ["vision", "safety", "guideline", "audit", "voice"]
    trace_by_agent = {t["agent"]: t for t in raw_trace if isinstance(t, dict) and "agent" in t}

    _DEFAULT_NOTES = {
        "vision": "Quality gate, OOD check and ONNX inference",
        "safety": "Deterministic clinical rules engine",
        "guideline": "RAG clinical guideline retrieval",
        "audit": "Hash-chained tamper-evident audit ledger append",
        "voice": "Multilingual speech narrative generation",
    }
    final_trace = []
    for ag in agents_order:
        if ag in trace_by_agent:
            final_trace.append(trace_by_agent[ag])
        else:
            final_trace.append({
                "agent": ag,
                "status": "skipped",
                "duration_ms": 0.0,
                "note": f"Skipped: {_DEFAULT_NOTES.get(ag, 'Agent skipped')}",
            })

    p_referable = None
    if inference_out and inference_out.raw_probabilities:
        def _get_p(probs: dict, g: int) -> float:
            v = probs.get(g)
            if v is not None:
                return float(v)
            v = probs.get(str(g))
            if v is not None:
                return float(v)
            return 0.0

        p_referable = float(
            _get_p(inference_out.raw_probabilities, 2)
            + _get_p(inference_out.raw_probabilities, 3)
            + _get_p(inference_out.raw_probabilities, 4)
        )

    screening_res = ScreeningResult(
        screening_id=uuid4(),
        patient_pseudonym_id=context.patient_pseudonym_id,
        eye_side=metadata.eye_side,
        camera_type=metadata.camera_type,
        grade=grade,
        confidence=confidence,
        p_referable=p_referable,
        referral=referral_enum,
        urgency=urgency_enum,
        follow_up_interval_months=interval,
        is_uncertain=is_uncertain,
        uncertainty_reasons=uncertainty_reasons,
        clinician_review_mandatory=True,
        report_en=state.get("report_en", "Clinician review mandatory."),
        report_hi=state.get("report_hi", "डॉक्टर द्वारा समीक्षा अनिवार्य है।"),
        language_requested=state.get("language_requested", "en"),
        image_sha256=metadata.image_sha256,
        previous_audit_hash=state.get("previous_audit_hash"),
        audit_hash=state.get("audit_hash"),
        voice_text=state.get("voice_text"),
        guideline_explanation=state.get("guideline_explanation"),
        guideline_citations=state.get("guideline_citations", []),
        guideline_sources=state.get("guideline_sources") or ["Standard templates (no guideline documents indexed)"],
        guideline_source_note=state.get("guideline_source_note") or "Standard templates (no guideline documents indexed)",
        trace=final_trace,
    )

    return {"final_result": screening_res, "trace": final_trace}


def should_skip_guideline(state: ScreeningAgentState) -> str:
    """Determine whether to skip the guideline agent due to early-exit uncertainty."""
    if state.get("early_exit") or state.get("is_uncertain"):
        logger.info("Graph routing: Early exit active. Skipping guideline agent -> audit.")
        return "audit"
    return "guideline"


def _traced_node(agent_name: str, fn: Callable) -> Callable:
    """Wrap a LangGraph node callable with timing and trace recording.

    The trace entry contains NO patient data, NO image data, and NO pseudonym.
    It records only the agent name, outcome status, duration in ms, and a
    generic human-readable note safe for display to any user.
    """

    def _wrapper(state: ScreeningAgentState) -> dict:
        start = time.perf_counter()
        updates = fn(state)
        elapsed_ms = round((time.perf_counter() - start) * 1000, 1)

        # Determine status from the returned state updates
        if updates.get("early_exit"):
            status = "early_exit"
        elif updates.get("is_uncertain") and agent_name == "vision":
            status = "early_exit"
        else:
            status = "passed"

        # Generic notes — no patient data, no image data
        _NOTES: dict[str, str] = {
            "vision": "Quality gate, OOD check and ONNX inference",
            "safety": "Deterministic clinical rules engine",
            "guideline": "RAG guideline retrieval and safety validation",
            "audit": "Hash-chained audit ledger append",
            "voice": "Multilingual speech narrative generation",
            "finalize": "Result assembly",
        }
        note = _NOTES.get(agent_name, "Agent completed")

        trace_entry = {
            "agent": agent_name,
            "status": status,
            "duration_ms": elapsed_ms,
            "note": note,
        }

        # Merge trace into updates
        existing_trace = list(state.get("trace") or [])
        updates["trace"] = existing_trace + [trace_entry]
        return updates

    return _wrapper


def build_screening_graph(
    vision_agent: Optional[VisionAgent] = None,
    safety_agent: Optional[SafetyAgent] = None,
    guideline_agent: Optional[GuidelineAgent] = None,
    audit_agent: Optional[AuditAgent] = None,
    voice_agent: Optional[VoiceAgent] = None,
) -> Any:
    """Construct and compile the 5-agent LangGraph workflow."""
    v_agent = vision_agent or VisionAgent()
    s_agent = safety_agent or SafetyAgent()
    g_agent = guideline_agent or GuidelineAgent()
    a_agent = audit_agent or AuditAgent()
    vo_agent = voice_agent or VoiceAgent()

    workflow = StateGraph(ScreeningAgentState)

    # 1. Add agent nodes
    workflow.add_node("vision", _traced_node("vision", v_agent))
    workflow.add_node("safety", _traced_node("safety", s_agent))
    workflow.add_node("guideline", _traced_node("guideline", g_agent))
    workflow.add_node("audit", _traced_node("audit", a_agent))
    workflow.add_node("voice", _traced_node("voice", vo_agent))
    workflow.add_node("finalize", finalize_node)

    # 2. Add edges & conditional branching
    workflow.set_entry_point("vision")
    workflow.add_edge("vision", "safety")

    # From safety, check if early-exit is active
    workflow.add_conditional_edges(
        "safety",
        should_skip_guideline,
        {
            "audit": "audit",
            "guideline": "guideline",
        },
    )

    workflow.add_edge("guideline", "audit")
    workflow.add_edge("audit", "voice")
    workflow.add_edge("voice", "finalize")
    workflow.add_edge("finalize", END)

    return workflow.compile()


# Module-level compiled graph runner
_compiled_graph = None


def get_screening_graph():
    """Retrieve or build the singleton compiled screening graph."""
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_screening_graph()
    return _compiled_graph


def run_screening_pipeline(
    image_bytes: bytes,
    image_metadata: ImageMetadata,
    patient_context: PatientContext,
    language_requested: str = "en",
    image_rgb: Optional[Any] = None,
) -> ScreeningResult:
    """Execute the full 5-agent screening pipeline through LangGraph."""
    graph = get_screening_graph()

    initial_state: ScreeningAgentState = {
        "image_bytes": image_bytes,
        "image_rgb": image_rgb,
        "image_metadata": image_metadata,
        "patient_context": patient_context,
        "language_requested": language_requested,
        "is_uncertain": False,
        "uncertainty_reasons": [],
        "early_exit": False,
        "guideline_citations": [],
        "trace": [],
    }

    result_state = graph.invoke(initial_state)
    return result_state["final_result"]
