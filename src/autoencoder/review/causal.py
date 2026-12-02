"""Second-stage judge: plausible causal analysis for events the first reviewer
classified as possible_equipment_issue.

Input per event: the same compact evidence pack and plot the first reviewer saw,
plus the first reviewer's judgement (review.json). Output: a ranked set of
fault hypotheses with mechanism, supporting and contradicting evidence, and the
checks that would confirm or rule each one out. The analysis is a hypothesis
built from the evidence pack only, not a diagnosis.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from autoencoder.review.prompt import DIRECTIONS, compact_evidence, gemini_client

CAUSAL_PROMPT_VERSION = "causal-analysis-v1"

FAULT_TYPES = [
    "bearing_mechanical",      # wear, damage, clearance, rub
    "lubrication",             # oil supply, oil condition, oil temperature control
    "misalignment",
    "unbalance",
    "looseness_or_structural",
    "seal_or_internal_leakage",
    "hydraulic_or_flow",       # cavitation, recirculation, wear rings, fouling, valve behaviour
    "thermal",                 # thermal growth, cooling loss, heat exchanger performance
    "electrical",              # motor/generator electrical faults
    "control_or_actuation",    # governor, valve positioner, control loop
    "instrumentation",         # the first review may still be wrong
    "other",
]

CAUSAL_SYSTEM_PROMPT = """\
You are a senior rotating-equipment diagnostics engineer at a power plant (steam turbine generator and
boiler feed water pump trains). A first reviewer has already looked at an anomaly event raised by an
autoencoder-based health monitor and judged it a possible_equipment_issue: a coherent deviation that
operating context does not explain. Your job is the next step: a plausible causal analysis of what is
going wrong in the equipment.

You have only the evidence pack, the plot, and the first reviewer's judgement. There is no vibration
spectrum, oil analysis, maintenance history or inspection data. So:
- Every cause you give is a hypothesis. Reason from physics and from the specific numbers in the
  evidence (which sensors moved, in what order, by how much, in which direction, whether they
  recovered, what load/flow/speed did, what happened on other components at the same time).
- Cite the evidence for each hypothesis by sensor name and value. Do not invent measurements, alarms
  or history that are not in the evidence.
- Give competing hypotheses honestly, with what supports and what contradicts each, and rank them.
- Separate what the evidence shows from what you infer. Say what the evidence cannot tell apart.
- The first reviewer can be wrong. If the evidence points to an instrument problem or an operating
  cause after all, say so in first_review_agreement and include it as a hypothesis.
- Onset order matters but is not proof of causation: the first sensor to move may simply be the most
  sensitive one.

How to read the evidence pack:
- movement[] has per-sensor robust z-scores against the 6 h of running data before the event, onset
  times, direction, peak and delta in stored units, and recovery within 2 h after the event.
- Values are in each sensor's stored_unit (SI). platform_display_unit is what operators see.
- operating_context gives load/flow/speed trends, hours since the last stop, and concurrent events on
  other components of the same equipment.
- model gives the per-window anomaly scores and which sensors the model blamed most often (a hint).
- The plot shows the score, the operating context and z-traces of the moved sensors, with the event
  shaded, from 2 h before the event to 2 h after it.

Return your analysis as a single JSON object matching the response schema."""

CAUSAL_SCHEMA = {
    "type": "object",
    "properties": {
        "affected_subsystem": {"type": "string",
                               "description": "Where the problem most plausibly sits, e.g. 'motor drive-end journal bearing'."},
        "most_likely_cause": {"type": "string", "description": "One or two sentences."},
        "fault_type": {"type": "string", "enum": FAULT_TYPES, "description": "Fault type of the most likely cause."},
        "causal_chain": {"type": "array", "items": {"type": "string"},
                         "description": "The physical sequence from root cause to the observed sensor changes, 2-5 steps."},
        "hypotheses": {
            "type": "array",
            "description": "2-4 competing hypotheses, most plausible first.",
            "items": {
                "type": "object",
                "properties": {
                    "rank": {"type": "integer"},
                    "cause": {"type": "string"},
                    "fault_type": {"type": "string", "enum": FAULT_TYPES},
                    "mechanism": {"type": "string", "description": "How this cause would produce the observed pattern."},
                    "supporting_evidence": {"type": "array", "items": {"type": "string"}},
                    "contradicting_evidence": {"type": "array", "items": {"type": "string"}},
                    "plausibility": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["rank", "cause", "fault_type", "mechanism", "supporting_evidence",
                             "contradicting_evidence", "plausibility"],
            },
        },
        "reasoning": {"type": "string", "description": "Your full reasoning, at most ~250 words."},
        "cannot_be_determined": {"type": "string",
                                 "description": "What the evidence cannot distinguish, and which missing data would."},
        "confirmatory_checks": {"type": "array", "items": {"type": "string"},
                                "description": "2-5 concrete checks, each naming the hypothesis it confirms or rules out."},
        "urgency": {"type": "string", "enum": ["monitor", "investigate_soon", "act_now"],
                    "description": "From the evidence: rate of change, recovery, magnitude relative to baseline."},
        "first_review_agreement": {"type": "string", "enum": ["agree", "partly_agree", "disagree"]},
        "first_review_note": {"type": "string", "description": "One sentence on where you agree or differ with the first reviewer."},
    },
    "required": ["affected_subsystem", "most_likely_cause", "fault_type", "causal_chain", "hypotheses", "reasoning",
                 "cannot_be_determined", "confirmatory_checks", "urgency", "first_review_agreement"],
}


# ── Blind variant: no first-review verdict, neutral framing, no-fault options ──
# Used to test whether the judge's output differs between events the first
# reviewer called possible_equipment_issue and benign ones. It must not be told
# which kind an event is, and it must be able to say "no equipment fault".

CAUSAL_BLIND_VERSION = "causal-analysis-blind-v1"
NO_FAULT_TYPES = ["operating_response", "no_fault_noise", "undetermined"]
URGENCY = ["none", "monitor", "investigate_soon", "act_now"]

CAUSAL_BLIND_SYSTEM_PROMPT = """\
You are a senior rotating-equipment diagnostics engineer at a power plant (steam turbine generator and
boiler feed water pump trains). An autoencoder-based health monitor flagged the event below: a period
where its reconstruction error stayed elevated. Flagged events can come from equipment faults, from
changes in how the equipment was operated, from instrument problems, or from noise. Your job is a
plausible causal analysis of what produced this event.

You have only the evidence pack, the timing check and the plot. There is no vibration spectrum, oil
analysis, maintenance history or inspection data. So:
- Every cause you give is a hypothesis. Reason from physics and from the specific numbers in the
  evidence (which sensors moved, in what order, by how much, in which direction, whether they
  recovered, what load/flow/speed did, what happened on other components at the same time).
- Cite the evidence for each hypothesis by sensor name and value. Do not invent measurements, alarms
  or history that are not in the evidence.
- Give competing hypotheses honestly, with what supports and what contradicts each, and rank them.
- If the event is best explained without an equipment fault, say so: use fault_type
  operating_response, instrumentation, no_fault_noise or undetermined, and urgency none if nothing
  needs doing.
- State which way you believe the influence runs (causal_direction) and the single measurable
  observation that would overturn that. Onset order alone is not proof of causation.

How to read the inputs:
- timing_check compares when the operating signals (load, flow, speed) and the equipment's own sensors
  first moved, using the same onset rule as movement[]. Use it as given.
- movement[] has per-sensor robust z-scores against the 6 h of running data before the event, onset
  times, direction, peak and delta in stored units, and recovery within 2 h after the event.
- Values are in each sensor's stored_unit (SI). platform_display_unit is what operators see.
- operating_context gives load/flow/speed trends, hours since the last stop, and concurrent events on
  other components of the same equipment.
- model gives the per-window anomaly scores and which sensors the model blamed most often (a hint).
- The plot shows the score, the operating context and z-traces of the moved sensors, with the event
  shaded, from 2 h before the event to 2 h after it.

Return your analysis as a single JSON object matching the response schema."""

_ALL_TYPES = FAULT_TYPES + NO_FAULT_TYPES
CAUSAL_BLIND_SCHEMA = {
    "type": "object",
    "properties": {
        "affected_subsystem": {"type": "string", "description": "Where the cause most plausibly sits, or 'none'."},
        "leading_hypothesis": {"type": "string", "description": "One or two sentences. A hypothesis, not an established cause."},
        "fault_type": {"type": "string", "enum": _ALL_TYPES, "description": "Type of the leading hypothesis."},
        "causal_direction": {"type": "string", "enum": DIRECTIONS},
        "overturning_evidence": {"type": "string", "description": "One sentence: the measurable observation that would overturn the direction."},
        "causal_chain": {"type": "array", "items": {"type": "string"},
                         "description": "The physical sequence from cause to the observed sensor changes, 1-5 steps."},
        "hypotheses": {
            "type": "array",
            "description": "2-4 competing hypotheses, most plausible first.",
            "items": {
                "type": "object",
                "properties": {
                    "rank": {"type": "integer"},
                    "cause": {"type": "string"},
                    "fault_type": {"type": "string", "enum": _ALL_TYPES},
                    "mechanism": {"type": "string"},
                    "supporting_evidence": {"type": "array", "items": {"type": "string"}},
                    "contradicting_evidence": {"type": "array", "items": {"type": "string"}},
                    "plausibility": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": ["rank", "cause", "fault_type", "mechanism", "supporting_evidence",
                             "contradicting_evidence", "plausibility"],
            },
        },
        "reasoning": {"type": "string", "description": "Your full reasoning, at most ~250 words."},
        "cannot_be_determined": {"type": "string"},
        "confirmatory_checks": {"type": "array", "items": {"type": "string"}},
        "urgency": {"type": "string", "enum": URGENCY},
    },
    "required": ["affected_subsystem", "leading_hypothesis", "fault_type", "causal_direction", "overturning_evidence",
                 "causal_chain", "hypotheses", "reasoning", "cannot_be_determined", "confirmatory_checks", "urgency"],
}


def causal_user_text(evidence: dict, review: dict | None, timing: dict | None = None) -> str:
    parts = []
    if review is not None:
        parts.append("First reviewer's judgement (JSON):\n" + json.dumps(review, separators=(",", ":")))
    if timing is not None:
        parts.append("timing_check (JSON):\n" + json.dumps(timing, separators=(",", ":"), default=str))
    parts.append("Evidence pack (JSON):\n" + json.dumps(compact_evidence(evidence), separators=(",", ":"), default=str))
    return "\n\n".join(parts)


def causal_cache_key(evidence: dict, review: dict | None, plot_path: Path, model: str, blind: bool = False,
                     timing: dict | None = None) -> str:
    h = hashlib.sha256()
    if blind:
        parts = (CAUSAL_BLIND_VERSION, model, CAUSAL_BLIND_SYSTEM_PROMPT, json.dumps(CAUSAL_BLIND_SCHEMA, sort_keys=True),
                 json.dumps(evidence, sort_keys=True, default=str), json.dumps(timing, sort_keys=True, default=str))
    else:
        parts = (CAUSAL_PROMPT_VERSION, model, CAUSAL_SYSTEM_PROMPT, json.dumps(CAUSAL_SCHEMA, sort_keys=True),
                 json.dumps(evidence, sort_keys=True, default=str), json.dumps(review, sort_keys=True))
    for part in parts:
        h.update(part.encode())
    h.update(Path(plot_path).read_bytes())
    return h.hexdigest()[:16]


def call_gemini_causal(evidence: dict, review: dict | None, plot_path: Path, model: str, thinking_budget: int | None = 2048,
                       client=None, attempts: int = 3, blind: bool = False, timing: dict | None = None,
                       seed: int | None = None) -> dict:
    """One causal analysis via the Gemini API, JSON out, temperature 0,
    optional fixed seed. Default: plot + first review + compact evidence.
    blind=True: plot + timing check + compact evidence, no first review.
    Retries transient errors."""
    import time

    from google.genai import types

    client = client or gemini_client()
    system, schema = (CAUSAL_BLIND_SYSTEM_PROMPT, CAUSAL_BLIND_SCHEMA) if blind else (CAUSAL_SYSTEM_PROMPT, CAUSAL_SCHEMA)
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0,
        seed=seed,
        response_mime_type="application/json",
        response_json_schema=schema,
        thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget) if thinking_budget is not None else None,
        max_output_tokens=8192,
    )
    contents = [types.Part.from_bytes(data=Path(plot_path).read_bytes(), mime_type="image/png"),
                causal_user_text(evidence, None if blind else review, timing if blind else None)]
    last = None
    for attempt in range(attempts):
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
            analysis = json.loads(response.text)
            missing = [k for k in schema["required"] if k not in analysis]
            if missing:
                raise RuntimeError(f"response missing {missing}")
            u = response.usage_metadata
            return {"analysis": analysis, "usage": {
                "input_tokens": u.prompt_token_count or 0,
                "cached_input_tokens": u.cached_content_token_count or 0,
                "output_tokens": u.candidates_token_count or 0,
                "thinking_tokens": u.thoughts_token_count or 0,
            }}
        except Exception as e:  # transient API errors, malformed JSON
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Gemini causal analysis failed after {attempts} attempts: {last}")
