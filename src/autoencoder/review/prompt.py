"""Prompt, output schema and Claude call for event review."""

from __future__ import annotations

import base64
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

PROMPT_VERSION = "event-review-v5"
DEFAULT_MODEL = "claude-sonnet-5-5"

CLASSES = ["operational_transient", "sensor_fault", "possible_equipment_issue", "nothing_coherent"]

SYSTEM_PROMPT = """\
You are a rotating-equipment condition-monitoring engineer reviewing an anomaly event raised by an
autoencoder-based health monitor at a power plant (steam turbine generator and boiler feed water pump
trains). An event is a period where the model's reconstruction error stayed elevated. Your job is to
judge what the event most plausibly is, from the evidence pack provided and nothing else.

Classify the event as exactly one of:

- operational_transient: explained by how the equipment was being operated -- a load, flow or speed
  change, start-up/shutdown proximity, a mode or test-flag change, cooling (condenser fan) changes.
  Typically several physically related sensors move together, consistent in direction with the
  operating change, and settle when operation settles.
- sensor_fault: an instrument problem rather than a process change -- one sensor (or one sensor of a
  redundant pair) misbehaving: flatline/stuck value, isolated spikes, single-sample steps, values
  outside physical/historical range, missing data, or a sensor decorrelating from a sister sensor it
  normally tracks -- with no corroboration from related sensors.
- possible_equipment_issue: a coherent, physically meaningful deviation in the monitored equipment that
  operating context does NOT explain -- e.g. bearing temperature and vibration rising together at
  steady load, a lube-oil temperature trend, a progressive shift in a vibration probe pair. Several
  related sensors corroborate it, or one key sensor drifts progressively at steady conditions.
- nothing_coherent: marginal or noisy -- small deviations, no consistent multi-sensor pattern, no
  clear instrument failure signature, nothing worth an engineer's attention.

How to read the evidence pack:
- movement[] has per-sensor robust z-scores against a pre-event baseline, onset times, direction,
  peak and delta in stored units. moved_in_order[] is the sensors that moved, ordered by onset --
  computed deterministically; use it, do not re-derive order from raw numbers.
- Values are in each sensor's stored_unit (the historian export is SI: K, Pa, m^3/s, ...), inferred from
  the tag type and the data. platform_display_unit is the unit the plant's monitoring platform shows
  (often imperial: F, psig, mil) -- use it to relate magnitudes to how operators see the sensor, but do
  arithmetic on values in stored_unit.
- operating_context gives load/flow/speed trends, hours since the last stop, plant flags, and
  concurrent events on other components of the same equipment (shared causes often show up there).
- model gives the per-window anomaly scores (as a multiple of the yellow threshold) and which sensors
  the model blamed most often. The model's blame is a hint, not ground truth.
- The attached plot shows the score, the operating context, and z-traces of the moved sensors, with
  the event shaded.

Be calibrated: confidence is your probability that the classification is right. Prefer
operational_transient when an operating change plausibly explains the pattern; reserve
possible_equipment_issue for deviations that persist at steady conditions or are physically
coherent in a way operation does not explain. Say what evidence would change your mind.

Record your review with the record_review tool."""

REVIEW_TOOL = {
    "name": "record_review",
    "description": "Record the classification and reasoning for one anomaly event.",
    "input_schema": {
        "type": "object",
        "properties": {
            "classification": {"type": "string", "enum": CLASSES},
            "confidence": {"type": "number", "minimum": 0, "maximum": 1,
                           "description": "Probability that the classification is correct."},
            "sensors_moved": {
                "type": "array",
                "description": "Sensors that meaningfully moved, in onset order (earliest first).",
                "items": {
                    "type": "object",
                    "properties": {
                        "order": {"type": "integer"},
                        "tag": {"type": "string"},
                        "direction": {"type": "string", "enum": ["up", "down", "erratic", "flat"]},
                        "onset": {"type": "string"},
                        "role_in_event": {"type": "string", "description": "A few words, e.g. driver/cause, response, instrument artefact"},
                    },
                    "required": ["order", "tag", "direction", "role_in_event"],
                },
            },
            "reasoning": {"type": "string", "description": "Written reasoning, at most ~120 words: what happened, in physical terms, and why this class."},
            "key_evidence": {"type": "array", "items": {"type": "string"},
                             "description": "Required. 2-4 short bullet points."},
            "alternative_explanation": {"type": "string", "description": "One sentence: most plausible alternative class and what evidence would support it."},
            "recommended_check": {"type": "string", "description": "One sentence: what an engineer should check next, if anything."},
        },
        "required": ["classification", "confidence", "sensors_moved", "reasoning", "key_evidence"],
    },
}


# ── Variants: the v5 prompt above, plus a causal-direction question ─────────

DIRECTIONS = ["operation_to_equipment", "equipment_internal", "external_unmeasured", "instrument", "undetermined"]

DIRECTION_TEXT = """\
Causal direction. Using everything in the pack, also state which way you believe the influence runs:
- operation_to_equipment: an operating change (load, flow, speed, start/stop, mode, test flag) came
  first and the equipment's sensors responded to it.
- equipment_internal: a change inside the monitored equipment drove its sensors; operating conditions
  were steady, or changed only afterwards.
- external_unmeasured: a cause outside what is measured here (e.g. cooling water or ambient temperature,
  an upstream or shared system) drove the sensors.
- instrument: the sensor itself changed, not the process.
- undetermined: the evidence cannot separate these.
Base it on timing (what moved first and by how long), physics (whether the direction and size of the
response fit the operating change) and corroboration. Onset order alone is not proof of causation.
Choose undetermined rather than guess. Then name the single most decisive observation that would
overturn your direction: something measurable, with the value or timing that would overturn it."""

TIMING_TEXT = """\
timing_check gives a deterministic comparison of when the operating signals (load, flow, speed) and the
equipment's own sensors first moved, using the same onset rule as movement[]. Use it as given; do not
re-derive it from the plot."""

REVIEW_TOOL_DIRECTION = json.loads(json.dumps(REVIEW_TOOL))
REVIEW_TOOL_DIRECTION["input_schema"]["properties"].update({
    "causal_direction": {"type": "string", "enum": DIRECTIONS},
    "direction_evidence": {"type": "string", "description": "At most ~60 words: the timing, physics and corroboration behind the direction."},
    "overturning_evidence": {"type": "string", "description": "One sentence: the measurable observation that would overturn the direction."},
})
REVIEW_TOOL_DIRECTION["input_schema"]["required"] += ["causal_direction", "direction_evidence", "overturning_evidence"]

_RECORD = "Record your review with the record_review tool."


@dataclass(frozen=True)
class Variant:
    name: str
    version: str
    system: str
    tool: dict = field(hash=False, compare=False)
    timing: bool = False  # include the deterministic timing_check in the user message


V5 = Variant("v5", PROMPT_VERSION, SYSTEM_PROMPT, REVIEW_TOOL)
VARIANTS = {v.name: v for v in [
    V5,
    Variant("direction", "event-review-v6-direction",
            SYSTEM_PROMPT.replace(_RECORD, DIRECTION_TEXT + "\n\n" + _RECORD), REVIEW_TOOL_DIRECTION),
    Variant("direction-timing", "event-review-v6-direction-timing",
            SYSTEM_PROMPT.replace(_RECORD, DIRECTION_TEXT + "\n\n" + TIMING_TEXT + "\n\n" + _RECORD),
            REVIEW_TOOL_DIRECTION, timing=True),
]}


def _flagged_quality(q: dict) -> dict:
    """Only the quality checks that fired -- the rest is noise to the reader."""
    out = {}
    if q.get("missing_pct") and q["missing_pct"] >= 5:
        out["missing_pct"] = q["missing_pct"]
    if q.get("flatline"):
        out["flatline_min"] = q["longest_constant_run_min"]
    if q.get("isolated_spikes"):
        out["isolated_spikes"] = q["isolated_spikes"]
    if q.get("max_single_sample_step_sd") and q["max_single_sample_step_sd"] >= 6:
        out["max_single_sample_step_sd"] = q["max_single_sample_step_sd"]
    if q.get("pct_outside_historical_P0.1_P99.9") and q["pct_outside_historical_P0.1_P99.9"] >= 5:
        out["pct_outside_historical_range"] = q["pct_outside_historical_P0.1_P99.9"]
    return out


def compact_evidence(evidence: dict) -> dict:
    """Prompt view of an evidence pack: full detail for sensors that moved,
    peak + fired quality flags only for the rest, and the per-window score
    list collapsed to a string. evidence.json keeps the full pack."""
    e = dict(evidence)
    movement, quiet = [], []
    for m in evidence["movement"]:
        q = _flagged_quality(m["quality"])
        if m["moved"]:
            row = {k: m[k] for k in ("tag", "onset", "onset_relative_to_event_start_min", "direction", "peak_z",
                                     "baseline_median", "peak_value", "delta_stored_units", "delta_pct_of_baseline", "recovery")}
        elif q or m.get("spread_note"):
            row = {"tag": m["tag"], "moved": False, "peak_z": m["peak_z"]}
        else:
            quiet.append(f"{m['tag']} ({m['peak_z']})")
            continue
        if q:
            row["quality_flags"] = q
        if m.get("spread_note"):
            row["spread_note"] = m["spread_note"]
        movement.append(row)
    e["movement"] = movement
    e["sensors_not_moved_no_flags"] = "tag (peak z): " + ", ".join(quiet) if quiet else "none"
    e.pop("moved_in_order", None)  # same information as the moved rows of movement, in order
    model = dict(evidence["model"])
    model["window_scores"] = " ".join(
        f"{w['score_vs_green_yellow']}{(w['zone'] or '?')[0]}" + (f"x{w['n_windows']}" if w.get("n_windows", 1) > 1 else "")
        for w in model["window_scores"])
    model["window_scores_format"] = ("max score/yellow-threshold + zone initial (g/y/r), in order; 'xN' = a chunk of N "
                                     "consecutive 30-min windows (long events are chunked to cover the whole event)")
    e["model"] = model
    # Sensor dictionary: name/units/role; the decoded measured_variable only when there is no platform name.
    e["sensors"] = [{k: v for k, v in s.items() if k != "measured_variable" or s["name"].startswith("(no platform name)")}
                    for s in evidence["sensors"]]
    return e


def user_text(evidence: dict, timing: dict | None = None) -> str:
    moved = [m for m in evidence["movement"] if m["moved"]]
    moved.sort(key=lambda m: m["onset"])
    order = ", ".join(f"{i}. {m['tag']} ({m['direction']})" for i, m in enumerate(moved, 1)) or "none above the onset threshold"
    timing_part = f"timing_check (JSON):\n{json.dumps(timing, separators=(',', ':'), default=str)}\n\n" if timing else ""
    return (
        f"Review this event. Sensors that moved, in onset order: {order}.\n\n{timing_part}Evidence pack (JSON):\n"
        + json.dumps(compact_evidence(evidence), separators=(",", ":"), default=str)
    )


def cache_key(evidence: dict, plot_path: Path, model: str, variant: Variant = V5, timing: dict | None = None) -> str:
    h = hashlib.sha256()
    h.update(variant.version.encode())
    h.update(model.encode())
    h.update(variant.system.encode())
    h.update(json.dumps(variant.tool, sort_keys=True).encode())
    h.update(json.dumps(evidence, sort_keys=True, default=str).encode())
    if variant.timing:  # only hashed when sent, so v5 keys are unchanged
        h.update(json.dumps(timing, sort_keys=True, default=str).encode())
    h.update(Path(plot_path).read_bytes())
    return h.hexdigest()[:16]


def build_request(evidence: dict, plot_path: Path, model: str = DEFAULT_MODEL, max_tokens: int = 2000) -> dict:
    image = base64.standard_b64encode(Path(plot_path).read_bytes()).decode()
    # Prompt caching: tools + system are identical for every event and come
    # first in the cache prefix order (tools -> system -> messages), so one
    # breakpoint on the system block caches both. Works in batches too (best effort).
    return {
        "model": model,
        "max_tokens": max_tokens,
        "temperature": 0,
        "system": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": {"type": "ephemeral"}}],
        "tools": [REVIEW_TOOL],
        "tool_choice": {"type": "tool", "name": "record_review"},
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}},
                {"type": "text", "text": user_text(evidence)},
            ],
        }],
    }


def parse_message(message) -> dict:
    """Extract the review + token usage from a Messages API response (live or batch)."""
    usage = message.usage
    for block in message.content:
        if block.type == "tool_use" and block.name == "record_review":
            return {"review": block.input, "usage": {
                "input_tokens": usage.input_tokens,
                "output_tokens": usage.output_tokens,
                "cache_creation_input_tokens": getattr(usage, "cache_creation_input_tokens", 0) or 0,
                "cache_read_input_tokens": getattr(usage, "cache_read_input_tokens", 0) or 0,
            }}
    raise RuntimeError(f"No record_review tool call in response (stop_reason={message.stop_reason})")


def call_claude(request: dict) -> dict:
    """One structured review call (normal Messages API). Needs the anthropic SDK and ANTHROPIC_API_KEY."""
    import anthropic

    return parse_message(anthropic.Anthropic().messages.create(**request))


def submit_batch(requests: dict[str, dict]) -> str:
    """Submit {custom_id: request params} as one Message Batch (half price, async). Returns the batch id."""
    import anthropic

    batch = anthropic.Anthropic().messages.batches.create(
        requests=[{"custom_id": cid, "params": params} for cid, params in requests.items()],
    )
    return batch.id


def batch_status(batch_id: str):
    import anthropic

    return anthropic.Anthropic().messages.batches.retrieve(batch_id)


def batch_results(batch_id: str) -> dict[str, dict]:
    """{custom_id: parsed result or {"error": ...}} for an ended batch."""
    import anthropic

    out = {}
    for entry in anthropic.Anthropic().messages.batches.results(batch_id):
        if entry.result.type == "succeeded":
            try:
                out[entry.custom_id] = parse_message(entry.result.message)
            except RuntimeError as e:
                out[entry.custom_id] = {"error": str(e)}
        else:
            out[entry.custom_id] = {"error": entry.result.type}
    return out


def call_claude_cli(evidence: dict, plot_path: Path, model: str = "sonnet", effort: str = "low",
                    timeout: int = 600, attempts: int = 2) -> dict:
    """call_claude_cli_once with a retry -- an occasional run exhausts the
    CLI's own structured-output retries."""
    for attempt in range(attempts):
        try:
            return call_claude_cli_once(evidence, plot_path, model, effort, timeout)
        except RuntimeError:
            if attempt == attempts - 1:
                raise


def call_claude_cli_once(evidence: dict, plot_path: Path, model: str = "sonnet", effort: str = "low",
                         timeout: int = 600) -> dict:
    """One review through the Claude Code CLI in headless mode -- uses the
    logged-in Claude subscription instead of an API key (draws on plan usage
    limits, not API credits). Lean invocation: no built-in tools, no MCP
    servers, no settings/CLAUDE.md, our system prompt only, plot sent inline
    as an image block, structured output via --json-schema."""
    import subprocess

    image = base64.standard_b64encode(Path(plot_path).read_bytes()).decode()
    message = {"type": "user", "message": {"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": image}},
        {"type": "text", "text": user_text(evidence)},
    ]}}
    system = SYSTEM_PROMPT.replace("Record your review with the record_review tool.",
                                   "Return your review as the structured output.")
    cmd = [
        "claude", "-p", "--input-format", "stream-json", "--output-format", "stream-json", "--verbose",
        "--model", model, "--effort", effort, "--tools", "", "--strict-mcp-config", "--setting-sources", "",
        "--no-session-persistence", "--system-prompt", system,
        "--json-schema", json.dumps(REVIEW_TOOL["input_schema"]),
    ]
    proc = subprocess.run(cmd, input=json.dumps(message) + "\n", capture_output=True, text=True, timeout=timeout)
    results = [json.loads(line) for line in proc.stdout.splitlines() if line.strip().startswith("{")]
    results = [r for r in results if r.get("type") == "result"]
    if proc.returncode != 0 or not results or results[-1].get("is_error") or not results[-1].get("structured_output"):
        detail = proc.stderr[-500:] or (f"{results[-1].get('subtype')}: {results[-1].get('errors')}" if results else "no result")
        raise RuntimeError(f"claude CLI failed (exit {proc.returncode}): {detail}")
    r = results[-1]
    # The CLI occasionally lets raw tool-call markup leak into a string field
    # (e.g. reasoning ending in '</parameter><parameter name="...">'), with the
    # fields after it missing -- treat as a failed attempt so it is retried.
    if re.search(r"</?(parameter|invoke|reasoning)\b", json.dumps(r["structured_output"])):
        raise RuntimeError("structured output contains leaked tool-call markup")
    u = r.get("usage", {})
    return {"review": r["structured_output"], "usage": {
        "input_tokens": u.get("input_tokens", 0),
        "output_tokens": u.get("output_tokens", 0),
        "cache_creation_input_tokens": u.get("cache_creation_input_tokens", 0),
        "cache_read_input_tokens": u.get("cache_read_input_tokens", 0),
        "list_price_equivalent_usd": r.get("total_cost_usd"),
        "duration_s": r.get("duration_ms", 0) / 1000,
    }}


# ── Gemini backend ───────────────────────────────────────────────────────────

GEMINI_SYSTEM_PROMPT = SYSTEM_PROMPT.replace(
    "Record your review with the record_review tool.",
    "Return your review as a single JSON object matching the response schema.")


def gemini_api_key() -> str:
    """GEMINI_API_KEY from the environment, else from a gitignored .env file in the working directory."""
    import os

    key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key and Path(".env").exists():
        for line in Path(".env").read_text().splitlines():
            name, _, value = line.partition("=")
            if name.strip() in ("GEMINI_API_KEY", "GOOGLE_API_KEY") and value.strip():
                key = value.strip().strip('"').strip("'")
                break
    if not key:
        raise RuntimeError("No Gemini API key: set GEMINI_API_KEY, or put GEMINI_API_KEY=... in a .env file "
                           "(gitignored) in the repo root.")
    return key


def gemini_client():
    from google import genai

    return genai.Client(api_key=gemini_api_key())


def list_gemini_models() -> list[str]:
    client = gemini_client()  # keep a reference: the pager needs the client open while it iterates
    return sorted(m.name for m in client.models.list()
                  if "generateContent" in (getattr(m, "supported_actions", None) or []))


def call_gemini(evidence: dict, plot_path: Path, model: str, thinking_budget: int | None = 512,
                client=None, attempts: int = 3, variant: Variant = V5, timing: dict | None = None,
                seed: int | None = None) -> dict:
    """One review via the Gemini API: plot + compact evidence in, JSON out
    (response_json_schema = the same review schema as the Claude path),
    temperature 0, bounded thinking, optional fixed seed (best-effort
    determinism -- Gemini does not guarantee identical outputs). Retries
    transient errors."""
    import time

    from google.genai import types

    client = client or gemini_client()
    system = variant.system.replace(_RECORD, "Return your review as a single JSON object matching the response schema.")
    config = types.GenerateContentConfig(
        system_instruction=system,
        temperature=0,
        seed=seed,
        response_mime_type="application/json",
        response_json_schema=variant.tool["input_schema"],
        thinking_config=types.ThinkingConfig(thinking_budget=thinking_budget) if thinking_budget is not None else None,
        max_output_tokens=4096,
    )
    contents = [types.Part.from_bytes(data=Path(plot_path).read_bytes(), mime_type="image/png"),
                user_text(evidence, timing if variant.timing else None)]
    last = None
    for attempt in range(attempts):
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
            review = json.loads(response.text)
            missing = [k for k in variant.tool["input_schema"]["required"] if k not in review]
            if missing:
                raise RuntimeError(f"response missing {missing}")
            u = response.usage_metadata
            return {"review": review, "usage": {
                "input_tokens": u.prompt_token_count or 0,
                "cached_input_tokens": u.cached_content_token_count or 0,
                "output_tokens": u.candidates_token_count or 0,
                "thinking_tokens": u.thoughts_token_count or 0,
            }}
        except Exception as e:  # transient API errors, malformed JSON
            last = e
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Gemini review failed after {attempts} attempts: {last}")
