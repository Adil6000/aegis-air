from __future__ import annotations

import hashlib
from dataclasses import dataclass
from app.schemas import SimulatedFrameInput
from app.telemetry import ZoneSpec


@dataclass
class TriageDecision:
    should_skip_llm: bool
    reason: str
    estimated_tokens_saved: int


class EdgeTriageGate:
    """
    Stage-1 lightweight edge filter (~2ms, $0 LLM cost).
    Skips unchanged empty routine frames while ALWAYS waking the reasoning agent
    on detected objects, OCR payloads, zone anomalies, or critical telemetry states.
    """

    AVG_VLM_TOKENS_PER_FRAME = 1450
    EST_COST_PER_1K_TOKENS_USD = 0.00045

    def __init__(self) -> None:
        self._last_zone_sig: dict[str, str] = {}
        self.total_seen: int = 0
        self.total_skipped: int = 0
        self.total_escalated_to_llm: int = 0

    def reset(self) -> None:
        self._last_zone_sig.clear()
        self.total_seen = 0
        self.total_skipped = 0
        self.total_escalated_to_llm = 0

    def evaluate(
        self,
        frame: SimulatedFrameInput,
        zone: ZoneSpec,
        injection_detected: bool,
    ) -> TriageDecision:
        self.total_seen += 1

        # Never skip if objects, OCR text, prompt injection, or critical battery exist
        if injection_detected:
            self.total_escalated_to_llm += 1
            return TriageDecision(
                False, "Prompt-injection flag raised -> mandatory agent inspection.", 0
            )

        if frame.detected_objects:
            self.total_escalated_to_llm += 1
            return TriageDecision(
                False,
                f"{len(frame.detected_objects)} object(s) detected -> routed to Verifier Agent.",
                0,
            )

        if frame.ocr_text:
            self.total_escalated_to_llm += 1
            return TriageDecision(
                False, "OCR text payload detected -> routed to Verifier Agent.", 0
            )

        if frame.telemetry.battery_pct <= 20.0:
            self.total_escalated_to_llm += 1
            return TriageDecision(
                False,
                "Critical battery telemetry (<=20%) -> logged with flight state.",
                0,
            )

        # Compute lightweight normalized state signature for empty scenes
        norm_desc = " ".join(frame.scene_description.lower().split())
        sig = hashlib.md5(f"{zone.zone_id}:{norm_desc}".encode("utf-8")).hexdigest()

        prev_sig = self._last_zone_sig.get(zone.zone_id)
        self._last_zone_sig[zone.zone_id] = sig

        if prev_sig == sig:
            self.total_skipped += 1
            return TriageDecision(
                True,
                f"Static unchanged empty frame in {zone.name}; skipped LLM call (heartbeat logged).",
                self.AVG_VLM_TOKENS_PER_FRAME,
            )

        # First clean baseline observation of an empty zone also needs no heavy LLM call
        self.total_skipped += 1
        return TriageDecision(
            True,
            f"Routine clear baseline in {zone.name} (0 objects); indexed locally without LLM call.",
            self.AVG_VLM_TOKENS_PER_FRAME,
        )

    def stats(self) -> dict[str, float | int]:
        pct = (
            round((self.total_skipped / self.total_seen) * 100.0, 1)
            if self.total_seen
            else 0.0
        )
        tokens_saved = self.total_skipped * self.AVG_VLM_TOKENS_PER_FRAME
        usd_saved = round((tokens_saved / 1000.0) * self.EST_COST_PER_1K_TOKENS_USD, 4)
        return {
            "frames_total": self.total_seen,
            "frames_triaged_skipped": self.total_skipped,
            "frames_sent_to_agent": self.total_escalated_to_llm,
            "llm_calls_saved_pct": pct,
            "estimated_tokens_saved": tokens_saved,
            "estimated_cost_saved_usd": usd_saved,
        }
