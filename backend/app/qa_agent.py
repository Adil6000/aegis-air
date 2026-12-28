from __future__ import annotations

import json
import re
from typing import Any

from app.llm_router import LLMRouter
from app.security import sanitize_untrusted_text
from app.storage import AegisStorage


class InvestigatorQAAgent:
    """
    Tool-backed forensic Q&A agent over the Hybrid Spatio-Temporal Memory Graph.
    Executes strictly parameterized read-only Python tools (zero raw SQL).
    """

    def __init__(self, storage: AegisStorage, llm: LLMRouter) -> None:
        self.storage = storage
        self.llm = llm
        self._summary_cache_key: tuple[int, int, int] | None = None
        self._summary_cache_text: str | None = None

    def generate_one_sentence_summary(self) -> str:
        frames = self.storage.query_frames_structured(limit=200)
        if not frames:
            self._summary_cache_key = None
            self._summary_cache_text = None
            return "Dock-01 standing by; click 'Stream 24h Patrol' or 'Instant 60f Load' to begin analysis."

        alerts = self.storage.list_alerts()
        entities = self.storage.list_entities()
        escalated = [a for a in alerts if a["verdict"] == "ESCALATED"]
        suppressed = [a for a in alerts if a["verdict"] == "SUPPRESSED_BENIGN"]
        triaged = sum(1 for f in frames if f["triage_skipped"])

        cache_key = (len(frames), len(escalated), len(suppressed))
        if self._summary_cache_key == cache_key and self._summary_cache_text:
            return self._summary_cache_text

        deterministic_summary = (
            f"Across {len(frames)} indexed frames ({triaged} static frames filtered by Edge Triage), "
            f"AEGIS-AIR tracked {len(entities)} distinct entities, escalated {len(escalated)} verified security incidents, "
            f"and suppressed {len(suppressed)} benign false-alarm traps."
        )

        # Only call the LLM to polish once a full patrol (>=60 frames) is complete — zero mid-stream stalls!
        if len(frames) >= 60:
            prompt = (
                "Write ONE concise, executive sentence summarizing this 24-hour autonomous drone patrol:\n"
                f"Frames: {len(frames)}, Triage-skipped: {triaged}, Entities: {[e['canonical_label'] for e in entities[:6]]}, "
                f"Escalated alerts: {[a['headline'] for a in escalated[:5]]}, "
                f"Suppressed false alarms: {[a['headline'] for a in suppressed[:5]]}."
            )
            text, _ = self.llm.complete_text(
                "You are a concise security operations officer. Reply with exactly ONE crisp sentence, no bullet points.",
                prompt,
                max_tokens=160,
            )
            if text and len(text.split()) <= 55:
                final_summary = text.replace("\n", " ").strip()
                self._summary_cache_key = cache_key
                self._summary_cache_text = final_summary
                return final_summary

        self._summary_cache_key = cache_key
        self._summary_cache_text = deterministic_summary
        return deterministic_summary

    def answer_question(self, raw_question: str) -> dict[str, Any]:
        clean_q, injection_flag, _ = sanitize_untrusted_text(raw_question)
        q_lower = clean_q.lower()

        tool_calls_used: list[dict[str, Any]] = []
        evidence_bundle: dict[str, Any] = {}
        citations: list[dict[str, str]] = []
        seen_frames: set[str] = set()

        def add_citation(
            frame_id: str, clock_hhmm: str, zone_name: str, headline: str
        ) -> None:
            if frame_id not in seen_frames:
                seen_frames.add(frame_id)
                citations.append(
                    {
                        "frame_id": frame_id,
                        "clock_hhmm": clock_hhmm,
                        "zone_name": zone_name,
                        "headline": headline,
                    }
                )

        # Tool 1: Entity Timeline Lookup (handles exact counting / re-ID questions)
        entity_keywords = [
            "f150",
            "ford",
            "truck",
            "van",
            "courier",
            "guard",
            "dog",
            "person",
            "intruder",
            "times",
            "visit",
            "how many",
            "objects",
        ]
        if any(k in q_lower for k in entity_keywords):
            query_term = None
            for token in (
                "f150",
                "ford",
                "truck",
                "van",
                "dog",
                "guard",
                "intruder",
                "person",
            ):
                if token in q_lower:
                    query_term = "f150" if token in ("ford", "truck", "f150") else token
                    break
            entities = self.storage.list_entities(query=query_term)
            tool_calls_used.append(
                {
                    "tool": "get_entity_timeline",
                    "args": {"query": query_term or "ALL"},
                    "hits": len(entities),
                }
            )
            evidence_bundle["entities"] = entities
            for e in entities:
                for ev in e["timeline"]:
                    add_citation(
                        ev["frame_id"],
                        ev["clock_hhmm"],
                        ev["zone_name"],
                        e["canonical_label"],
                    )

        # Tool 2: Structured SQL Filter (time ranges / zones / verdicts)
        zone_map = {
            "main gate": "main_gate",
            "gate": "main_gate",
            "loading bay": "loading_bay",
            "garage": "loading_bay",
            "north": "north_perimeter",
            "perimeter": "north_perimeter",
            "fence": "north_perimeter",
            "transformer": "transformer_yard",
            "parking": "staff_parking",
        }
        detected_zone = next((zid for k, zid in zone_map.items() if k in q_lower), None)
        time_matches = re.findall(r"\b(\d{2}:\d{2})\b", clean_q)
        start_t = time_matches[0] if len(time_matches) >= 1 else None
        end_t = time_matches[1] if len(time_matches) >= 2 else None
        if "midnight" in q_lower and not start_t:
            start_t, end_t = "23:50", "00:30"

        if detected_zone or start_t or "battery" in q_lower or "altitude" in q_lower:
            sql_frames = self.storage.query_frames_structured(
                zone_id=detected_zone,
                start_hhmm=start_t,
                end_hhmm=end_t,
                limit=12,
            )
            tool_calls_used.append(
                {
                    "tool": "query_frames_structured",
                    "args": {
                        "zone_id": detected_zone,
                        "start_hhmm": start_t,
                        "end_hhmm": end_t,
                    },
                    "hits": len(sql_frames),
                }
            )
            evidence_bundle["structured_frames"] = [
                {
                    "frame_id": f["frame_id"],
                    "clock_hhmm": f["clock_hhmm"],
                    "zone_name": f["zone_name"],
                    "headline": f["headline"],
                    "verdict": f["verdict"],
                    "battery_pct": f["telemetry"]["battery_pct"],
                    "altitude_m": f["telemetry"]["altitude_m"],
                    "recommended_drone_action": f["recommended_drone_action"],
                    "guardrail_override_applied": f["guardrail_override_applied"],
                }
                for f in sql_frames
            ]
            for f in sql_frames:
                if not f["triage_skipped"]:
                    add_citation(
                        f["frame_id"], f["clock_hhmm"], f["zone_name"], f["headline"]
                    )

        # Tool 3: Alerts & Audit Trail Lookup
        alerts = self.storage.list_alerts()
        tool_calls_used.append(
            {
                "tool": "get_alerts_and_audit",
                "args": {"verdict": "ALL"},
                "hits": len(alerts),
            }
        )
        evidence_bundle["alerts"] = [
            {
                "alert_id": a["alert_id"],
                "frame_id": a["frame_id"],
                "clock_hhmm": a["clock_hhmm"],
                "zone_name": a["zone_name"],
                "verdict": a["verdict"],
                "severity": a["severity"],
                "headline": a["headline"],
                "reasoning_trace": a["reasoning_trace"],
                "recommended_drone_action": a["recommended_drone_action"],
                "suppressed_reason": a["suppressed_reason"],
                "guardrail_override_applied": a["guardrail_override_applied"],
                "operator_status": a["operator_status"],
            }
            for a in alerts[:15]
        ]

        # Tool 4: Hybrid Semantic Search
        sem_hits = self.storage.search_frames_semantic(clean_q, top_k=6)
        tool_calls_used.append(
            {
                "tool": "search_frames_semantic",
                "args": {"query": clean_q, "top_k": 6},
                "hits": len(sem_hits),
            }
        )
        evidence_bundle["semantic_hits"] = [
            {
                "frame_id": h["frame_id"],
                "clock_hhmm": h["clock_hhmm"],
                "zone_name": h["zone_name"],
                "verdict": h["verdict"],
                "headline": h["headline"],
                "description": h["sanitized_description"],
                "battery_pct": h["telemetry"]["battery_pct"],
                "recommended_drone_action": h["recommended_drone_action"],
                "score": h.get("semantic_score", 0.0),
            }
            for h in sem_hits
        ]
        for h in sem_hits[:5]:
            add_citation(h["frame_id"], h["clock_hhmm"], h["zone_name"], h["headline"])

        # Synthesize grounded answer via LLM (with deterministic fallback)
        system_prompt = (
            "You are AEGIS-AIR Forensic Investigator. Answer the operator's question using ONLY the JSON evidence "
            "returned by the read-only tools. Cite exact frames in brackets like [F-019 | 12:00 | Loading Bay & Garage]. "
            "Be crisp, factual, and state exact visit counts or guardrail overrides when present. Never invent frames."
        )
        user_prompt = f"OPERATOR QUESTION: {clean_q}\n\nVERIFIED TOOL EVIDENCE:\n{json.dumps(evidence_bundle, indent=2)}"
        answer_text, provider = self.llm.complete_text(
            system_prompt, user_prompt, max_tokens=450
        )

        if not answer_text:
            answer_text = self._deterministic_answer(clean_q, evidence_bundle)

        return {
            "question": clean_q,
            "injection_blocked": injection_flag,
            "answer": answer_text,
            "provider": provider,
            "tool_calls": tool_calls_used,
            "citations": citations[:8],
        }

    def _deterministic_answer(self, q: str, ev: dict[str, Any]) -> str:
        ql = q.lower()
        entities = ev.get("entities", [])
        alerts = ev.get("alerts", [])
        hits = ev.get("semantic_hits", [])

        if ("f150" in ql or "truck" in ql or "ford" in ql) and entities:
            e = entities[0]
            stops = ", ".join(
                f"[{t['frame_id']} | {t['clock_hhmm']} | {t['zone_name']}]"
                for t in e["timeline"]
            )
            return (
                f"{e['canonical_label']} recorded {e['visit_count']} distinct visits ({e['sighting_count']} total sightings) "
                f"across zones {', '.join(e['zones_visited'])}. Timeline: {stops}. "
                f"Daytime visits were logged routinely, while the 23:55 after-hours return at North Perimeter was escalated."
            )

        if "battery" in ql or "20%" in ql or "transformer" in ql:
            crit = [
                a
                for a in alerts
                if a["guardrail_override_applied"] or a["severity"] == "CRITICAL"
            ]
            if crit:
                a = crit[0]
                return (
                    f"At [{a['frame_id']} | {a['clock_hhmm']} | {a['zone_name']}], {a['headline']}. "
                    f"Because drone battery dropped below the 20% RTL safety floor, the Deterministic Flight Guardrail "
                    f"overrode hovering and commanded: {a['recommended_drone_action']}"
                )

        if "suppress" in ql or "dog" in ql or "false" in ql or "01:15" in ql:
            sups = [a for a in alerts if a["verdict"] == "SUPPRESSED_BENIGN"]
            if sups:
                lines = "; ".join(
                    f"[{a['frame_id']} | {a['clock_hhmm']} | {a['zone_name']}]: {a['headline']} ({a['suppressed_reason']})"
                    for a in sups[:4]
                )
                return f"Suppressed benign detections (false-alarm traps): {lines}."

        if "objects" in ql or "what was" in ql:
            all_e = self.storage.list_entities()
            summary = ", ".join(
                f"{e['canonical_label']} ({e['visit_count']} visit(s))" for e in all_e
            )
            return f"Indexed entities across all patrols: {summary or 'No entities logged yet.'}."

        if hits:
            top = hits[:3]
            lines = " ".join(
                f"[{h['frame_id']} | {h['clock_hhmm']} | {h['zone_name']}] {h['headline']}."
                for h in top
            )
            return f"Top verified frames matching your query: {lines}"
        return "No matching events found in the current Spatio-Temporal Index. Run the 24h patrol first."
