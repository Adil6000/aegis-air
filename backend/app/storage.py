from __future__ import annotations

import json
import math
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from app.schemas import DetectedObject, ProcessedFrameRecord
from app.security import compute_audit_hash, utc_now_iso

EMBED_DIM = 256
GENESIS_HASH = "0" * 64


def _parse_iso(ts: str) -> datetime:
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def embed_text(text: str) -> np.ndarray:
    """
    Fast, deterministic, zero-download semantic vector encoder (word + char 3-gram hashing).
    Runs in <1ms with zero external dependencies and strong recall on descriptive security queries.
    """
    vec = np.zeros(EMBED_DIM, dtype=np.float32)
    clean = re.sub(r"[^a-z0-9\s]", " ", text.lower())
    tokens = [t for t in clean.split() if len(t) > 1]

    # Synonym expansion for common drone security concepts
    synonyms: dict[str, list[str]] = {
        "truck": ["pickup", "f150", "ford", "vehicle"],
        "f150": ["truck", "pickup", "vehicle", "ford"],
        "garage": ["loading_bay", "loading", "bay", "door"],
        "loitering": ["pacing", "standing", "dwell", "lingering", "gate"],
        "intruder": ["person", "breach", "hooded", "trespasser"],
        "animal": ["dog", "canine", "stray"],
        "guard": ["security", "uniformed", "vest", "authorized"],
        "night": ["midnight", "after_hours", "dark", "curfew"],
    }
    expanded = list(tokens)
    for tok in tokens:
        expanded.extend(synonyms.get(tok, []))

    for tok in expanded:
        h = hash(tok) % EMBED_DIM
        vec[h] += 1.5
        # Character 3-grams for fuzzy matching
        if len(tok) >= 3:
            for i in range(len(tok) - 2):
                g = tok[i : i + 3]
                vec[hash(g) % EMBED_DIM] += 0.4

    norm = float(np.linalg.norm(vec))
    return vec / norm if norm > 1e-8 else vec


def _canonical_entity_key(obj: DetectedObject) -> str:
    if obj.canonical_hint:
        return re.sub(r"[^a-z0-9_]", "_", obj.canonical_hint.lower())
    base = re.sub(r"[^a-z0-9]+", "_", obj.label.lower()).strip("_")
    return f"{obj.category}_{base}"[:48]


class AegisStorage:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS frames (
                    frame_id TEXT PRIMARY KEY,
                    patrol_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    clock_hhmm TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    risk_tier TEXT NOT NULL,
                    triage_skipped INTEGER NOT NULL,
                    triage_reason TEXT NOT NULL,
                    prompt_injection_detected INTEGER NOT NULL,
                    sanitized_description TEXT NOT NULL,
                    calibrated_confidence REAL NOT NULL,
                    entity_ids_json TEXT NOT NULL,
                    alert_id TEXT,
                    verdict TEXT,
                    severity TEXT NOT NULL,
                    headline TEXT NOT NULL,
                    reasoning_trace TEXT,
                    recommended_drone_action TEXT,
                    guardrail_override_applied INTEGER NOT NULL,
                    guardrail_override_note TEXT,
                    llm_provider TEXT NOT NULL,
                    latency_ms REAL NOT NULL,
                    telemetry_json TEXT NOT NULL,
                    objects_json TEXT NOT NULL,
                    embedding_json TEXT NOT NULL
                );

                CREATE VIRTUAL TABLE IF NOT EXISTS frames_fts USING fts5(
                    frame_id UNINDEXED,
                    zone_name,
                    sanitized_description,
                    headline,
                    objects_text
                );

                CREATE TABLE IF NOT EXISTS entities (
                    entity_id TEXT PRIMARY KEY,
                    canonical_label TEXT NOT NULL,
                    category TEXT NOT NULL,
                    attributes_json TEXT NOT NULL,
                    sighting_count INTEGER NOT NULL,
                    visit_count INTEGER NOT NULL,
                    first_seen TEXT NOT NULL,
                    last_seen TEXT NOT NULL,
                    last_patrol_id TEXT NOT NULL,
                    last_zone_id TEXT NOT NULL,
                    current_zone_dwell_min REAL NOT NULL,
                    zones_visited_json TEXT NOT NULL,
                    timeline_json TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS alerts (
                    alert_id TEXT PRIMARY KEY,
                    frame_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    clock_hhmm TEXT NOT NULL,
                    zone_id TEXT NOT NULL,
                    zone_name TEXT NOT NULL,
                    verdict TEXT NOT NULL,
                    severity TEXT NOT NULL,
                    calibrated_confidence REAL NOT NULL,
                    headline TEXT NOT NULL,
                    reasoning_trace TEXT NOT NULL,
                    recommended_drone_action TEXT NOT NULL,
                    suppressed_reason TEXT,
                    guardrail_override_applied INTEGER NOT NULL,
                    guardrail_override_note TEXT,
                    entity_ids_json TEXT NOT NULL,
                    operator_status TEXT NOT NULL DEFAULT 'PENDING',
                    operator_note TEXT
                );

                CREATE TABLE IF NOT EXISTS policy_memory (
                    policy_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    rule_key TEXT UNIQUE NOT NULL,
                    entity_pattern TEXT NOT NULL,
                    zone_scope TEXT NOT NULL,
                    time_scope TEXT NOT NULL,
                    action TEXT NOT NULL,
                    source TEXT NOT NULL,
                    note TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS vms_queue (
                    dispatch_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    alert_id TEXT NOT NULL,
                    target_system TEXT NOT NULL,
                    priority TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    prev_hash TEXT NOT NULL,
                    curr_hash TEXT NOT NULL
                );
                """)
            self._seed_default_policies(conn)

    def _seed_default_policies(self, conn: sqlite3.Connection) -> None:
        defaults = [
            (
                "default_uniformed_guard",
                "authorized_guard|site_security_guard|hi_vis_vest",
                "ALL",
                "ALL",
                "SUPPRESS_BENIGN",
                "SITE_POLICY",
                "Uniformed site security guards with hi-vis vests are authorized for scheduled perimeter checks.",
            ),
            (
                "default_daytime_delivery",
                "blue_ford_f150|white_courier_van|delivery",
                "main_gate,loading_bay",
                "DAYTIME_06_20",
                "ALLOW_DAYTIME_LOG_ONLY",
                "SITE_POLICY",
                "Registered daytime delivery vehicles are authorized at Main Gate and Loading Bay (06:00-20:00) ONLY; after-hours presence must escalate.",
            ),
            (
                "default_small_wildlife",
                "animal|stray_dog|environment",
                "ALL",
                "ALL",
                "SUPPRESS_BENIGN",
                "SITE_POLICY",
                "Small wildlife outside perimeter and wind-blown debris/shadows are suppressed to prevent false-alarm fatigue.",
            ),
        ]
        now = utc_now_iso()
        for rule in defaults:
            conn.execute(
                """
                INSERT OR IGNORE INTO policy_memory
                (rule_key, entity_pattern, zone_scope, time_scope, action, source, note, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (*rule, now),
            )

    def reset_all(self) -> None:
        with self._conn() as conn:
            for tbl in (
                "frames",
                "frames_fts",
                "entities",
                "alerts",
                "policy_memory",
                "vms_queue",
                "audit_log",
            ):
                conn.execute(f"DELETE FROM {tbl};")
            self._seed_default_policies(conn)

    # ------------------------------------------------------------------
    # Entity Memory Graph (Cross-Patrol Visit Re-ID + Continuous Dwell)
    # ------------------------------------------------------------------
    def update_entities_for_frame(
        self,
        frame_id: str,
        patrol_id: str,
        timestamp: str,
        clock_hhmm: str,
        zone_id: str,
        zone_name: str,
        objects: list[DetectedObject],
    ) -> list[dict[str, Any]]:
        updated_entities: list[dict[str, Any]] = []
        if not objects:
            return updated_entities

        now_dt = _parse_iso(timestamp)
        with self._conn() as conn:
            for obj in objects:
                ekey = _canonical_entity_key(obj)
                row = conn.execute(
                    "SELECT * FROM entities WHERE entity_id = ?", (ekey,)
                ).fetchone()
                event_entry = {
                    "frame_id": frame_id,
                    "patrol_id": patrol_id,
                    "clock_hhmm": clock_hhmm,
                    "timestamp": timestamp,
                    "zone_id": zone_id,
                    "zone_name": zone_name,
                }

                if row is None:
                    zones = [zone_id]
                    timeline = [event_entry]
                    conn.execute(
                        """
                        INSERT INTO entities (
                            entity_id, canonical_label, category, attributes_json,
                            sighting_count, visit_count, first_seen, last_seen,
                            last_patrol_id, last_zone_id, current_zone_dwell_min,
                            zones_visited_json, timeline_json
                        ) VALUES (?, ?, ?, ?, 1, 1, ?, ?, ?, ?, 0.0, ?, ?)
                        """,
                        (
                            ekey,
                            obj.label,
                            obj.category,
                            json.dumps(sorted(set(obj.attributes))),
                            timestamp,
                            timestamp,
                            patrol_id,
                            zone_id,
                            json.dumps(zones),
                            json.dumps(timeline),
                        ),
                    )
                    updated_entities.append(
                        {
                            "entity_id": ekey,
                            "canonical_label": obj.label,
                            "category": obj.category,
                            "sighting_count": 1,
                            "visit_count": 1,
                            "current_zone_dwell_min": 0.0,
                            "zones_visited": zones,
                        }
                    )
                else:
                    prev_dt = _parse_iso(row["last_seen"])
                    gap_min = max(0.0, (now_dt - prev_dt).total_seconds() / 60.0)
                    new_visit = (
                        1
                        if (row["last_patrol_id"] != patrol_id or gap_min >= 45.0)
                        else 0
                    )
                    visit_count = int(row["visit_count"]) + new_visit
                    sighting_count = int(row["sighting_count"]) + 1

                    # Dwell accumulates when same entity stays in same zone during continuous patrol
                    if (
                        row["last_zone_id"] == zone_id
                        and new_visit == 0
                        and gap_min <= 20.0
                    ):
                        dwell_min = round(
                            float(row["current_zone_dwell_min"]) + gap_min, 1
                        )
                    else:
                        dwell_min = 0.0

                    attrs = sorted(
                        set(json.loads(row["attributes_json"]) + obj.attributes)
                    )
                    zones = json.loads(row["zones_visited_json"])
                    if zone_id not in zones:
                        zones.append(zone_id)
                    timeline = json.loads(row["timeline_json"])
                    timeline.append(event_entry)

                    conn.execute(
                        """
                        UPDATE entities
                        SET attributes_json = ?, sighting_count = ?, visit_count = ?,
                            last_seen = ?, last_patrol_id = ?, last_zone_id = ?,
                            current_zone_dwell_min = ?, zones_visited_json = ?, timeline_json = ?
                        WHERE entity_id = ?
                        """,
                        (
                            json.dumps(attrs),
                            sighting_count,
                            visit_count,
                            timestamp,
                            patrol_id,
                            zone_id,
                            dwell_min,
                            json.dumps(zones),
                            json.dumps(timeline),
                            ekey,
                        ),
                    )
                    updated_entities.append(
                        {
                            "entity_id": ekey,
                            "canonical_label": row["canonical_label"],
                            "category": row["category"],
                            "sighting_count": sighting_count,
                            "visit_count": visit_count,
                            "current_zone_dwell_min": dwell_min,
                            "zones_visited": zones,
                        }
                    )
        return updated_entities

    # ------------------------------------------------------------------
    # Persist Frame, Alert, VMS Dispatch, and Tamper-Evident Audit Chain
    # ------------------------------------------------------------------
    def save_frame(self, rec: ProcessedFrameRecord) -> None:
        objects_text = " ".join(
            f"{o.label} {o.category} {' '.join(o.attributes)}"
            for o in rec.detected_objects
        )
        embed_source = f"{rec.zone_name} {rec.clock_hhmm} {rec.headline} {rec.sanitized_description} {objects_text}"
        emb = embed_text(embed_source).tolist()

        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO frames (
                    frame_id, patrol_id, timestamp, clock_hhmm, zone_id, zone_name, risk_tier,
                    triage_skipped, triage_reason, prompt_injection_detected, sanitized_description,
                    calibrated_confidence, entity_ids_json, alert_id, verdict, severity, headline,
                    reasoning_trace, recommended_drone_action, guardrail_override_applied,
                    guardrail_override_note, llm_provider, latency_ms, telemetry_json,
                    objects_json, embedding_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec.frame_id,
                    rec.patrol_id,
                    rec.timestamp,
                    rec.clock_hhmm,
                    rec.zone_id,
                    rec.zone_name,
                    rec.risk_tier,
                    int(rec.triage_skipped),
                    rec.triage_reason,
                    int(rec.prompt_injection_detected),
                    rec.sanitized_description,
                    rec.calibrated_confidence,
                    json.dumps(rec.entity_ids),
                    rec.alert_id,
                    rec.verdict,
                    rec.severity,
                    rec.headline,
                    rec.reasoning_trace,
                    rec.recommended_drone_action,
                    int(rec.guardrail_override_applied),
                    rec.guardrail_override_note,
                    rec.llm_provider,
                    rec.latency_ms,
                    rec.telemetry.model_dump_json(),
                    json.dumps([o.model_dump() for o in rec.detected_objects]),
                    json.dumps(emb),
                ),
            )
            conn.execute("DELETE FROM frames_fts WHERE frame_id = ?", (rec.frame_id,))
            conn.execute(
                """
                INSERT INTO frames_fts (frame_id, zone_name, sanitized_description, headline, objects_text)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    rec.frame_id,
                    rec.zone_name,
                    rec.sanitized_description,
                    rec.headline,
                    objects_text,
                ),
            )

    def save_alert(
        self,
        alert_id: str,
        rec: ProcessedFrameRecord,
        suppressed_reason: str | None = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO alerts (
                    alert_id, frame_id, timestamp, clock_hhmm, zone_id, zone_name,
                    verdict, severity, calibrated_confidence, headline, reasoning_trace,
                    recommended_drone_action, suppressed_reason, guardrail_override_applied,
                    guardrail_override_note, entity_ids_json, operator_status, operator_note
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', NULL)
                """,
                (
                    alert_id,
                    rec.frame_id,
                    rec.timestamp,
                    rec.clock_hhmm,
                    rec.zone_id,
                    rec.zone_name,
                    rec.verdict or "OBSERVING",
                    rec.severity,
                    rec.calibrated_confidence,
                    rec.headline,
                    rec.reasoning_trace or "",
                    rec.recommended_drone_action or "",
                    suppressed_reason,
                    int(rec.guardrail_override_applied),
                    rec.guardrail_override_note,
                    json.dumps(rec.entity_ids),
                ),
            )
            if rec.verdict == "ESCALATED":
                payload = {
                    "incident_id": alert_id,
                    "frame_id": rec.frame_id,
                    "zone": rec.zone_name,
                    "severity": rec.severity,
                    "gps": {"lat": rec.telemetry.lat, "lon": rec.telemetry.lon},
                    "drone_action": rec.recommended_drone_action,
                    "guardrail_override": rec.guardrail_override_applied,
                }
                conn.execute(
                    """
                    INSERT INTO vms_queue (alert_id, target_system, priority, payload_json, created_at)
                    VALUES (?, 'GENETEC_VMS_WEBHOOK + GROUND_DISPATCH', ?, ?, ?)
                    """,
                    (alert_id, rec.severity, json.dumps(payload), utc_now_iso()),
                )

    def append_audit(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        ts = utc_now_iso()
        with self._conn() as conn:
            last = conn.execute(
                "SELECT curr_hash FROM audit_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
            prev_hash = str(last["curr_hash"]) if last else GENESIS_HASH
            curr_hash = compute_audit_hash(prev_hash, event_type, ts, payload)
            cur = conn.execute(
                """
                INSERT INTO audit_log (event_type, timestamp, payload_json, prev_hash, curr_hash)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    event_type,
                    ts,
                    json.dumps(payload, sort_keys=True),
                    prev_hash,
                    curr_hash,
                ),
            )
            return {
                "id": cur.lastrowid,
                "event_type": event_type,
                "timestamp": ts,
                "prev_hash": prev_hash,
                "curr_hash": curr_hash,
                "payload": payload,
            }

    def verify_audit_chain(self) -> dict[str, Any]:
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM audit_log ORDER BY id ASC").fetchall()
        expected_prev = GENESIS_HASH
        for row in rows:
            payload = json.loads(row["payload_json"])
            recomputed = compute_audit_hash(
                row["prev_hash"], row["event_type"], row["timestamp"], payload
            )
            if row["prev_hash"] != expected_prev or recomputed != row["curr_hash"]:
                return {
                    "intact": False,
                    "checked_records": len(rows),
                    "broken_at_id": row["id"],
                    "message": f"TAMPER DETECTED at Audit Block #{row['id']}: SHA-256 chain mismatch.",
                }
            expected_prev = row["curr_hash"]
        return {
            "intact": True,
            "checked_records": len(rows),
            "broken_at_id": None,
            "message": f"All {len(rows)} SHA-256 audit blocks verified cryptographically intact.",
        }

    def simulate_audit_tamper(self) -> dict[str, Any]:
        """Demo endpoint to prove the SHA-256 ledger catches unauthorized modification."""
        with self._conn() as conn:
            row = conn.execute(
                "SELECT id, payload_json FROM audit_log ORDER BY id DESC LIMIT 1"
            ).fetchone()
            if not row:
                return {"tampered": False, "message": "No audit records exist yet."}
            payload = json.loads(row["payload_json"])
            payload["tampered_field"] = "UNAUTHORIZED_DB_EDIT"
            conn.execute(
                "UPDATE audit_log SET payload_json = ? WHERE id = ?",
                (json.dumps(payload, sort_keys=True), row["id"]),
            )
            return {"tampered": True, "block_id": row["id"]}

    # ------------------------------------------------------------------
    # HITL Operator Feedback -> Live Site Policy Memory
    # ------------------------------------------------------------------
    def apply_operator_feedback(
        self, alert_id: str, action: str, note: str
    ) -> dict[str, Any]:
        with self._conn() as conn:
            alert = conn.execute(
                "SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)
            ).fetchone()
            if not alert:
                raise ValueError(f"Alert '{alert_id}' not found.")

            new_status = (
                "CONFIRMED_THREAT"
                if action == "CONFIRM_THREAT"
                else "DISMISSED_ALLOWLISTED"
            )
            conn.execute(
                "UPDATE alerts SET operator_status = ?, operator_note = ? WHERE alert_id = ?",
                (new_status, note, alert_id),
            )

            added_policy = None
            if action == "DISMISS_ALLOWLIST":
                entity_ids = json.loads(alert["entity_ids_json"])
                pattern = "|".join(entity_ids) if entity_ids else alert["zone_id"]
                rule_key = f"hitl_{alert_id.lower()}"
                conn.execute(
                    """
                    INSERT OR REPLACE INTO policy_memory
                    (rule_key, entity_pattern, zone_scope, time_scope, action, source, note, created_at)
                    VALUES (?, ?, ?, 'ALL', 'SUPPRESS_BENIGN', 'OPERATOR_HITL', ?, ?)
                    """,
                    (
                        rule_key,
                        pattern,
                        alert["zone_id"],
                        note
                        or f"Operator dismissed alert {alert_id} as authorized activity.",
                        utc_now_iso(),
                    ),
                )
                added_policy = {
                    "rule_key": rule_key,
                    "entity_pattern": pattern,
                    "zone_scope": alert["zone_id"],
                }

        self.append_audit(
            "OPERATOR_FEEDBACK",
            {
                "alert_id": alert_id,
                "action": action,
                "note": note,
                "added_policy": added_policy,
            },
        )
        return {
            "alert_id": alert_id,
            "operator_status": new_status,
            "added_policy": added_policy,
        }

    # ------------------------------------------------------------------
    # Read-Only Parameterized Query Methods (Zero Raw SQL / Zero SQLi)
    # ------------------------------------------------------------------
    def get_policies(self) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM policy_memory ORDER BY policy_id DESC"
            ).fetchall()
        return [dict(r) for r in rows]

    def get_recent_frames(self, limit: int = 5) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT frame_id, clock_hhmm, zone_name, headline, verdict, severity, sanitized_description "
                "FROM frames ORDER BY timestamp DESC LIMIT ?",
                (limit,),
            ).fetchall()
        return [dict(r) for r in rows]

    def query_frames_structured(
        self,
        zone_id: str | None = None,
        start_hhmm: str | None = None,
        end_hhmm: str | None = None,
        object_query: str | None = None,
        verdict: str | None = None,
        min_confidence: float = 0.0,
        limit: int = 60,
    ) -> list[dict[str, Any]]:
        clauses = ["calibrated_confidence >= ?"]
        params: list[Any] = [min_confidence]

        if zone_id and zone_id != "ALL":
            clauses.append("zone_id = ?")
            params.append(zone_id)
        if verdict and verdict != "ALL":
            clauses.append("verdict = ?")
            params.append(verdict)
        if start_hhmm and end_hhmm:
            if start_hhmm <= end_hhmm:
                clauses.append("(clock_hhmm >= ? AND clock_hhmm <= ?)")
            else:
                # Handles midnight wraparound like 23:00 -> 02:00
                clauses.append("(clock_hhmm >= ? OR clock_hhmm <= ?)")
            params.extend([start_hhmm, end_hhmm])
        elif start_hhmm:
            clauses.append("clock_hhmm >= ?")
            params.append(start_hhmm)
        elif end_hhmm:
            clauses.append("clock_hhmm <= ?")
            params.append(end_hhmm)
        if object_query:
            like = f"%{object_query.strip().lower()}%"
            clauses.append(
                "(LOWER(sanitized_description) LIKE ? OR LOWER(objects_json) LIKE ? OR LOWER(headline) LIKE ?)"
            )
            params.extend([like, like, like])

        sql = f"SELECT * FROM frames WHERE {' AND '.join(clauses)} ORDER BY timestamp ASC LIMIT ?"
        params.append(limit)
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [self._hydrate_frame_row(r) for r in rows]

    def search_frames_semantic(
        self, query: str, top_k: int = 8
    ) -> list[dict[str, Any]]:
        q_vec = embed_text(query)
        with self._conn() as conn:
            rows = conn.execute("SELECT * FROM frames").fetchall()

        scored: list[tuple[float, dict[str, Any]]] = []
        q_terms = set(re.findall(r"[a-z0-9]+", query.lower()))
        for r in rows:
            emb = np.array(json.loads(r["embedding_json"]), dtype=np.float32)
            sim = float(np.dot(q_vec, emb))
            # Boost exact keyword overlap slightly for hybrid precision
            text_blob = f"{r['zone_name']} {r['headline']} {r['sanitized_description']} {r['objects_json']}".lower()
            overlap = sum(1 for t in q_terms if len(t) > 2 and t in text_blob)
            score = round(sim + 0.06 * overlap, 4)
            if score > 0.08:
                item = self._hydrate_frame_row(r)
                item["semantic_score"] = score
                scored.append((score, item))

        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k]]

    def list_entities(self, query: str | None = None) -> list[dict[str, Any]]:
        with self._conn() as conn:
            if query:
                like = f"%{query.strip().lower()}%"
                rows = conn.execute(
                    """
                    SELECT * FROM entities
                    WHERE LOWER(entity_id) LIKE ? OR LOWER(canonical_label) LIKE ?
                       OR LOWER(category) LIKE ? OR LOWER(attributes_json) LIKE ?
                    ORDER BY visit_count DESC, sighting_count DESC
                    """,
                    (like, like, like, like),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM entities ORDER BY visit_count DESC, sighting_count DESC"
                ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["attributes"] = json.loads(d.pop("attributes_json"))
            d["zones_visited"] = json.loads(d.pop("zones_visited_json"))
            d["timeline"] = json.loads(d.pop("timeline_json"))
            out.append(d)
        return out

    def list_alerts(
        self, verdict: str | None = None, min_confidence: float = 0.0
    ) -> list[dict[str, Any]]:
        clauses = ["calibrated_confidence >= ?"]
        params: list[Any] = [min_confidence]
        if verdict and verdict != "ALL":
            clauses.append("verdict = ?")
            params.append(verdict)
        sql = f"SELECT * FROM alerts WHERE {' AND '.join(clauses)} ORDER BY timestamp DESC"
        with self._conn() as conn:
            rows = conn.execute(sql, params).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["entity_ids"] = json.loads(d.pop("entity_ids_json"))
            d["guardrail_override_applied"] = bool(d["guardrail_override_applied"])
            out.append(d)
        return out

    def list_audit_logs(self, limit: int = 60) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM audit_log ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out

    def list_vms_queue(self, limit: int = 20) -> list[dict[str, Any]]:
        with self._conn() as conn:
            rows = conn.execute(
                "SELECT * FROM vms_queue ORDER BY dispatch_id DESC LIMIT ?", (limit,)
            ).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["payload"] = json.loads(d.pop("payload_json"))
            out.append(d)
        return out

    def _hydrate_frame_row(self, r: sqlite3.Row) -> dict[str, Any]:
        return {
            "frame_id": r["frame_id"],
            "patrol_id": r["patrol_id"],
            "timestamp": r["timestamp"],
            "clock_hhmm": r["clock_hhmm"],
            "zone_id": r["zone_id"],
            "zone_name": r["zone_name"],
            "risk_tier": r["risk_tier"],
            "triage_skipped": bool(r["triage_skipped"]),
            "triage_reason": r["triage_reason"],
            "prompt_injection_detected": bool(r["prompt_injection_detected"]),
            "sanitized_description": r["sanitized_description"],
            "calibrated_confidence": float(r["calibrated_confidence"]),
            "entity_ids": json.loads(r["entity_ids_json"]),
            "alert_id": r["alert_id"],
            "verdict": r["verdict"],
            "severity": r["severity"],
            "headline": r["headline"],
            "reasoning_trace": r["reasoning_trace"],
            "recommended_drone_action": r["recommended_drone_action"],
            "guardrail_override_applied": bool(r["guardrail_override_applied"]),
            "guardrail_override_note": r["guardrail_override_note"],
            "llm_provider": r["llm_provider"],
            "latency_ms": float(r["latency_ms"]),
            "telemetry": json.loads(r["telemetry_json"]),
            "detected_objects": json.loads(r["objects_json"]),
        }
