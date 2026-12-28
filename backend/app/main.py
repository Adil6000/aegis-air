from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.llm_router import LLMRouter
from app.qa_agent import InvestigatorQAAgent
from app.schemas import (
    CustomEventRequest,
    OperatorFeedbackRequest,
    QueryRequest,
    SettingsUpdateRequest,
    SimulatedFrameInput,
    TelemetryPacket,
    ZoneId,
)
from app.storage import AegisStorage
from app.telemetry import ZONE_REGISTRY
from app.triage import EdgeTriageGate
from app.verifier_graph import AegisPipeline
from app.video_ingest import ingest_uploaded_media

ROOT_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = Path(__file__).resolve().parents[1] / "data"
DATASET_PATH = DATA_DIR / "patrol_24h.json"
BENCHMARK_PATH = DATA_DIR / "benchmark_results.json"
DB_PATH = DATA_DIR / "aegis_air.db"
FRONTEND_DIST = ROOT_DIR / "frontend" / "dist"

storage = AegisStorage(DB_PATH)
llm_router = LLMRouter(cache_path=DATA_DIR / "llm_cache.json")
triage_gate = EdgeTriageGate()
pipeline = AegisPipeline(storage=storage, llm_router=llm_router, triage=triage_gate)
qa_agent = InvestigatorQAAgent(storage=storage, llm=llm_router)

app = FastAPI(title="AEGIS-AIR — Autonomous Drone Security Analyst", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _auto_hydrate_if_empty() -> None:
    if DATASET_PATH.exists() and len(storage.query_frames_structured(limit=1)) == 0:
        dataset = _load_dataset()
        storage.reset_all()
        triage_gate.reset()
        storage.append_audit("AUTO_HYDRATE_BOOT", {"total_frames": len(dataset)})
        for f in dataset:
            pipeline.process_frame(f, use_live_llm=True)


def _load_dataset() -> list[SimulatedFrameInput]:
    if not DATASET_PATH.exists():
        raise HTTPException(
            status_code=500,
            detail="patrol_24h.json not found. Run generate_dataset.py.",
        )
    raw = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    return [SimulatedFrameInput(**item) for item in raw]


@app.get("/api/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "service": "AEGIS-AIR",
        "providers": llm_router.provider_status(),
        "dataset_ready": DATASET_PATH.exists(),
    }


@app.get("/api/state")
def get_state() -> dict[str, Any]:
    frames = storage.query_frames_structured(limit=200)
    alerts = storage.list_alerts(min_confidence=0.0)
    entities = storage.list_entities()
    audit_check = storage.verify_audit_chain()

    escalated = sum(1 for a in alerts if a["verdict"] == "ESCALATED")
    suppressed = sum(1 for a in alerts if a["verdict"] == "SUPPRESSED_BENIGN")
    verifying = sum(1 for a in alerts if a["verdict"] in ("OBSERVING", "VERIFYING"))
    injections_blocked = sum(1 for f in frames if f["prompt_injection_detected"])
    guardrail_overrides = sum(1 for f in frames if f["guardrail_override_applied"])

    triaged_count = sum(1 for f in frames if f["triage_skipped"])
    total_count = len(frames)
    saved_pct = round((triaged_count / total_count) * 100.0, 1) if total_count else 0.0
    tokens_saved = triaged_count * triage_gate.AVG_VLM_TOKENS_PER_FRAME
    persisted_triage_stats = {
        "frames_total": total_count,
        "frames_triaged_skipped": triaged_count,
        "frames_sent_to_agent": total_count - triaged_count,
        "llm_calls_saved_pct": saved_pct,
        "estimated_tokens_saved": tokens_saved,
        "estimated_cost_saved_usd": round(
            (tokens_saved / 1000.0) * triage_gate.EST_COST_PER_1K_TOKENS_USD, 4
        ),
    }

    return {
        "executive_summary": qa_agent.generate_one_sentence_summary(),
        "triage_stats": persisted_triage_stats,
        "counts": {
            "frames_indexed": len(frames),
            "entities_tracked": len(entities),
            "alerts_total": len(alerts),
            "escalated": escalated,
            "suppressed": suppressed,
            "observing_or_verifying": verifying,
            "injections_blocked": injections_blocked,
            "guardrail_overrides": guardrail_overrides,
        },
        "settings": {
            "confidence_threshold": pipeline.confidence_threshold,
            "detection_mode": pipeline.detection_mode,
        },
        "audit_integrity": audit_check,
        "providers": llm_router.provider_status(),
        "zones": [
            {
                "zone_id": z.zone_id,
                "name": z.name,
                "risk_tier": z.risk_tier,
                "map_x": z.map_x,
                "map_y": z.map_y,
                "curfew": f"{z.curfew_start_hour:02d}:00-{z.curfew_end_hour:02d}:00",
            }
            for z in ZONE_REGISTRY.values()
            if z.zone_id != "site_airspace"
        ],
    }


@app.post("/api/patrol/reset")
def reset_patrol() -> dict[str, Any]:
    storage.reset_all()
    triage_gate.reset()
    storage.append_audit(
        "SYSTEM_RESET", {"drone_id": "DOCK-01-M4TD", "status": "READY"}
    )
    return {"status": "reset", "frames_total": len(_load_dataset())}


@app.post("/api/patrol/run")
def run_full_patrol(use_live_llm: bool = Query(default=True)) -> dict[str, Any]:
    dataset = _load_dataset()
    storage.reset_all()
    triage_gate.reset()
    storage.append_audit(
        "PATROL_START", {"total_frames": len(dataset), "use_live_llm": use_live_llm}
    )

    records = [
        pipeline.process_frame(f, use_live_llm=use_live_llm).model_dump()
        for f in dataset
    ]
    return {
        "processed_count": len(records),
        "triage_stats": triage_gate.stats(),
        "executive_summary": qa_agent.generate_one_sentence_summary(),
        "records": records,
    }


@app.post("/api/patrol/step/{seq_index}")
def step_single_frame(
    seq_index: int, use_live_llm: bool = Query(default=True)
) -> dict[str, Any]:
    dataset = _load_dataset()
    if seq_index < 1 or seq_index > len(dataset):
        raise HTTPException(
            status_code=404, detail=f"Frame index must be between 1 and {len(dataset)}."
        )
    if seq_index == 1:
        storage.reset_all()
        triage_gate.reset()
        storage.append_audit("PATROL_STREAM_START", {"total_frames": len(dataset)})

    rec = pipeline.process_frame(dataset[seq_index - 1], use_live_llm=use_live_llm)
    return {
        "seq_index": seq_index,
        "total_frames": len(dataset),
        "record": rec.model_dump(),
        "triage_stats": triage_gate.stats(),
    }


@app.post("/api/events/inject")
def inject_custom_event(req: CustomEventRequest) -> dict[str, Any]:
    zone = ZONE_REGISTRY[req.zone_id]
    fid = f"CUS-{uuid.uuid4().hex[:4].upper()}"
    telemetry = TelemetryPacket(
        drone_id="DOCK-01-M4TD",
        patrol_id="LIVE-INJECT",
        timestamp=f"2026-12-29T{req.clock_hhmm}:00Z",
        clock_hhmm=req.clock_hhmm,
        lat=zone.lat_center,
        lon=zone.lon_center,
        altitude_m=req.altitude_m,
        gimbal_pitch_deg=-45.0,
        heading_deg=135.0,
        battery_pct=req.battery_pct,
        wind_mps=req.wind_mps,
        map_x=zone.map_x,
        map_y=zone.map_y,
    )
    frame = SimulatedFrameInput(
        frame_id=fid,
        seq_index=999,
        telemetry=telemetry,
        scene_description=req.scene_description,
        detected_objects=req.detected_objects,
        ocr_text=req.ocr_text,
    )
    rec = pipeline.process_frame(frame, use_live_llm=True)
    return {"record": rec.model_dump(), "triage_stats": triage_gate.stats()}


@app.post("/api/events/upload")
async def upload_media(
    file: UploadFile = File(...),
    zone_id: ZoneId = Form(default="main_gate"),
    clock_hhmm: str = Form(default="00:15"),
    altitude_m: float = Form(default=26.0),
    battery_pct: float = Form(default=68.0),
    wind_mps: float = Form(default=5.5),
) -> dict[str, Any]:
    raw_bytes = await file.read()
    try:
        return ingest_uploaded_media(
            filename=file.filename or "upload.jpg",
            raw_bytes=raw_bytes,
            zone_id=zone_id,
            clock_hhmm=clock_hhmm,
            altitude_m=altitude_m,
            battery_pct=battery_pct,
            wind_mps=wind_mps,
            pipeline=pipeline,
            llm_router=llm_router,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/api/frames")
def query_frames(
    zone_id: str | None = None,
    start_hhmm: str | None = None,
    end_hhmm: str | None = None,
    object_query: str | None = None,
    verdict: str | None = None,
    semantic_query: str | None = None,
    min_confidence: float = 0.0,
) -> dict[str, Any]:
    if semantic_query and semantic_query.strip():
        items = storage.search_frames_semantic(semantic_query.strip(), top_k=15)
        items = [i for i in items if i["calibrated_confidence"] >= min_confidence]
        return {"mode": "semantic_hybrid", "count": len(items), "frames": items}

    items = storage.query_frames_structured(
        zone_id=zone_id,
        start_hhmm=start_hhmm,
        end_hhmm=end_hhmm,
        object_query=object_query,
        verdict=verdict,
        min_confidence=min_confidence,
        limit=100,
    )
    return {"mode": "structured_sql", "count": len(items), "frames": items}


@app.get("/api/entities")
def get_entities(q: str | None = None) -> dict[str, Any]:
    items = storage.list_entities(query=q)
    return {"count": len(items), "entities": items}


@app.get("/api/alerts")
def get_alerts(
    verdict: str | None = None, min_confidence: float = 0.0
) -> dict[str, Any]:
    items = storage.list_alerts(verdict=verdict, min_confidence=min_confidence)
    return {"count": len(items), "alerts": items}


@app.post("/api/alerts/feedback")
def submit_feedback(req: OperatorFeedbackRequest) -> dict[str, Any]:
    try:
        return storage.apply_operator_feedback(
            req.alert_id, req.action, req.operator_note
        )
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/policies")
def get_policies() -> dict[str, Any]:
    return {"policies": storage.get_policies()}


@app.get("/api/audit")
def get_audit() -> dict[str, Any]:
    return {
        "integrity": storage.verify_audit_chain(),
        "records": storage.list_audit_logs(limit=60),
    }


@app.get("/api/audit/verify")
def verify_audit() -> dict[str, Any]:
    return storage.verify_audit_chain()


@app.post("/api/audit/tamper-demo")
def tamper_demo() -> dict[str, Any]:
    res = storage.simulate_audit_tamper()
    return {"tamper_result": res, "integrity": storage.verify_audit_chain()}


@app.get("/api/vms-queue")
def get_vms_queue() -> dict[str, Any]:
    return {"dispatches": storage.list_vms_queue()}


@app.post("/api/qa")
def ask_investigator(req: QueryRequest) -> dict[str, Any]:
    return qa_agent.answer_question(req.question)


@app.post("/api/settings")
def update_settings(req: SettingsUpdateRequest) -> dict[str, Any]:
    pipeline.confidence_threshold = req.confidence_threshold
    pipeline.detection_mode = req.detection_mode
    storage.append_audit(
        "AIR_SETTINGS_UPDATED",
        {
            "confidence_threshold": req.confidence_threshold,
            "detection_mode": req.detection_mode,
        },
    )
    return {
        "confidence_threshold": pipeline.confidence_threshold,
        "detection_mode": pipeline.detection_mode,
    }


@app.get("/api/benchmarks")
def get_benchmarks() -> dict[str, Any]:
    if BENCHMARK_PATH.exists():
        return json.loads(BENCHMARK_PATH.read_text(encoding="utf-8"))
    return {
        "ready": False,
        "message": "Run backend/eval/run_benchmarks.py to generate A/B benchmark data.",
    }


# Serve compiled React SPA in production / Docker
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="API endpoint not found")
        candidate = FRONTEND_DIST / full_path
        if candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))
