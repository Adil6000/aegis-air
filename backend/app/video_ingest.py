from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from app.llm_router import LLMRouter
from app.schemas import SimulatedFrameInput, TelemetryPacket, ZoneId
from app.security import validate_upload_bytes
from app.telemetry import ZONE_REGISTRY
from app.verifier_graph import AegisPipeline


def extract_mp4_keyframes(
    video_bytes: bytes, max_keyframes: int = 4
) -> list[tuple[int, bytes]]:
    """
    Uses OpenCV scene-change delta detection to pull up to `max_keyframes`
    salient JPEG frames from an uploaded MP4 clip (skipping redundant static frames).
    """
    keyframes: list[tuple[int, bytes]] = []
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tmp:
        tmp.write(video_bytes)
        tmp_path = Path(tmp.name)

    try:
        cap = cv2.VideoCapture(str(tmp_path))
        fps = max(1.0, cap.get(cv2.CAP_PROP_FPS) or 24.0)
        sample_step = max(1, int(fps))  # sample 1 frame per second
        prev_gray = None
        frame_idx = 0

        while cap.isOpened() and len(keyframes) < max_keyframes:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % sample_step == 0:
                small = cv2.resize(frame, (320, 180))
                gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
                is_salient = prev_gray is None
                if prev_gray is not None:
                    diff = float(np.mean(cv2.absdiff(prev_gray, gray)))
                    if diff >= 12.0:
                        is_salient = True
                if is_salient:
                    ok_enc, buf = cv2.imencode(
                        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 82]
                    )
                    if ok_enc:
                        keyframes.append((int(frame_idx / fps), buf.tobytes()))
                        prev_gray = gray
            frame_idx += 1
        cap.release()
    finally:
        tmp_path.unlink(missing_ok=True)
    return keyframes


def ingest_uploaded_media(
    filename: str,
    raw_bytes: bytes,
    zone_id: ZoneId,
    clock_hhmm: str,
    altitude_m: float,
    battery_pct: float,
    wind_mps: float,
    pipeline: AegisPipeline,
    llm_router: LLMRouter,
) -> dict[str, Any]:
    is_valid, media_type, msg = validate_upload_bytes(filename, raw_bytes)
    if not is_valid:
        raise ValueError(msg)

    zone = ZONE_REGISTRY[zone_id]
    frames_to_analyze: list[tuple[int, bytes, str]] = []

    if media_type == "video/mp4":
        kfs = extract_mp4_keyframes(raw_bytes, max_keyframes=4)
        if not kfs:
            raise ValueError("Could not extract valid frames from MP4 video.")
        frames_to_analyze = [(sec, b, "image/jpeg") for sec, b in kfs]
    else:
        frames_to_analyze = [(0, raw_bytes, media_type)]

    processed_records = []
    for idx, (offset_sec, img_bytes, mime) in enumerate(frames_to_analyze, start=1):
        desc, objs, ocr, vision_provider = llm_router.analyze_image_bytes(
            img_bytes, mime
        )
        fid = f"UPL-{abs(hash((filename, offset_sec, idx))) % 9000 + 1000}"
        telemetry = TelemetryPacket(
            drone_id="DOCK-01-M4TD",
            patrol_id="LIVE-UPLOAD",
            timestamp=f"2026-12-29T{clock_hhmm}:{offset_sec % 60:02d}Z",
            clock_hhmm=clock_hhmm,
            lat=zone.lat_center,
            lon=zone.lon_center,
            altitude_m=altitude_m,
            gimbal_pitch_deg=-45.0,
            heading_deg=90.0,
            battery_pct=battery_pct,
            wind_mps=wind_mps,
            map_x=zone.map_x,
            map_y=zone.map_y,
        )
        sim_frame = SimulatedFrameInput(
            frame_id=fid,
            seq_index=900 + idx,
            telemetry=telemetry,
            scene_description=f"[{vision_provider}] {desc}",
            detected_objects=objs,
            ocr_text=ocr,
            image_ref=filename,
        )
        rec = pipeline.process_frame(sim_frame, use_live_llm=True)
        processed_records.append(rec.model_dump())

    return {
        "filename": filename,
        "media_type": media_type,
        "keyframes_analyzed": len(processed_records),
        "records": processed_records,
    }
