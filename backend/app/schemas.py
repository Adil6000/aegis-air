from __future__ import annotations
from typing import Literal, Optional
from pydantic import BaseModel, Field, ConfigDict

ZoneId = Literal[
    "main_gate",
    "loading_bay",
    "north_perimeter",
    "transformer_yard",
    "staff_parking",
    "site_airspace",
]

RiskTier = Literal["PUBLIC", "CONTROLLED", "PERIMETER", "RESTRICTED"]
AlertStatus = Literal["OBSERVING", "VERIFYING", "ESCALATED", "SUPPRESSED_BENIGN"]
Severity = Literal["INFO", "LOW", "MEDIUM", "HIGH", "CRITICAL"]
DetectionMode = Literal["CLOSE_RANGE_LARGE", "LONG_RANGE_SMALL", "AUTO"]


class TelemetryPacket(BaseModel):
    model_config = ConfigDict(extra="forbid")

    drone_id: str = Field(default="DOCK-01-M4TD")
    patrol_id: str
    timestamp: str = Field(description="ISO-8601 timestamp e.g. 2026-12-28T00:01:00Z")
    clock_hhmm: str = Field(description="24h local time HH:MM")
    lat: float
    lon: float
    altitude_m: float = Field(ge=0.0, le=120.0)
    gimbal_pitch_deg: float = Field(ge=-90.0, le=15.0)
    heading_deg: float = Field(ge=0.0, le=360.0)
    battery_pct: float = Field(ge=0.0, le=100.0)
    wind_mps: float = Field(ge=0.0, le=35.0)
    map_x: float = Field(ge=0.0, le=1000.0, description="Isometric SVG blueprint X")
    map_y: float = Field(ge=0.0, le=600.0, description="Isometric SVG blueprint Y")


class DetectedObject(BaseModel):
    label: str
    category: Literal["vehicle", "person", "animal", "environment", "anomaly"]
    attributes: list[str] = Field(default_factory=list)
    raw_confidence: float = Field(ge=0.0, le=1.0)
    canonical_hint: Optional[str] = None


class SimulatedFrameInput(BaseModel):
    frame_id: str
    seq_index: int
    telemetry: TelemetryPacket
    scene_description: str
    detected_objects: list[DetectedObject] = Field(default_factory=list)
    ocr_text: Optional[str] = None
    image_ref: Optional[str] = None
    # Benchmark-only metadata (NEVER passed to the agent at inference time)
    eval_ground_truth: Optional[
        Literal["TRUE_THREAT", "FALSE_ALARM_TRAP", "NORMAL_ROUTINE"]
    ] = None
    eval_scenario_tag: Optional[str] = None


class VerifierLLMOutput(BaseModel):
    verdict: AlertStatus
    severity: Severity
    calibrated_confidence: float = Field(ge=0.0, le=1.0)
    headline: str = Field(max_length=120)
    reasoning_trace: str
    recommended_drone_action: str
    suppressed_reason: Optional[str] = None


class ProcessedFrameRecord(BaseModel):
    frame_id: str
    patrol_id: str
    timestamp: str
    clock_hhmm: str
    zone_id: ZoneId
    zone_name: str
    risk_tier: RiskTier
    triage_skipped: bool
    triage_reason: str
    prompt_injection_detected: bool
    sanitized_description: str
    calibrated_confidence: float
    entity_ids: list[str] = Field(default_factory=list)
    alert_id: Optional[str] = None
    verdict: Optional[AlertStatus] = None
    severity: Severity = "INFO"
    headline: str
    reasoning_trace: Optional[str] = None
    recommended_drone_action: Optional[str] = None
    guardrail_override_applied: bool = False
    guardrail_override_note: Optional[str] = None
    llm_provider: str = "NONE_TRIAGED"
    latency_ms: float = 0.0
    telemetry: TelemetryPacket
    detected_objects: list[DetectedObject] = Field(default_factory=list)


class CustomEventRequest(BaseModel):
    zone_id: ZoneId
    clock_hhmm: str = Field(default="00:15")
    altitude_m: float = Field(default=28.0, ge=5.0, le=100.0)
    battery_pct: float = Field(default=72.0, ge=5.0, le=100.0)
    wind_mps: float = Field(default=5.0, ge=0.0, le=30.0)
    scene_description: str = Field(min_length=5, max_length=600)
    ocr_text: Optional[str] = Field(default=None, max_length=300)
    detected_objects: list[DetectedObject] = Field(default_factory=list)


class OperatorFeedbackRequest(BaseModel):
    alert_id: str
    action: Literal["CONFIRM_THREAT", "DISMISS_ALLOWLIST"]
    operator_note: str = Field(default="", max_length=300)


class QueryRequest(BaseModel):
    question: str = Field(min_length=2, max_length=400)


class SettingsUpdateRequest(BaseModel):
    confidence_threshold: float = Field(default=0.60, ge=0.20, le=0.95)
    detection_mode: DetectionMode = "AUTO"
