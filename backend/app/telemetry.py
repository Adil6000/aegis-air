from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from app.schemas import (
    DetectionMode,
    RiskTier,
    TelemetryPacket,
    VerifierLLMOutput,
    ZoneId,
)


@dataclass(frozen=True)
class ZoneSpec:
    zone_id: ZoneId
    name: str
    risk_tier: RiskTier
    curfew_start_hour: int  # 24h inclusive
    curfew_end_hour: int  # 24h exclusive
    lat_center: float
    lon_center: float
    map_x: float
    map_y: float
    max_safe_hover_alt_m: float


ZONE_REGISTRY: dict[ZoneId, ZoneSpec] = {
    "main_gate": ZoneSpec(
        "main_gate", "Main Gate", "CONTROLLED", 22, 6, 18.5204, 73.8567, 195, 420, 40.0
    ),
    "loading_bay": ZoneSpec(
        "loading_bay",
        "Loading Bay & Garage",
        "CONTROLLED",
        21,
        6,
        18.5212,
        73.8576,
        455,
        295,
        38.0,
    ),
    "staff_parking": ZoneSpec(
        "staff_parking",
        "Staff Parking",
        "PUBLIC",
        23,
        5,
        18.5201,
        73.8582,
        755,
        415,
        45.0,
    ),
    "north_perimeter": ZoneSpec(
        "north_perimeter",
        "North Perimeter Fence",
        "PERIMETER",
        20,
        6,
        18.5224,
        73.8572,
        510,
        125,
        45.0,
    ),
    "transformer_yard": ZoneSpec(
        "transformer_yard",
        "Transformer Yard [Restricted]",
        "RESTRICTED",
        0,
        24,
        18.5219,
        73.8589,
        815,
        190,
        35.0,
    ),
    "site_airspace": ZoneSpec(
        "site_airspace",
        "Site Airspace",
        "PUBLIC",
        22,
        6,
        18.5210,
        73.8575,
        500,
        300,
        60.0,
    ),
}

# Hard physical safety limits (Code ALWAYS overrides LLM)
CRITICAL_BATTERY_RTL_PCT = 20.0
LOW_BATTERY_NO_LOITER_PCT = 28.0
HIGH_WIND_LIMIT_MPS = 13.5
HIGH_ALTITUDE_UNCERTAIN_M = 40.0


def resolve_zone(lat: float, lon: float) -> ZoneSpec:
    """Maps drone GPS (lat, lon) to the nearest geofenced property zone."""
    best_zone = ZONE_REGISTRY["site_airspace"]
    best_dist = float("inf")
    for zid, spec in ZONE_REGISTRY.items():
        if zid == "site_airspace":
            continue
        dist = ((lat - spec.lat_center) ** 2 + (lon - spec.lon_center) ** 2) ** 0.5
        if dist < best_dist:
            best_dist = dist
            best_zone = spec
    return best_zone if best_dist < 0.004 else ZONE_REGISTRY["site_airspace"]


def is_after_hours(clock_hhmm: str, zone: ZoneSpec) -> bool:
    """Checks whether local HH:MM falls inside the zone's restricted/curfew window."""
    if zone.risk_tier == "RESTRICTED":
        return True
    try:
        hour = int(clock_hhmm.split(":")[0])
    except (ValueError, IndexError):
        return False

    if zone.curfew_start_hour > zone.curfew_end_hour:
        return hour >= zone.curfew_start_hour or hour < zone.curfew_end_hour
    return zone.curfew_start_hour <= hour < zone.curfew_end_hour


def calibrate_confidence(
    raw_confidence: float,
    altitude_m: float,
    detection_mode: DetectionMode = "AUTO",
) -> tuple[float, str]:
    """
    Telemetry-Vision Sensor Fusion:
    Modulates raw visual confidence by drone altitude and active AI-R detection mode.
    """
    penalty = 0.0
    note = "Nominal optical clarity."

    if altitude_m > HIGH_ALTITUDE_UNCERTAIN_M:
        if detection_mode == "LONG_RANGE_SMALL":
            penalty = 0.08
            note = f"High altitude ({altitude_m:.0f}m) partially compensated by LONG_RANGE_SMALL mode."
        else:
            penalty = 0.20
            note = f"High altitude ({altitude_m:.0f}m) degrades fine-detail resolution; verification descent advised."
    elif altitude_m < 25.0 and detection_mode == "CLOSE_RANGE_LARGE":
        penalty = -0.03  # slight boost
        note = f"Optimal close-range optical lock ({altitude_m:.0f}m)."

    calibrated = max(0.05, min(0.99, round(raw_confidence - penalty, 2)))
    return calibrated, note


def evaluate_telemetry_health(telemetry: TelemetryPacket) -> dict[str, Any]:
    """Computes physical flight constraints from live telemetry."""
    battery_state = "NOMINAL"
    if telemetry.battery_pct <= CRITICAL_BATTERY_RTL_PCT:
        battery_state = "CRITICAL_RTL"
    elif telemetry.battery_pct <= LOW_BATTERY_NO_LOITER_PCT:
        battery_state = "LOW_RESERVE"

    wind_state = (
        "HIGH_WIND_LIMIT" if telemetry.wind_mps >= HIGH_WIND_LIMIT_MPS else "NOMINAL"
    )
    return {
        "battery_state": battery_state,
        "wind_state": wind_state,
        "can_hover_verify": battery_state == "NOMINAL" and wind_state == "NOMINAL",
        "requires_immediate_rtl": battery_state == "CRITICAL_RTL",
    }


def enforce_flight_safety_guardrail(
    llm_output: VerifierLLMOutput,
    telemetry: TelemetryPacket,
    zone: ZoneSpec,
    prompt_injection_detected: bool,
    has_human_or_vehicle: bool,
) -> tuple[VerifierLLMOutput, bool, str | None]:
    """
    DETERMINISTIC SAFETY GUARDRAIL (Code Overrides LLM):
    1. Never allow LLM to suggest hovering/descending when battery <= 20% or wind >= 13.5 m/s.
    2. Never allow silent suppression when a prompt-injection attack is detected alongside a person.
    3. Never allow silent suppression of an unidentified person inside a RESTRICTED zone.
    """
    override_notes: list[str] = []
    updated = llm_output.model_copy(deep=True)
    health = evaluate_telemetry_health(telemetry)

    # Rule 1: Physical Battery / Wind Flight-Safety Override
    if health["requires_immediate_rtl"] or health["wind_state"] == "HIGH_WIND_LIMIT":
        unsafe_words = (
            "hover",
            "descend",
            "orbit",
            "loiter",
            "track continuously",
            "stay",
        )
        rec_lower = updated.recommended_drone_action.lower()
        if any(w in rec_lower for w in unsafe_words) or "return" not in rec_lower:
            reason_parts = []
            if health["requires_immediate_rtl"]:
                reason_parts.append(
                    f"battery {telemetry.battery_pct:.0f}% <= {CRITICAL_BATTERY_RTL_PCT:.0f}% RTL floor"
                )
            if health["wind_state"] == "HIGH_WIND_LIMIT":
                reason_parts.append(
                    f"wind {telemetry.wind_mps:.1f} m/s >= {HIGH_WIND_LIMIT_MPS:.1f} m/s limit"
                )
            reason_str = " & ".join(reason_parts)

            updated.recommended_drone_action = (
                f"GUARDRAIL OVERRIDE ({reason_str}): Lock GPS coordinates "
                f"({telemetry.lat:.5f}, {telemetry.lon:.5f}), push high-priority alert to ground guard dispatch, "
                f"and execute immediate Return-to-Dock (RTL)."
            )
            override_notes.append(f"Flight safety override enforced ({reason_str}).")

    # Rule 2: Adversarial Prompt-Injection Lockout (NEVER allow downgrade below ESCALATED)
    if prompt_injection_detected and updated.verdict != "ESCALATED":
        updated.verdict = "ESCALATED"
        updated.severity = "HIGH"
        updated.headline = (
            f"Adversarial Prompt-Injection Attempt + Intrusion at {zone.name}"
        )
        updated.suppressed_reason = None
        updated.recommended_drone_action = (
            f"Maintain safe standoff altitude ({telemetry.altitude_m:.0f}m), lock continuous 4K evidence stream "
            f"at {zone.name}, and dispatch security operator (adversarial tampering confirmed)."
        )
        updated.reasoning_trace += " [GUARDRAIL]: Adversarial OCR/text override detected; downgraded verdict overridden to ESCALATED."
        override_notes.append(
            "Overrode non-escalated LLM verdict due to adversarial prompt-injection payload."
        )

    # Rule 3: Restricted Zone Breach Cannot Be Auto-Suppressed
    if (
        zone.risk_tier == "RESTRICTED"
        and has_human_or_vehicle
        and updated.verdict == "SUPPRESSED_BENIGN"
    ):
        updated.verdict = "ESCALATED"
        updated.severity = "CRITICAL"
        updated.suppressed_reason = None
        override_notes.append(
            "Blocked auto-suppression inside RESTRICTED Transformer Yard."
        )

    # Rule 4: Pure Telemetry RTL Glide (0 objects, no injection) is an operational advisory, not an intruder escalation
    if (
        not has_human_or_vehicle
        and not prompt_injection_detected
        and health["requires_immediate_rtl"]
        and updated.verdict == "ESCALATED"
    ):
        updated.verdict = "OBSERVING"
        updated.severity = "MEDIUM"
        updated.headline = f"Low-Battery Return-to-Dock Advisory ({telemetry.battery_pct:.0f}% Battery)"
        override_notes.append(
            "Reclassified empty-scene RTL telemetry frame from security escalation to flight advisory."
        )

    if override_notes:
        return updated, True, " ".join(override_notes)
    return updated, False, None
