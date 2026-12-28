# Feature Spec: AEGIS-AIR — Autonomous Drone Security Analyst Agent

## 1. Value to a Property Owner
Industrial and commercial sites using docked drones generate hours of aerial footage and telemetry daily. Passive recording only helps after a loss occurs, while naive motion alerts flood operators with false alarms (stray animals, wind, authorized staff).

**AEGIS-AIR** transforms a docked patrol drone into a 24/7 autonomous security analyst that:
1. Cuts false-alarm fatigue by verifying anomalies across multiple frames, entity visit history, and site curfew policies before escalating.
2. Reduces compute and bandwidth costs through a tiered edge-triage gate that skips static empty frames while preserving full telemetry audit trails.
3. Recommends safe, drone-native flight actions (e.g., altitude descent for low-confidence targets, or forced Return-to-Dock + ground dispatch on low battery) rather than passive bounding boxes.

## 2. Core Requirements
1. **Telemetry-Fused Perception & Multi-Frame Verification:** Fuse GPS geofencing, altitude, wind, and battery telemetry with visual detections; escalate threats only after stateful verification (`OBSERVING -> VERIFYING -> ESCALATED | SUPPRESSED_BENIGN`) bounded by deterministic flight-safety guardrails.
2. **Hybrid Spatio-Temporal Index & Cross-Patrol Entity Memory:** Index every patrol frame by timestamp, geofence zone, canonicalized entity (tracking repeat visits and dwell duration across 24 hours), full-text SQL filters, and semantic embeddings.
3. **Investigator Q&A, HITL Policy Memory & Tamper-Evident Audit:** Answer natural-language follow-up queries with clickable frame citations, allow operators to dismiss/allowlist benign recurring activity dynamically, and log every decision in a SHA-256 hash-chained audit ledger.

## 3. Hidden Assumptions Questioned
- *Assumption 1: Run a VLM on every frame.* -> Unscalable. Solved with a Stage-1 delta triage gate.
- *Assumption 2: A drone is a floating CCTV camera.* -> False. Altitude changes detection certainty, and battery/wind constrain whether the drone can loiter to verify.
- *Assumption 3: Vector-only RAG handles security Q&A.* -> Fails exact counting ("entered twice today") and time-window queries. Solved via a Hybrid SQL + Entity Memory Graph + Semantic index.
- *Assumption 4: Trust LLM action recommendations blindly.* -> Dangerous in physical AI. Solved with a deterministic Python flight-safety guardrail that overrides unsafe LLM commands.