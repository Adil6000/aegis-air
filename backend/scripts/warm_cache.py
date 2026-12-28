import json
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND_DIR))

from app.llm_router import LLMRouter
from app.schemas import SimulatedFrameInput
from app.storage import AegisStorage
from app.triage import EdgeTriageGate
from app.verifier_graph import AegisPipeline

DATA_DIR = BACKEND_DIR / "data"
dataset = [
    SimulatedFrameInput(**r)
    for r in json.loads((DATA_DIR / "patrol_24h.json").read_text(encoding="utf-8"))
]

storage = AegisStorage(DATA_DIR / "aegis_air.db")
storage.reset_all()
triage = EdgeTriageGate()
llm = LLMRouter(cache_path=DATA_DIR / "llm_cache.json")
pipeline = AegisPipeline(storage=storage, llm_router=llm, triage=triage)

for i, frame in enumerate(dataset, start=1):
    rec = pipeline.process_frame(frame, use_live_llm=True)
    if not rec.triage_skipped:
        print(
            f"[{i:02d}/60] {rec.frame_id} | {rec.clock_hhmm} | "
            f"{(rec.verdict or 'NONE'):<17} | {rec.llm_provider} | {rec.latency_ms:.0f}ms"
        )

print("\n[DONE] Triage Stats:", triage.stats())
