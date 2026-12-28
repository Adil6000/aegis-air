from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from dotenv import load_dotenv

from app.schemas import DetectedObject, VerifierLLMOutput

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def _extract_json_block(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(
            r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE | re.DOTALL
        ).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        text = text[start : end + 1]
    return json.loads(text)


class LLMRouter:
    def __init__(self, cache_path: Path | None = None) -> None:
        self.gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        self.groq_key = (os.getenv("GROQ_API_KEY") or "").strip()
        self.gemini_models = [
            os.getenv("GEMINI_PRIMARY_MODEL", "gemini-3.8-flash"),
            os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite"),
        ]
        self.groq_models = [
            os.getenv("GROQ_PRIMARY_MODEL", "openai/gpt-oss-120b"),
            os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b"),
        ]
        self.cache_path = cache_path or (
            Path(__file__).resolve().parents[1] / "data" / "llm_cache.json"
        )
        self._cache: dict[str, Any] = self._load_cache()

        self._gemini_client = None
        self._groq_client = None
        if self.gemini_key and "PASTE_" not in self.gemini_key:
            try:
                from google import genai

                self._gemini_client = genai.Client(api_key=self.gemini_key)
            except Exception:
                self._gemini_client = None

        if self.groq_key and "PASTE_" not in self.groq_key:
            try:
                from groq import Groq

                self._groq_client = Groq(api_key=self.groq_key)
            except Exception:
                self._groq_client = None

    def _load_cache(self) -> dict[str, Any]:
        if self.cache_path.exists():
            try:
                return json.loads(self.cache_path.read_text(encoding="utf-8"))
            except Exception:
                return {}
        return {}

    def _save_cache(self) -> None:
        try:
            self.cache_path.parent.mkdir(parents=True, exist_ok=True)
            self.cache_path.write_text(
                json.dumps(self._cache, indent=2), encoding="utf-8"
            )
        except Exception:
            pass

    def provider_status(self) -> dict[str, bool]:
        return {
            "gemini_configured": self._gemini_client is not None,
            "groq_configured": self._groq_client is not None,
            "deterministic_fallback": True,
        }

    # ------------------------------------------------------------------
    # 1. Structured JSON Completion (Gemini -> Groq -> None)
    # ------------------------------------------------------------------
    def complete_json(
        self,
        system_prompt: str,
        user_prompt: str,
        cache_key: str | None = None,
        use_live_llm: bool = True,
    ) -> tuple[dict[str, Any] | None, str]:
        ck = None
        if cache_key:
            ck = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()[:24]
            if ck in self._cache:
                cached = self._cache[ck]
                return cached["data"], f"{cached['provider']} (cached)"

        if not use_live_llm:
            return None, "DETERMINISTIC_FAST"

        # Try Gemini first
        if self._gemini_client is not None:
            from google.genai import types

            for model in self.gemini_models:
                try:
                    resp = self._gemini_client.models.generate_content(
                        model=model,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            response_mime_type="application/json",
                            temperature=0.1,
                            max_output_tokens=700,
                        ),
                    )
                    parsed = _extract_json_block(resp.text or "")
                    if ck:
                        self._cache[ck] = {
                            "data": parsed,
                            "provider": f"gemini:{model}",
                        }
                        self._save_cache()
                    return parsed, f"gemini:{model}"
                except Exception:
                    continue

        # Failover to Groq
        if self._groq_client is not None:
            for model in self.groq_models:
                try:
                    kwargs: dict[str, Any] = {
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "response_format": {"type": "json_object"},
                        "temperature": 0.1,
                        "max_completion_tokens": 1024,
                    }
                    if "gpt-oss" in model:
                        kwargs["reasoning_effort"] = "low"
                        kwargs["include_reasoning"] = False

                    resp = self._groq_client.chat.completions.create(**kwargs)
                    content = (resp.choices[0].message.content or "").strip()
                    if not content:
                        continue
                    parsed = _extract_json_block(content)
                    if ck:
                        self._cache[ck] = {"data": parsed, "provider": f"groq:{model}"}
                        self._save_cache()
                    return parsed, f"groq:{model}"
                except Exception:
                    continue

        return None, "DETERMINISTIC_FALLBACK"

    # ------------------------------------------------------------------
    # 2. Natural-Language Text Completion (Q&A + Executive Summary)
    # ------------------------------------------------------------------
    def complete_text(
        self,
        system_prompt: str,
        user_prompt: str,
        max_tokens: int = 512,
    ) -> tuple[str | None, str]:
        if self._gemini_client is not None:
            from google.genai import types

            for model in self.gemini_models:
                try:
                    resp = self._gemini_client.models.generate_content(
                        model=model,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=0.2,
                            max_output_tokens=max_tokens,
                        ),
                    )
                    text = (resp.text or "").strip()
                    if text:
                        return text, f"gemini:{model}"
                except Exception:
                    continue

        if self._groq_client is not None:
            for model in self.groq_models:
                try:
                    kwargs: dict[str, Any] = {
                        "model": model,
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": user_prompt},
                        ],
                        "temperature": 0.2,
                        "max_completion_tokens": max(768, max_tokens),
                    }
                    if "gpt-oss" in model:
                        kwargs["reasoning_effort"] = "low"
                        kwargs["include_reasoning"] = False
                    resp = self._groq_client.chat.completions.create(**kwargs)
                    text = (resp.choices[0].message.content or "").strip()
                    if text:
                        return text, f"groq:{model}"
                except Exception:
                    continue

        return None, "DETERMINISTIC_FALLBACK"

    # ------------------------------------------------------------------
    # 3. Multimodal Vision Analysis for Real Uploaded Images / Keyframes
    # ------------------------------------------------------------------
    def analyze_image_bytes(
        self,
        image_bytes: bytes,
        mime_type: str = "image/jpeg",
    ) -> tuple[str, list[DetectedObject], str | None, str]:
        """
        Uses Gemini Vision when configured to extract real objects, scene description,
        and any visible text/OCR. Falls back to OpenCV computer-vision scene descriptor
        if Gemini key is absent or rate-limited.
        """
        if self._gemini_client is not None:
            from google.genai import types

            prompt = (
                "You are an aerial drone security perception module. Analyze this surveillance frame "
                "and return STRICT JSON with keys: "
                '{"scene_description": "concise factual description", '
                '"ocr_text": null or string of visible text/signs, '
                '"detected_objects": [{"label": "e.g. White Pickup Truck", '
                '"category": "vehicle|person|animal|environment|anomaly", '
                '"attributes": ["attr1", "attr2"], "raw_confidence": 0.88, '
                '"canonical_hint": "snake_case_id"}]}.'
            )
            for model in self.gemini_models:
                try:
                    resp = self._gemini_client.models.generate_content(
                        model=model,
                        contents=[
                            prompt,
                            types.Part.from_bytes(
                                data=image_bytes, mime_type=mime_type
                            ),
                        ],
                        config=types.GenerateContentConfig(
                            response_mime_type="application/json",
                            temperature=0.1,
                            max_output_tokens=600,
                        ),
                    )
                    data = _extract_json_block(resp.text or "")
                    objs = [
                        DetectedObject(**o) for o in data.get("detected_objects", [])
                    ]
                    return (
                        str(
                            data.get(
                                "scene_description", "Uploaded aerial frame analyzed."
                            )
                        ),
                        objs,
                        data.get("ocr_text"),
                        f"gemini-vision:{model}",
                    )
                except Exception:
                    continue

        # Local OpenCV fallback (zero crash even without Gemini key)
        arr = np.frombuffer(image_bytes, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return (
                "Uploaded visual frame received (local decoder fallback).",
                [
                    DetectedObject(
                        label="Unverified Visual Target",
                        category="anomaly",
                        raw_confidence=0.68,
                    )
                ],
                None,
                "opencv:local_fallback",
            )

        h, w = img.shape[:2]
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_luma = float(np.mean(gray))
        edges = cv2.Canny(gray, 80, 180)
        edge_density = float(np.mean(edges > 0))
        lighting = (
            "low-light night scene" if mean_luma < 75 else "daylight/illuminated scene"
        )
        desc = (
            f"Uploaded {w}x{h} aerial frame ({lighting}, edge complexity {edge_density:.2f}). "
            "Local OpenCV heuristic flagged salient visual region for security verification."
        )
        objs = [
            DetectedObject(
                label="Salient Visual Activity (Uploaded Frame)",
                category="anomaly",
                attributes=[lighting.replace(" ", "_"), f"{w}x{h}"],
                raw_confidence=0.76,
                canonical_hint="uploaded_visual_target",
            )
        ]
        return desc, objs, None, "opencv:local_fallback"
