import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai
from groq import Groq

load_dotenv(Path(__file__).resolve().parents[2] / ".env")


def test_gemini():
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key or "PASTE_" in api_key:
        print("[FAIL] GEMINI_API_KEY missing in .env")
        return
    client = genai.Client(api_key=api_key)
    for model in [
        os.getenv("GEMINI_PRIMARY_MODEL", "gemini-helium"),
        os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite"),
    ]:
        try:
            resp = client.models.generate_content(
                model=model,
                contents="Reply with exactly: GEMINI_OK",
            )
            print(f"[PASS] Gemini ({model}): {(resp.text or '').strip()}")
            return
        except Exception as e:
            print(f"[WARN] Gemini ({model}) failed: {e}")


def test_groq():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key or "PASTE_" in api_key:
        print("[FAIL] GROQ_API_KEY missing in .env")
        return
    client = Groq(api_key=api_key)
    for model in [
        os.getenv("GROQ_PRIMARY_MODEL", "openai/gpt-oss-120b"),
        os.getenv("GROQ_FALLBACK_MODEL", "openai/gpt-oss-20b"),
    ]:
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[{"role": "user", "content": "Reply with exactly: GROQ_OK"}],
                max_tokens=20,
            )
            content = (resp.choices[0].message.content or "").strip()
            print(f"[PASS] Groq ({model}): {content}")
            return
        except Exception as e:
            print(f"[WARN] Groq ({model}) failed: {e}")


if __name__ == "__main__":
    test_gemini()
    test_groq()
