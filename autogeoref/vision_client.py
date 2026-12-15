"""Cached Groq image requests shared by the notebook and batch processor."""
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import time

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage


def extract_json(text):
    decoder = json.JSONDecoder()
    for index, char in enumerate(str(text)):
        if char == "{":
            try:
                value, _ = decoder.raw_decode(str(text)[index:])
                if isinstance(value, dict):
                    return value
            except json.JSONDecodeError:
                pass
    raise ValueError("Vision response does not contain a JSON object")


class VisionQuotaError(RuntimeError):
    """A daily quota cannot be solved by retrying every few seconds."""
    status_code = 429


def retry_seconds(text, fallback=30):
    match = re.search(r"try again in\s+(?:(\d+(?:\.\d+)?)h)?(?:(\d+(?:\.\d+)?)m)?(?:(\d+(?:\.\d+)?)s)?", text, re.I)
    if match and any(match.groups()):
        return sum(float(v or 0)*factor for v, factor in zip(match.groups(), (3600, 60, 1)))
    return fallback


class GroqVision:
    def __init__(self, project_root, cache_dir, min_interval=23):
        load_dotenv(Path(project_root)/".env", override=False)
        key = os.getenv("VISION_API_KEY", os.getenv("GROQ_API_KEY", "")).strip()
        if not key:
            raise ValueError("GROQ_API_KEY is missing from project .env")
        self.model = os.getenv("VISION_MODEL", os.getenv("GROQ_MODEL", "qwen/qwen3.8-27b"))
        self.base_url = os.getenv("VISION_BASE_URL", os.getenv("GROQ_BASE_URL", "https://api.groq.com/openai/v1"))
        self.llm = ChatOpenAI(model=self.model, api_key=key,
                             base_url=self.base_url,
                             temperature=0, timeout=120, max_retries=1)
        self.cache_dir = Path(cache_dir); self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.interval = min_interval
        self.last_call = 0
        self.output_limit = int(os.getenv("GROQ_MAX_OUTPUT_TOKENS", "950"))
        self.quota_path = self.cache_dir/("quota_"+hashlib.sha256((key+self.model).encode()).hexdigest()[:24]+".json")

    def __call__(self, image, prompt, max_new_tokens=5000):
        image = image.convert("RGB").copy()
        image.thumbnail((1600, 1600))
        buffer = io.BytesIO(); image.save(buffer, "JPEG", quality=93)
        encoded = buffer.getvalue()
        signature = hashlib.sha256(encoded+json.dumps([prompt, self.model, getattr(self, 'base_url', ''), max_new_tokens]).encode()).hexdigest()
        path = self.cache_dir/(signature+".json")
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))["response"]
        if self.quota_path.is_file():
            remaining = json.loads(self.quota_path.read_text())["retry_at"]-time.time()
            if remaining > 0:
                raise VisionQuotaError(f"Groq quota cooldown: retry after approximately {math.ceil(remaining)} seconds; cached replies are still usable.")
        for attempt in range(5):
            delay = max(0, self.interval-(time.monotonic()-self.last_call))
            if delay:
                time.sleep(delay)
            self.last_call = time.monotonic()
            message = HumanMessage(content=[{"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"+base64.b64encode(encoded).decode()}}])
            try:
                response = self.llm.invoke([message], max_tokens=min(max_new_tokens, self.output_limit)).content
                if isinstance(response, list):
                    response = "\n".join(v["text"] for v in response if isinstance(v, dict) and v.get("type") == "text")
                response = str(response)
                # Never cache a cut-off/invalid JSON response as a success.
                extract_json(response)
                path.write_text(json.dumps({"model": self.model, "response": response}, ensure_ascii=False), encoding="utf-8")
                return response
            except Exception as exc:
                if getattr(exc, "status_code", None) != 429 or attempt == 4:
                    raise
                if "request too large" in str(exc).casefold():
                    # Waiting cannot fix a permanently oversized request.
                    raise
                delay = retry_seconds(str(exc))
                if "tokens per day" in str(exc).casefold() or delay > 120:
                    self.quota_path.write_text(json.dumps({"retry_at": time.time()+delay+2}))
                    raise VisionQuotaError(f"Groq daily quota reached; retry after approximately {math.ceil(delay)} seconds. Successful responses are cached.") from exc
                delay = min(60, max(5, delay+1))
                print(f"Groq token allowance: retry in {delay:.0f}s", flush=True)
                time.sleep(delay)
