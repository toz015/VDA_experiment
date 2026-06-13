"""Shared chat backends + HF subset loader for the Who&When baselines.

Used by:
  - scripts/baseline_who_step_by_step.py
  - scripts/baseline_who_all_at_once.py
  - scripts/baseline_who_binary_search.py

Reuses Vertex auth machinery from vda/discriminator.py implicitly via the
same SDK calls. No prompt logic lives here — only transport.
"""

import time
from typing import Dict, List, Optional


class ChatModel:
    id: str

    def chat(self, prompt: str, max_tokens: int = 1024) -> str:
        raise NotImplementedError


class VertexJSONChat(ChatModel):
    """Gemini via google-genai. Free-form text output (NOT JSON mode)."""

    def __init__(self, model: str, project: str, location: str = "global",
                 temperature: float = 0.2, thinking_budget: Optional[int] = 0,
                 timeout_ms: int = 60000, max_retries: int = 8):
        self.id = f"vertex_json/{model}@T={temperature}"
        self.model_name = model
        self.temperature = temperature
        self.max_retries = max_retries

        from google import genai
        from google.genai import types as genai_types
        self._types = genai_types
        self._client = genai.Client(
            vertexai=True, project=project, location=location,
            http_options=genai_types.HttpOptions(timeout=timeout_ms),
        )
        self._tb = thinking_budget

    def chat(self, prompt: str, max_tokens: int = 1024) -> str:
        cfg_kwargs = dict(temperature=self.temperature, max_output_tokens=max_tokens)
        if self._tb is not None:
            cfg_kwargs["thinking_config"] = self._types.ThinkingConfig(thinking_budget=self._tb)
        cfg = self._types.GenerateContentConfig(**cfg_kwargs)

        last_exc = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.models.generate_content(
                    model=self.model_name, contents=prompt, config=cfg,
                )
                return resp.text or ""
            except Exception as e:
                last_exc = e
                msg = str(e).lower()
                rate = "429" in msg or "resource_exhausted" in msg or ("rate" in msg and "limit" in msg)
                wait = min(60, 8 * (2 ** min(attempt, 3))) if rate else (1.5 ** attempt)
                time.sleep(wait)
        raise last_exc


class VertexMaaSChat(ChatModel):
    """Qwen / GPT-OSS via Vertex MaaS OpenAI-compat endpoint."""

    def __init__(self, model: str, project: str, location: str = "global",
                 temperature: float = 0.2, max_retries: int = 10):
        self.id = f"vertex_maas/{model}@T={temperature}"
        self.model = model
        self.project = project
        self.location = location
        self.temperature = temperature
        self.max_retries = max_retries

        from google.auth import default as auth_default
        from google.auth.transport.requests import Request
        from openai import OpenAI
        self._auth_default = auth_default
        self._auth_request = Request
        self._OpenAI = OpenAI
        self._creds, _ = auth_default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        if not self._creds.valid:
            self._creds.refresh(self._auth_request())
        host = "aiplatform.googleapis.com" if location == "global" else f"{location}-aiplatform.googleapis.com"
        self._base_url = f"https://{host}/v1/projects/{project}/locations/{location}/endpoints/openapi"
        self._client = OpenAI(api_key=self._creds.token, base_url=self._base_url)

    def _rebuild(self):
        if not self._creds.valid:
            self._creds.refresh(self._auth_request())
        self._client = self._OpenAI(api_key=self._creds.token, base_url=self._base_url)

    def chat(self, prompt: str, max_tokens: int = 1024) -> str:
        last_exc = None
        for attempt in range(self.max_retries):
            try:
                resp = self._client.chat.completions.create(
                    model=self.model, temperature=self.temperature,
                    max_completion_tokens=max_tokens,
                    messages=[{"role": "user", "content": prompt}],
                )
                return resp.choices[0].message.content or ""
            except Exception as e:
                last_exc = e
                msg = str(e).lower()
                rate = "429" in msg or "resource_exhausted" in msg or ("rate" in msg and "limit" in msg)
                if "auth" in msg or "401" in msg or "expired" in msg:
                    try:
                        self._rebuild()
                    except Exception:
                        pass
                wait = min(60, 8 * (2 ** min(attempt, 3))) if rate else (1.5 ** attempt)
                time.sleep(wait)
        raise last_exc


def build_chat(spec: Dict) -> ChatModel:
    p = spec["provider"]
    if p == "vertex_json":
        return VertexJSONChat(
            model=spec["model"], project=spec["project"],
            location=spec.get("location", "global"),
            temperature=spec.get("temperature", 0.2),
            thinking_budget=spec.get("thinking_budget", 0),
        )
    if p == "vertex_maas":
        return VertexMaaSChat(
            model=spec["model"], project=spec["project"],
            location=spec.get("location", "global"),
            temperature=spec.get("temperature", 0.2),
        )
    raise ValueError(f"Unsupported provider for chat baseline: {p}")


def load_subset_rows(subset: str) -> List[Dict]:
    """Load HF subset, attach (trace_id, gt_step, gt_agent), filter mistake_step != None.

    Applies MISTAKE_STEP_OVERRIDES so the 3 Hand-Crafted traces whose upstream
    `mistake_step` overflows `history` (full-history indices) are scored against
    their recovered in-range step. The baselines iterate the full history, so the
    override value (a full-history index) is the correct gt_step here.
    """
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from vda_datasets.who_and_when import corrected_mistake_step

    from datasets import load_dataset
    ds = load_dataset("Kevin355/Who_and_When", subset)["train"]
    rows = []
    for tid, r in enumerate(ds):
        ms = r.get("mistake_step")
        if ms is None:
            continue
        rows.append({
            **r,
            "_trace_id": tid,
            "_gt_step": corrected_mistake_step(subset, r.get("question_ID", ""), int(ms)),
            "_gt_agent": r["mistake_agent"],
        })
    return rows
