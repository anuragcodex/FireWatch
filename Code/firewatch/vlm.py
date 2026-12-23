"""Stage 2: vision-language 'second opinion' on Stage-1 candidates.

Modes
    single : the VLM sees only the current frame with the candidate box      (E4, SmokeBench-style baseline)
    pair   : the VLM sees a BEFORE | NOW composite (camera memory vs. now)   (E5, ours)
Optional weather text is appended to the prompt (E5 +weather).

Backends
    qwen : Qwen2.5-VL via Hugging Face transformers (default 7B, Apache-2.0)
    mock : deterministic stand-in for tests / CPU dry runs
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from PIL import Image

LABELS = ("smoke", "cloud", "fog", "dust", "haze", "other")

PROMPT_SINGLE = (
    "You are checking a wildfire camera alert. The image is from a fixed mountain-top camera. "
    "The orange box marks the region an automatic detector flagged.\n"
    "Is the content of the box wildfire smoke, or a lookalike?\n"
    "{weather}"
    "Answer ONLY with JSON: {{\"label\": one of {labels}, \"confidence\": 0-1, \"reason\": \"one short sentence\"}}"
)

PROMPT_PAIR = (
    "You are checking a wildfire camera alert from a fixed mountain-top camera.\n"
    "LEFT = BEFORE: the camera's normal view from earlier. RIGHT = NOW. The orange box marks the region an "
    "automatic detector flagged, at the same place in both images.\n"
    "Wildfire smoke is NEW compared with BEFORE, starts from one point on the ground or a ridge, and rises or "
    "spreads. Clouds, fog and haze are often already present BEFORE, drift sideways, or cover a wide area evenly.\n"
    "{weather}"
    "Answer ONLY with JSON: {{\"label\": one of {labels}, \"confidence\": 0-1, \"reason\": \"one short sentence\"}}"
)


@dataclass
class Verdict:
    label: str
    confidence: float
    reason: str
    raw: str

    @property
    def smoke_prob(self) -> float:
        return self.confidence if self.label == "smoke" else 1.0 - self.confidence


def build_prompt(mode: str, weather: str | None = None) -> str:
    w = f"Weather at the camera: {weather}\n" if weather else ""
    tmpl = PROMPT_PAIR if mode == "pair" else PROMPT_SINGLE
    return tmpl.format(weather=w, labels=list(LABELS))


def parse_verdict(text: str) -> Verdict:
    """Robust JSON extraction: models sometimes wrap JSON in prose or code fences."""
    m = re.search(r"\{.*\}", text, flags=re.S)
    label, conf, reason = "other", 0.5, ""
    if m:
        try:
            obj = json.loads(m.group(0))
            label = str(obj.get("label", "other")).strip().lower()
            conf = float(obj.get("confidence", 0.5))
            reason = str(obj.get("reason", ""))
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
    else:
        low = text.lower()
        for lab in LABELS:
            if lab in low:
                label = lab
                break
    if label not in LABELS:
        label = "other"
    return Verdict(label, min(max(conf, 0.0), 1.0), reason, text)


class VLMChecker:
    def __init__(self, backend: str = "qwen", model_name: str = "Qwen/Qwen2.5-VL-7B-Instruct",
                 max_new_tokens: int = 96, dtype: str = "auto", load_4bit: bool = False):
        self.backend = backend
        self.max_new_tokens = max_new_tokens
        if backend == "qwen":
            import torch
            from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration
            if dtype == "auto":  # bf16 on Ampere+ (A100, L40S, RTX 30/40); fp16 on T4/P100 (Colab, Kaggle)
                use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
                dtype = "bfloat16" if use_bf16 else "float16"
            kw = {"torch_dtype": getattr(torch, dtype), "device_map": "auto"}
            if load_4bit:  # ~5 GB for the 7B model; needs `pip install bitsandbytes`
                from transformers import BitsAndBytesConfig
                kw["quantization_config"] = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=getattr(torch, dtype))
            self.model = Qwen2_5_VLForConditionalGeneration.from_pretrained(model_name, **kw)
            self.processor = AutoProcessor.from_pretrained(model_name)
        elif backend != "mock":
            raise ValueError(f"unknown backend {backend!r}")

    def check(self, image: Image.Image, mode: str = "pair", weather: str | None = None) -> Verdict:
        prompt = build_prompt(mode, weather)
        if self.backend == "mock":
            return parse_verdict('{"label": "smoke", "confidence": 0.5, "reason": "mock backend"}')
        messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=[text], images=[image], return_tensors="pt").to(self.model.device)
        out = self.model.generate(**inputs, max_new_tokens=self.max_new_tokens, do_sample=False)
        answer = self.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
        return parse_verdict(answer)
