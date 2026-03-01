"""Mistral-powered reasoning engine for frugal configuration proposals."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Optional

from ecostral.config import SECRETS
from ecostral.hardware.profiler import HardwareSpec
from ecostral.hardware.targets import DeploymentTarget


@dataclass
class FrugalConfig:
    """A proposed frugal optimization configuration."""
    precision: str                   # e.g. "fp8", "int8", "fp16"
    technique: str                   # primary optimization technique
    batch_size: int = 1
    use_tensorrt: bool = False
    use_onnx: bool = False
    additional_techniques: list[str] = field(default_factory=list)
    rationale: str = ""              # Mistral's reasoning

    def to_dict(self) -> dict:
        return {
            "precision": self.precision,
            "technique": self.technique,
            "batch_size": self.batch_size,
            "use_tensorrt": self.use_tensorrt,
            "use_onnx": self.use_onnx,
            "additional_techniques": self.additional_techniques,
            "rationale": self.rationale,
        }


_SYSTEM_PROMPT = """\
You are an expert AI deployment optimizer. Your goal is to propose the most frugal
(lowest energy, lowest carbon, lowest cost) configuration for deploying a language model,
while maintaining accuracy within 90% of the baseline.

You must output ONLY a valid JSON object with these exact fields:
{
  "precision": "<one of: fp32, fp16, bf16, fp8, int8, int4>",
  "technique": "<primary optimization technique from the allowed list>",
  "batch_size": <integer>,
  "use_tensorrt": <true or false>,
  "use_onnx": <true or false>,
  "additional_techniques": ["<optional list of secondary techniques>"],
  "rationale": "<1-2 sentence explanation of why this is the most frugal choice>"
}

Rules:
- Only use techniques from the provided allowed list
- Never violate hardware constraints
- Prefer lower precision when accuracy allows
- Prefer TensorRT on datacenter GPUs for best efficiency
- Prefer ONNX on mobile/embedded targets
- Consider past experiment results to avoid dominated configurations
"""


class ReasoningEngine:
    """
    Calls Mistral API to propose a FrugalConfig based on:
    - Hardware specification
    - Past experiment results (from W&B memory)
    - Active search space (feasible techniques)
    - Model information
    """

    def __init__(self, model: str = "mistral-large-latest"):
        from mistralai import Mistral
        self._client = Mistral(api_key=SECRETS.mistral_api_key)
        self._model = model

    def propose(
        self,
        hardware: HardwareSpec,
        past_runs_text: str,
        search_space: list[str],
        model_info: dict,
        baseline_accuracy: float = 1.0,
    ) -> FrugalConfig:
        """
        Request a configuration proposal from Mistral.

        Args:
            hardware: Current HardwareSpec
            past_runs_text: Formatted string of past W&B runs
            search_space: List of feasible techniques for this hardware+target
            model_info: Dict with keys: model_id, param_count, architecture, context_length
            baseline_accuracy: Minimum acceptable accuracy floor

        Returns:
            FrugalConfig with the proposed configuration and rationale
        """
        user_message = self._build_prompt(
            hardware, past_runs_text, search_space, model_info, baseline_accuracy
        )

        response = self._client.chat.complete(
            model=self._model,
            messages=[
                {"role": "system", "content": _SYSTEM_PROMPT},
                {"role": "user", "content": user_message},
            ],
            temperature=0.2,
            max_tokens=512,
        )

        raw = response.choices[0].message.content
        return self._parse_response(raw, search_space)

    def _build_prompt(
        self,
        hardware: HardwareSpec,
        past_runs_text: str,
        search_space: list[str],
        model_info: dict,
        baseline_accuracy: float,
    ) -> str:
        hw_dict = hardware.to_dict()
        return f"""\
## Model to Deploy
{json.dumps(model_info, indent=2)}

## Hardware Specification
{json.dumps(hw_dict, indent=2)}

## Allowed Optimization Techniques (hardware + target filtered)
{json.dumps(search_space, indent=2)}

## Accuracy Constraint
Minimum acceptable accuracy: {baseline_accuracy * 0.9:.4f} (90% of baseline {baseline_accuracy:.4f})

## Past Experiment Results (W&B memory)
{past_runs_text}

## Task
Propose the single most frugal configuration. Output ONLY valid JSON.
"""

    def _parse_response(self, raw: str, search_space: list[str]) -> FrugalConfig:
        """Parse Mistral's JSON response into a FrugalConfig."""
        # Extract JSON block if wrapped in markdown
        json_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", raw, re.DOTALL)
        if json_match:
            json_str = json_match.group(1)
        else:
            # Try to find a bare JSON object
            json_match = re.search(r"\{.*\}", raw, re.DOTALL)
            json_str = json_match.group(0) if json_match else raw

        try:
            data = json.loads(json_str)
        except json.JSONDecodeError:
            # Fallback: return a safe default config
            return FrugalConfig(
                precision="fp16",
                technique=search_space[0] if search_space else "fp16",
                rationale=f"Fallback config (parse failed): {raw[:200]}",
            )

        # Validate and sanitize
        precision = data.get("precision", "fp16")
        technique = data.get("technique", search_space[0] if search_space else "fp16")
        if technique not in search_space and search_space:
            technique = search_space[0]

        return FrugalConfig(
            precision=precision,
            technique=technique,
            batch_size=int(data.get("batch_size", 1)),
            use_tensorrt=bool(data.get("use_tensorrt", False)),
            use_onnx=bool(data.get("use_onnx", False)),
            additional_techniques=list(data.get("additional_techniques", [])),
            rationale=str(data.get("rationale", "")),
        )
