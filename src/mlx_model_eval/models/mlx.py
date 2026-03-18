"""Pydantic models for MLX model data."""

from __future__ import annotations

import re

from pydantic import BaseModel, model_validator


class MLXModel(BaseModel):
    """Represents an MLX model from the HuggingFace cache."""

    name: str  # HuggingFace repo ID (e.g., mlx-community/Llama-3.2-3B-Instruct-4bit)
    size: int = 0  # bytes on disk
    parameter_size: str = ""  # e.g., "3B"
    parameter_size_b: float = 0.0  # parsed to billions
    quantization: str = ""  # e.g., "4bit"
    family: str = ""
    repo_id: str = ""
    local_path: str = ""

    @model_validator(mode="after")
    def _auto_parse_parameter_size(self) -> "MLXModel":
        """Automatically populate ``parameter_size_b`` from ``parameter_size``."""
        if self.parameter_size and self.parameter_size_b == 0.0:
            self.parameter_size_b = parse_parameter_size(self.parameter_size)
        if not self.repo_id and self.name:
            self.repo_id = self.name
        return self


class ModelInfo(BaseModel):
    """Extended model info from config inspection."""

    name: str
    capabilities: list[str] = []  # e.g., ["completion", "vision", "tools"]
    num_ctx: int = 4096
    parameter_size: str = ""
    family: str = ""
    tokenizer_type: str = ""
    template: str = ""
    system: str = ""
    has_vision: bool = False
    has_tools: bool = False


class ModelCompatibility(BaseModel):
    """Model compatibility with current hardware."""

    model: MLXModel
    required_memory: int = 0  # bytes
    available_memory: int = 0
    tier: str = "unknown"  # excellent/good/marginal/poor/incompatible
    can_run: bool = True
    notes: list[str] = []


class DownloadProgress(BaseModel):
    """Progress update during model download from HuggingFace."""

    status: str = ""
    repo_id: str = ""
    total: int = 0
    completed: int = 0
    percent: float = 0.0


def parse_parameter_size(size_str: str) -> float:
    """Parse parameter size string like '8B', '70B', '1.5B' to float in billions.

    Handles common formats:
    - "8B" -> 8.0
    - "1.5B" -> 1.5
    - "70B" -> 70.0
    - "" -> 0.0
    - "3" -> 3.0 (plain number assumed billions)
    """
    if not size_str:
        return 0.0
    size_str = size_str.strip().upper()
    if size_str.endswith("B"):
        try:
            return float(size_str[:-1])
        except ValueError:
            return 0.0
    try:
        return float(size_str)
    except ValueError:
        return 0.0


def extract_model_info_from_name(repo_id: str) -> dict[str, str]:
    """Extract parameter size and quantization from a HuggingFace repo ID.

    Examples:
        mlx-community/Llama-3.2-3B-Instruct-4bit -> {param_size: "3B", quant: "4bit"}
        mlx-community/Mistral-7B-Instruct-v0.3-8bit -> {param_size: "7B", quant: "8bit"}
    """
    name = repo_id.split("/")[-1] if "/" in repo_id else repo_id

    # Extract parameter size (e.g., 3B, 7B, 70B)
    param_match = re.search(r"(\d+(?:\.\d+)?)[Bb](?![it])", name)
    param_size = f"{param_match.group(1)}B" if param_match else ""

    # Extract quantization (e.g., 4bit, 8bit)
    quant_match = re.search(r"(\d+)[-_]?bit", name, re.IGNORECASE)
    quant = f"{quant_match.group(1)}bit" if quant_match else ""

    return {"parameter_size": param_size, "quantization": quant}
