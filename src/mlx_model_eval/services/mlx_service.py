"""MLX inference service for Apple Silicon.

Provides model loading, inference, and management using mlx-lm and mlx-vlm
for text and vision models respectively. No server process required - models
load directly into Python memory via Apple's Metal framework.
"""

from __future__ import annotations

import asyncio
import gc
import json
import logging
import re
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class MLXService:
    """Facade for MLX-based model inference on Apple Silicon."""

    def __init__(self, model_cache_dir: str = "") -> None:
        self._model_cache_dir = model_cache_dir or ""
        self._loaded_model: Any | None = None
        self._loaded_tokenizer: Any | None = None
        self._loaded_model_name: str = ""
        self._is_vision_model: bool = False
        self._inference_lock = asyncio.Lock()

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    async def health_check(self) -> bool:
        """Return ``True`` if MLX Metal backend is available."""
        try:
            import mlx.core as mx
            return mx.metal.is_available()
        except Exception:
            return False

    # ------------------------------------------------------------------
    # Model catalogue
    # ------------------------------------------------------------------

    async def list_models(self) -> list[dict[str, Any]]:
        """Return locally cached MLX models by scanning the HuggingFace cache."""
        return await asyncio.to_thread(self._list_models_sync)

    def _list_models_sync(self) -> list[dict[str, Any]]:
        """Synchronous implementation of list_models."""
        try:
            from huggingface_hub import scan_cache_dir

            cache_info = scan_cache_dir()
        except Exception as exc:
            logger.error("Failed to scan HuggingFace cache: %s", exc)
            return []

        models: list[dict[str, Any]] = []
        for repo in cache_info.repos:
            # Only include MLX-format models (have .safetensors and config.json)
            if not self._is_mlx_model(repo):
                continue

            name = repo.repo_id
            size = repo.size_on_disk
            # Extract info from model name
            from ..models.mlx import extract_model_info_from_name
            info = extract_model_info_from_name(name)

            models.append({
                "name": name,
                "model": name,
                "size": size,
                "parameter_size": info.get("parameter_size", ""),
                "quantization": info.get("quantization", ""),
                "repo_id": name,
                "local_path": str(repo.repo_path),
            })

        return models

    def _is_mlx_model(self, repo: Any) -> bool:
        """Check if a cached repo is an MLX model (has weights and config)."""
        try:
            repo_path = repo.repo_path
            # Check for MLX weight files
            has_weights = any(
                (repo_path / "refs").exists()
                and any(
                    f.name.endswith(".safetensors")
                    for rev in repo.revisions
                    for f in rev.files
                )
                for _ in [None]
            )
            has_config = any(
                f.name == "config.json"
                for rev in repo.revisions
                for f in rev.files
            )
            return has_weights and has_config
        except Exception:
            return False

    async def search_models(self, query: str = "", limit: int = 20) -> list[dict[str, Any]]:
        """Search the mlx-community org on HuggingFace for models."""
        return await asyncio.to_thread(self._search_models_sync, query, limit)

    def _search_models_sync(self, query: str, limit: int) -> list[dict[str, Any]]:
        """Synchronous search implementation."""
        try:
            from huggingface_hub import HfApi

            api = HfApi()
            search_query = query if query else None
            models = api.list_models(
                author="mlx-community",
                search=search_query,
                sort="downloads",
                direction=-1,
                limit=limit,
            )

            results = []
            for m in models:
                results.append({
                    "name": m.id,
                    "repo_id": m.id,
                    "downloads": getattr(m, "downloads", 0),
                    "likes": getattr(m, "likes", 0),
                    "last_modified": str(getattr(m, "last_modified", "")),
                })
            return results
        except Exception as exc:
            logger.error("Failed to search HuggingFace models: %s", exc)
            return []

    async def download_model(self, repo_id: str) -> str:
        """Download a model from HuggingFace. Returns the local path."""
        return await asyncio.to_thread(self._download_model_sync, repo_id)

    def _download_model_sync(self, repo_id: str) -> str:
        """Synchronous download implementation."""
        from huggingface_hub import snapshot_download

        local_path = snapshot_download(repo_id)
        return local_path

    async def show_model(self, name: str) -> dict[str, Any]:
        """Return detailed information for a model by inspecting its config."""
        return await asyncio.to_thread(self._show_model_sync, name)

    def _show_model_sync(self, name: str) -> dict[str, Any]:
        """Load config.json and tokenizer_config.json from the model."""
        from huggingface_hub import hf_hub_download

        info: dict[str, Any] = {"name": name}

        try:
            config_path = hf_hub_download(name, "config.json")
            with open(config_path) as f:
                config = json.load(f)
            info["config"] = config
            info["architectures"] = config.get("architectures", [])
            info["model_type"] = config.get("model_type", "")
            info["max_position_embeddings"] = config.get("max_position_embeddings", 4096)

            # Extract parameter count if available
            num_params = config.get("num_parameters", 0)
            if not num_params:
                # Estimate from hidden_size and num_layers
                hidden = config.get("hidden_size", 0)
                layers = config.get("num_hidden_layers", 0)
                if hidden and layers:
                    num_params = hidden * hidden * layers * 4  # rough estimate
            info["num_parameters"] = num_params

        except Exception as exc:
            logger.warning("Failed to load config.json for %s: %s", name, exc)
            info["config"] = {}

        try:
            tok_path = hf_hub_download(name, "tokenizer_config.json")
            with open(tok_path) as f:
                tok_config = json.load(f)
            info["tokenizer_config"] = tok_config
            info["chat_template"] = tok_config.get("chat_template", "")
        except Exception:
            info["tokenizer_config"] = {}
            info["chat_template"] = ""

        return info

    async def get_model_capabilities(self, name: str) -> set[str]:
        """Infer capability tags from model metadata."""
        capabilities: set[str] = {"text"}

        try:
            info = await self.show_model(name)
        except Exception:
            return capabilities

        config = info.get("config", {})
        architectures = [a.lower() for a in config.get("architectures", [])]
        model_type = config.get("model_type", "").lower()
        name_lower = name.lower()

        # Vision detection
        vision_markers = ["clip", "vision", "llava", "visual", "pixtral", "vlm"]
        if any(marker in arch for arch in architectures for marker in vision_markers):
            capabilities.add("vision")
        if any(marker in model_type for marker in vision_markers):
            capabilities.add("vision")
        if any(marker in name_lower for marker in ["vision", "llava", "vlm", "pixtral"]):
            capabilities.add("vision")

        # Code detection
        if "code" in name_lower or "coder" in name_lower:
            capabilities.add("code")

        # Tool/function calling detection
        chat_template = info.get("chat_template", "")
        if isinstance(chat_template, str):
            template_lower = chat_template.lower()
            if any(m in template_lower for m in ["tool_call", "tools", "function_call"]):
                capabilities.add("tools")

        return capabilities

    async def get_model_digest(self, name: str) -> str:
        """Return a unique identifier for the model version (commit hash)."""
        try:
            from huggingface_hub import HfApi
            api = HfApi()
            model_info = api.model_info(name)
            return model_info.sha or ""
        except Exception:
            return ""

    # ------------------------------------------------------------------
    # Model loading / unloading
    # ------------------------------------------------------------------

    async def load_model(self, name: str) -> None:
        """Load a model into memory. Caches the loaded model."""
        if self._loaded_model_name == name and self._loaded_model is not None:
            return  # Already loaded

        # Unload any previously loaded model
        await self.unload_model()

        is_vision = "vision" in (await self.get_model_capabilities(name))

        await asyncio.to_thread(self._load_model_sync, name, is_vision)
        self._loaded_model_name = name
        self._is_vision_model = is_vision
        logger.info("Loaded model: %s (vision=%s)", name, is_vision)

    def _load_model_sync(self, name: str, is_vision: bool) -> None:
        """Synchronous model loading."""
        if is_vision:
            from mlx_vlm import load as vlm_load
            model, processor = vlm_load(name)
            self._loaded_model = model
            self._loaded_tokenizer = processor
        else:
            from mlx_lm import load
            model, tokenizer = load(name)
            self._loaded_model = model
            self._loaded_tokenizer = tokenizer

    async def unload_model(self) -> None:
        """Unload the currently loaded model and free memory."""
        self._loaded_model = None
        self._loaded_tokenizer = None
        self._loaded_model_name = ""
        self._is_vision_model = False
        gc.collect()

    # ------------------------------------------------------------------
    # Inference
    # ------------------------------------------------------------------

    async def chat(
        self,
        model_name: str,
        messages: list[dict[str, Any]],
        max_tokens: int = 512,
        temperature: float = 0.0,
        seed: int | None = None,
        images: list[str] | None = None,
    ) -> dict[str, Any]:
        """Run inference and return a response dict matching Ollama's format.

        Timing metrics are measured manually with time.perf_counter_ns().
        Returns dict with keys: message, eval_count, eval_duration,
        prompt_eval_count, prompt_eval_duration, load_duration, total_duration.
        All durations are in nanoseconds.
        """
        async with self._inference_lock:
            # Ensure model is loaded
            await self.load_model(model_name)

            if self._is_vision_model and images:
                return await asyncio.to_thread(
                    self._chat_vision_sync,
                    messages, max_tokens, temperature, seed, images,
                )
            else:
                return await asyncio.to_thread(
                    self._chat_text_sync,
                    messages, max_tokens, temperature, seed,
                )

    def _chat_text_sync(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        seed: int | None,
    ) -> dict[str, Any]:
        """Synchronous text inference using mlx_lm.stream_generate."""
        import mlx.core as mx
        from mlx_lm import stream_generate

        if seed is not None:
            mx.random.seed(seed)

        model = self._loaded_model
        tokenizer = self._loaded_tokenizer

        # Apply chat template
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Tokenize to count prompt tokens
        prompt_tokens = tokenizer.encode(prompt)
        prompt_token_count = len(prompt_tokens)

        total_start = time.perf_counter_ns()

        # Stream generate for accurate TTFT measurement
        generated_text = ""
        token_count = 0
        ttft_ns = 0
        gen_start = time.perf_counter_ns()

        for response in stream_generate(
            model,
            tokenizer,
            prompt,
            max_tokens=max_tokens,
            temp=temperature if temperature > 0 else 0.0,
        ):
            if token_count == 0:
                ttft_ns = time.perf_counter_ns() - gen_start
            token_count += 1
            generated_text = response.text if hasattr(response, "text") else str(response)

        total_end = time.perf_counter_ns()
        total_duration = total_end - total_start
        eval_duration = total_duration - ttft_ns if ttft_ns else total_duration

        return {
            "message": {"role": "assistant", "content": generated_text},
            "eval_count": token_count,
            "eval_duration": eval_duration,
            "prompt_eval_count": prompt_token_count,
            "prompt_eval_duration": ttft_ns,
            "load_duration": 0,  # Model already loaded
            "total_duration": total_duration,
        }

    def _chat_vision_sync(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float,
        seed: int | None,
        images: list[str],
    ) -> dict[str, Any]:
        """Synchronous vision inference using mlx_vlm."""
        import mlx.core as mx
        from mlx_vlm import generate as vlm_generate
        from mlx_vlm.utils import load_image

        if seed is not None:
            mx.random.seed(seed)

        model = self._loaded_model
        processor = self._loaded_tokenizer

        # Load the first image
        image = load_image(images[0]) if images else None

        # Extract prompt text from messages
        prompt_text = ""
        for msg in messages:
            if msg.get("role") == "user":
                content = msg.get("content", "")
                if isinstance(content, str):
                    prompt_text = content
                elif isinstance(content, list):
                    for part in content:
                        if isinstance(part, dict) and part.get("type") == "text":
                            prompt_text = part.get("text", "")

        total_start = time.perf_counter_ns()
        ttft_start = time.perf_counter_ns()

        output = vlm_generate(
            model,
            processor,
            image,
            prompt_text,
            max_tokens=max_tokens,
        )

        total_end = time.perf_counter_ns()
        total_duration = total_end - total_start

        # Estimate token count from output length
        token_count = len(output.split()) if isinstance(output, str) else 0
        # Use a rough estimate: 1.3 tokens per word
        token_count = int(token_count * 1.3)

        return {
            "message": {"role": "assistant", "content": output if isinstance(output, str) else ""},
            "eval_count": token_count,
            "eval_duration": total_duration,
            "prompt_eval_count": 0,
            "prompt_eval_duration": time.perf_counter_ns() - ttft_start,
            "load_duration": 0,
            "total_duration": total_duration,
        }

    # ------------------------------------------------------------------
    # Parameter helpers
    # ------------------------------------------------------------------

    @staticmethod
    def parse_parameter_size(size_str: str) -> float:
        """Parse a human-readable parameter count into billions."""
        if not size_str:
            return 0.0
        size_str = size_str.strip().upper()
        match = re.match(r"^([\d.]+)\s*([BKMGT]?)$", size_str)
        if not match:
            return 0.0
        value = float(match.group(1))
        suffix = match.group(2)
        multipliers = {"B": 1.0, "K": 1e-6, "M": 1e-3, "G": 1.0, "T": 1e3, "": 1.0}
        return value * multipliers.get(suffix, 1.0)
