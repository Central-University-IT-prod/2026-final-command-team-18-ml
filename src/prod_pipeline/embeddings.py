from __future__ import annotations

from contextlib import nullcontext
import logging
import os
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

import numpy as np

from .logging_utils import get_logger


logger = get_logger("embeddings")


class BaseEmbedder(ABC):
    @abstractmethod
    def encode(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        raise NotImplementedError

    @property
    @abstractmethod
    def model_name(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def device(self) -> str:
        raise NotImplementedError

    @property
    @abstractmethod
    def backend(self) -> str:
        raise NotImplementedError


class HashEmbedder(BaseEmbedder):
    def __init__(self, n_features: int = 768) -> None:
        self.n_features = n_features

    @property
    def model_name(self) -> str:
        return f"hash-{self.n_features}"

    @property
    def device(self) -> str:
        return "cpu"

    @property
    def backend(self) -> str:
        return "hash"

    def encode(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        matrix = np.zeros((len(texts), self.n_features), dtype=np.float32)
        for row_index, text in enumerate(texts):
            for token in text.split():
                bucket = hash(token) % self.n_features
                matrix[row_index, bucket] += 1.0
        norms = np.linalg.norm(matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return matrix / norms


class SentenceTransformerEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "intfloat/multilingual-e5-large-instruct", *, device_override: Optional[str] = None) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        from sentence_transformers import SentenceTransformer
        import torch

        try:
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
        except Exception:
            pass
        try:
            from transformers.utils import logging as transformers_logging

            transformers_logging.set_verbosity_error()
            if hasattr(transformers_logging, "disable_progress_bar"):
                transformers_logging.disable_progress_bar()
        except Exception:
            pass

        device = _resolve_device(torch, requested_device=device_override)
        local_files_only = os.getenv("PROD_PIPELINE_ENCODER_LOCAL_FILES_ONLY", "0").strip().lower() in {"1", "true", "yes"}
        cache_folder = os.getenv("SENTENCE_TRANSFORMERS_HOME") or os.getenv("HF_HOME")
        self._model_name = model_name
        self._device = device
        self._compute_dtype, self._compute_dtype_name = _resolve_compute_dtype(torch, device)
        try:
            self.model = SentenceTransformer(
                model_name,
                device=device,
                cache_folder=cache_folder,
                local_files_only=local_files_only,
            )
            if device.startswith("cuda") and self._compute_dtype is not None and self._compute_dtype != torch.float32:
                self.model = self.model.to(dtype=self._compute_dtype)
        except Exception:
            logger.warning(
                "encoder_load_failed model=%s device=%s dtype=%s local_files_only=%s cache_folder=%s",
                model_name,
                device,
                self._compute_dtype_name,
                local_files_only,
                cache_folder or "",
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
            raise
        logger.info(
            "encoder_loaded model=%s device=%s dtype=%s local_files_only=%s cache_folder=%s",
            model_name,
            device,
            self._compute_dtype_name,
            local_files_only,
            cache_folder or "",
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return self._device

    @property
    def backend(self) -> str:
        return "sentence-transformer"

    def encode(self, texts: List[str], batch_size: int = 128) -> np.ndarray:
        if not texts:
            dimension = int(self.model.get_sentence_embedding_dimension())
            return np.empty((0, dimension), dtype=np.float32)
        prepared = [f"passage: {text}" for text in texts]
        import torch

        with torch.inference_mode():
            with _autocast_context(torch, self._device, self._compute_dtype):
                matrix = self.model.encode(
                    prepared,
                    batch_size=batch_size,
                    convert_to_numpy=True,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
        return matrix.astype(np.float32)


class TransformersEmbedder(BaseEmbedder):
    def __init__(self, model_name: str = "ai-forever/ruBert-base", *, device_override: Optional[str] = None) -> None:
        os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
        import torch
        from transformers import AutoModel, AutoTokenizer

        try:
            from huggingface_hub.utils import disable_progress_bars

            disable_progress_bars()
        except Exception:
            pass
        try:
            from transformers.utils import logging as transformers_logging

            transformers_logging.set_verbosity_error()
            if hasattr(transformers_logging, "disable_progress_bar"):
                transformers_logging.disable_progress_bar()
        except Exception:
            pass

        device = _resolve_device(torch, requested_device=device_override)
        local_files_only = os.getenv("PROD_PIPELINE_ENCODER_LOCAL_FILES_ONLY", "0").strip().lower() in {"1", "true", "yes"}
        cache_folder = os.getenv("SENTENCE_TRANSFORMERS_HOME") or os.getenv("HF_HOME")
        self._model_name = model_name
        self._device = device
        self._max_length = int(os.getenv("PROD_PIPELINE_ENCODER_MAX_LENGTH", "512"))
        self._compute_dtype, self._compute_dtype_name = _resolve_compute_dtype(torch, device)
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_name,
                cache_dir=cache_folder,
                local_files_only=local_files_only,
            )
            model_kwargs = {}
            if device.startswith("cuda") and self._compute_dtype is not None and self._compute_dtype != torch.float32:
                model_kwargs["torch_dtype"] = self._compute_dtype
            self.model = AutoModel.from_pretrained(
                model_name,
                cache_dir=cache_folder,
                local_files_only=local_files_only,
                **model_kwargs,
            )
            self.model.to(device)
            self.model.eval()
        except Exception:
            logger.warning(
                "transformer_encoder_load_failed model=%s device=%s dtype=%s local_files_only=%s cache_folder=%s",
                model_name,
                device,
                self._compute_dtype_name,
                local_files_only,
                cache_folder or "",
                exc_info=logger.isEnabledFor(logging.DEBUG),
            )
            raise
        logger.info(
            "transformer_encoder_loaded model=%s device=%s dtype=%s local_files_only=%s cache_folder=%s",
            model_name,
            device,
            self._compute_dtype_name,
            local_files_only,
            cache_folder or "",
        )

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return self._device

    @property
    def backend(self) -> str:
        return "transformers"

    def encode(self, texts: List[str], batch_size: int = 64) -> np.ndarray:
        import torch
        import torch.nn.functional as F

        outputs = []
        if not texts:
            hidden_size = int(getattr(self.model.config, "hidden_size", 768))
            return np.empty((0, hidden_size), dtype=np.float32)
        with torch.inference_mode():
            for start in range(0, len(texts), batch_size):
                batch = texts[start : start + batch_size]
                encoded = self.tokenizer(
                    batch,
                    padding=True,
                    pad_to_multiple_of=8 if self._device.startswith("cuda") else None,
                    truncation=True,
                    max_length=self._max_length,
                    return_tensors="pt",
                )
                encoded = {name: tensor.to(self._device, non_blocking=self._device.startswith("cuda")) for name, tensor in encoded.items()}
                with _autocast_context(torch, self._device, self._compute_dtype):
                    model_output = self.model(**encoded)
                    hidden = model_output.last_hidden_state
                    mask = encoded["attention_mask"].unsqueeze(-1).to(hidden.dtype)
                    pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-6)
                    pooled = F.normalize(pooled, p=2, dim=1)
                outputs.append(pooled.detach().cpu().numpy().astype(np.float32))
                del encoded, model_output, hidden, mask, pooled
        return np.vstack(outputs)


def _resolve_device(torch_module, requested_device: Optional[str] = None) -> str:
    requested_device = (requested_device or os.getenv("PROD_PIPELINE_DEVICE", "")).strip().lower()
    if requested_device:
        return requested_device
    if torch_module.cuda.is_available():
        return "cuda"
    if torch_module.backends.mps.is_available():
        return "mps"
    return "cpu"


def _resolve_compute_dtype(torch_module, device: str) -> Tuple[Optional[object], str]:
    raw = os.getenv("PROD_PIPELINE_ENCODER_DTYPE", "auto").strip().lower()
    if not device.startswith("cuda"):
        return None, "fp32"
    if raw in {"", "auto"}:
        if hasattr(torch_module.cuda, "is_bf16_supported") and torch_module.cuda.is_bf16_supported():
            return torch_module.bfloat16, "bf16"
        return torch_module.float16, "fp16"
    if raw in {"bf16", "bfloat16"}:
        return torch_module.bfloat16, "bf16"
    if raw in {"fp16", "float16", "half"}:
        return torch_module.float16, "fp16"
    return torch_module.float32, "fp32"


def _autocast_context(torch_module, device: str, dtype: Optional[object]):
    if not device.startswith("cuda") or dtype is None or dtype == torch_module.float32:
        return nullcontext()
    return torch_module.autocast(device_type="cuda", dtype=dtype)


def build_embedder(backend: str, model_name: str, *, device_override: Optional[str] = None) -> BaseEmbedder:
    if backend == "hash":
        return HashEmbedder()
    if backend == "sentence-transformer":
        return SentenceTransformerEmbedder(model_name=model_name, device_override=device_override)
    if backend == "transformers":
        return TransformersEmbedder(model_name=model_name, device_override=device_override)
    raise ValueError(f"Unsupported encoder backend: {backend}")


def is_oom_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return (
        "out of memory" in message
        or "cuda error: out of memory" in message
        or "mps backend out of memory" in message
        or "insufficient memory" in message
    )


def cleanup_device_memory(device: str) -> None:
    device_name = (device or "").lower()
    if device_name.startswith("cpu") or not device_name:
        return
    try:
        import gc
        import torch

        gc.collect()
        if device_name.startswith("cuda") and torch.cuda.is_available():
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            return
        if device_name.startswith("mps") and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
    except Exception:
        logger.debug("device_cleanup_failed device=%s", device, exc_info=True)


def device_memory_stats(device: str) -> Dict[str, float]:
    device_name = (device or "").lower()
    if device_name.startswith("cpu") or not device_name:
        return {}
    try:
        import torch

        if device_name.startswith("cuda") and torch.cuda.is_available():
            if ":" in device_name:
                device_index = int(device_name.split(":", 1)[1])
            else:
                device_index = torch.cuda.current_device()
            return {
                "allocated_mb": round(torch.cuda.memory_allocated(device_index) / (1024 * 1024), 3),
                "reserved_mb": round(torch.cuda.memory_reserved(device_index) / (1024 * 1024), 3),
                "peak_allocated_mb": round(torch.cuda.max_memory_allocated(device_index) / (1024 * 1024), 3),
            }
        if device_name.startswith("mps") and hasattr(torch, "mps"):
            stats: Dict[str, float] = {}
            if hasattr(torch.mps, "current_allocated_memory"):
                stats["allocated_mb"] = round(torch.mps.current_allocated_memory() / (1024 * 1024), 3)
            if hasattr(torch.mps, "driver_allocated_memory"):
                stats["reserved_mb"] = round(torch.mps.driver_allocated_memory() / (1024 * 1024), 3)
            if hasattr(torch.mps, "recommended_max_memory"):
                stats["peak_allocated_mb"] = round(torch.mps.recommended_max_memory() / (1024 * 1024), 3)
            return stats
    except Exception:
        logger.debug("device_memory_stats_failed device=%s", device, exc_info=True)
    return {}
