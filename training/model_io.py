"""Model persistence and inference helpers for NeuroForge (PyTorch)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn


_FORMAT_VERSION = 1


def _validate_model(model: nn.Module) -> None:
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")


def save_model(model: nn.Module, path, metadata: dict | None = None) -> str:
    """Save model weights and metadata; architecture is recreated by the caller."""
    _validate_model(model)
    if metadata is not None and not isinstance(metadata, dict):
        raise TypeError("metadata must be a dictionary or None.")

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": _FORMAT_VERSION,
        "model_class": model.__class__.__name__,
        "model_state_dict": {
            key: value.detach().cpu().clone()
            for key, value in model.state_dict().items()
        },
        "metadata": metadata or {},
    }
    temporary = destination.with_name(destination.name + ".tmp")
    try:
        torch.save(payload, temporary)
        os.replace(temporary, destination)
    finally:
        if temporary.exists():
            temporary.unlink()
    return str(destination)


def load_model(model: nn.Module, path, device="cpu", strict: bool = True,
               return_metadata: bool = False):
    """Load saved weights into an already-constructed model instance."""
    _validate_model(model)
    source = Path(path)
    if not source.is_file():
        raise FileNotFoundError(f"Model file not found: {source}")
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available.")

    try:
        checkpoint = torch.load(source, map_location=target_device, weights_only=True)
    except TypeError:  # compatibility with older supported PyTorch versions
        checkpoint = torch.load(source, map_location=target_device)

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid model checkpoint.")
    if checkpoint.get("format_version") != _FORMAT_VERSION:
        raise ValueError("Unsupported or invalid model checkpoint format.")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError("Checkpoint does not contain model weights.")

    model.to(target_device)
    model.load_state_dict(state, strict=strict)
    model.eval()
    metadata = checkpoint.get("metadata", {})
    return (model, metadata) if return_metadata else model


def predict(model: nn.Module, inputs, device=None) -> torch.Tensor:
    """Run inference for one input or a batch and return a detached CPU tensor."""
    _validate_model(model)
    if not isinstance(inputs, torch.Tensor):
        inputs = torch.as_tensor(inputs, dtype=torch.float32)
    if inputs.numel() == 0:
        raise ValueError("inputs cannot be empty.")
    if not (inputs.is_floating_point() or inputs.is_complex()):
        inputs = inputs.to(torch.float32)

    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    target_device = torch.device(device)
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available.")

    model.to(target_device)
    was_training = model.training
    model.eval()
    try:
        with torch.inference_mode():
            result = model(inputs.to(target_device))
    finally:
        model.train(was_training)

    if not isinstance(result, torch.Tensor):
        raise TypeError("Model output must be a torch.Tensor.")
    return result.detach().cpu()


def predict_batches(model: nn.Module, batches: Iterable, device=None) -> list[torch.Tensor]:
    """Run inference for an iterable of input batches."""
    outputs = []
    for batch in batches:
        if isinstance(batch, (tuple, list)) and len(batch) == 2:
            batch = batch[0]  # DataLoader-style (features, targets)
        outputs.append(predict(model, batch, device=device))
    return outputs


class ModelManager:
    """Convenience facade for saving, loading and predicting with models."""

    save = staticmethod(save_model)
    load = staticmethod(load_model)
    predict = staticmethod(predict)
    predict_batches = staticmethod(predict_batches)
