"""Daecore BYO-LoRA training pipeline.

Exposes a single `train` entry point invoked by `daecore train` CLI.
Heavy ML deps (sentence-transformers, peft, optimum) are imported lazily
inside `train()` so the package can be imported without `[training]` extras.
"""
from __future__ import annotations

from daecore.training.lora import train_embedder

__all__ = ['train_embedder']
