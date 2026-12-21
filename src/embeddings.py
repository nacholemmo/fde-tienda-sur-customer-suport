"""Embeddings locales con multilingual-e5-small (384 dimensiones), en ONNX y sin PyTorch.

El modelo se descarga una sola vez (~490 MB) en .modelos/. El cálculo corre en la maquina.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from fastembed import TextEmbedding
from fastembed.common.model_description import ModelSource, PoolingType

MODELO = "intfloat/multilingual-e5-small"
DIMENSIONES = 384
CACHE = Path(__file__).resolve().parent.parent / ".modelos"


@lru_cache(maxsize=1)
def _modelo() -> TextEmbedding:
    TextEmbedding.add_custom_model(
        model=MODELO,
        pooling=PoolingType.MEAN,
        normalization=True,
        sources=ModelSource(hf=MODELO),
        dim=DIMENSIONES,
        model_file="onnx/model.onnx",
    )
    return TextEmbedding(MODELO, cache_dir=str(CACHE))


def embeber_documentos(textos: list[str]) -> list[list[float]]:
    return [v.tolist() for v in _modelo().embed([f"passage: {t}" for t in textos])]


def embeber_consulta(consulta: str) -> list[float]:
    return next(iter(_modelo().embed([f"query: {consulta}"]))).tolist()
