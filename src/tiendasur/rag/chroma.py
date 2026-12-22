"""Conexión a ChromaDB (CHROMA_HOST y CHROMA_PORT, por defecto localhost:8000)."""

from __future__ import annotations

import os

import chromadb
from chromadb.api import ClientAPI

from tiendasur.config import CONFIGURACION_ELEGIDA, CONFIGURACIONES


def crear_cliente() -> ClientAPI:
    return chromadb.HttpClient(
        host=os.getenv("CHROMA_HOST", "localhost"), port=int(os.getenv("CHROMA_PORT", "8000"))
    )


def abrir_coleccion(config: str = CONFIGURACION_ELEGIDA, cliente: ClientAPI | None = None) -> chromadb.Collection:
    """Abre una colección ya cargada. Los embeddings los calculamos nosotros, no ChromaDB."""
    return (cliente or crear_cliente()).get_collection(CONFIGURACIONES[config].coleccion, embedding_function=None)
