"""Fixture compartida: los documentos reales cargados en un ChromaDB temporal, sin Docker ni modelo."""

import chromadb
import pytest

from apoyo import vector
from tiendasur.config import CONFIGURACIONES, DOCUMENTOS
from tiendasur.rag.ingesta import ingestar


@pytest.fixture(scope="module", params=CONFIGURACIONES.values(), ids=lambda c: c.nombre)
def coleccion(request, tmp_path_factory):
    cliente = chromadb.PersistentClient(str(tmp_path_factory.mktemp("chroma")))
    return ingestar(DOCUMENTOS, request.param, cliente, lambda ts: [vector(t) for t in ts])
