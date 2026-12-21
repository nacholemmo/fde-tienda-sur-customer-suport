"""Interfaz web para consultar el RAG.

    uv run python src/web.py        # http://localhost:8080

Es una demo local: el rol se elige en la pantalla para poder comparar los permisos. En un
sistema real saldría del login, y por eso el servidor solo escucha en 127.0.0.1.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path

import chromadb
import uvicorn
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from starlette.middleware.trustedhost import TrustedHostMiddleware

from embeddings import embeber_consulta
from ingesta import CONFIGURACIONES, crear_cliente
from modelos import Entrada
from proveedores import Proveedor, crear_proveedor
from rag import responder_con_fragmentos
from trazas import activar

PAGINA = Path(__file__).resolve().parent / "web_estatico" / "index.html"
PUERTO = 8080
log = logging.getLogger("web")


def _abrir_coleccion() -> chromadb.Collection:
    return crear_cliente().get_collection(CONFIGURACIONES["grande"].coleccion, embedding_function=None)


def crear_app(
    proveedor: Proveedor | None = None,
    abrir_coleccion: Callable[[], chromadb.Collection] = _abrir_coleccion,
    embeber: Callable[[str], list[float]] = embeber_consulta,
) -> FastAPI:
    @asynccontextmanager
    async def al_iniciar(app: FastAPI):
        app.state.proveedor = proveedor or crear_proveedor()
        embeber("calentar")  # carga el modelo ahora, para que la primera consulta no espere
        yield

    app = FastAPI(title="TiendaSur · Asistente", lifespan=al_iniciar, docs_url=None, redoc_url=None)
    # Rechaza pedidos de otros sitios que apunten su dominio a esta máquina.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])

    @app.get("/")
    def pagina() -> FileResponse:
        return FileResponse(PAGINA, headers={"Cache-Control": "no-store"})

    @app.post("/api/consultar")
    def consultar(entrada: Entrada) -> dict:
        try:
            coleccion = abrir_coleccion()
        except Exception as e:
            log.error("ChromaDB no disponible: %s", e)
            raise HTTPException(
                503, "No hay conexión con ChromaDB. Corré `docker compose up -d` y después la ingesta."
            ) from e
        resultado, fragmentos = responder_con_fragmentos(
            entrada, proveedor=app.state.proveedor, coleccion=coleccion, embeber=embeber
        )
        return {"resultado": resultado.model_dump(mode="json"), "fragmentos": [asdict(f) for f in fragmentos]}

    return app


def main() -> None:
    load_dotenv()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    activar()
    print(f"Abrí http://localhost:{PUERTO}  (Ctrl+C para cortar)")
    uvicorn.run(crear_app(), host="127.0.0.1", port=PUERTO, log_level="warning")


if __name__ == "__main__":
    main()
