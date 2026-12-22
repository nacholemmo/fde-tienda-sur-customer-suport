"""Trazas para Phoenix (http://localhost:6006), con OpenTelemetry.

Si nadie llama a activar(), OpenTelemetry no registra nada: los tests y el resto del código
funcionan igual sin Phoenix. Los nombres de los atributos son los de OpenInference.
Lo que se guarda incluye el texto de los fragmentos: Phoenix es una herramienta interna.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence
from typing import TYPE_CHECKING

from opentelemetry import trace

if TYPE_CHECKING:
    from tiendasur.rag.busqueda import Resultado

from tiendasur.config import PROYECTO_PHOENIX as PROYECTO

trazador = trace.get_tracer("tiendasur")


def _url() -> str:
    return os.getenv("PHOENIX_URL", "http://127.0.0.1:6006").rstrip("/")


def _autorizacion() -> dict[str, str]:
    """PHOENIX_API_KEY hace falta si Phoenix corre con autenticación."""
    clave = os.getenv("PHOENIX_API_KEY")
    return {"Authorization": f"Bearer {clave}"} if clave else {}


def activar() -> bool:
    """Empieza a mandar trazas si Phoenix responde y nos acepta. Si no, avisa y sigue sin trazas."""
    pedido = urllib.request.Request(f"{_url()}/v1/projects", headers=_autorizacion())
    try:
        urllib.request.urlopen(pedido, timeout=2).close()
    except urllib.error.HTTPError as e:
        print(f"Phoenix rechazó la conexión ({e.code}): sigo sin trazas. ¿Falta PHOENIX_API_KEY en .env?", file=sys.stderr)
        return False
    except OSError:
        return False
    from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
    from opentelemetry.sdk.resources import Resource
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import BatchSpanProcessor

    proveedor = TracerProvider(resource=Resource({"openinference.project.name": PROYECTO}))
    proveedor.add_span_processor(BatchSpanProcessor(OTLPSpanExporter(endpoint=f"{_url()}/v1/traces", headers=_autorizacion())))
    trace.set_tracer_provider(proveedor)
    return True


def enviar_pendientes() -> None:
    proveedor = trace.get_tracer_provider()
    if hasattr(proveedor, "force_flush"):
        proveedor.force_flush()


def id_span(span: trace.Span) -> str:
    return trace.format_span_id(span.get_span_context().span_id)


def anotar(anotaciones: list[dict]) -> None:
    """Agrega evaluaciones a spans ya enviados. Cada una: span_id, name, annotator_kind, result."""
    pedido = urllib.request.Request(
        f"{_url()}/v1/span_annotations?sync=true",
        data=json.dumps({"data": anotaciones}).encode(),
        headers={"Content-Type": "application/json", **_autorizacion()},
    )
    # Phoenix guarda los spans en segundo plano: da 404 hasta que los termina de escribir.
    for intento in range(10):
        try:
            urllib.request.urlopen(pedido, timeout=30).close()
            return
        except urllib.error.HTTPError as e:
            if e.code != 404 or intento == 9:
                raise
            time.sleep(1)


def atributos_documentos(fragmentos: Sequence[Resultado]) -> dict:
    a: dict = {}
    for i, f in enumerate(fragmentos):
        p = f"retrieval.documents.{i}.document"
        a[f"{p}.id"] = f.fragmento_id
        a[f"{p}.content"] = f.texto
        a[f"{p}.score"] = f.puntaje
        a[f"{p}.metadata"] = json.dumps(
            {
                "documento": f.documento, "seccion": f.seccion, "similitud": f.similitud,
                "puesto_vectorial": f.puesto_vectorial, "puesto_bm25": f.puesto_bm25,
            }
        )
    return a


def atributos_llm(system: str, mensajes: list[dict]) -> dict:
    a = {"openinference.span.kind": "LLM"}
    for i, m in enumerate([{"role": "system", "content": system}, *mensajes]):
        a[f"llm.input_messages.{i}.message.role"] = m["role"]
        a[f"llm.input_messages.{i}.message.content"] = m["content"]
    return a
