"""Las trazas guardan la consulta enmascarada (H3) y los fragmentos con su puntaje."""

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

import motor
import rag
from modelos import Entrada
from proveedores import ProveedorSimulado
from test_busqueda import coleccion, vector  # noqa: F401 (coleccion es una fixture)


def test_traza_completa_y_sin_datos_personales(coleccion, monkeypatch):  # noqa: F811
    memoria = InMemorySpanExporter()
    proveedor = TracerProvider()
    proveedor.add_span_processor(SimpleSpanProcessor(memoria))
    for modulo in (rag, motor):
        monkeypatch.setattr(modulo, "trazador", proveedor.get_tracer("test"))
    monkeypatch.setattr(rag, "SIMILITUD_MINIMA", 0.01)

    entrada = Entrada(consulta="Quiero devolver el sillón, mi DNI es 30.123.456")
    rag.responder(entrada, proveedor=ProveedorSimulado(), coleccion=coleccion, embeber=vector)

    spans = {s.name: s.attributes for s in memoria.get_finished_spans()}
    assert set(spans) == {"responder", "buscar", "modelo"}
    assert spans["buscar"]["retrieval.documents.0.document.id"]
    assert "30.123.456" not in str(spans) and "[DNI]" in spans["responder"]["input.value"]
