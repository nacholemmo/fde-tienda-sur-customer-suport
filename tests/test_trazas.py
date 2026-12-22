"""Las trazas guardan la consulta enmascarada (H3) y los fragmentos con su puntaje."""

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from apoyo import vector
from tiendasur import config
from tiendasur.motor import motor
from tiendasur.motor.modelos import Entrada
from tiendasur.motor.proveedores import ProveedorSimulado
from tiendasur.rag import responder as rag


def test_traza_completa_y_sin_datos_personales(coleccion, monkeypatch):
    memoria = InMemorySpanExporter()
    proveedor = TracerProvider()
    proveedor.add_span_processor(SimpleSpanProcessor(memoria))
    for modulo in (rag, motor):
        monkeypatch.setattr(modulo, "trazador", proveedor.get_tracer("test"))
    monkeypatch.setattr(config, "SIMILITUD_MINIMA", 0.01)

    entrada = Entrada(consulta="Quiero devolver el sillón, mi DNI es 30.123.456")
    rag.responder(entrada, proveedor=ProveedorSimulado(), coleccion=coleccion, embeber=vector)

    spans = {s.name: s.attributes for s in memoria.get_finished_spans()}
    assert set(spans) == {"responder", "buscar", "modelo"}
    assert spans["buscar"]["retrieval.documents.0.document.id"]
    assert "30.123.456" not in str(spans) and "[DNI]" in spans["responder"]["input.value"]
