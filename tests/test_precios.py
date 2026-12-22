import json

import pytest

from tiendasur.motor.modelos import Entrada
from tiendasur.motor.motor import motor
from tiendasur.motor.precios import ModeloSinPrecio, calcular_costo, validar_modelo
from tiendasur.motor.proveedores import (
    ProveedorSimulado,
    RespuestaModelo,
    crear_proveedor,
)
from tiendasur.rag.busqueda import Resultado


def test_modelo_con_precio():
    assert validar_modelo("claude-haiku-5-5").entrada == 0.10


def test_modelo_sin_precio_falla_al_crear_el_proveedor(monkeypatch):
    # Falla antes de crear el cliente de la API: no se paga ninguna llamada.
    monkeypatch.setenv("ANTHROPIC_MODEL", "claude-inexistente")
    with pytest.raises(ModeloSinPrecio, match="claude-inexistente"):
        crear_proveedor("anthropic")


def test_costo_haiku():
    # 100.000 de entrada a USD 0,10/M + 100.000 de salida a USD 0,50/M
    assert calcular_costo("claude-haiku-5-5", 100_000, 100_000) == pytest.approx(0.06)


def test_costo_haiku_prompt_largo_usa_la_otra_tarifa():
    # Más de 100.000 tokens de entrada: USD 0,50 / 2,50 por millón
    assert calcular_costo("claude-haiku-5-5", 200_000, 100_000) == pytest.approx(0.35)


def test_costo_con_el_modelo_validado_aunque_la_api_devuelva_otro_nombre():
    valida = json.dumps({
        "categoria": "devolucion",
        "respuesta_sugerida": "Podés devolverlo dentro de los 30 días desde la entrega.",
        "politica_citada": {"documento": "politica_devoluciones", "seccion": "1"},
        "requiere_humano": False,
        "motivo_requiere_humano": None,
        "confianza": 0.9,
    })

    class ConNombreDistinto(ProveedorSimulado):
        def __init__(self):
            super().__init__()
            self.modelo = "claude-haiku-5-5"

        def completar(self, system, mensajes):
            return RespuestaModelo(valida, 1000, 500, "claude-haiku-5-5-variante")

    fragmento = Resultado("politica_devoluciones", "id", "texto", 0.03, "Devoluciones", "1", 0.9, 1, 1)
    r = motor(Entrada(consulta="Quiero devolver mi pedido"), ConNombreDistinto(), [fragmento])
    assert r.ok
    assert r.medicion.modelo == "claude-haiku-5-5-variante"
    assert r.medicion.costo_usd == pytest.approx(0.00035)
