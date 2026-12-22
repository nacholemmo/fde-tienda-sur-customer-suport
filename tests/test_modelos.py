import pytest
from pydantic import ValidationError

from tiendasur.motor.modelos import Entrada, Salida

SALIDA_OK = {
    "categoria": "devolucion",
    "respuesta_sugerida": "Podés devolverlo dentro de los 30 días desde la entrega.",
    "politica_citada": {"documento": "politica_devoluciones", "seccion": "1"},
    "requiere_humano": False,
    "motivo_requiere_humano": None,
    "confianza": 0.9,
}


def test_entrada_normaliza_id_pedido():
    assert Entrada(consulta="Quiero devolver mi pedido", id_pedido=" a-1043 ").id_pedido == "A-1043"


@pytest.mark.parametrize(
    "cambios, campo",
    [
        ({"consulta": "hola"}, "consulta"),  # largo mínimo
        ({"id_pedido": "1043"}, "id_pedido"),  # patrón
        ({"rol": "gerente"}, "rol"),  # Enum
        ({"monto_ars": -1}, "monto_ars"),  # rango
    ],
)
def test_entrada_invalida(cambios, campo):
    datos = {"consulta": "Quiero devolver mi pedido", "id_pedido": "A-1043", **cambios}
    with pytest.raises(ValidationError) as e:
        Entrada(**datos)
    assert e.value.errors()[0]["loc"] == (campo,)


def test_salida_valida():
    assert Salida(**SALIDA_OK).confianza == 0.9


@pytest.mark.parametrize(
    "cambios, campo",
    [
        ({"categoria": "reclamo"}, "categoria"),
        ({"confianza": 1.5}, "confianza"),
        ({"respuesta_sugerida": "ok"}, "respuesta_sugerida"),
        ({"politica_citada": {"documento": "politica_devoluciones", "seccion": "uno"}}, "politica_citada.seccion"),
    ],
)
def test_salida_invalida(cambios, campo):
    with pytest.raises(ValidationError) as e:
        Salida(**{**SALIDA_OK, **cambios})
    assert ".".join(map(str, e.value.errors()[0]["loc"])) == campo


def test_sin_politica_tiene_que_ir_a_humano():
    with pytest.raises(ValidationError, match="politica_citada es obligatoria"):
        Salida(**{**SALIDA_OK, "politica_citada": None})


def test_humano_sin_motivo_falla():
    with pytest.raises(ValidationError, match="motivo_requiere_humano es obligatorio"):
        Salida(**{**SALIDA_OK, "requiere_humano": True})
