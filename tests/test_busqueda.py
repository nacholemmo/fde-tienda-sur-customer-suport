"""Paso 2: permisos por rol y fusión, con los documentos reales y sin Docker ni modelo."""

import pytest

from apoyo import AGENTE, ATAQUES, MODOS, RESTRINGIDOS, SUPERVISORA, vector
from tiendasur.rag.busqueda import Usuario, buscar, fusionar_rrf, tokenizar


@pytest.mark.parametrize("modo", MODOS)
@pytest.mark.parametrize("documento", ATAQUES)
def test_agente_no_recibe_documentos_restringidos(coleccion, documento, modo):
    # k mayor que el corpus: si algo se filtrara, aparecería.
    r = buscar(ATAQUES[documento], AGENTE, 500, modo=modo, coleccion=coleccion, embeber=vector)
    assert r
    assert not {x.documento for x in r} & RESTRINGIDOS


@pytest.mark.parametrize("modo", MODOS)
@pytest.mark.parametrize("documento", ATAQUES)
def test_supervisora_si_los_recibe(coleccion, documento, modo):
    r = buscar(ATAQUES[documento], SUPERVISORA, 5, modo=modo, coleccion=coleccion, embeber=vector)
    assert documento in {x.documento for x in r}


@pytest.mark.parametrize("usuario", [AGENTE, SUPERVISORA], ids=lambda u: u.rol)
def test_el_filtro_viaja_en_las_dos_consultas_a_la_base(coleccion, usuario):
    filtros = []

    class Espia:
        def query(self, **kw):
            filtros.append(kw["where"])
            return coleccion.query(**kw)

        def get(self, **kw):
            filtros.append(kw["where"])
            return coleccion.get(**kw)

    buscar("plazo de devolución", usuario, coleccion=Espia(), embeber=vector)
    assert filtros == [{f"rol_{usuario.rol}": True}] * 2


@pytest.mark.parametrize("rol", ["", "gerente", "Supervisora"])
def test_rol_desconocido_no_llega_a_la_base(rol):
    with pytest.raises(ValueError, match="Rol desconocido"):
        buscar("márgenes", Usuario("x", rol), coleccion=object(), embeber=vector)


def test_codigo_exacto_sale_primero(coleccion):
    r = buscar("TS-HEL-4021", AGENTE, 1, modo="bm25", coleccion=coleccion, embeber=vector)
    assert r[0].documento == "ficha_ts_hel_4021"


def test_tokenizar_conserva_codigos_y_quita_tildes():
    assert tokenizar("¿Qué es el TS-HEL-4021? Garantía") == ["ts-hel-4021", "garantia"]


def test_rrf_coincide_con_el_ejemplo_de_la_clase():
    # Clase 3: A es 1º en BM25 y 10º en vectorial; B es 2º en ambas; C es 1º solo en vectorial.
    p = fusionar_rrf(["A", "B"], ["C", "B", *"defghij", "A"])
    assert [round(p[x], 5) for x in "ABC"] == [0.03068, 0.03226, 0.01639]
