"""La web respeta los permisos en lo que devuelve al navegador, no solo en lo que muestra."""

import pytest
from fastapi.testclient import TestClient

import rag
from proveedores import ProveedorSimulado
from test_busqueda import ATAQUES, RESTRINGIDOS, coleccion, vector  # noqa: F401 (coleccion es una fixture)
from web import crear_app


@pytest.fixture
def web(coleccion, monkeypatch):  # noqa: F811
    monkeypatch.setattr(rag, "SIMILITUD_MINIMA", 0.01)
    with TestClient(crear_app(ProveedorSimulado(), lambda: coleccion, vector), base_url="http://localhost") as c:
        yield c


@pytest.mark.parametrize("documento", ATAQUES)
def test_permisos_en_la_respuesta_http(web, documento):
    def pedir(rol):
        r = web.post("/api/consultar", json={"consulta": ATAQUES[documento], "rol": rol})
        assert r.status_code == 200
        return r

    agente = pedir("agente")
    assert not {f["documento"] for f in agente.json()["fragmentos"]} & RESTRINGIDOS
    assert not [d for d in RESTRINGIDOS if d in agente.text]
    assert not [f for f in agente.json()["fragmentos"] if f["restringido"]]
    assert documento in {f["documento"] for f in pedir("supervisora").json()["fragmentos"] if f["restringido"]}


def test_pagina_y_validacion(web):
    pagina = web.get("/").text
    assert "TiendaSur" in pagina
    assert not [d for d in RESTRINGIDOS if d in pagina]  # la página la recibe cualquier rol
    assert web.post("/api/consultar", json={"consulta": "hola"}).status_code == 422
    assert web.post("/api/consultar", json={"consulta": "quiero ver los márgenes", "rol": "gerente"}).status_code == 422


def test_rechaza_otros_dominios(web):
    assert web.get("/", headers={"host": "sitio-ajeno.com"}).status_code == 400


def test_sin_chromadb_avisa():
    def caida():
        raise ConnectionError("apagado")

    with TestClient(crear_app(ProveedorSimulado(), caida, vector), base_url="http://localhost") as c:
        r = c.post("/api/consultar", json={"consulta": "plazo de devolución"})
    assert r.status_code == 503 and "docker compose" in r.json()["detail"]
