"""Paso 1: ingesta contra una base en memoria y vectores falsos (sin Docker ni modelo)."""

import chromadb
import pytest

from tiendasur.config import CONFIGURACIONES
from tiendasur.config import DOCUMENTOS as CARPETA
from tiendasur.rag.ingesta import fragmentar, ingestar, leer_documento, limpiar
from tiendasur.rag.permisos import ROLES, clave_rol

CHICO, GRANDE = CONFIGURACIONES["chico"], CONFIGURACIONES["grande"]


def vectores_falsos(textos):
    return [[float(len(t)), 1.0, 0.0] for t in textos]


@pytest.fixture
def cliente(tmp_path_factory):
    return chromadb.PersistentClient(str(tmp_path_factory.mktemp("chroma")))


def escribir(carpeta, nombre="doc", roles="[agente, supervisora]", cuerpo="## 1. Uno\n\nHola."):
    (carpeta / f"{nombre}.md").write_text(
        f'---\ndocumento: {nombre}\ntitulo: Doc\nversion: "1"\nroles: {roles}\n---\n{cuerpo}\n', encoding="utf-8"
    )


def test_limpiar_quita_pies_de_pagina():
    assert limpiar("Uno  \n\nTiendaSur · Documento interno · Página 2 de 3\n\nDos") == "Uno\n\nDos"


@pytest.mark.parametrize("config", CONFIGURACIONES.values(), ids=lambda c: c.nombre)
def test_fragmentos_de_los_documentos_reales(config):
    for ruta in CARPETA.rglob("*.md"):
        meta, cuerpo = leer_documento(ruta)
        assert "Página" not in cuerpo
        for f in fragmentar(meta, cuerpo, config):
            m = f.metadatos
            assert m["fin"] - m["inicio"] <= config.tamano
            assert f.texto.endswith(cuerpo[m["inicio"] : m["fin"]])  # el rango es exacto
            assert {r for r in ROLES if m[clave_rol(r)]} == set(meta["roles"])


@pytest.mark.parametrize("roles", ["[]", "[gerente]", "agente", "null"])
def test_roles_invalidos_cortan_la_ingesta(tmp_path, cliente, roles):
    escribir(tmp_path, roles=roles)
    with pytest.raises(ValueError, match="roles"):
        ingestar(tmp_path, GRANDE, cliente, vectores_falsos)


def test_reingestar_no_duplica(cliente):
    n = ingestar(CARPETA, CHICO, cliente, vectores_falsos).count()
    assert ingestar(CARPETA, CHICO, cliente, vectores_falsos).count() == n


def test_restringir_un_documento_pisa_el_permiso_viejo(tmp_path, cliente):
    escribir(tmp_path)
    assert ingestar(tmp_path, GRANDE, cliente, vectores_falsos).get(where={"rol_agente": True})["ids"]
    escribir(tmp_path, roles="[supervisora]")
    c = ingestar(tmp_path, GRANDE, cliente, vectores_falsos)
    assert not c.get(where={"rol_agente": True})["ids"]
    assert c.get(where={"rol_supervisora": True})["ids"]


def test_borrar_un_documento_lo_saca_de_la_base(tmp_path, cliente):
    escribir(tmp_path, "queda")
    escribir(tmp_path, "se_va")
    ingestar(tmp_path, GRANDE, cliente, vectores_falsos)
    (tmp_path / "se_va.md").unlink()
    c = ingestar(tmp_path, GRANDE, cliente, vectores_falsos)
    assert {m["documento"] for m in c.get()["metadatas"]} == {"queda"}
