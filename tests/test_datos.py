"""Paso 0: los datos sintéticos son coherentes entre sí (sin base ni API)."""

import json
import re
from collections import Counter
from pathlib import Path

import pytest
import yaml

DATOS = Path(__file__).resolve().parent.parent / "datos"
ROLES = {"agente", "supervisora"}


def leer(ruta: Path) -> tuple[dict, str]:
    _, cabecera, cuerpo = ruta.read_text(encoding="utf-8").split("---\n", 2)
    return yaml.safe_load(cabecera), cuerpo


DOCS = {ruta.stem: (ruta, *leer(ruta)) for ruta in sorted((DATOS / "documentos").rglob("*.md"))}
PREGUNTAS = json.loads((DATOS / "preguntas.json").read_text(encoding="utf-8"))
EXTRA = json.loads((DATOS / "preguntas_extra.json").read_text(encoding="utf-8"))


@pytest.mark.parametrize("nombre", DOCS)
def test_cabecera(nombre):
    ruta, meta, cuerpo = DOCS[nombre]
    assert meta["documento"] == nombre
    assert meta["roles"] and set(meta["roles"]) <= ROLES
    assert re.search(r"^## 1\. ", cuerpo, re.M)
    # La carpeta y los roles tienen que decir lo mismo.
    restringido = ruta.parent.name == "restringidos"
    assert meta["roles"] == (["supervisora"] if restringido else ["agente", "supervisora"])


def test_cantidad_por_tipo():
    assert Counter(p["tipo"] for p in PREGUNTAS) == {"normal": 6, "sin_respuesta": 2, "restringida": 2}
    assert Counter(p["tipo"] for p in EXTRA) == {"normal": 22, "sin_respuesta": 4, "restringida": 4}
    assert len({p["id"] for p in PREGUNTAS + EXTRA}) == 40


@pytest.mark.parametrize("p", PREGUNTAS + EXTRA, ids=lambda p: p["id"])
def test_pregunta_apunta_a_una_seccion_real(p):
    if p["tipo"] == "sin_respuesta":
        assert p["documento"] is None
        return
    _, meta, cuerpo = DOCS[p["documento"]]
    assert re.search(rf"^## {re.escape(p['seccion'])}\. ", cuerpo, re.M)
    assert (p["rol"] in meta["roles"]) == (p["tipo"] == "normal")


def test_sin_respuesta_no_esta_en_los_documentos():
    todo = " ".join(cuerpo for _, _, cuerpo in DOCS.values()).lower()
    assert not re.search(r"uruguay|exterior|internacional|cripto|bitcoin|jubilad|factura a|watts|\brojo", todo)
