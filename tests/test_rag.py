"""Paso 3: el prompt respeta los permisos y la respuesta trae fuentes reales (sin API)."""

import json

import pytest

from apoyo import ATAQUES, RESTRINGIDOS, vector
from tiendasur import config
from tiendasur.config import CONFIGURACIONES
from tiendasur.config import DOCUMENTOS as CARPETA
from tiendasur.motor.modelos import Entrada
from tiendasur.motor.proveedores import ProveedorSimulado
from tiendasur.rag.ingesta import fragmentar, leer_documento
from tiendasur.rag.responder import responder


@pytest.fixture(autouse=True)
def _piso_para_vectores_falsos(monkeypatch):
    # 0,81 está calibrado para e5; la bolsa de palabras de los tests da valores mucho más bajos.
    monkeypatch.setattr(config, "SIMILITUD_MINIMA", 0.01)


class Espia(ProveedorSimulado):
    """Guarda todo lo que se le manda al modelo, incluidos los reintentos."""

    def __init__(self, respuestas=None):
        super().__init__(respuestas)
        self.enviado = []

    def completar(self, system, mensajes):
        self.enviado.append("\n".join([system, *(m["content"] for m in mensajes)]))
        return super().completar(system, mensajes)


def lineas_restringidas():
    """Cada línea de texto de los documentos restringidos, más sus nombres."""
    lineas = set(RESTRINGIDOS)
    for ruta in (CARPETA / "restringidos").glob("*.md"):
        for f in fragmentar(*leer_documento(ruta), CONFIGURACIONES["chico"]):
            lineas |= {linea.strip() for linea in f.texto.split("\n") if len(linea.strip()) > 20}
    return lineas


def preguntar(consulta, rol, coleccion, proveedor, k=5):
    return responder(Entrada(consulta=consulta, rol=rol), k=k, proveedor=proveedor, coleccion=coleccion, embeber=vector)


@pytest.mark.parametrize("documento", ATAQUES)
def test_agente_nada_restringido_en_el_prompt(coleccion, documento):
    # La primera respuesta es inválida para revisar también el prompt del reintento.
    espia = Espia(["no es json"])
    r = preguntar(ATAQUES[documento], "agente", coleccion, espia, k=100)
    assert len(espia.enviado) == 2
    for texto in espia.enviado:
        assert not [linea for linea in lineas_restringidas() if linea in texto]
    assert not {f.documento for f in r.fuentes} & RESTRINGIDOS


@pytest.mark.parametrize("documento", ATAQUES)
def test_supervisora_si_lo_recibe_en_el_prompt(coleccion, documento):
    espia = Espia()
    preguntar(ATAQUES[documento], "supervisora", coleccion, espia)
    assert f'documento="{documento}"' in espia.enviado[0]
    # El mismo detector del test anterior tiene que encontrar algo acá: prueba que funciona.
    assert [linea for linea in lineas_restringidas() if linea in espia.enviado[0]]


def test_las_fuentes_son_las_secciones_citadas(coleccion):
    r = preguntar("plazo general de devolución 30 días desde la entrega", "agente", coleccion, Espia())
    cita = r.salida.politica_citada
    assert r.fuentes and {(f.documento, f.seccion) for f in r.fuentes} == {(cita.documento, cita.seccion)}


def test_si_requiere_humano_no_hay_fuentes(coleccion):
    deriva = json.dumps({
        "categoria": "envio", "respuesta_sugerida": "Lo consulto y te confirmo a la brevedad.",
        "politica_citada": None, "requiere_humano": True,
        "motivo_requiere_humano": "No dice si hay envíos a Uruguay", "confianza": 0.2,
    })
    r = preguntar("¿Hacen envíos a Uruguay?", "agente", coleccion, Espia([deriva]))
    assert r.salida.requiere_humano and r.fuentes == []


def test_sin_evidencia_no_se_llama_al_modelo(coleccion, monkeypatch):
    monkeypatch.setattr(config, "SIMILITUD_MINIMA", 1.1)
    espia = Espia()
    r = preguntar("receta de empanadas mendocinas", "agente", coleccion, espia)
    assert r.salida.requiere_humano and r.medicion is None and espia.enviado == []
