"""Paso 3: responde solo con lo recuperado y cita sus fuentes.

    uv run tiendasur-responder "¿Hasta cuándo puedo devolver un sillón?" --rol agente
    PROVEEDOR_LLM=simulado uv run tiendasur-responder "..."     # sin API key

Hay tres barreras contra inventar:
1. Si nada se parece a la consulta, se deriva a una persona sin llamar al modelo.
2. El modelo tiene la instrucción de derivar si los fragmentos no contienen la respuesta.
3. El código rechaza cualquier cita que no esté entre los fragmentos recuperados.
"""

from __future__ import annotations

import argparse
import logging
import sys
from collections.abc import Callable

import chromadb
from dotenv import load_dotenv

from tiendasur import config
from tiendasur.config import K
from tiendasur.motor.modelos import (
    Categoria,
    Entrada,
    ErrorMotor,
    Fuente,
    ResultadoRAG,
    Salida,
)
from tiendasur.motor.motor import motor
from tiendasur.motor.precios import ModeloSinPrecio
from tiendasur.motor.privacidad import enmascarar
from tiendasur.motor.proveedores import Proveedor, crear_proveedor
from tiendasur.rag.busqueda import Resultado, Usuario, buscar
from tiendasur.rag.embeddings import embeber_consulta
from tiendasur.rag.permisos import ROLES
from tiendasur.trazas import activar, atributos_documentos, enviar_pendientes, trazador


def _derivar(motivo: str) -> ResultadoRAG:
    return ResultadoRAG(
        salida=Salida(
            categoria=Categoria.otra,
            respuesta_sugerida="No encontré información para responder esto. Lo tiene que revisar una persona.",
            requiere_humano=True,
            motivo_requiere_humano=motivo,
            confianza=0.0,
        ),
        requiere_aprobacion_supervisora=False,
        fuentes=[],
        medicion=None,
    )


def responder(
    entrada: Entrada,
    *,
    k: int = K,
    proveedor: Proveedor | None = None,
    coleccion: chromadb.Collection | None = None,
    embeber: Callable[[str], list[float]] = embeber_consulta,
) -> ResultadoRAG | ErrorMotor:
    """Busca con el rol de la entrada, responde con el motor de la PE2 y agrega las fuentes."""
    return responder_con_fragmentos(entrada, k=k, proveedor=proveedor, coleccion=coleccion, embeber=embeber)[0]


def responder_con_fragmentos(
    entrada: Entrada,
    *,
    k: int = K,
    proveedor: Proveedor | None = None,
    coleccion: chromadb.Collection | None = None,
    embeber: Callable[[str], list[float]] = embeber_consulta,
) -> tuple[ResultadoRAG | ErrorMotor, list[Resultado]]:
    """Igual que responder(), más los fragmentos recuperados (ya filtrados por rol) para mostrarlos."""
    atributos = {
        "openinference.span.kind": "CHAIN",
        "input.value": enmascarar(entrada.consulta),  # H3: tampoco se guardan datos personales
        "user.id": entrada.rol.value,
    }
    with trazador.start_as_current_span("responder", attributes=atributos) as span:
        fragmentos = _recuperar(entrada, k, coleccion, embeber)
        r = _responder(entrada, fragmentos, proveedor)
        span.set_attributes({"output.value": r.model_dump_json(), "output.mime_type": "application/json"})
        return r, fragmentos


def _recuperar(entrada, k, coleccion, embeber) -> list[Resultado]:
    usuario = Usuario("motor", entrada.rol.value)
    atributos = {"openinference.span.kind": "RETRIEVER", "input.value": enmascarar(entrada.consulta)}
    with trazador.start_as_current_span("buscar", attributes=atributos) as span:
        fragmentos = buscar(entrada.consulta, usuario, k, coleccion=coleccion, embeber=embeber)
        span.set_attributes(atributos_documentos(fragmentos))
    return fragmentos


def _responder(entrada: Entrada, fragmentos: list[Resultado], proveedor) -> ResultadoRAG | ErrorMotor:
    similitudes = [f.similitud for f in fragmentos if f.similitud is not None]
    if not similitudes or max(similitudes) < config.SIMILITUD_MINIMA:
        return _derivar("Ningún documento disponible se parece a la consulta.")

    resultado = motor(entrada, proveedor, fragmentos)
    if isinstance(resultado, ErrorMotor):
        return resultado

    salida = resultado.salida
    if salida.requiere_humano:
        # Si se deriva, no se muestran citas: no respaldan ninguna respuesta.
        salida = salida.model_copy(update={"politica_citada": None, "otras_citas": []})
    citas = ([salida.politica_citada] if salida.politica_citada else []) + salida.otras_citas
    citadas = {(c.documento, c.seccion) for c in citas}
    return ResultadoRAG(
        salida=salida,
        requiere_aprobacion_supervisora=resultado.requiere_aprobacion_supervisora,
        medicion=resultado.medicion,
        fuentes=[
            Fuente(
                documento=f.documento, titulo=f.titulo, seccion=f.seccion,
                fragmento_id=f.fragmento_id, puntaje=f.puntaje,
            )
            for f in fragmentos
            if (f.documento, f.seccion) in citadas
        ],
    )


def main() -> int:
    load_dotenv()
    activar()
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Responde con los documentos de TiendaSur.")
    p.add_argument("consulta")
    p.add_argument("--rol", choices=ROLES, default="agente")
    p.add_argument("--monto", type=int, default=None, help="monto en pesos, si se conoce")
    p.add_argument("-k", type=int, default=K)
    a = p.parse_args()
    try:
        proveedor = crear_proveedor()
    except ModeloSinPrecio as e:
        print(f"Error de configuración: {e}")
        return 2
    r = responder(Entrada(consulta=a.consulta, rol=a.rol, monto_ars=a.monto), k=a.k, proveedor=proveedor)
    enviar_pendientes()
    print(r.model_dump_json(indent=2))
    return 0 if r.ok else 1


if __name__ == "__main__":
    sys.exit(main())
