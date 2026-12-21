"""Paso 2: búsqueda híbrida (vectorial + BM25) con el permiso aplicado en la consulta a la base.

    uv run python src/busqueda.py "¿Qué es el TS-HEL-4021?" --rol agente
"""

from __future__ import annotations

import argparse
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

import chromadb
from rank_bm25 import BM25Okapi

from embeddings import embeber_consulta
from ingesta import CONFIGURACIONES, ROLES, clave_rol, crear_cliente

CANDIDATOS = 20  # cuántos trae cada búsqueda antes de fusionar
K_RRF = 60

Modo = Literal["hibrida", "vectorial", "bm25"]

_VACIAS = set(
    "a al algo ante como con cual cuales cuando cuanto cuantos de del desde donde el ella en entre es esa ese "
    "eso esta este esto fue ha hace hago hasta hay la las le les lo los me mi mis muy no nos o para pero por "
    "porque que quien se ser si sin sobre son su sus te tengo tiene tu un una uno y ya yo".split()
)


@dataclass(frozen=True)
class Usuario:
    """Quién consulta. El rol viene de la sesión, nunca del texto de la consulta."""

    nombre: str
    rol: str


@dataclass(frozen=True)
class Resultado:
    documento: str
    fragmento_id: str
    texto: str
    puntaje: float  # RRF en la híbrida; coseno o BM25 en los otros modos
    titulo: str
    seccion: str
    similitud: float | None  # coseno, si apareció en la búsqueda vectorial
    puesto_vectorial: int | None
    puesto_bm25: int | None
    restringido: bool = False  # True si hay algún rol que no lo puede leer


def tokenizar(texto: str) -> list[str]:
    """Minúsculas, sin tildes ni palabras vacías. Un código (TS-HEL-4021) queda como un solo token."""
    plano = unicodedata.normalize("NFKD", texto.lower())
    plano = "".join(c for c in plano if not unicodedata.combining(c))
    return [t for t in re.findall(r"[a-z0-9]+(?:-[a-z0-9]+)*", plano) if t not in _VACIAS]


def fusionar_rrf(*rankings: list[str]) -> dict[str, float]:
    """Reciprocal Rank Fusion: suma 1 / (60 + puesto). Usa puestos porque las escalas no se comparan."""
    puntajes: dict[str, float] = {}
    for ranking in rankings:
        for puesto, id_ in enumerate(ranking, start=1):
            puntajes[id_] = puntajes.get(id_, 0.0) + 1 / (K_RRF + puesto)
    return puntajes


def buscar(
    consulta: str,
    usuario: Usuario,
    k: int = 5,
    *,
    modo: Modo = "hibrida",
    coleccion: chromadb.Collection | None = None,
    embeber: Callable[[str], list[float]] = embeber_consulta,
) -> list[Resultado]:
    """Devuelve los k mejores fragmentos que el rol del usuario puede leer."""
    # Un rol desconocido falla acá: nunca se consulta la base sin filtro.
    filtro = {clave_rol(usuario.rol): True}
    if coleccion is None:
        coleccion = crear_cliente().get_collection(
            CONFIGURACIONES["grande"].coleccion, embedding_function=None
        )

    datos: dict[str, tuple[str, dict]] = {}
    similitud: dict[str, float] = {}
    bm25: dict[str, float] = {}

    if modo != "bm25":
        r = coleccion.query(
            query_embeddings=[embeber(consulta)],
            n_results=max(CANDIDATOS, k),
            where=filtro,
            include=["documents", "metadatas", "distances"],
        )
        for id_, texto, meta, distancia in zip(
            r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0]
        ):
            datos[id_] = (texto, meta)
            similitud[id_] = 1 - distancia

    if modo != "vectorial":
        # Con este tamaño de corpus se arma en cada consulta: siempre usa los permisos vigentes.
        r = coleccion.get(where=filtro, include=["documents", "metadatas"])
        terminos = set(tokenizar(consulta))
        corpus = [tokenizar(t) for t in r["documents"]]
        if terminos and any(corpus):
            puntajes = BM25Okapi(corpus).get_scores(sorted(terminos))
            # Sin ninguna palabra en común no es candidato.
            hallados = [i for i, tokens in enumerate(corpus) if terminos & set(tokens)]
            hallados.sort(key=lambda i: (-puntajes[i], r["ids"][i]))
            for i in hallados[: max(CANDIDATOS, k)]:
                datos[r["ids"][i]] = (r["documents"][i], r["metadatas"][i])
                bm25[r["ids"][i]] = float(puntajes[i])

    finales = {"vectorial": similitud, "bm25": bm25}.get(modo) if modo != "hibrida" else None
    if finales is None:
        finales = fusionar_rrf(list(similitud), list(bm25))
    puesto_v = {id_: n for n, id_ in enumerate(similitud, start=1)}
    puesto_b = {id_: n for n, id_ in enumerate(bm25, start=1)}

    mejores = sorted(finales, key=lambda id_: (-finales[id_], id_))[:k]
    return [
        Resultado(
            documento=datos[id_][1]["documento"],
            fragmento_id=id_,
            texto=datos[id_][0],
            puntaje=round(finales[id_], 5),
            titulo=datos[id_][1]["titulo"],
            seccion=datos[id_][1]["seccion"],
            similitud=round(similitud[id_], 4) if id_ in similitud else None,
            puesto_vectorial=puesto_v.get(id_),
            puesto_bm25=puesto_b.get(id_),
            restringido=not all(datos[id_][1][clave_rol(r)] for r in ROLES),
        )
        for id_ in mejores
    ]


def main() -> None:
    p = argparse.ArgumentParser(description="Busca en los documentos de TiendaSur.")
    p.add_argument("consulta")
    p.add_argument("--rol", choices=ROLES, default="agente")
    p.add_argument("--modo", choices=["hibrida", "vectorial", "bm25"], default="hibrida")
    p.add_argument("-k", type=int, default=5)
    a = p.parse_args()
    for n, r in enumerate(buscar(a.consulta, Usuario("cli", a.rol), a.k, modo=a.modo), start=1):
        print(f"{n}. {r.documento} · sección {r.seccion} · puntaje {r.puntaje} "
              f"(vectorial #{r.puesto_vectorial or '-'}, BM25 #{r.puesto_bm25 or '-'})")
        print("   " + r.texto.replace("\n", " ")[:160])


if __name__ == "__main__":
    main()
