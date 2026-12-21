"""Paso 1: lee los documentos, los limpia, los fragmenta y los guarda en ChromaDB.

    uv run python src/ingesta.py

Se crea una colección por configuración de fragmentado, para poder compararlas en el paso 4.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import chromadb
import yaml
from chromadb.api import ClientAPI
from langchain_text_splitters import RecursiveCharacterTextSplitter

from embeddings import MODELO, embeber_documentos
from modelos import Rol

CARPETA = Path(__file__).resolve().parent.parent / "datos" / "documentos"
ROLES = tuple(r.value for r in Rol)  # los dos roles de la ficha (PE1)


@dataclass(frozen=True)
class Configuracion:
    """Tamaños en caracteres. El solapamiento es ~10 % (baseline de la clase 3)."""

    nombre: str
    tamano: int
    solapamiento: int

    @property
    def coleccion(self) -> str:
        return f"tiendasur_{self.nombre}"


CONFIGURACIONES = {
    c.nombre: c for c in (Configuracion("chico", 200, 20), Configuracion("grande", 800, 80))
}


@dataclass(frozen=True)
class Fragmento:
    id: str
    texto: str
    metadatos: dict


def clave_rol(rol: str) -> str:
    """Nombre del metadato booleano que habilita a un rol, por ejemplo rol_agente."""
    if rol not in ROLES:
        raise ValueError(f"Rol desconocido: {rol!r}")
    return f"rol_{rol}"


def limpiar(texto: str) -> str:
    """Quita los pies de página repetidos, los espacios sobrantes y las líneas en blanco de más."""
    texto = re.sub(r"^TiendaSur · .* · Página \d+ de \d+[ \t]*$", "", texto, flags=re.M)
    texto = re.sub(r"[ \t]+$", "", texto, flags=re.M)
    return re.sub(r"\n{3,}", "\n\n", texto).strip()


def leer_documento(ruta: Path) -> tuple[dict, str]:
    """Devuelve la cabecera validada y el cuerpo limpio.

    Un documento sin roles válidos corta la ingesta: es más seguro que adivinar quién lo puede leer.
    """
    partes = ruta.read_text(encoding="utf-8").split("---\n", 2)
    if len(partes) != 3 or partes[0]:
        raise ValueError(f"{ruta.name}: falta la cabecera YAML")
    meta = yaml.safe_load(partes[1]) or {}
    faltan = {"documento", "titulo", "version", "roles"} - meta.keys()
    if faltan:
        raise ValueError(f"{ruta.name}: faltan campos en la cabecera: {sorted(faltan)}")
    roles = meta["roles"]
    if not isinstance(roles, list) or not roles or not set(roles) <= set(ROLES):
        raise ValueError(f"{ruta.name}: roles inválidos: {roles!r}")
    return meta, limpiar(partes[2])


def fragmentar(meta: dict, cuerpo: str, config: Configuracion) -> list[Fragmento]:
    """Corta primero por sección (## N. Título) y, si no entra, por párrafos, líneas y oraciones.

    Un fragmento nunca mezcla dos secciones, así la cita es exacta.
    """
    cortador = RecursiveCharacterTextSplitter(
        chunk_size=config.tamano,
        chunk_overlap=config.solapamiento,
        separators=["\n\n", "\n", ". ", " ", ""],
        keep_separator="end",
        add_start_index=True,
    )
    roles = {clave_rol(r): r in meta["roles"] for r in ROLES}
    huella = hashlib.sha256((json.dumps(meta, sort_keys=True, default=str) + cuerpo).encode()).hexdigest()
    encabezados = list(re.finditer(r"^## (\d+(?:\.\d+)*)\. (.+)$", cuerpo, flags=re.M))
    if not encabezados:
        raise ValueError(f"{meta['documento']}: no tiene secciones numeradas")

    fragmentos: list[Fragmento] = []
    for i, enc in enumerate(encabezados):
        fin = encabezados[i + 1].start() if i + 1 < len(encabezados) else len(cuerpo)
        seccion, titulo_seccion = enc.groups()
        for parte in cortador.create_documents([cuerpo[enc.end() : fin]]):
            inicio = enc.end() + parte.metadata["start_index"]
            indice = len(fragmentos)
            fragmentos.append(
                Fragmento(
                    id=f"{meta['documento']}:{seccion}:{indice}",
                    # El contexto va dentro del texto: un fragmento suelto dice de dónde salió.
                    texto=f"{meta['titulo']} > {seccion}. {titulo_seccion}\n{parte.page_content}",
                    metadatos={
                        "documento": meta["documento"],
                        "titulo": meta["titulo"],
                        "version": str(meta["version"]),
                        "seccion": seccion,
                        "titulo_seccion": titulo_seccion,
                        "indice": indice,
                        "inicio": inicio,
                        "fin": inicio + len(parte.page_content),
                        "hash_documento": huella,
                        # Siempre los dos booleanos, también en False: así, si un documento pasa
                        # a ser restringido, reingestarlo pisa el permiso viejo.
                        **roles,
                    },
                )
            )
    return fragmentos


def crear_cliente() -> ClientAPI:
    return chromadb.HttpClient(
        host=os.getenv("CHROMA_HOST", "localhost"), port=int(os.getenv("CHROMA_PORT", "8000"))
    )


def ingestar(
    carpeta: Path = CARPETA,
    config: Configuracion = CONFIGURACIONES["grande"],
    cliente: ClientAPI | None = None,
    embeber: Callable[[list[str]], list[list[float]]] = embeber_documentos,
) -> chromadb.Collection:
    """Procesa la carpeta y devuelve la colección. Se puede correr las veces que haga falta."""
    rutas = sorted(Path(carpeta).rglob("*.md"))
    if not rutas:
        raise ValueError(f"No hay documentos .md en {carpeta}")
    # Se lee y valida todo antes de tocar la base.
    fragmentos = [f for r in rutas for f in fragmentar(*leer_documento(r), config)]
    ids = [f.id for f in fragmentos]
    if len(set(ids)) != len(ids):
        raise ValueError("Hay dos documentos con el mismo nombre en la cabecera")
    vectores = embeber([f.texto for f in fragmentos])

    coleccion = (cliente or crear_cliente()).get_or_create_collection(
        config.coleccion,
        embedding_function=None,  # los vectores los calculamos nosotros
        configuration={"hnsw": {"space": "cosine"}},
        metadata={"modelo": MODELO, "tamano": config.tamano, "solapamiento": config.solapamiento},
    )
    # Primero se borra lo que ya no existe, para no dejar versiones viejas consultables.
    sobran = sorted(set(coleccion.get(include=[])["ids"]) - set(ids))
    if sobran:
        coleccion.delete(ids=sobran)
    coleccion.upsert(
        ids=ids,
        embeddings=vectores,
        documents=[f.texto for f in fragmentos],
        metadatas=[f.metadatos for f in fragmentos],
    )
    return coleccion


def main() -> int:
    try:
        cliente = crear_cliente()
    except Exception as e:
        print(f"No me pude conectar a ChromaDB: {e}\n¿Está levantado? docker compose up -d")
        return 1

    for config in CONFIGURACIONES.values():
        coleccion = ingestar(config=config, cliente=cliente)
        metas = coleccion.get(include=["metadatas"])["metadatas"]
        print(f"\n{coleccion.name} (tamaño {config.tamano}, solapamiento {config.solapamiento})")
        print(f"  documentos: {len({m['documento'] for m in metas})} | fragmentos: {len(metas)}")
        for rol in ROLES:
            visibles = [m for m in metas if m[clave_rol(rol)]]
            print(f"  {rol}: puede leer {len(visibles)} fragmentos de {len({m['documento'] for m in visibles})} documentos")

    ejemplo = coleccion.get(where={"documento": "margenes_categoria"}, limit=1)
    print(f"\nEjemplo de fragmento: {ejemplo['ids'][0]}")
    print(json.dumps(ejemplo["metadatas"][0], ensure_ascii=False, indent=2, sort_keys=True))
    print(f"\n{ejemplo['documents'][0]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
