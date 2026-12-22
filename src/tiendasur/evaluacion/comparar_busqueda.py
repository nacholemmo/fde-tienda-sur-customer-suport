"""Compara vectorial y híbrida con consultas de código o nombre exacto.

    uv run tiendasur-comparar
"""

from __future__ import annotations

from tiendasur.config import CONFIGURACIONES, DOCUMENTOS
from tiendasur.rag.busqueda import Usuario, buscar
from tiendasur.rag.chroma import abrir_coleccion, crear_cliente
from tiendasur.rag.ingesta import leer_documento

CODIGOS_ERROR = {"E-12": "4012", "E-21": "4021", "E-31": "4102", "E-13": "4120"}


def consultas() -> list[tuple[str, str]]:
    casos = []
    for ruta in sorted((DOCUMENTOS / "productos").glob("*.md")):
        meta, _ = leer_documento(ruta)
        nombre, codigo = meta["titulo"].removesuffix(")").split(" (")
        casos += [(f"¿Qué características tiene el {codigo}?", meta["documento"]), (nombre, meta["documento"])]
    casos += [(f"La heladera muestra {e}, ¿qué hago?", f"ficha_ts_hel_{n}") for e, n in CODIGOS_ERROR.items()]
    casos += [("¿Cuándo entrega Logística Ñandú?", "envios"), ("¿Correo Austral coordina horario?", "envios")]
    return casos


def main() -> None:
    usuario = Usuario("comparacion", "agente")
    cliente = crear_cliente()
    casos = consultas()
    for config in CONFIGURACIONES.values():
        col = abrir_coleccion(config.nombre, cliente)
        aciertos = {"vectorial": 0, "hibrida": 0}
        print(f"\n{col.name}\n| Consulta | Esperado | Vectorial #1 | Híbrida #1 |\n|---|---|---|---|")
        for consulta, esperado in casos:
            celdas = []
            for modo in aciertos:
                primero = buscar(consulta, usuario, 1, modo=modo, coleccion=col)[0].documento
                aciertos[modo] += primero == esperado
                celdas.append(f"{'✅' if primero == esperado else '❌'} {primero}")
            print(f"| {consulta} | {esperado} | {' | '.join(celdas)} |")
        print(f"Aciertos en top-1: vectorial {aciertos['vectorial']}/{len(casos)}, híbrida {aciertos['hibrida']}/{len(casos)}")


if __name__ == "__main__":
    main()
