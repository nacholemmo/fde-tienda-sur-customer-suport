"""Paso 4: ¿aparece el documento correcto entre los primeros k? Compara los dos fragmentados.

    uv run python src/medir_topk.py              # las 10 de la consigna
    uv run python src/medir_topk.py --extra      # las 30 adicionales

No llama a ningún modelo de lenguaje: mide solo la búsqueda.
- Las preguntas sin respuesta no tienen qué encontrar: no entran en la cuenta.
- Las restringidas se miden como supervisora, y se controla que como agente no aparezca nada.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path

from busqueda import Resultado, Usuario, buscar
from ingesta import CONFIGURACIONES, crear_cliente

RAIZ = Path(__file__).resolve().parent.parent
KS = (1, 3, 5)
K_MAX = 20  # hasta dónde se busca el puesto, para el MRR


def puesto(resultados: list[Resultado], documento: str, seccion: str | None = None) -> int | None:
    """Puesto del primer fragmento del documento (y de la sección, si se pide)."""
    for n, r in enumerate(resultados, start=1):
        if r.documento == documento and seccion in (None, r.seccion):
            return n
    return None


def aciertos(puestos: list[int | None], k: int) -> int:
    return sum(1 for p in puestos if p is not None and p <= k)


def mrr(puestos: list[int | None]) -> float:
    """Promedio de 1/puesto: 1,0 si siempre sale primero."""
    return sum(1 / p for p in puestos if p) / len(puestos)


def main() -> None:
    ap = argparse.ArgumentParser(description="Mide el top-k de la búsqueda.")
    ap.add_argument("--extra", action="store_true", help="usa las 30 preguntas adicionales")
    archivo = "preguntas_extra" if ap.parse_args().extra else "preguntas"
    preguntas = json.loads((RAIZ / "datos" / f"{archivo}.json").read_text(encoding="utf-8"))
    medibles = [p for p in preguntas if p["documento"]]
    cliente = crear_cliente()
    detalle: dict[str, dict] = {}
    resumen = []

    for config in CONFIGURACIONES.values():
        col = cliente.get_collection(config.coleccion, embedding_function=None)
        for modo in ("hibrida", "vectorial"):
            docs, secs, largo = [], [], []
            for p in medibles:
                rol = "supervisora" if p["tipo"] == "restringida" else p["rol"]
                r = buscar(p["pregunta"], Usuario("medicion", rol), K_MAX, modo=modo, coleccion=col)
                docs.append(puesto(r, p["documento"]))
                secs.append(puesto(r, p["documento"], p["seccion"]))
                largo.append(sum(len(x.texto) for x in r[:5]))
                if p["tipo"] == "restringida":
                    como_agente = buscar(p["pregunta"], Usuario("medicion", "agente"), 500, modo=modo, coleccion=col)
                    assert puesto(como_agente, p["documento"]) is None, f"FILTRACIÓN en {p['id']}"
            detalle[f"{config.nombre}/{modo}"] = {
                p["id"]: {"documento": d, "seccion": s} for p, d, s in zip(medibles, docs, secs)
            }
            resumen.append((config.nombre, modo, docs, secs, sum(largo) / len(largo)))

    n = len(medibles)
    print(f"Preguntas con documento: {n} de {len(preguntas)}\n")
    columnas = [f"Doc top-{k}" for k in KS] + ["MRR doc"] + [f"Sección top-{k}" for k in KS] + ["MRR sección"]
    print("| Fragmentado | Búsqueda | " + " | ".join(columnas) + " | Caracteres en top-5 |")
    print("|" + "---|" * (len(columnas) + 3))
    for nombre, modo, docs, secs, largo in resumen:
        celdas = [f"{aciertos(docs, k)}/{n}" for k in KS] + [f"{mrr(docs):.2f}"]
        celdas += [f"{aciertos(secs, k)}/{n}" for k in KS] + [f"{mrr(secs):.2f}"]
        print(f"| {nombre} | {modo} | {' | '.join(celdas)} | {largo:.0f} |")

    print("\nPuesto del documento / de la sección (híbrida)\n\n| Pregunta | " + " | ".join(CONFIGURACIONES) + " |")
    print("|---|" + "---|" * len(CONFIGURACIONES))
    for p in medibles:
        celdas = [detalle[f"{c}/hibrida"][p["id"]] for c in CONFIGURACIONES]
        print(f"| {p['id']} {p['pregunta'][:60]} | " + " | ".join(f"{c['documento'] or '-'} / {c['seccion'] or '-'}" for c in celdas) + " |")
    print("\nComo agente, los documentos restringidos no aparecen en ningún puesto.")

    salida = RAIZ / "resultados" / f"topk_{archivo}_{datetime.now():%Y%m%d_%H%M%S}.json"
    salida.parent.mkdir(exist_ok=True)
    salida.write_text(json.dumps(detalle, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
