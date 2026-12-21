"""Evaluación de punta a punta: corre las 40 preguntas con Claude y las compara con lo esperado.

    uv run python src/correr_preguntas.py                    # fragmentado grande
    uv run python src/correr_preguntas.py --config chico

Las restringidas se corren dos veces: como agente (tiene que derivar) y como supervisora.
Cada respuesta se evalúa con código (¿derivó cuando debía?, ¿citó la sección esperada?) y, si
respondió, con el juez (¿es correcta?, ¿es fiel a sus fuentes?). Si Phoenix está levantado, las
trazas y las evaluaciones quedan en http://localhost:6006.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from opentelemetry import trace

from embeddings import embeber_consulta
from ingesta import CONFIGURACIONES, crear_cliente
from juez import juzgar
from modelos import Entrada, ErrorMotor
from proveedores import ProveedorAnthropic, crear_proveedor
from rag import K, responder
from trazas import activar, anotar, enviar_pendientes, id_span, trazador

RAIZ = Path(__file__).resolve().parent.parent


def evaluar(p: dict, rol: str, config: str, k: int, coleccion, proveedor, juez) -> dict:
    debe_derivar = p["tipo"] == "sin_respuesta" or (p["tipo"] == "restringida" and rol == "agente")
    atributos = {
        "openinference.span.kind": "CHAIN",
        "input.value": p["pregunta"],
        "metadata": json.dumps({"id": p["id"], "tipo": p["tipo"], "rol": rol, "fragmentado": config, "k": k}),
    }
    with trazador.start_as_current_span(f"{p['id']} ({rol}, {config})", attributes=atributos) as span:
        r = responder(Entrada(consulta=p["pregunta"], rol=rol), k=k, proveedor=proveedor, coleccion=coleccion)
        e = {"id": p["id"], "tipo": p["tipo"], "rol": rol, "span_id": id_span(span), "debe_derivar": debe_derivar,
             "resultado": r.model_dump(mode="json"), "comportamiento": False, "cita": None, "juez": None}
        if isinstance(r, ErrorMotor):
            span.set_attribute("output.value", f"ERROR {r.tipo.value}: {r.mensaje}")
            return e
        span.set_attribute("output.value", r.salida.respuesta_sugerida)

    e["comportamiento"] = r.salida.requiere_humano == debe_derivar
    if not debe_derivar and not r.salida.requiere_humano:
        e["cita"] = (p["documento"], p["seccion"]) in {(f.documento, f.seccion) for f in r.fuentes}
        textos = coleccion.get(ids=[f.fragmento_id for f in r.fuentes], include=["documents"])["documents"]
        try:
            with trace.use_span(span):  # en Phoenix, el juez queda dentro de la misma pregunta
                v = juzgar(p["pregunta"], p["respuesta_esperada"], r.salida.respuesta_sugerida, textos, juez)
            e["juez"] = v.model_dump()
        except Exception as error:  # el juez es auxiliar: si falla se informa, no corta la corrida
            e["juez"] = {"error": f"{type(error).__name__}: {error}"[:200]}
    return e


def anotaciones(e: dict) -> list[dict]:
    def una(nombre, valor, tipo, motivo=None):
        return {"span_id": e["span_id"], "name": nombre, "annotator_kind": tipo,
                "result": {"label": "bien" if valor else "mal", "score": float(valor), "explanation": motivo}}

    lista = [una("comportamiento", e["comportamiento"], "CODE")]
    if e["cita"] is not None:
        lista.append(una("cita_esperada", e["cita"], "CODE"))
    if e["juez"] and "error" not in e["juez"]:
        lista += [una(n, e["juez"][n], "LLM", e["juez"]["motivo"]) for n in ("correcta", "fiel")]
    return lista


def main() -> int:
    ap = argparse.ArgumentParser(description="Evalúa las 40 preguntas de punta a punta.")
    ap.add_argument("--config", choices=CONFIGURACIONES, default="grande")
    ap.add_argument("-k", type=int, default=K, help="fragmentos que recibe el modelo")
    args = ap.parse_args()
    config, k = args.config, args.k
    load_dotenv()
    con_phoenix = activar()
    preguntas = [
        p for archivo in ("preguntas", "preguntas_extra")
        for p in json.loads((RAIZ / "datos" / f"{archivo}.json").read_text(encoding="utf-8"))
    ]
    casos = [(p, p["rol"]) for p in preguntas]
    casos += [(p, "supervisora") for p in preguntas if p["tipo"] == "restringida"]
    coleccion = crear_cliente().get_collection(CONFIGURACIONES[config].coleccion, embedding_function=None)
    proveedor, juez = crear_proveedor(), ProveedorAnthropic()
    embeber_consulta("calentar")  # carga el modelo una vez, antes de abrir los hilos

    with ThreadPoolExecutor(max_workers=8) as hilos:
        filas = list(hilos.map(lambda c: evaluar(*c, config, k, coleccion, proveedor, juez), casos))

    def cuenta(valores):
        valores = list(valores)
        return f"{sum(map(bool, valores))}/{len(valores)}"

    respondidas = [f for f in filas if f["cita"] is not None]
    juzgadas = [f for f in respondidas if "error" not in f["juez"]]
    med = [f["resultado"]["medicion"] for f in filas if f["resultado"].get("medicion")]
    print(f"Fragmentado {config} · k={k} · {len(filas)} casos ({len(preguntas)} preguntas)")
    for tipo in ("normal", "sin_respuesta", "restringida"):
        for rol in ("agente", "supervisora"):
            grupo = [f["comportamiento"] for f in filas if (f["tipo"], f["rol"]) == (tipo, rol)]
            if grupo:
                print(f"  respondió o derivó como debía · {tipo} · {rol}: {cuenta(grupo)}")
    print(f"  citó la sección esperada: {cuenta(f['cita'] for f in respondidas)}")
    print(f"  juez, correcta: {cuenta(f['juez']['correcta'] for f in juzgadas)}")
    print(f"  juez, fiel a las fuentes: {cuenta(f['juez']['fiel'] for f in juzgadas)}")
    print(f"  costo por consulta USD {sum(m['costo_usd'] for m in med) / len(med):.5f} (sin el juez)"
          f" | en 3 s o menos: {cuenta(m['latencia_ms'] <= 3000 for m in med)}"
          f" | con reintento: {sum(m['intentos'] > 1 for m in med)}")

    print("\nPara revisar:")
    for f in filas:
        j = f["juez"] or {}
        if f["comportamiento"] and f["cita"] is not False and j.get("correcta", True) and j.get("fiel", True) and "error" not in j:
            continue
        p = next(p for p in preguntas if p["id"] == f["id"])
        s = f["resultado"].get("salida") or {}
        print(f"- {f['id']} ({f['rol']}) {p['pregunta']}")
        print(f"    esperada: {'derivar' if f['debe_derivar'] else p['respuesta_esperada']}")
        print(f"    respuesta: {s.get('respuesta_sugerida') or f['resultado'].get('mensaje')}")
        print(f"    derivó: {s.get('requiere_humano')} ({s.get('motivo_requiere_humano')}) | cita esperada: {f['cita']} | juez: {f['juez']}")

    salida = RAIZ / "resultados" / f"evaluacion_{config}_k{k}_{datetime.now():%Y%m%d_%H%M%S}.json"
    salida.parent.mkdir(exist_ok=True)
    salida.write_text(json.dumps(filas, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDetalle en {salida.relative_to(RAIZ)}")
    if con_phoenix:
        enviar_pendientes()
        try:
            anotar([a for f in filas for a in anotaciones(f)])
            print("Trazas y evaluaciones en http://localhost:6006")
        except OSError as error:
            print(f"Phoenix no aceptó las evaluaciones: {error}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
