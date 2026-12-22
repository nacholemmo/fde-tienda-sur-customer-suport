"""Precios publicados por modelo, en USD por millón de tokens.
Claude Haiku 5.5 tiene dos tarifas según el largo del prompt: hasta 100K tokens de
entrada, USD 0,10 / 0,50; por encima, USD 0,50 / 2,50. El motor manda prompts de
~1K tokens, así que siempre aplica la primera.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Precio:
    entrada: float  # USD por 1M de tokens de entrada
    salida: float  # USD por 1M de tokens de salida
    entrada_largo: float | None = None  # tarifa para prompts de más de `umbral_largo`
    salida_largo: float | None = None
    umbral_largo: int | None = None


PRECIOS: dict[str, Precio] = {
    "claude-haiku-5-5": Precio(0.10, 0.50, 0.50, 2.50, 100_000),
    "claude-sonnet-5-5": Precio(2.00, 10.00),
    "claude-opus-5-5": Precio(4.00, 20.00),
    "simulado": Precio(0.0, 0.0),
}


class ModeloSinPrecio(ValueError):
    """El modelo no está en PRECIOS: no se podría calcular el costo de la llamada."""


def validar_modelo(modelo: str) -> Precio:
    """Devuelve el precio del modelo o falla si no está cargado.

    Se llama al crear el proveedor, antes de cualquier llamada a la API: así un modelo
    sin precio falla al arrancar y no después de haber pagado la consulta.
    """
    precio = PRECIOS.get(modelo)
    if precio is None:
        disponibles = ", ".join(m for m in PRECIOS if m != "simulado")
        raise ModeloSinPrecio(
            f"No hay precio cargado para el modelo {modelo!r}. "
            f"Modelos con precio: {disponibles}. Agregalo en src/tiendasur/motor/precios.py o cambiá ANTHROPIC_MODEL."
        )
    return precio


def calcular_costo(modelo: str, tokens_entrada: int, tokens_salida: int) -> float:
    """Costo en USD de una llamada, a partir de los tokens del campo usage."""
    precio = validar_modelo(modelo)
    entrada, salida = precio.entrada, precio.salida
    if precio.umbral_largo is not None and tokens_entrada > precio.umbral_largo:
        entrada, salida = precio.entrada_largo, precio.salida_largo
    return tokens_entrada / 1_000_000 * entrada + tokens_salida / 1_000_000 * salida
