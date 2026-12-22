"""Proveedores de LLM detrás de una misma interfaz.
El motor solo conoce `Proveedor.completar(...)`; cambiar de Anthropic a otro
proveedor (o al simulado, sin API key) no toca el resto del código.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from typing import Protocol

from tiendasur.motor.modelos import TipoError
from tiendasur.motor.precios import validar_modelo

MODELO_POR_DEFECTO = "claude-haiku-5-5"


@dataclass
class RespuestaModelo:
    texto: str
    tokens_entrada: int
    tokens_salida: int
    modelo: str


class ErrorProveedor(Exception):
    """Error de la API traducido a un tipo propio del motor."""

    def __init__(self, tipo: TipoError, mensaje: str):
        super().__init__(mensaje)
        self.tipo = tipo
        self.mensaje = mensaje


class Proveedor(Protocol):
    modelo: str

    def completar(self, system: str, mensajes: list[dict]) -> RespuestaModelo: ...


class ProveedorAnthropic:
    """Llamada real a la API de Anthropic. La clave sale de ANTHROPIC_API_KEY."""

    def __init__(self, modelo: str | None = None, max_tokens: int = 2048):
        self.modelo = modelo or os.getenv("ANTHROPIC_MODEL") or MODELO_POR_DEFECTO
        # Antes de crear el cliente: un modelo sin precio falla acá, sin gastar una llamada.
        validar_modelo(self.modelo)

        import anthropic  # import local: el modo simulado no necesita el paquete

        self._anthropic = anthropic
        self.max_tokens = max_tokens
        # max_retries: el SDK reintenta solo los 429 / 5xx / errores de red.
        self.cliente = anthropic.Anthropic(max_retries=2, timeout=30.0)

    def completar(self, system: str, mensajes: list[dict]) -> RespuestaModelo:
        a = self._anthropic
        try:
            respuesta = self.cliente.messages.create(
                model=self.modelo,
                max_tokens=self.max_tokens,
                system=system,
                messages=mensajes,
                # Haiku 5.5 piensa por defecto (effort medium). Para clasificar y
                # redactar 2-4 oraciones alcanza con low: menos tokens de salida.
                output_config={"effort": "low"},
            )
        except a.AuthenticationError as e:
            raise ErrorProveedor(TipoError.autenticacion, f"API key inválida o ausente: {e.message}") from e
        except a.RateLimitError as e:
            raise ErrorProveedor(TipoError.limite_uso, f"Límite de uso de la API: {e.message}") from e
        except a.APIConnectionError as e:  # incluye APITimeoutError
            raise ErrorProveedor(TipoError.conexion, f"Sin conexión con la API: {e}") from e
        except a.APIStatusError as e:
            raise ErrorProveedor(TipoError.api, f"Error {e.status_code} de la API: {e.message}") from e

        if respuesta.stop_reason == "refusal":
            raise ErrorProveedor(TipoError.api, "El modelo rechazó la consulta (stop_reason=refusal)")

        # La respuesta puede empezar con bloques de thinking: se leen por tipo.
        # Si cortó por max_tokens, el JSON queda incompleto: falla la validación y se reintenta.
        texto = "".join(b.text for b in respuesta.content if b.type == "text")
        return RespuestaModelo(
            texto=texto,
            tokens_entrada=respuesta.usage.input_tokens,
            tokens_salida=respuesta.usage.output_tokens,
            modelo=respuesta.model,
        )


class ProveedorSimulado:
    """Sin API key. Devuelve respuestas fijas para probar el flujo y el manejo de errores.

    `respuestas` es una lista de textos que devuelve en orden (sirve para forzar una
    salida inválida en el primer intento y válida en el segundo).
    """

    def __init__(self, respuestas: list[str] | None = None):
        self.modelo = "simulado"
        self._respuestas = list(respuestas) if respuestas else []

    def completar(self, system: str, mensajes: list[dict]) -> RespuestaModelo:
        if self._respuestas:
            texto = self._respuestas.pop(0)
        else:
            # Cita el primer fragmento del prompt, para que la cita sea válida.
            m = re.search(r'documento="([^"]+)" seccion="([^"]+)"', str(mensajes[0]["content"]))
            texto = json.dumps(
                {
                    "categoria": "devolucion",
                    "respuesta_sugerida": "Respuesta simulada: no se llamó a ningún modelo.",
                    "politica_citada": {"documento": m[1], "seccion": m[2]} if m else None,
                    "requiere_humano": m is None,
                    "motivo_requiere_humano": None if m else "Sin fragmentos (respuesta simulada)",
                    "confianza": 0.9,
                },
                ensure_ascii=False,
            )
        tokens_entrada = (len(system) + sum(len(str(m["content"])) for m in mensajes)) // 4
        return RespuestaModelo(texto, tokens_entrada, len(texto) // 4, self.modelo)


def crear_proveedor(nombre: str | None = None) -> Proveedor:
    nombre = (nombre or os.getenv("PROVEEDOR_LLM") or "anthropic").lower()
    if nombre == "simulado":
        return ProveedorSimulado()
    if nombre == "anthropic":
        return ProveedorAnthropic()
    raise ValueError(f"Proveedor desconocido: {nombre!r} (usá 'anthropic' o 'simulado')")
