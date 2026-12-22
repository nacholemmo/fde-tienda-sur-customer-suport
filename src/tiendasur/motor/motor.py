"""Motor LLM de TiendaSur (PE2): consulta + fragmentos -> modelo -> salida validada + medición.

En la PE3 las políticas dejan de estar fijas en el prompt: llegan como fragmentos recuperados.
El punto de entrada es rag.responder().
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Sequence

from pydantic import ValidationError

from tiendasur.motor.modelos import (
    UMBRAL_APROBACION,
    CampoFallido,
    Categoria,
    Entrada,
    ErrorMotor,
    Medicion,
    ResultadoMotor,
    Salida,
    TipoError,
)
from tiendasur.motor.precios import calcular_costo
from tiendasur.motor.privacidad import enmascarar
from tiendasur.motor.prompts import REINTENTO_PROMPT, armar_system_prompt, armar_user
from tiendasur.motor.proveedores import ErrorProveedor, Proveedor, crear_proveedor
from tiendasur.rag.busqueda import Resultado
from tiendasur.trazas import atributos_llm, trazador

log = logging.getLogger("motor")

MAX_INTENTOS = 2  # un intento + un reintento


def _limpiar_json(texto: str) -> str:
    """Quita un bloque ```json ... ``` si el modelo lo agregó igual."""
    texto = texto.strip()
    m = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", texto, flags=re.DOTALL)
    return m.group(1) if m else texto


def _campos_fallidos(error: ValidationError) -> list[CampoFallido]:
    return [
        CampoFallido(
            campo=".".join(str(p) for p in err["loc"]) or "(objeto completo)",
            error=err["msg"],
        )
        for err in error.errors()
    ]


def _citas_sin_respaldo(salida: Salida, fragmentos: Sequence[Resultado]) -> list[CampoFallido]:
    """Cada cita tiene que ser de una sección que el modelo recibió. Se verifica en código."""
    recibidas = {(f.documento, f.seccion) for f in fragmentos}
    citas = ([salida.politica_citada] if salida.politica_citada else []) + salida.otras_citas
    return [
        CampoFallido(
            campo="citas",
            error=f"{c.documento} sección {c.seccion} no está entre los fragmentos recibidos",
        )
        for c in citas
        if (c.documento, c.seccion) not in recibidas
    ]


def _requiere_aprobacion(entrada: Entrada, salida: Salida) -> bool:
    """H2: la regla del monto se aplica en código, no se le pide al modelo."""
    return (
        salida.categoria == Categoria.devolucion
        and entrada.monto_ars is not None
        and entrada.monto_ars > UMBRAL_APROBACION
    )


def motor(
    entrada: Entrada, proveedor: Proveedor | None, fragmentos: Sequence[Resultado]
) -> ResultadoMotor | ErrorMotor:
    """`fragmentos` ya viene filtrado por rol: acá no se decide ningún permiso."""
    proveedor = proveedor or crear_proveedor()
    system = armar_system_prompt()
    mensajes: list[dict] = [
        {
            "role": "user",
            "content": armar_user(
                consulta=enmascarar(entrada.consulta),  # H3
                id_pedido=entrada.id_pedido,
                canal=entrada.canal.value,
                rol=entrada.rol.value,
                fragmentos=fragmentos,
            ),
        }
    ]

    tokens_entrada = tokens_salida = 0
    # El costo se calcula con el modelo que se validó al crear el proveedor; el nombre que
    # devuelve la API (`modelo`) solo se informa en la medición.
    modelo_precio = modelo = proveedor.modelo
    inicio = time.perf_counter()

    def medicion(intentos: int) -> Medicion:
        return Medicion(
            modelo=modelo,
            tokens_entrada=tokens_entrada,
            tokens_salida=tokens_salida,
            costo_usd=round(calcular_costo(modelo_precio, tokens_entrada, tokens_salida), 8),
            latencia_ms=round((time.perf_counter() - inicio) * 1000, 1),
            intentos=intentos,
        )

    fallidos: list[CampoFallido] = []
    for intento in range(1, MAX_INTENTOS + 1):
        try:
            with trazador.start_as_current_span("modelo", attributes=atributos_llm(system, mensajes)) as span:
                respuesta = proveedor.completar(system, mensajes)
                span.set_attributes({
                    "llm.model_name": respuesta.modelo,
                    "llm.token_count.prompt": respuesta.tokens_entrada,
                    "llm.token_count.completion": respuesta.tokens_salida,
                    "llm.token_count.total": respuesta.tokens_entrada + respuesta.tokens_salida,
                    "llm.output_messages.0.message.role": "assistant",
                    "llm.output_messages.0.message.content": respuesta.texto,
                })
        except ErrorProveedor as e:
            log.error("Error de la API (intento %d): %s", intento, e.mensaje)
            return ErrorMotor(
                tipo=e.tipo,
                mensaje=e.mensaje,
                medicion=medicion(intento) if tokens_entrada else None,
            )

        modelo = respuesta.modelo
        tokens_entrada += respuesta.tokens_entrada
        tokens_salida += respuesta.tokens_salida

        try:
            salida = Salida.model_validate_json(_limpiar_json(respuesta.texto))
            fallidos = _citas_sin_respaldo(salida, fragmentos)
        except ValidationError as e:
            fallidos = _campos_fallidos(e)
        if fallidos:
            log.warning(
                "Salida inválida (intento %d/%d): %s",
                intento,
                MAX_INTENTOS,
                "; ".join(f"{f.campo}: {f.error}" for f in fallidos),
            )
            # Para el reintento se le muestra al modelo su respuesta y qué falló.
            mensajes += [
                {"role": "assistant", "content": respuesta.texto or "(vacío)"},
                {
                    "role": "user",
                    "content": REINTENTO_PROMPT.format(
                        errores="\n".join(f"- {f.campo}: {f.error}" for f in fallidos)
                    ),
                },
            ]
            continue

        return ResultadoMotor(
            salida=salida,
            requiere_aprobacion_supervisora=_requiere_aprobacion(entrada, salida),
            medicion=medicion(intento),
        )

    return ErrorMotor(
        tipo=TipoError.validacion,
        mensaje=f"La salida del modelo no se pudo validar después de {MAX_INTENTOS} intentos",
        campos_fallidos=fallidos,
        medicion=medicion(MAX_INTENTOS),
    )

