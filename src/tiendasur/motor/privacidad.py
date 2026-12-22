"""H3: enmascarar DNI y tarjetas antes de mandar texto al modelo externo."""

import re

# Tarjeta: 13 a 19 dígitos, con o sin espacios o guiones entre grupos.
_TARJETA = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
# DNI argentino: 7 u 8 dígitos, con o sin puntos (12.345.678 o 12345678).
_DNI = re.compile(r"\b\d{1,2}\.?\d{3}\.?\d{3}\b")


def enmascarar(texto: str) -> str:
    """Reemplaza tarjetas por [TARJETA] y DNI por [DNI]. Primero tarjetas, que son más largas."""
    texto = _TARJETA.sub("[TARJETA]", texto)
    return _DNI.sub("[DNI]", texto)
