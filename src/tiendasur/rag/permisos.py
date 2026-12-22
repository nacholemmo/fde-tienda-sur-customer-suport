"""Roles y el metadato que habilita a cada uno. Lo usan la ingesta y la búsqueda."""

from __future__ import annotations

from tiendasur.motor.modelos import Rol

ROLES = tuple(r.value for r in Rol)  # los dos roles de la ficha (PE1)


def clave_rol(rol: str) -> str:
    """Nombre del metadato booleano que habilita a un rol, por ejemplo rol_agente."""
    if rol not in ROLES:
        raise ValueError(f"Rol desconocido: {rol!r}")
    return f"rol_{rol}"
