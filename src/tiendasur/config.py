"""Rutas y valores ajustables, todos en un lugar.

Las direcciones de los servicios se leen de variables de entorno (ver .env.example).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

# Rutas
RAIZ = Path(__file__).resolve().parents[2]
DATOS = RAIZ / "datos"
DOCUMENTOS = DATOS / "documentos"
RESULTADOS = RAIZ / "resultados"
CACHE_MODELOS = RAIZ / ".modelos"

# Embeddings
MODELO_EMBEDDINGS = "intfloat/multilingual-e5-small"
DIMENSIONES = 384


# Fragmentado: una colección de ChromaDB por configuración, para poder compararlas.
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
CONFIGURACION_ELEGIDA = "grande"  # la que gana en la medición (README, paso 4)

# Búsqueda
CANDIDATOS = 20  # cuántos trae cada búsqueda antes de fusionar
K_RRF = 60  # constante de la fusión RRF

# Respuesta
K = 10  # fragmentos que recibe el modelo; con 5, el párrafo correcto a veces quedaba afuera
# Piso bajo a propósito: solo corta lo claramente ajeno (recetas, empleo), que da 0,79 a 0,83.
# No separa todo: "¿Envíos a Uruguay?" da 0,85, igual que preguntas con respuesta (desde 0,84).
# Esos casos los resuelve el modelo. Vale para multilingual-e5-small; con otro modelo, recalibrar.
SIMILITUD_MINIMA = 0.81

# Servicios
PUERTO_WEB = 8080
PROYECTO_PHOENIX = "tiendasur-rag"
