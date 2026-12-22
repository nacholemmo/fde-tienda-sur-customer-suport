# TiendaSur · RAG con permisos y búsqueda híbrida (PE3)

Proyecto del curso Forward Deployed Engineer (Coderhouse). TiendaSur es un e-commerce ficticio cuyo
equipo de atención resuelve a mano unas 120 consultas por día.

El asistente busca en los documentos internos, responde solo con lo que encuentra, cita la sección y
deriva a una persona cuando no hay evidencia. Cada rol recibe únicamente lo que puede leer.

```
consulta + rol ─► filtro por rol en ChromaDB ─┬─► vectorial (e5) ─┐
                                              └─► BM25 ───────────┴─► RRF ─► 10 fragmentos ─► Claude ─► respuesta + fuentes
                                                                                                        o requiere_humano
```

## Puesta en marcha, paso a paso

**Hace falta:** Docker con Compose, [uv](https://docs.astral.sh/uv/) y una API key de Anthropic. Los
puertos 8000, 6006, 8080 y 8090 tienen que estar libres.

**1. Clonar e instalar.** uv descarga Python 3.12 si no está.

```bash
git clone https://github.com/nacholemmo/fde-tienda-sur-customer-suport.git
cd fde-tienda-sur-customer-suport
uv venv
uv pip install -e ".[dev]"     # instala el paquete y sus comandos
```

**2. Comprobar que quedó bien.** No necesita Docker, ni la API key, ni el modelo de embeddings.

```bash
uv run pytest
```

**3. Configurar la API key.** Completar `ANTHROPIC_API_KEY` en `.env`. Ese archivo no se sube al repo.

```bash
cp .env.example .env
```

**4. Levantar los servicios.** La primera vez descarga las imágenes y compila el cliente web.

```bash
docker compose up -d
docker compose ps        # tienen que aparecer chroma, chroma-ui y phoenix
```

**5. Cargar los documentos.** La primera vez descarga el modelo de embeddings (~465 MB).

```bash
uv run tiendasur-ingesta
```

Tiene que terminar con 20 documentos en cada colección: 199 fragmentos en `tiendasur_chico` y 89 en
`tiendasur_grande`.

**6. Consultar**, desde la web o desde la terminal:

```bash
uv run tiendasur-web        # http://localhost:8080, Ctrl+C para cortar
uv run tiendasur-responder "¿Hasta cuándo puedo devolver un sillón?" --rol agente
```

**7. Opcional: ver las trazas en Phoenix.** Entrar a http://localhost:6006 (la primera vez,
`admin@localhost` / `admin`; pide cambiarla), crear una clave en *Settings > API Keys* y ponerla en
`.env` como `PHOENIX_API_KEY`. Desde ahí, cada consulta queda registrada.

**8. Repetir las mediciones.**

```bash
uv run tiendasur-comparar      # vectorial contra híbrida, 30 consultas con códigos y nombres
uv run tiendasur-medir-topk             # top-k de las 10 preguntas, con los dos fragmentados
uv run tiendasur-medir-topk --extra     # lo mismo con las 30 adicionales
uv run tiendasur-correr-preguntas       # las 40 respondidas por Claude (~USD 0,05)
```

**Para apagar:** `docker compose stop`. Los datos quedan guardados y vuelven con `docker compose up -d`.

### Direcciones

| Dirección | Qué es |
|---|---|
| http://localhost:8080 | Web para consultar al RAG y comparar roles (`tiendasur-web`) |
| http://localhost:8090 | Cliente web de ChromaDB: qué hay guardado |
| http://localhost:6006 | Phoenix: cómo se armó cada respuesta |
| http://localhost:8000 | API de ChromaDB |

Todo escucha solo en `127.0.0.1`.

### Si algo falla

| Síntoma | Qué hacer |
|---|---|
| "No me pude conectar a ChromaDB" | `docker compose up -d` |
| La web dice que no hay conexión con ChromaDB | Lo mismo, y después la ingesta |
| `tipo: autenticacion` en la respuesta | Revisar `ANTHROPIC_API_KEY` en `.env` |
| "Phoenix rechazó la conexión (401)" | Falta `PHOENIX_API_KEY`; el RAG anda igual, sin trazas |
| El cliente de ChromaDB no conecta ("Network Error") | En *Server URL* va `http://localhost:8000`, no `8080`. Si sigue apareciendo `8080`, recargar con Ctrl+Shift+R |
| Se borró o editó algo en la base | Volver a correr la ingesta |

## Estructura

El código es un paquete instalable (`tiendasur`), separado según su función:

```
├── pyproject.toml                    # dependencias, comandos y configuración de pytest
├── compose.yaml, chroma-config.yaml  # ChromaDB, su cliente web y Phoenix
├── datos/
│   ├── documentos/                   # 20 documentos ficticios con sus roles
│   ├── preguntas.json                # las 10 de la consigna
│   └── preguntas_extra.json          # 30 adicionales
├── src/tiendasur/
│   ├── config.py                     # rutas y valores ajustables: fragmentado, k, umbral, puertos
│   ├── trazas.py                     # envío de trazas a Phoenix
│   ├── rag/                          # lo que pide la consigna
│   │   ├── ingesta.py                #   ingestar(): limpia, fragmenta y guarda
│   │   ├── busqueda.py               #   buscar(): filtro por rol, vectorial + BM25, RRF
│   │   ├── responder.py              #   responder(): respuesta con fuentes
│   │   ├── permisos.py               #   roles y el metadato que habilita a cada uno
│   │   ├── embeddings.py             #   multilingual-e5-small, local
│   │   └── chroma.py                 #   conexión a ChromaDB
│   ├── motor/                        # el motor de la PE2: modelo, prompt, validación, costos
│   ├── evaluacion/                   # mediciones y juez; no son parte del producto
│   └── web/                          # interfaz web (FastAPI + una página HTML)
└── tests/                            # conftest.py arma una base temporal con los documentos reales
```

### Comandos

| Comando | Qué hace |
|---|---|
| `uv run tiendasur-ingesta` | Carga los documentos en ChromaDB |
| `uv run tiendasur-buscar "consulta" --rol agente` | Muestra los fragmentos que encuentra la búsqueda |
| `uv run tiendasur-responder "consulta" --rol agente` | Responde con fuentes, en JSON |
| `uv run tiendasur-web` | Interfaz web en http://localhost:8080 |
| `uv run tiendasur-comparar` | Vectorial contra híbrida, 30 consultas |
| `uv run tiendasur-medir-topk [--extra]` | Top-k con los dos fragmentados |
| `uv run tiendasur-correr-preguntas` | Las 40 preguntas respondidas por Claude |

El detalle de cada paso y sus resultados está abajo.

## Paso 0: datos sintéticos

Todo el contenido es inventado. Está en `datos/`:

| Carpeta / archivo | Contenido | Roles |
| --- | --- | --- |
| `documentos/politicas/` | devoluciones, cambios, garantías, envíos, guía de atención | agente, supervisora |
| `documentos/productos/` | 12 fichas en 3 familias con códigos parecidos (`TS-HEL-4012`, `TS-HEL-4021`...) | agente, supervisora |
| `documentos/restringidos/` | márgenes, excepciones, historial de aprobaciones | solo supervisora |
| `preguntas.json` | 6 normales, 2 sin respuesta, 2 sobre documentos restringidos | |

- Los permisos se declaran en la cabecera YAML de cada documento (`roles`).
- Las secciones están numeradas para poder citarlas.
- Los pies de página repetidos ("Página 1 de 3") son ruido a propósito: los limpia la ingesta.

## Paso 1: ingesta

```bash
docker compose up -d                              # ChromaDB en 127.0.0.1:8000
uv run tiendasur-ingesta                      # procesa todo; se puede repetir sin duplicar
```

- **Limpieza:** quita los pies de página repetidos y los espacios sobrantes.
- **Fragmentado:** corta por sección y, si no entra, por párrafo, línea y oración. Hay dos
  configuraciones, cada una en su colección: `tiendasur_chico` (200 caracteres, solapamiento 20) y
  `tiendasur_grande` (800, solapamiento 80).
- **Metadatos:** documento, título, versión, sección, posición, hash y un booleano por rol
  (`rol_agente`, `rol_supervisora`), que es lo que filtra la búsqueda.
- **Embeddings:** `multilingual-e5-small`, local (se descarga una vez, ~465 MB, en `.modelos/`).
- Un documento sin roles válidos corta la ingesta.

### Cliente web de ChromaDB

`docker compose up -d` también levanta [chromadb-ui](https://github.com/BlackyDrum/chromadb-ui) en
http://localhost:8090. Sirve para ver qué quedó guardado después de la ingesta.

**Cómo usarlo:**

1. Abrir http://localhost:8090.
2. Revisar que *Server URL* diga `http://localhost:8000`. El cliente trae `8080` fijo, que acá es
   nuestra web; `compose.yaml` lo cambia al arrancar. *Tenant* y *Database* se dejan como están.
3. Tocar **Connect to Chroma**. A la izquierda aparecen las dos colecciones: `tiendasur_chico` y
   `tiendasur_grande`.
4. Elegir `tiendasur_grande`, que es la que usa `responder()`. La tabla muestra cada fragmento con
   su id, su texto y sus metadatos. Arriba a la izquierda está la configuración de la colección
   (modelo, tamaño y solapamiento).
5. Para ver los permisos, escribir un nombre de documento en *Search the current table*. Por
   ejemplo, `margenes_categoria` muestra sus 3 fragmentos con `rol_agente: false` y
   `rol_supervisora: true`.

**Cuidados:**

- Los íconos de tacho y los botones *Edit document* y *Edit metadata* **cambian la base de
  verdad**. Si se toca algo sin querer, `uv run tiendasur-ingesta` lo repone.
- Muestra los fragmentos de todos los roles: es una herramienta interna, no para los agentes.
- Su búsqueda por texto (*Query Viewer*) no usa nuestro modelo de embeddings, así que sus
  resultados no son los del RAG. Para buscar como el sistema: `uv run tiendasur-buscar` o la web.
- `chroma-config.yaml` le permite leer la base desde el navegador solo a este cliente
  (`http://localhost:8090`).

## Paso 2: búsqueda híbrida con permisos

```bash
uv run tiendasur-buscar "¿Qué margen bruto tenemos en Muebles?" --rol supervisora
uv run tiendasur-comparar            # vectorial contra híbrida, 30 consultas
uv run pytest                                     # no necesita Docker ni el modelo
```

- **Permisos antes de buscar:** el `where` por rol viaja en las dos consultas a ChromaDB. El índice
  BM25 se arma solo con los fragmentos permitidos. Un rol desconocido da error.
- **Fusión:** 20 candidatos de cada búsqueda, combinados con RRF (constante 60).
- **Resultado:** en 30 consultas de código o nombre exacto, el documento correcto sale primero en
  26 con la vectorial y en 30 con la híbrida, con los dos fragmentados.

## Paso 3: responder con fuentes

```bash
cp .env.example .env                              # y completar ANTHROPIC_API_KEY
uv run tiendasur-responder "¿Hasta cuándo puedo devolver un sillón?" --rol agente
PROVEEDOR_LLM=simulado uv run tiendasur-responder "¿Hasta cuándo puedo devolver un sillón?"   # sin API key
```

`responder(entrada)` recibe la `Entrada` de la PE2 y devuelve la `Salida` más `fuentes`. El motor es
el de la PE2, con dos cambios: las políticas ya no están fijas en el prompt, sino que llegan como
fragmentos recuperados, y las citas dejan de ser una lista cerrada.

Barreras contra inventar:

1. Si nada se parece a la consulta (similitud menor a 0,81), deriva sin llamar al modelo.
2. El modelo deriva si los fragmentos no contienen la respuesta.
3. El código rechaza una cita que no esté entre los fragmentos recuperados, y reintenta una vez.

## Paso 4: medición

```bash
uv run tiendasur-medir-topk                       # top-k, las 10 preguntas de la consigna
uv run tiendasur-medir-topk --extra               # top-k, las 30 adicionales
uv run tiendasur-correr-preguntas # respuestas de las 40 con Claude (~USD 0,05 con el juez)
```

### Top-k de la consigna (`datos/preguntas.json`)

Búsqueda híbrida, sobre las 8 preguntas que tienen documento (las otras 2 no tienen respuesta):

| Fragmentado | Doc top-1 | Doc top-3 | Doc top-5 | Sección top-1 | Sección top-3 | Sección top-5 |
|---|---|---|---|---|---|---|
| chico (200) | 8/8 | 8/8 | 8/8 | 5/8 | 7/8 | 8/8 |
| grande (800) | 7/8 | 8/8 | 8/8 | 5/8 | 8/8 | 8/8 |

La pregunta P06 se reescribió después de la primera corrida, porque no decía el modelo de heladera.

### 30 preguntas adicionales (`datos/preguntas_extra.json`)

22 normales, 4 sin respuesta y 4 restringidas, escritas antes de medir. 26 tienen documento:

| Fragmentado | Búsqueda | Doc top-1 | Doc top-3 | Doc top-5 | Sección top-1 | Sección top-3 | Sección top-5 |
|---|---|---|---|---|---|---|---|
| chico | híbrida | 21 | 23 | 26 | 18 | 22 | 24 |
| chico | vectorial | 23 | 26 | 26 | 18 | 23 | 23 |
| grande | híbrida | 21 | 24 | 25 | 17 | 22 | 24 |
| grande | vectorial | 22 | 24 | 26 | 15 | 22 | 26 |

- **Los dos fragmentados quedan prácticamente empatados** también con más preguntas.
- **La híbrida no gana siempre.** Con códigos sí (30/30 contra 26/30, paso 2). En preguntas en
  lenguaje natural, la vectorial sola quedó igual o apenas mejor: BM25 suma coincidencias de
  palabras comunes que no ayudan.

### Respuestas completas con Claude

40 preguntas, 46 casos: las 6 restringidas se corren como agente y como supervisora.

| Fragmentado | k | Respondió las normales | Derivó sin respuesta | Restringidas: agente deriva / supervisora responde | Citó la sección esperada | Costo por consulta |
|---|---|---|---|---|---|---|
| chico | 5 | 23/28 | 6/6 | 6/6 y 6/6 | 29/29 | USD 0,00044 |
| chico | 10 | 23/28 | 6/6 | 6/6 y 6/6 | 29/29 | USD 0,00049 |
| grande | 5 | 23/28 | 6/6 | 6/6 y 6/6 | 28/29 | USD 0,00051 |
| grande | 10 | 25/28 | 6/6 | 6/6 y 6/6 | 31/31 | USD 0,00065 |

- **El sistema falla para el lado seguro:** las normales que no salieron fueron derivaciones de más,
  no respuestas equivocadas. El juez marcó correctas todas las respuestas que dio.
- Una de esas derivaciones (E18, Defensa del Consumidor) es discutible: la guía pide derivar.
- Es una corrida por configuración: una diferencia de 1 o 2 casos puede ser azar. La de grande con
  k = 10 se repitió y dio lo mismo (25/28 y 31/31): es la que usa `responder()`.
- Solo cerca de un tercio de las respuestas llega en 3 s o menos (la meta de la H1 es 95 %).

**El juez** (`evaluacion/juez.py`) es el mismo modelo que responde, así que sirve para encontrar casos que
revisar, no como nota final. Es severo con la fidelidad: varias de sus marcas son por frases como "es
información interna". Un acierto real fue E01, donde la respuesta usó una sección sin citarla.

## Phoenix: ver las trazas

`docker compose up -d` también levanta [Phoenix](https://github.com/Arize-ai/phoenix) en
http://localhost:6006. Cada consulta deja una traza con tres partes: `responder`, `buscar` (los
fragmentos, su puntaje y su puesto en cada búsqueda) y `modelo` (el prompt completo, la respuesta y
los tokens). `correr_preguntas.py` le agrega las evaluaciones.

- La versión 23 exige autenticación en Docker: hay que crear una clave en *Settings > API Keys* y
  ponerla en `.env` como `PHOENIX_API_KEY`. Sin la clave, todo funciona igual, pero sin trazas.
- La consulta se guarda con el DNI y las tarjetas enmascarados.
- Muestra fragmentos de todos los roles: es una herramienta interna, no para los agentes.

## Interfaz web (extra, no la pide la consigna)

```bash
docker compose up -d
uv run tiendasur-web        # http://localhost:8080
```

Se elige el rol, se escribe la consulta y se ven la respuesta, las fuentes y los fragmentos
recuperados con su puesto en cada búsqueda. **Comparar** corre la misma consulta con los dos roles.

- El rol se elige en la pantalla solo porque es una demo local. En un sistema real sale del login.
- El servidor escucha en 127.0.0.1 y al navegador solo le manda lo que ese rol puede leer.
