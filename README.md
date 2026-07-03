# Freundt Labs - Webinar: De la Automatización al Agente de IA

Demo educativo usado en el webinar del 1 de julio de 2026 de Freundt Labs. Recorre, con código funcional, el camino desde una automatización tradicional hasta un agente de IA autónomo, pasando por LangChain, una base de datos vectorial (RAG) y LangGraph.

Es material de aprendizaje, no un producto listo para producción. La idea es que puedas leer el código, ejecutarlo, romperlo y entender por qué se comporta como se comporta en cada etapa.

## Qué construye este demo

```
Automatización tradicional
        |
    LangChain
        |
Base de datos vectorial (RAG)
        |
    LangGraph
        |
   Agente de IA
```

Cada parte resuelve el mismo problema (avisar a los usuarios registrados en un webinar) con un enfoque distinto, para que se pueda comparar directamente cuánto control tiene el programador sobre el flujo y cuánto le delega al modelo.

## Estructura del proyecto

```
APP/
├── main.py             Punto de entrada, menú interactivo
├── automation.py       Parte 1: automatización tradicional
├── langchain_flow.py   Parte 2: LangChain
├── vector_db.py        Parte 3: FAISS + RAG
├── langgraph_flow.py   Parte 4: LangGraph
├── agent.py            Parte 5: agente de IA
├── tools.py             Herramientas que usa el agente
├── csv_loader.py        Carga y limpieza del CSV
├── prompts.py           Prompts centralizados
├── models.py            Configuración del LLM (Groq)
├── config.py            Variables de entorno
├── usuarios.csv         Datos ficticios del webinar
├── .env.example         Plantilla de configuración
├── requirements.txt     Dependencias
├── faiss_index/         Se genera al ejecutar (índice vectorial)
└── logs/                Se genera al ejecutar (logs y correos simulados)
```

`faiss_index/` y `logs/` no vienen en el repositorio: se crean solos la primera vez que corres el proyecto.

## Requisitos previos

- Python 3.10 o superior
- Una cuenta gratuita en [Groq](https://console.groq.com) (para el LLM)
- Opcional: una cuenta gratuita en [Resend](https://resend.com) (solo si vas a enviar correos reales)

## Instalación

```bash
git clone <url-de-tu-fork>
cd APP

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac / Linux

pip install -r requirements.txt

copy .env.example .env       # Windows
# cp .env.example .env       # Mac / Linux
```

Después de copiar el `.env`, ábrelo y completa tus propias claves siguiendo la sección de abajo. Luego ejecuta:

```bash
python main.py
```

## Configurar las claves API

El proyecto necesita dos servicios externos. Ambos tienen plan gratuito y no piden tarjeta para el nivel que usa este demo.

### 1. Groq (obligatorio, es el LLM)

1. Crea una cuenta en [console.groq.com](https://console.groq.com).
2. Genera una API key.
3. Pégala en tu `.env`:

```
GROQ_API_KEY=gsk_tu_clave_aqui
GROQ_MODEL=llama-3.3-70b-versatile
```

Groq va cambiando qué modelos tiene disponibles y a veces retira alguno (por ejemplo `llama3-70b-8192` ya no existe). Si el proyecto falla con un error de modelo no encontrado, revisa la lista actual en [console.groq.com/docs/models](https://console.groq.com/docs/models) y actualiza `GROQ_MODEL`. `llama-3.1-8b-instant` es una alternativa más rápida y con más cuota diaria si te topas con un límite de tokens.

### 2. Resend (opcional, solo para enviar correos reales)

Si dejas `DEMO_MODE=True` no necesitas esta clave: los correos se simulan y quedan escritos en `logs/correos_simulados.txt`.

Si quieres ver el envío real:

1. Crea una cuenta en [resend.com](https://resend.com).
2. Genera una API key y pégala en tu `.env` como `RESEND_API_KEY`.
3. Ten en cuenta esta limitación importante: **sin verificar un dominio propio, tu cuenta de Resend queda en modo de prueba**. En ese modo solo puedes enviar usando `onboarding@resend.dev` como remitente, y los correos únicamente llegan a la dirección de correo con la que te registraste en Resend, sin importar qué destinatario pongas en el código o en el CSV.
4. Para enviar a cualquier destinatario real, tienes que verificar un dominio propio en [resend.com/domains](https://resend.com/domains) y usar un remitente de ese dominio (por ejemplo `webinar@tudominio.com`) en `FROM_EMAIL`.

Si quieres probar el envío real sin comprar un dominio, la forma más simple es poner tu propio correo en algunas filas del `usuarios.csv` (así verás llegar los mensajes) y dejar el resto tal cual: verás cómo el sistema maneja los envíos que fallan por no tener dominio verificado, lo cual también es útil para entender el manejo de errores.

### Modo demo

```
DEMO_MODE=True
```

Con `DEMO_MODE=True` los correos no se envían de verdad, se guardan en `logs/correos_simulados.txt`. Es el modo recomendado para explorar el proyecto sin gastar cuota de Resend.

## Sobre la base de datos vectorial (Parte 3)

`vector_db.py` implementa RAG con FAISS. En vez de usar un modelo de embeddings neuronal como `all-MiniLM-L6-v2` (que descarga unos 90 MB de HuggingFace la primera vez y puede quedarse trabado si la conexión es lenta o inestable), el proyecto usa una clase propia llamada `EmbeddingLocal`: genera vectores de 384 dimensiones a partir de hashing de palabras, sin descargar nada ni depender de internet.

No entiende sinónimos ni contexto como un modelo neuronal real, pero encuentra coincidencias por palabra clave y permite mostrar el flujo completo de RAG (recuperar, aumentar el contexto, generar respuesta) de forma instantánea. Si quieres usar embeddings semánticos de verdad, cambia `EmbeddingLocal` por `HuggingFaceEmbeddings("all-MiniLM-L6-v2")` en `vector_db.py` (ya está declarada la dependencia en `requirements.txt`).

## Conceptos que recorre el demo

### Automatización tradicional (Parte 1)

Código con flujo fijo: leer CSV, filtrar por una regla hardcodeada, generar el texto del correo con el LLM y enviarlo. El modelo solo redacta texto, no decide nada sobre el proceso.

### LangChain (Parte 2)

El mismo flujo, pero organizado con `Chain = Prompt | LLM | Parser`. El criterio de filtrado deja de estar fijo en el código y pasa a ser un parámetro, lo que hace el prompt reutilizable para distintos casos sin tocar la lógica.

```python
chain = PROMPT | LLM | StrOutputParser()
resultado = chain.invoke({"nombre": "Carlos", "empresa": "TechCorp"})
```

### Base de datos vectorial / RAG (Parte 3)

Convierte cada usuario en un vector y permite buscarlos por significado en vez de por coincidencia exacta de texto. La diferencia frente a una consulta SQL es que "usuarios del cono sur" puede encontrar registros de Chile o Argentina sin que esas palabras aparezcan literalmente en los datos.

### LangGraph (Parte 4)

Modela el proceso como un grafo con estado compartido entre nodos, incluyendo ciclos y aristas condicionales. Sigue siendo determinístico (el programador define el grafo), pero ya soporta ramificaciones y iteración, algo que una chain lineal de LangChain no puede hacer con la misma claridad.

```python
grafo = StateGraph(MiEstado)
grafo.add_node("paso1", funcion_paso1)
grafo.add_node("paso2", funcion_paso2)
grafo.add_edge("paso1", "paso2")
app = grafo.compile()
resultado = app.invoke(estado_inicial)
```

### Agente de IA (Parte 5)

Aquí el LLM deja de ejecutar un plan fijo y empieza a decidirlo. Se le da un conjunto de herramientas (`tools.py`) y un objetivo, y el modelo elige qué herramienta usar, en qué orden y cuándo detenerse, siguiendo el patrón ReAct (razonar, actuar, observar, repetir).

```python
# Automatización: el programador decide exactamente qué hacer
if not usuario.telefono:
    enviar_email(usuario, "Por favor comparte tu teléfono")

# Agente: el LLM decide qué hacer
agente.invoke("Analiza a este usuario y actúa como consideres apropiado")
```

## Cambiar el criterio de filtrado

En la automatización (`automation.py`), edita directamente la fecha de corte:

```python
fecha_corte = date(2026, 6, 15)
```

En LangChain, el criterio es un parámetro:

```python
from langchain_flow import ejecutar_flujo_langchain

ejecutar_flujo_langchain(criterio="pais", pais="Chile")
ejecutar_flujo_langchain(criterio="asistio")
ejecutar_flujo_langchain(criterio="todos")
```

En el agente, simplemente se le describe el objetivo en lenguaje natural:

```python
from agent import consultar_agente

respuesta = consultar_agente("Encuentra todos los CTOs y envíales un correo especial")
```

## Agregar una herramienta nueva al agente

1. Abre `tools.py` y define una función decorada con `@tool`. El docstring es lo que el modelo lee para decidir cuándo usarla, así que debe ser específico sobre qué recibe, qué hace y cuándo conviene invocarla:

```python
@tool
def mi_nueva_herramienta(parametro: str) -> str:
    """
    Descripción clara de qué hace esta herramienta y cuándo usarla.

    Args:
        parametro: qué representa este valor.

    Returns:
        Qué devuelve y en qué formato.
    """
    resultado = hacer_algo(parametro)
    return f"Resultado: {resultado}"
```

2. Agrégala a la lista `TODAS_LAS_TOOLS` al final de `tools.py`. El agente tendrá acceso a ella automáticamente en la siguiente ejecución.

## Preguntas frecuentes

**¿Por qué FAISS y no Pinecone o Chroma?**
FAISS corre completamente local y no depende de un servicio externo adicional, lo cual simplifica el demo. En un proyecto real, Pinecone, Weaviate o Chroma pueden ser mejores opciones según tus necesidades de escala.

**¿Por qué Groq y no OpenAI?**
Groq es notablemente rápido y su tier gratuito alcanza para este tipo de demo. Los conceptos (chains, grafos, agentes) son los mismos con cualquier proveedor de LLM compatible con LangChain.

**¿El agente puede equivocarse?**
Sí. No es infalible: puede elegir la herramienta equivocada o razonar de forma incorrecta. Por eso el proyecto guarda un log de decisiones en `logs/agente_decisiones.jsonl`, pensado para que un humano pueda auditar lo que hizo.

**¿Cuánto costaría esto en producción?**
Groq y FAISS tienen tiers gratuitos generosos para volúmenes bajos; Resend ofrece 100 correos/día gratis y luego cobra por plan. Los costos reales dependen del volumen de usuarios y de cuántas llamadas al LLM haga el agente por caso.

**¿Dónde quedan los logs?**

```bash
cat logs/agente_decisiones.jsonl      # decisiones del agente, en JSON Lines
cat logs/correos_simulados.txt        # correos generados en modo demo
cat logs/langgraph_log.jsonl          # log del flujo de LangGraph
```

## Sobre Freundt Labs

Freundt Labs es una comunidad educativa de inteligencia artificial en Latinoamérica.

- Web: [freundtlabs.com](https://freundtlabs.com)
- Correo: operaciones@freundtlabs.com
- Comunidad de WhatsApp: [chat.whatsapp.com/JSUD3PX5oiDKxuMKuXd7vC](https://chat.whatsapp.com/JSUD3PX5oiDKxuMKuXd7vC)

---

Material del Webinar del 1 de julio de 2026, Freundt Labs.
