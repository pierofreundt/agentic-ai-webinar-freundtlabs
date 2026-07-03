"""
Parte 5 del webinar: agente de IA autónomo (patrón ReAct) sobre LangGraph.

A diferencia de langgraph_flow.py, aquí el programador no define los
pasos del proceso. Solo se le dan al LLM unas herramientas (tools.py) y
un objetivo; el propio modelo decide qué herramienta usar, en qué orden,
y cuándo detenerse. El grafo es mínimo: nodo_agente <-> tools.
"""

import operator
from typing import TypedDict, Annotated, List, Optional, Sequence

from langchain_core.messages import (
    BaseMessage,
    HumanMessage,
    SystemMessage,
    AIMessage,
    ToolMessage,
)

from langgraph.graph import StateGraph, END, START
from langgraph.prebuilt import ToolNode

import config
from models import llm_agente
from tools import TODAS_LAS_TOOLS
from prompts import PROMPT_SISTEMA_AGENTE
from csv_loader import cargar_csv, limpiar_datos, detectar_telefono_vacio
from csv_loader import detectar_observaciones_vacias, detectar_correos_duplicados


class EstadoAgente(TypedDict):
    """
    Estado del agente ReAct.

    A diferencia del estado de LangGraph en la Parte 4, aquí casi todo
    el estado es el historial de mensajes: el agente decide qué hacer
    a partir de esa conversación, no de campos predefinidos por el
    programador. Annotated[list, operator.add] hace que los mensajes
    nuevos se agreguen al historial en vez de reemplazarlo.
    """
    messages: Annotated[list[BaseMessage], operator.add]
    usuario_objetivo: Optional[str]
    resumen_acciones: List[str]


def nodo_agente(estado: EstadoAgente) -> dict:
    """
    Nodo principal: el LLM lee el historial completo y decide si necesita
    llamar a una herramienta o si ya puede dar una respuesta final.
    bind_tools() le muestra al modelo las tools disponibles (a partir de
    sus docstrings), y el modelo elige cuál usar, si acaso.
    """
    print("\n  AGENTE RAZONANDO...")

    llm_con_tools = llm_agente.bind_tools(TODAS_LAS_TOOLS)

    respuesta = llm_con_tools.invoke(estado["messages"])

    if hasattr(respuesta, "content") and respuesta.content:
        print(f"\n  AGENTE PIENSA:")
        print(f"  {'─'*50}")
        for linea in str(respuesta.content).split("\n")[:15]:
            if linea.strip():
                print(f"  {linea}")
        print(f"  {'─'*50}")

    if hasattr(respuesta, "tool_calls") and respuesta.tool_calls:
        for tool_call in respuesta.tool_calls:
            print(f"\n  AGENTE DECIDE USAR: {tool_call['name']}")
            for key, val in tool_call.get("args", {}).items():
                val_str = str(val)[:80] + "..." if len(str(val)) > 80 else str(val)
                print(f"     Argumento '{key}': {val_str}")

    return {"messages": [respuesta]}


def decidir_siguiente_paso(estado: EstadoAgente) -> str:
    """
    Revisa el último mensaje: si tiene tool_calls, el agente quiere usar
    una herramienta y el grafo va a "tools"; si no, el agente terminó y
    el grafo va a END.
    """
    ultimo_mensaje = estado["messages"][-1]

    if hasattr(ultimo_mensaje, "tool_calls") and ultimo_mensaje.tool_calls:
        print(f"\n  Agente usará herramienta, continuando ciclo ReAct")
        return "tools"
    else:
        print(f"\n  Agente completó su trabajo, fin del ciclo ReAct")
        return "end"


def construir_grafo_agente() -> StateGraph:
    """
    Construye el grafo del agente:

    START → nodo_agente → (¿tool_calls?) → tools → nodo_agente (ciclo)
                                          → END

    El grafo es simple a propósito: la complejidad está en el
    razonamiento del LLM, no en la estructura del grafo.
    """
    nodo_herramientas = ToolNode(TODAS_LAS_TOOLS)

    grafo = StateGraph(EstadoAgente)

    grafo.add_node("agente", nodo_agente)
    grafo.add_node("tools", nodo_herramientas)

    grafo.set_entry_point("agente")

    grafo.add_conditional_edges(
        "agente",
        decidir_siguiente_paso,
        {
            "tools": "tools",
            "end": END,
        }
    )

    grafo.add_edge("tools", "agente")

    return grafo.compile()


def analizar_usuario_con_agente(nombre_o_correo: str) -> dict:
    """
    Le da al agente un objetivo sobre un usuario específico y lo deja
    decidir cómo lograrlo: qué buscar, si enviar un correo, qué hacer
    si faltan datos o hay un duplicado.
    """
    print(f"\n  Analizando usuario: {nombre_o_correo}")

    agente = construir_grafo_agente()

    mensaje_inicial = HumanMessage(content=f"""
Analiza al usuario "{nombre_o_correo}" del webinar de Freundt Labs.

Tu trabajo es:
1. Buscar su información completa
2. Analizar si tiene datos incompletos (teléfono, observaciones)
3. Verificar si su correo está duplicado
4. Tomar las acciones que consideres apropiadas
5. Guardar un log de todo lo que hagas y por qué

Recuerda: Debes RAZONAR sobre cada situación.
No hay reglas fijas. Usa tu criterio.
""")

    estado_inicial = {
        "messages": [
            SystemMessage(content=PROMPT_SISTEMA_AGENTE),
            mensaje_inicial,
        ],
        "usuario_objetivo": nombre_o_correo,
        "resumen_acciones": [],
    }

    print(f"\n  Iniciando ciclo ReAct del agente...")
    print(f"  {'═'*55}")

    estado_final = agente.invoke(
        estado_inicial,
        config={
            "recursion_limit": 25
        }
    )

    return estado_final


def ejecutar_agente_completo() -> None:
    """
    El agente analiza de forma autónoma los casos especiales del CSV:
    usuarios sin teléfono, con observaciones vacías o con correo
    duplicado. A diferencia de una automatización, no aplica la misma
    acción a todos: razona sobre cada caso según su contexto completo.
    """
    print("\n" + "═"*60)
    print("  PARTE 5: AGENTE DE IA AUTÓNOMO")
    print("  Freundt Labs - Webinar de Agentic AI")
    print("═"*60)

    _mostrar_concepto_agente()

    print("  Cargando datos para identificar casos especiales...")
    df = limpiar_datos(cargar_csv())

    sin_telefono = detectar_telefono_vacio(df)
    sin_obs = detectar_observaciones_vacias(df)
    duplicados = detectar_correos_duplicados(df)

    print(f"\n  Casos especiales detectados:")
    print(f"     Sin teléfono       : {len(sin_telefono)} usuarios")
    print(f"     Sin observaciones  : {len(sin_obs)} usuarios")
    print(f"     Correos duplicados : {len(duplicados)} grupos")

    if not sin_telefono.empty:
        print(f"\n  {'─'*55}")
        print(f"  CASO 1: Usuarios sin teléfono")
        print(f"  {'─'*55}")
        print(f"  El agente decidirá qué hacer con cada uno.")
        print(f"  (No hay regla fija, el agente razona)")

        usuarios_demo = sin_telefono.head(2)

        for _, usuario in usuarios_demo.iterrows():
            nombre = usuario["nombre"]
            print(f"\n  Agente analiza: {nombre}")

            try:
                estado_final = analizar_usuario_con_agente(nombre)

                ultimo_mensaje = estado_final["messages"][-1]
                if hasattr(ultimo_mensaje, "content") and ultimo_mensaje.content:
                    print(f"\n  CONCLUSIÓN DEL AGENTE:")
                    print(f"  {'─'*50}")
                    for linea in str(ultimo_mensaje.content).split("\n")[:10]:
                        if linea.strip():
                            print(f"  {linea}")
                    print(f"  {'─'*50}")

            except Exception as e:
                print(f"  Error al ejecutar agente para {nombre}: {str(e)[:100]}")

    if duplicados:
        print(f"\n  {'─'*55}")
        print(f"  CASO 2: Correos duplicados")
        print(f"  {'─'*55}")

        primer_duplicado = duplicados[0]
        correo_dup = primer_duplicado["correo"]
        nombres = [r["nombre"] for r in primer_duplicado["registros"]]

        print(f"  Correo duplicado: {correo_dup}")
        print(f"  Registros encontrados: {nombres}")

        tarea_duplicado = HumanMessage(content=f"""
Se detectó un correo duplicado en el sistema: {correo_dup}

Aparece en {primer_duplicado["cantidad"]} registros:
{chr(10).join([f"- {r['nombre']} ({r['fecha_registro']})" for r in primer_duplicado["registros"]])}

Analiza esta situación:
1. Busca información de estos usuarios
2. Razona: ¿son la misma persona? ¿son personas distintas?
3. Decide qué acción tomar
4. Ejecuta la acción que consideres apropiada
5. Guarda un log con tu razonamiento
""")

        print(f"\n  Agente analiza el correo duplicado: {correo_dup}")

        try:
            agente = construir_grafo_agente()
            estado_inicial = {
                "messages": [
                    SystemMessage(content=PROMPT_SISTEMA_AGENTE),
                    tarea_duplicado,
                ],
                "usuario_objetivo": correo_dup,
                "resumen_acciones": [],
            }

            estado_final = agente.invoke(estado_inicial, config={"recursion_limit": 20})

            ultimo_mensaje = estado_final["messages"][-1]
            if hasattr(ultimo_mensaje, "content") and ultimo_mensaje.content:
                print(f"\n  CONCLUSIÓN DEL AGENTE SOBRE EL DUPLICADO:")
                print(f"  {'─'*50}")
                for linea in str(ultimo_mensaje.content).split("\n")[:12]:
                    if linea.strip():
                        print(f"  {linea}")
                print(f"  {'─'*50}")

        except Exception as e:
            print(f"  Error: {str(e)[:100]}")

    _mostrar_comparacion_final()


def consultar_agente(pregunta: str) -> str:
    """Modo interactivo: hace una pregunta libre al agente y devuelve su respuesta final."""
    print(f"\n  Consultando al agente: '{pregunta}'")

    agente = construir_grafo_agente()

    estado_inicial = {
        "messages": [
            SystemMessage(content=PROMPT_SISTEMA_AGENTE),
            HumanMessage(content=pregunta),
        ],
        "usuario_objetivo": None,
        "resumen_acciones": [],
    }

    estado_final = agente.invoke(estado_inicial, config={"recursion_limit": 15})

    ultimo_mensaje = estado_final["messages"][-1]
    respuesta = getattr(ultimo_mensaje, "content", "Sin respuesta")

    return str(respuesta)


def _mostrar_concepto_agente() -> None:
    """Explica visualmente el concepto de agente."""
    print("""
  ╔══════════════════════════════════════════════════════════════╗
  ║                 ¿QUÉ ES UN AGENTE DE IA?                     ║
  ╠══════════════════════════════════════════════════════════════╣
  ║                                                              ║
  ║  Un agente es un sistema donde el LLM:                       ║
  ║  1. Recibe un OBJETIVO (no instrucciones paso a paso)        ║
  ║  2. DECIDE qué herramientas usar y cuándo                    ║
  ║  3. ACTÚA usando esas herramientas                           ║
  ║  4. OBSERVA los resultados                                   ║
  ║  5. RAZONA sobre qué hacer a continuación                    ║
  ║  6. Repite hasta lograr el objetivo                          ║
  ║                                                              ║
  ║  PATRÓN: ReAct (Reason + Act)                               ║
  ║                                                              ║
  ║  Razono → Actúo → Observo → Razono → Actúo → Observo → ...  ║
  ║                                                              ║
  ║  DIFERENCIA CLAVE vs AUTOMATIZACIÓN:                         ║
  ║                                                              ║
  ║  AUTOMATIZACIÓN: "Si teléfono vacío → SIEMPRE enviar email"  ║
  ║                                                              ║
  ║  AGENTE: "Este usuario no tiene teléfono, pero es CTO de     ║
  ║           una empresa y dejó observaciones detalladas.       ║
  ║           Parece comprometido. Le enviaré un correo          ║
  ║           personalizado pidiendo el teléfono, verificando    ║
  ║           antes si ya le escribí algo."                      ║
  ║                                                              ║
  ╚══════════════════════════════════════════════════════════════╝
""")


def _mostrar_comparacion_final() -> None:
    """Muestra la comparación final entre todos los enfoques del webinar."""
    print("""
╔══════════════════════════════════════════════════════════════════════╗
║              COMPARACIÓN FINAL DE TODOS LOS ENFOQUES                ║
╠══════════════════════════════════════════════════════════════════════╣
║                                                                      ║
║  1. AUTOMATIZACIÓN TRADICIONAL                                       ║
║     ┌────────────────────────────────────────────────────────┐      ║
║     │ if fecha > "2026-07-01":                               │      ║
║     │     enviar_correo(usuario)   # Siempre. Sin pensar.    │      ║
║     └────────────────────────────────────────────────────────┘      ║
║     + Rápida, predecible, barata                                     ║
║     - No maneja excepciones, no se adapta, no razona                 ║
║                                                                      ║
║  2. LANGCHAIN                                                        ║
║     ┌────────────────────────────────────────────────────────┐      ║
║     │ chain = PROMPT | LLM | PARSER                          │      ║
║     │ email = chain.invoke({...datos_usuario...})            │      ║
║     └────────────────────────────────────────────────────────┘      ║
║     + Prompts parametrizables, código limpio, reutilizable           ║
║     - Flujo sigue siendo lineal, no hay ramificaciones               ║
║                                                                      ║
║  3. BASE VECTORIAL (RAG)                                             ║
║     ┌────────────────────────────────────────────────────────┐      ║
║     │ docs = faiss.similarity_search("usuarios de Chile")    │      ║
║     │ respuesta = llm.invoke(pregunta + docs)                │      ║
║     └────────────────────────────────────────────────────────┘      ║
║     + Búsqueda semántica, respuestas fundamentadas en datos          ║
║     - Solo búsqueda y respuesta, no actúa por su cuenta               ║
║                                                                      ║
║  4. LANGGRAPH (Grafo Determinístico)                                 ║
║     ┌────────────────────────────────────────────────────────┐      ║
║     │ grafo = [leer_csv] → [vectordb] → [generar] → [enviar]│      ║
║     │ grafo.invoke(estado_inicial)                           │      ║
║     └────────────────────────────────────────────────────────┘      ║
║     + Estado compartido, ramificaciones, ciclos posibles             ║
║     - El flujo lo define el programador, no el LLM                  ║
║                                                                      ║
║  5. AGENTE (ReAct con LangGraph)                                 *   ║
║     ┌────────────────────────────────────────────────────────┐      ║
║     │ agente.invoke("Analiza a Carlos y toma las acciones   │      ║
║     │                que consideres necesarias")             │      ║
║     └────────────────────────────────────────────────────────┘      ║
║     + Razona, decide, se adapta al contexto                          ║
║     + Maneja excepciones no previstas                                ║
║     + Puede usar herramientas en cualquier orden                     ║
║     + Justifica sus decisiones                                       ║
║     - Más lento, más costoso, menos predecible                       ║
║     - Puede equivocarse (necesita supervisión)                       ║
║                                                                      ║
╠══════════════════════════════════════════════════════════════════════╣
║  ¿CUÁNDO USAR CADA UNO?                                              ║
║                                                                      ║
║  Automatización → proceso siempre igual, alto volumen, bajo costo   ║
║  LangChain      → necesitas LLM pero flujo fijo y claro             ║
║  RAG            → responder preguntas sobre documentos/datos         ║
║  LangGraph      → flujos complejos con estado y ramificaciones       ║
║  Agente         → situaciones ambiguas que requieren razonamiento    ║
║                                                                      ║
╚══════════════════════════════════════════════════════════════════════╝
""")
