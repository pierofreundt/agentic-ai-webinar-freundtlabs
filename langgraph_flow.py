"""
Parte 4 del webinar: el mismo flujo modelado con LangGraph.

LangGraph organiza el proceso como un grafo de nodos que comparten un
estado. A diferencia de la Parte 2, aquí hay ciclos (se puede volver a
un nodo anterior) y aristas condicionales, pero el grafo lo sigue
definiendo el programador: el flujo es determinístico, no lo decide
el LLM. Eso es lo que cambia en la Parte 5 (agente).
"""

import json
import time
from datetime import date, datetime
from typing import List, Dict, Optional, TypedDict

from langgraph.graph import StateGraph, END, START

from langchain_core.output_parsers import StrOutputParser

import config
from csv_loader import cargar_csv, limpiar_datos, filtrar_usuarios, usuario_a_texto
from models import llm_emails
from prompts import PROMPT_LANGCHAIN_FILTRADO
from automation import _enviar_correo_resend


class EstadoFlujo(TypedDict):
    """
    Estado compartido entre todos los nodos del grafo.

    Cada nodo recibe el estado completo y devuelve solo las claves
    que quiere actualizar; LangGraph hace el merge con el resto.
    """
    usuarios_filtrados: List[Dict]
    criterio_descripcion: str
    fecha_corte: Optional[str]

    contexto_vectorial: str
    usuario_actual: Dict
    correo_generado: str

    emails_enviados: List[str]
    errores: List[str]
    logs: List[Dict]
    usuario_idx: int


def nodo_leer_csv(estado: EstadoFlujo) -> Dict:
    """Lee el CSV y filtra usuarios según el criterio de fecha."""
    print("\n  ┌─────────────────────────────────────────┐")
    print("  │  NODO 1: Leer y filtrar CSV              │")
    print("  └─────────────────────────────────────────┘")

    fecha_corte_str = estado.get("fecha_corte", "2026-07-01")
    fecha_corte = date.fromisoformat(fecha_corte_str)

    df = limpiar_datos(cargar_csv())
    df_filtrado = filtrar_usuarios(df, fecha_desde=fecha_corte)

    print(f"  Total usuarios: {len(df)}")
    print(f"  Usuarios filtrados: {len(df_filtrado)}")

    if df_filtrado.empty:
        print("  No hay usuarios que procesar.")
        return {
            "usuarios_filtrados": [],
            "criterio_descripcion": estado.get("criterio_descripcion", "registro reciente"),
            "usuario_idx": 0,
            "emails_enviados": [],
            "errores": [],
            "logs": [],
        }

    usuarios_lista = df_filtrado.to_dict("records")

    print(f"  {len(usuarios_lista)} usuarios listos para procesar")

    return {
        "usuarios_filtrados": usuarios_lista,
        "usuario_actual": usuarios_lista[0],
        "usuario_idx": 0,
        "emails_enviados": [],
        "errores": [],
        "logs": [],
        "contexto_vectorial": "",
        "correo_generado": "",
    }


def nodo_buscar_vectorial(estado: EstadoFlujo) -> Dict:
    """Consulta FAISS para enriquecer el contexto del usuario actual."""
    print("\n  ┌─────────────────────────────────────────┐")
    print("  │  NODO 2: Consultar Base Vectorial        │")
    print("  └─────────────────────────────────────────┘")

    usuario_actual = estado.get("usuario_actual", {})
    pais = usuario_actual.get("pais", "")
    empresa = usuario_actual.get("empresa", "")

    try:
        from vector_db import inicializar_vector_db, buscar_en_vectordb

        consulta = f"usuarios de {pais} en empresas de tecnología"

        db = inicializar_vector_db()
        documentos = buscar_en_vectordb(db, consulta, k=3)

        contexto = f"Contexto de usuarios similares en {pais}:\n"
        for doc in documentos[:3]:
            primera_linea = doc.page_content.split("\n")[0]
            contexto += f"  - {primera_linea}\n"

        print(f"  Contexto recuperado de FAISS: {len(documentos)} documentos")

    except Exception as e:
        contexto = f"Contexto no disponible: {str(e)}"
        print(f"  FAISS no disponible: {str(e)[:50]}")

    return {
        "contexto_vectorial": contexto
    }


def nodo_generar_correo(estado: EstadoFlujo) -> Dict:
    """Genera el correo personalizado con el LLM, usando el contexto vectorial del nodo anterior."""
    print("\n  ┌─────────────────────────────────────────┐")
    print("  │  NODO 3: Generar Correo con LLM          │")
    print("  └─────────────────────────────────────────┘")

    usuario = estado.get("usuario_actual", {})
    contexto = estado.get("contexto_vectorial", "")
    criterio = estado.get("criterio_descripcion", "miembro de la comunidad")

    nombre = usuario.get("nombre", "")
    print(f"  Generando email para: {nombre}")

    try:
        parser = StrOutputParser()
        chain = PROMPT_LANGCHAIN_FILTRADO | llm_emails | parser

        correo = chain.invoke({
            "nombre": usuario.get("nombre", ""),
            "empresa": usuario.get("empresa", ""),
            "cargo": usuario.get("cargo", ""),
            "pais": usuario.get("pais", ""),
            "fecha_registro": str(usuario.get("fecha_registro", ""))[:10],
            "observaciones": usuario.get("observaciones", "") or "Sin observaciones adicionales",
            "criterio_descripcion": criterio,
        })

        print(f"  Correo generado para {nombre} ({len(correo)} caracteres)")

        return {"correo_generado": correo}

    except Exception as e:
        error = f"Error al generar correo para {nombre}: {str(e)}"
        print(f"  {error}")
        return {
            "correo_generado": "",
            "errores": estado.get("errores", []) + [error]
        }


def nodo_enviar_correo(estado: EstadoFlujo) -> Dict:
    """Envía el correo generado usando Resend. Se ejecuta siempre que haya correo_generado."""
    print("\n  ┌─────────────────────────────────────────┐")
    print("  │  NODO 4: Enviar Correo                   │")
    print("  └─────────────────────────────────────────┘")

    usuario = estado.get("usuario_actual", {})
    correo_texto = estado.get("correo_generado", "")

    if not correo_texto:
        print("  No hay correo generado. Saltando envío.")
        return {}

    correo_destinatario = usuario.get("correo", "")
    nombre = usuario.get("nombre", "")

    print(f"  Enviando a: {correo_destinatario}")

    try:
        _enviar_correo_resend(
            destinatario=correo_destinatario,
            nombre=nombre,
            asunto="Freundt Labs - Tu lugar en la comunidad de IA",
            contenido=correo_texto
        )

        emails_anteriores = estado.get("emails_enviados", [])
        return {
            "emails_enviados": emails_anteriores + [correo_destinatario]
        }

    except Exception as e:
        error = f"Error al enviar a {correo_destinatario}: {str(e)}"
        print(f"  {error}")
        errores_anteriores = estado.get("errores", [])
        return {
            "errores": errores_anteriores + [error]
        }


def nodo_guardar_log(estado: EstadoFlujo) -> Dict:
    """Guarda un registro de la acción realizada, independiente de si otros nodos fallaron."""
    print("\n  ┌─────────────────────────────────────────┐")
    print("  │  NODO 5: Guardar Log                     │")
    print("  └─────────────────────────────────────────┘")

    usuario = estado.get("usuario_actual", {})
    emails_enviados = estado.get("emails_enviados", [])
    errores = estado.get("errores", [])

    registro = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "flujo": "langgraph_determinístico",
        "usuario": usuario.get("nombre", ""),
        "correo": usuario.get("correo", ""),
        "enviado": usuario.get("correo", "") in emails_enviados,
        "errores_count": len(errores),
    }

    from pathlib import Path
    archivo_log = Path(config.LOGS_DIR) / "langgraph_log.jsonl"
    with open(archivo_log, "a", encoding="utf-8") as f:
        f.write(json.dumps(registro, ensure_ascii=False) + "\n")

    print(f"  Log guardado para: {usuario.get('nombre', '')}")
    print(f"     Estado: {'Enviado' if registro['enviado'] else 'No enviado'}")

    logs_anteriores = estado.get("logs", [])
    return {
        "logs": logs_anteriores + [registro]
    }


def hay_mas_usuarios(estado: EstadoFlujo) -> str:
    """
    Arista condicional: decide si el grafo vuelve a siguiente_usuario
    o termina en END, según si quedan usuarios por procesar.
    """
    idx_actual = estado.get("usuario_idx", 0)
    usuarios = estado.get("usuarios_filtrados", [])

    idx_siguiente = idx_actual + 1

    if idx_siguiente < len(usuarios):
        return "continuar"
    else:
        return "terminar"


def nodo_siguiente_usuario(estado: EstadoFlujo) -> Dict:
    """Avanza al siguiente usuario y vuelve a nodo_buscar_vectorial, cerrando el ciclo."""
    idx_actual = estado.get("usuario_idx", 0)
    usuarios = estado.get("usuarios_filtrados", [])

    idx_siguiente = idx_actual + 1

    print(f"\n  Avanzando al usuario {idx_siguiente + 1}/{len(usuarios)}...")

    time.sleep(0.5)

    return {
        "usuario_idx": idx_siguiente,
        "usuario_actual": usuarios[idx_siguiente],
        "correo_generado": "",
        "contexto_vectorial": "",
    }


def construir_grafo() -> StateGraph:
    """
    Construye y compila el grafo:

    START → leer_csv → buscar_vectorial → generar_correo → enviar_correo
    → guardar_log → (¿hay_mas_usuarios?) → siguiente_usuario → buscar_vectorial (ciclo)
                                          → END
    """
    print("\n  Construyendo grafo de LangGraph...")

    grafo = StateGraph(EstadoFlujo)

    grafo.add_node("leer_csv",          nodo_leer_csv)
    grafo.add_node("buscar_vectorial",  nodo_buscar_vectorial)
    grafo.add_node("generar_correo",    nodo_generar_correo)
    grafo.add_node("enviar_correo",     nodo_enviar_correo)
    grafo.add_node("guardar_log",       nodo_guardar_log)
    grafo.add_node("siguiente_usuario", nodo_siguiente_usuario)

    grafo.set_entry_point("leer_csv")

    grafo.add_edge("leer_csv",         "buscar_vectorial")
    grafo.add_edge("buscar_vectorial", "generar_correo")
    grafo.add_edge("generar_correo",   "enviar_correo")
    grafo.add_edge("enviar_correo",    "guardar_log")

    grafo.add_conditional_edges(
        "guardar_log",
        hay_mas_usuarios,
        {
            "continuar":  "siguiente_usuario",
            "terminar":   END,
        }
    )

    grafo.add_edge("siguiente_usuario", "buscar_vectorial")

    grafo_compilado = grafo.compile()

    print("  Grafo compilado exitosamente")
    return grafo_compilado


def ejecutar_flujo_langgraph(
    fecha_corte: str = "2026-07-01",
    criterio_descripcion: str = "registrado recientemente en la comunidad Freundt Labs"
) -> None:
    """Ejecuta el flujo completo de LangGraph desde el estado inicial hasta END."""
    print("\n" + "═"*60)
    print("  PARTE 4: LANGGRAPH FLOW")
    print("  Freundt Labs - Webinar de Agentic AI")
    print("═"*60)

    _mostrar_diagrama_grafo()

    grafo = construir_grafo()

    estado_inicial = {
        "fecha_corte": fecha_corte,
        "criterio_descripcion": criterio_descripcion,
        "usuarios_filtrados": [],
        "usuario_actual": {},
        "usuario_idx": 0,
        "contexto_vectorial": "",
        "correo_generado": "",
        "emails_enviados": [],
        "errores": [],
        "logs": [],
    }

    print(f"\n  Ejecutando grafo con fecha de corte: {fecha_corte}")
    print(f"  ─────────────────────────────────────────────────\n")

    resultado_final = grafo.invoke(estado_inicial)

    _mostrar_resumen_final(resultado_final)


def _mostrar_diagrama_grafo() -> None:
    """Muestra el diagrama ASCII del grafo en consola."""
    print("""
  DIAGRAMA DEL GRAFO LANGGRAPH:
  ═════════════════════════════════════════════
         [START]
            │
            ▼
    ┌──────────────────┐
    │   leer_csv       │  Lee CSV y filtra por fecha
    └──────────────────┘
            │
            ▼
    ┌──────────────────────┐
    │  buscar_vectorial    │  Consulta FAISS ←──────────┐
    └──────────────────────┘                            │
            │                                           │
            ▼                                           │
    ┌─────────────────────┐                             │
    │  generar_correo     │  LLM genera email           │
    └─────────────────────┘                             │
            │                                           │  CICLO: procesar
            ▼                                           │  cada usuario
    ┌─────────────────────┐                             │
    │   enviar_correo     │  Resend envía               │
    └─────────────────────┘                             │
            │                                           │
            ▼                                           │
    ┌─────────────────────┐                             │
    │   guardar_log       │  Registra acción            │
    └─────────────────────┘                             │
            │                                           │
            ▼                                           │
     ¿hay_mas_usuarios?                                 │
      /           \\                                    │
  "terminar"   "continuar"                              │
      │              │                                  │
      ▼              ▼                                  │
    [END]   ┌──────────────────────┐                   │
            │  siguiente_usuario   │ ──────────────────┘
            └──────────────────────┘

  ═════════════════════════════════════════════
""")


def _mostrar_resumen_final(estado: Dict) -> None:
    """Muestra el resumen final después de ejecutar el grafo."""
    emails_enviados = estado.get("emails_enviados", [])
    errores = estado.get("errores", [])
    logs = estado.get("logs", [])
    usuarios = estado.get("usuarios_filtrados", [])

    print(f"\n  {'═'*50}")
    print(f"  RESUMEN FINAL DEL GRAFO LANGGRAPH")
    print(f"  {'═'*50}")
    print(f"  Usuarios procesados : {len(usuarios)}")
    print(f"  Emails enviados     : {len(emails_enviados)}")
    print(f"  Errores encontrados : {len(errores)}")
    print(f"  Logs generados      : {len(logs)}")

    print(f"""
  ╔══════════════════════════════════════════════════════╗
  ║  DIFERENCIAS CON LO QUE VIENE                        ║
  ╠══════════════════════════════════════════════════════╣
  ║                                                      ║
  ║  LANGGRAPH (este módulo):                            ║
  ║  - Estado compartido entre nodos                     ║
  ║  - Flujo visual como grafo                           ║
  ║  - Ciclos posibles (iterar sobre usuarios)           ║
  ║  - Aristas condicionales                             ║
  ║  - El flujo lo define el programador (determinístico)║
  ║  - No hay razonamiento, no hay adaptación            ║
  ║                                                      ║
  ║  AGENTE (Parte 5):                                   ║
  ║  - El LLM decide el flujo                            ║
  ║  - Razona sobre casos especiales                     ║
  ║  - Puede usar herramientas en cualquier orden        ║
  ║  - Se adapta al contexto                             ║
  ║  - Detecta problemas no previstos por el programador ║
  ╚══════════════════════════════════════════════════════╝
""")
