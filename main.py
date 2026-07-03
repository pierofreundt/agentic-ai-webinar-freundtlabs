"""
Freundt Labs - Webinar Agentic AI
Punto de entrada del proyecto. Ejecutar con: python main.py

Requisitos previos:
    1. pip install -r requirements.txt
    2. Copiar .env.example como .env y configurar las claves API
    3. Tener el archivo usuarios.csv en el mismo directorio
"""

import sys
import os

if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding='utf-8', errors='replace')

import logging
from datetime import date

logging.basicConfig(
    level=logging.WARNING,
    format="%(asctime)s | %(name)s | %(levelname)s | %(message)s"
)

logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("langchain").setLevel(logging.WARNING)
logging.getLogger("sentence_transformers").setLevel(logging.WARNING)
logging.getLogger("faiss").setLevel(logging.ERROR)


def mostrar_banner() -> None:
    """Muestra el banner principal del webinar."""
    print("\n" + "═"*60)
    print("""
  ███████╗██████╗ ███████╗██╗   ██╗███╗   ██╗██████╗ ████████╗
  ██╔════╝██╔══██╗██╔════╝██║   ██║████╗  ██║██╔══██╗╚══██╔══╝
  █████╗  ██████╔╝█████╗  ██║   ██║██╔██╗ ██║██║  ██║   ██║
  ██╔══╝  ██╔══██╗██╔══╝  ██║   ██║██║╚██╗██║██║  ██║   ██║
  ██║     ██║  ██║███████╗╚██████╔╝██║ ╚████║██████╔╝   ██║
  ╚═╝     ╚═╝  ╚═╝╚══════╝ ╚═════╝ ╚═╝  ╚═══╝╚═════╝    ╚═╝
    """)
    print("  ╔══════════════════════════════════════════════════════╗")
    print("  ║        LABS   -   WEBINAR AGENTIC AI                 ║")
    print("  ║                                                      ║")
    print("  ║   De la Automatización Tradicional al Agente de IA   ║")
    print("  ║                    01 de Julio 2026                  ║")
    print("  ╚══════════════════════════════════════════════════════╝")
    print("═"*60)


def mostrar_menu() -> str:
    """Muestra el menú principal y retorna la opción elegida."""
    print("""
  ╔══════════════════════════════════════════════════════════╗
  ║                    MENÚ PRINCIPAL                        ║
  ╠══════════════════════════════════════════════════════════╣
  ║                                                          ║
  ║  [1] Parte 1: Automatización Tradicional                 ║
  ║      Leer CSV → Filtrar → Generar email → Enviar         ║
  ║                                                          ║
  ║  [2] Parte 2: LangChain Flow                             ║
  ║      Chain = Prompt | LLM | Parser (criterio flexible)   ║
  ║                                                          ║
  ║  [3] Parte 2B: Demo de Criterios Cambiables              ║
  ║      Mostrar cómo cambiar filtros sin tocar el código    ║
  ║                                                          ║
  ║  [4] Parte 3: Base de Datos Vectorial (RAG)              ║
  ║      Crear FAISS y hacer consultas en lenguaje natural   ║
  ║                                                          ║
  ║  [5] Parte 4: LangGraph Flow                             ║
  ║      Grafo con estado compartido y ciclos                ║
  ║                                                          ║
  ║  [6] Parte 5: Agente de IA Autónomo                      ║
  ║      El agente razona, decide y actúa                    ║
  ║                                                          ║
  ║  [7] Consulta libre al Agente                            ║
  ║      Haz cualquier pregunta en lenguaje natural          ║
  ║                                                          ║
  ║  [8] Ver Resumen del CSV                                 ║
  ║      Estadísticas del archivo de usuarios                ║
  ║                                                          ║
  ║  [9] Comparación Final                                   ║
  ║      Diferencias entre todos los enfoques                ║
  ║                                                          ║
  ║  [0] Salir                                               ║
  ║                                                          ║
  ╚══════════════════════════════════════════════════════════╝
""")
    opcion = input("  Elige una opción [0-9]: ").strip()
    return opcion


def ejecutar_opcion(opcion: str) -> None:
    """Ejecuta la opción seleccionada por el usuario."""

    if opcion == "1":
        print("\n  Iniciando Parte 1: Automatización Tradicional...")
        from automation import ejecutar_automatizacion_tradicional
        ejecutar_automatizacion_tradicional()

    elif opcion == "2":
        print("\n  Iniciando Parte 2: LangChain Flow...")
        print("\n  ¿Qué criterio quieres usar?")
        print("  [a] Fecha posterior al 01/07/2026 (default)")
        print("  [b] Solo usuarios de Chile")
        print("  [c] Solo usuarios de Perú")
        print("  [d] Solo asistentes al webinar")
        print("  [e] Solo NO asistentes")

        sub_opcion = input("\n  Elige [a-e] (Enter para default): ").strip().lower()

        from langchain_flow import ejecutar_flujo_langchain

        mapa = {
            "a": {"criterio": "fecha"},
            "b": {"criterio": "pais", "pais": "Chile"},
            "c": {"criterio": "peru"},
            "d": {"criterio": "asistio"},
            "e": {"criterio": "no_asistio"},
        }

        kwargs = mapa.get(sub_opcion, {"criterio": "fecha"})
        ejecutar_flujo_langchain(**kwargs)

    elif opcion == "3":
        print("\n  Iniciando Demo de Criterios Cambiables...")
        from langchain_flow import demo_criterios_cambiables
        demo_criterios_cambiables()

    elif opcion == "4":
        print("\n  Iniciando Parte 3: Base de Datos Vectorial (RAG)...")
        _demo_rag()

    elif opcion == "5":
        print("\n  Iniciando Parte 4: LangGraph Flow...")
        from langgraph_flow import ejecutar_flujo_langgraph
        ejecutar_flujo_langgraph(
            fecha_corte="2026-07-01",
            criterio_descripcion="registrado recientemente en la comunidad Freundt Labs"
        )

    elif opcion == "6":
        print("\n  Iniciando Parte 5: Agente de IA Autónomo...")
        print("\n  Aviso: el agente hace llamadas reales al LLM.")
        print("  Esto puede tomar 30-60 segundos por usuario.")
        confirmar = input("  ¿Continuar? [s/N]: ").strip().lower()
        if confirmar in ("s", "si", "sí", "y", "yes"):
            from agent import ejecutar_agente_completo
            ejecutar_agente_completo()
        else:
            print("  Cancelado.")

    elif opcion == "7":
        print("\n  Consulta libre al Agente de IA")
        print("  Puedes preguntar cualquier cosa sobre los usuarios.")
        print("  Ejemplos:")
        print("    - ¿Hay usuarios de Chile sin teléfono?")
        print("    - ¿Cuántos CTOs se registraron?")
        print("    - ¿Quién es Valentina Torres?")
        print("    - Analiza a Sofía Castro y toma acción si es necesario")

        pregunta = input("\n  Tu pregunta: ").strip()
        if pregunta:
            from agent import consultar_agente
            respuesta = consultar_agente(pregunta)
            print(f"\n  RESPUESTA DEL AGENTE:")
            print(f"  {'─'*50}")
            for linea in respuesta.split("\n"):
                if linea.strip():
                    print(f"  {linea}")
            print(f"  {'─'*50}")
        else:
            print("  No ingresaste ninguna pregunta.")

    elif opcion == "8":
        from csv_loader import cargar_csv, limpiar_datos, mostrar_resumen
        from csv_loader import detectar_telefono_vacio, detectar_observaciones_vacias
        from csv_loader import detectar_correos_duplicados

        df = limpiar_datos(cargar_csv())
        mostrar_resumen(df)

        print("\n  ANOMALÍAS DETECTADAS:")
        print("  ─"*25)

        sin_tel = detectar_telefono_vacio(df)
        if not sin_tel.empty:
            print(f"\n  Usuarios sin teléfono ({len(sin_tel)}):")
            for _, u in sin_tel.iterrows():
                print(f"     • {u['nombre']} ({u['empresa']}, {u['pais']})")

        duplicados = detectar_correos_duplicados(df)
        if duplicados:
            print(f"\n  Correos duplicados ({len(duplicados)} grupos):")
            for dup in duplicados:
                print(f"     • {dup['correo']} → {dup['cantidad']} registros:")
                for r in dup["registros"]:
                    print(f"       - {r['nombre']} ({str(r.get('fecha_registro',''))[:10]})")

    elif opcion == "9":
        from agent import _mostrar_comparacion_final
        _mostrar_comparacion_final()

    elif opcion == "0":
        print("\n  ¡Hasta pronto! Gracias por ser parte de Freundt Labs.\n")
        sys.exit(0)

    else:
        print(f"\n  Opción '{opcion}' no reconocida. Por favor elige entre 0 y 9.")


def _demo_rag() -> None:
    """Demo interactivo de la base de datos vectorial."""
    from vector_db import inicializar_vector_db, buscar_en_vectordb, explicar_rag
    from vector_db import buscar_con_score
    from prompts import PROMPT_ANALISIS_RAG
    from models import llm
    from langchain_core.output_parsers import StrOutputParser

    explicar_rag()

    print("  Inicializando base de datos vectorial...")
    db = inicializar_vector_db()

    consultas_demo = [
        "¿Quiénes se registraron después del 1 de julio?",
        "¿Quiénes son de Chile?",
        "¿Qué empresas de fintech tienen participantes?",
        "¿Quiénes trabajan en inteligencia artificial o datos?",
        "¿Hay usuarios del sector bancario o financiero?",
    ]

    print("\n  CONSULTAS DE EJEMPLO:")
    print("  ─"*40)
    for i, consulta in enumerate(consultas_demo, 1):
        print(f"  [{i}] {consulta}")
    print(f"  [0] Escribir mi propia consulta")

    eleccion = input("\n  Elige una consulta [0-5]: ").strip()

    if eleccion == "0":
        consulta_usuario = input("  Escribe tu consulta: ").strip()
        if not consulta_usuario:
            return
        consulta = consulta_usuario
    elif eleccion.isdigit() and 1 <= int(eleccion) <= len(consultas_demo):
        consulta = consultas_demo[int(eleccion) - 1]
    else:
        consulta = consultas_demo[0]

    print(f"\n  Ejecutando consulta RAG: '{consulta}'")
    print("  ─"*45)

    print("\n  PASO 1 - RETRIEVAL: Búsqueda en FAISS...")
    resultados_con_score = buscar_con_score(db, consulta, k=4)

    print(f"\n  Documentos recuperados y su similitud:")
    for doc, score in resultados_con_score:
        nombre = doc.metadata.get("nombre", "N/A")
        pais = doc.metadata.get("pais", "N/A")
        print(f"    • {nombre} ({pais}), similitud: {score:.4f}")

    print("\n  PASO 2 - AUGMENTATION: Preparando contexto para el LLM...")
    contexto = "\n\n---\n\n".join([doc.page_content for doc, _ in resultados_con_score])
    print(f"  Contexto preparado: {len(contexto)} caracteres")

    print("\n  PASO 3 - GENERATION: LLM genera respuesta con contexto...")
    chain_rag = PROMPT_ANALISIS_RAG | llm | StrOutputParser()

    respuesta = chain_rag.invoke({
        "contexto": contexto,
        "pregunta": consulta,
    })

    print(f"\n  {'═'*50}")
    print(f"  RESPUESTA DEL SISTEMA RAG:")
    print(f"  {'═'*50}")
    for linea in respuesta.split("\n"):
        if linea.strip():
            print(f"  {linea}")
    print(f"  {'═'*50}")

    print(f"""
  ─────────────────────────────────────────────────────────
  ¿QUÉ ACABA DE PASAR? (explicación RAG)

  1. Tu pregunta "{consulta[:40]}..."
     se convirtió en un vector numérico

  2. FAISS buscó los documentos cuyo vector
     es más SIMILAR (no igual, sino similar)

  3. Esos documentos se agregaron como CONTEXTO
     al prompt del LLM (esto es la "A" de RAG)

  4. El LLM generó una respuesta basada en
     esos datos reales, no en sus conocimientos

  ¿POR QUÉ NO ES SQL?
  Si usaras SQL: SELECT * WHERE pais = 'Chile'
  Con RAG: entiende "usuarios del cono sur" sin
  saber exactamente qué países son el cono sur.
  ─────────────────────────────────────────────────────────
""")


def validar_entorno() -> None:
    """Valida que el entorno esté correctamente configurado antes de iniciar."""
    from config import validar_configuracion, mostrar_configuracion
    validar_configuracion()
    mostrar_configuracion()


def main() -> None:
    """Función principal: muestra el banner y el menú en bucle."""
    mostrar_banner()

    print("\n  Verificando configuración...")
    validar_entorno()

    print("\n  Todo listo. Bienvenido al webinar de Freundt Labs.")
    print("  Tip: si DEMO_MODE=True, los correos se simulan (no se envían realmente)")

    while True:
        opcion = mostrar_menu()
        try:
            ejecutar_opcion(opcion)
        except KeyboardInterrupt:
            print("\n\n  Interrumpido por el usuario.")
        except Exception as e:
            print(f"\n  Error inesperado: {str(e)}")
            print("  Si el error persiste, revisa tu .env y reinstala las dependencias.")
            import traceback
            print("\n  Detalle del error:")
            traceback.print_exc()

        input("\n  [Presiona Enter para volver al menú...]")


if __name__ == "__main__":
    main()
