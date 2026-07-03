"""
Parte 2 del webinar: el mismo flujo de automation.py, ahora con LangChain.

La diferencia clave frente a la Parte 1 es que el criterio de filtrado
deja de estar fijo en el código y pasa a ser un parámetro de la chain
(PROMPT | LLM | Parser). El flujo sigue siendo lineal, pero es mucho
más fácil de reutilizar y ajustar.
"""

from datetime import date
from typing import List, Dict, Optional, Callable
import time

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

import config
from csv_loader import (
    cargar_csv,
    limpiar_datos,
    filtrar_usuarios,
    mostrar_resumen
)
from models import llm_emails, llm
from prompts import PROMPT_EMAIL_BIENVENIDA, PROMPT_LANGCHAIN_FILTRADO
from automation import _enviar_correo_resend


def crear_chain_email_bienvenida():
    """Crea la chain PROMPT | LLM | Parser para el email de bienvenida."""
    parser = StrOutputParser()
    chain = PROMPT_EMAIL_BIENVENIDA | llm_emails | parser
    return chain


def crear_chain_personalizable(criterio_descripcion: str):
    """
    Crea una chain que recibe el criterio de filtrado como parámetro,
    en lugar de tenerlo hardcodeado como en automation.py.
    """
    parser = StrOutputParser()
    chain = PROMPT_LANGCHAIN_FILTRADO | llm_emails | parser

    def chain_con_criterio(datos_usuario: Dict) -> str:
        """Invoca la chain agregando el criterio automáticamente."""
        return chain.invoke({
            **datos_usuario,
            "criterio_descripcion": criterio_descripcion
        })

    return chain_con_criterio


def ejecutar_flujo_langchain(
    criterio: str = "fecha",
    fecha_desde: Optional[date] = None,
    pais: Optional[str] = None,
    asistio: Optional[bool] = None
) -> None:
    """
    Ejecuta el flujo con criterio parametrizable.

    Args:
        criterio: "fecha", "pais", "asistio", "no_asistio", "peru" o "todos".
        fecha_desde: fecha de corte cuando criterio="fecha".
        pais: país a filtrar cuando criterio="pais".
        asistio: True/False cuando criterio="asistio".
    """
    print("\n" + "═"*60)
    print("  PARTE 2: LANGCHAIN FLOW")
    print("  Freundt Labs - Webinar de Agentic AI")
    print("═"*60)

    _mostrar_concepto_langchain()

    print("\n  PASO 1: Cargando y limpiando datos...")
    df = limpiar_datos(cargar_csv())
    mostrar_resumen(df)

    print("\n  PASO 2: Aplicando criterio de filtrado parametrizable...")

    if criterio == "fecha":
        fecha_corte = fecha_desde or date(2026, 7, 1)
        df_filtrado = filtrar_usuarios(df, fecha_desde=fecha_corte)
        descripcion_criterio = f"registrado después del {fecha_corte.strftime('%d/%m/%Y')}"

    elif criterio == "pais":
        pais_filtro = pais or "Chile"
        df_filtrado = filtrar_usuarios(df, pais=pais_filtro)
        descripcion_criterio = f"usuario de {pais_filtro}"

    elif criterio == "asistio":
        df_filtrado = filtrar_usuarios(df, asistio=True)
        descripcion_criterio = "asistió al webinar de Freundt Labs"

    elif criterio == "no_asistio":
        df_filtrado = filtrar_usuarios(df, asistio=False)
        descripcion_criterio = "no pudo asistir al webinar (perdió el evento)"

    elif criterio == "peru":
        df_filtrado = filtrar_usuarios(df, pais="Perú")
        descripcion_criterio = "miembro de la comunidad peruana de Freundt Labs"

    else:  # "todos"
        df_filtrado = df.copy()
        descripcion_criterio = "miembro de la comunidad Freundt Labs"

    print(f"\n  Criterio aplicado: '{descripcion_criterio}'")
    print(f"     Usuarios que cumplen el criterio: {len(df_filtrado)}")

    if len(df_filtrado) == 0:
        print("\n  No hay usuarios que cumplan el criterio.")
        return

    print("\n  PASO 3: Creando la Chain de LangChain...")

    chain_email = crear_chain_personalizable(descripcion_criterio)

    print(f"  Chain creada: PROMPT_LANGCHAIN_FILTRADO | llm_emails | StrOutputParser()")
    print(f"  Criterio inyectado: '{descripcion_criterio}'")

    print(f"\n  PASO 4: Procesando {len(df_filtrado)} usuarios con la Chain...")

    exitosos = 0
    fallidos = 0

    for i, (_, fila) in enumerate(df_filtrado.iterrows(), 1):
        usuario = fila.to_dict()

        print(f"\n  [{i}/{len(df_filtrado)}] {usuario['nombre']} | {usuario['pais']} | {usuario['empresa']}")

        try:
            print(f"     Invocando chain...")

            email_generado = chain_email({
                "nombre": usuario.get("nombre", ""),
                "empresa": usuario.get("empresa", ""),
                "cargo": usuario.get("cargo", ""),
                "pais": usuario.get("pais", ""),
                "fecha_registro": str(usuario.get("fecha_registro", ""))[:10],
                "observaciones": usuario.get("observaciones", "") or "Sin observaciones",
            })

            print(f"     Chain ejecutada exitosamente ({len(email_generado)} chars)")

            _enviar_correo_resend(
                destinatario=usuario["correo"],
                nombre=usuario["nombre"],
                asunto=f"Freundt Labs - Bienvenido a nuestra comunidad",
                contenido=email_generado
            )

            exitosos += 1

        except Exception as e:
            print(f"     Error en la chain: {str(e)}")
            fallidos += 1

        time.sleep(0.5)

    print(f"\n  {'═'*45}")
    print(f"  RESUMEN DEL FLUJO LANGCHAIN")
    print(f"  {'═'*45}")
    print(f"  Criterio usado   : {descripcion_criterio}")
    print(f"  Total procesados : {len(df_filtrado)}")
    print(f"  Exitosos         : {exitosos}")
    print(f"  Fallidos         : {fallidos}")

    _mostrar_ventajas_langchain()


def demo_criterios_cambiables() -> None:
    """Muestra visualmente que el criterio es un parámetro, no código hardcodeado."""
    print("\n" + "═"*60)
    print("  DEMO: CRITERIOS CAMBIABLES EN LANGCHAIN")
    print("═"*60)

    df = limpiar_datos(cargar_csv())

    criterios = [
        {
            "nombre": "Solo usuarios de Chile",
            "filtro": {"pais": "Chile"},
            "descripcion": "miembro de la comunidad chilena de Freundt Labs"
        },
        {
            "nombre": "Fecha posterior al 1 de julio",
            "filtro": {"fecha_desde": date(2026, 7, 1)},
            "descripcion": "registrado después del 1 de julio de 2026"
        },
        {
            "nombre": "Solo asistentes al webinar",
            "filtro": {"asistio": True},
            "descripcion": "asistente confirmado al webinar de Agentic AI"
        },
        {
            "nombre": "Solo usuarios de Perú",
            "filtro": {"pais": "Perú"},
            "descripcion": "miembro de la comunidad peruana de Freundt Labs"
        },
    ]

    for criterio_info in criterios:
        df_filtrado = filtrar_usuarios(df, **criterio_info["filtro"])
        print(f"\n  Criterio: {criterio_info['nombre']}")
        print(f"     Usuarios que cumplen: {len(df_filtrado)}")
        print(f"     Descripción para el LLM: '{criterio_info['descripcion']}'")

        nombres = df_filtrado["nombre"].head(3).tolist()
        print(f"     Primeros usuarios: {', '.join(nombres)}" +
              (f" y {len(df_filtrado)-3} más..." if len(df_filtrado) > 3 else ""))

    print(f"\n  Al cambiar solo el criterio, el LLM adapta automáticamente")
    print(f"  el mensaje del correo para que sea contextualmente relevante.\n")


def _mostrar_concepto_langchain() -> None:
    """Muestra una explicación visual de LangChain."""
    print("""
  ╔══════════════════════════════════════════════════════════╗
  ║  ¿CÓMO FUNCIONA UNA CHAIN DE LANGCHAIN?                  ║
  ╠══════════════════════════════════════════════════════════╣
  ║                                                          ║
  ║  chain = PROMPT | LLM | PARSER                          ║
  ║                                                          ║
  ║  {"nombre": "Carlos",}  →  [PROMPT]  →  "Hola Carlos..."║
  ║                                           ↓             ║
  ║                                         [LLM]           ║
  ║                                           ↓             ║
  ║                           AIMessage("Estimado Carlos")  ║
  ║                                           ↓             ║
  ║                                       [PARSER]          ║
  ║                                           ↓             ║
  ║                           "Estimado Carlos..."  (str)   ║
  ║                                                          ║
  ╚══════════════════════════════════════════════════════════╝
""")


def _mostrar_ventajas_langchain() -> None:
    """Muestra las ventajas y limitaciones de LangChain."""
    print(f"""
  ╔══════════════════════════════════════════════════════════╗
  ║  LANGCHAIN: VENTAJAS Y LIMITACIONES                      ║
  ╠══════════════════════════════════════════════════════════╣
  ║                                                          ║
  ║  Ventajas:                                               ║
  ║  • Prompts parametrizables (criterio cambiable)          ║
  ║  • Código más limpio y legible                           ║
  ║  • Componentes intercambiables (cambiar de LLM fácil)   ║
  ║  • Integración con muchas herramientas (FAISS, etc.)    ║
  ║  • Manejo de conversaciones (memoria)                    ║
  ║  • Facilita el testing de prompts                        ║
  ║                                                          ║
  ║  Limitaciones:                                           ║
  ║  • El flujo sigue siendo lineal (no hay ramificaciones)  ║
  ║  • No hay estado compartido entre pasos                  ║
  ║  • El LLM no decide el flujo, solo genera texto          ║
  ║  • Para flujos complejos, se necesita LangGraph          ║
  ║                                                          ║
  ║  PRÓXIMO PASO: LangGraph → estados + ramificaciones      ║
  ╚══════════════════════════════════════════════════════════╝
""")
