"""
Parte 1 del webinar: automatización tradicional.

Flujo fijo definido por el programador: leer CSV, filtrar, generar
correo con el LLM y enviarlo. El LLM solo genera texto, no decide nada;
el control del flujo está completamente en este código.
"""

import time
from datetime import date, datetime
from typing import List, Dict

import config
from csv_loader import (
    cargar_csv,
    limpiar_datos,
    filtrar_usuarios,
    mostrar_resumen,
    usuario_a_texto
)
from models import llm_emails
from prompts import PROMPT_EMAIL_BIENVENIDA


def ejecutar_automatizacion_tradicional() -> None:
    """
    Ejecuta el flujo completo: leer y limpiar el CSV, filtrar usuarios
    registrados después del 01/07/2026, y para cada uno generar y
    enviar un correo.
    """
    print("\n" + "═"*60)
    print("  PARTE 1: AUTOMATIZACIÓN TRADICIONAL")
    print("  Freundt Labs - Webinar de Agentic AI")
    print("═"*60)

    print("\n  PASO 1: Leyendo CSV de usuarios...")

    df = cargar_csv()
    df = limpiar_datos(df)
    mostrar_resumen(df)

    print("  PASO 2: Filtrando usuarios registrados después del 01/07/2026...")

    fecha_corte = date(2026, 7, 1)

    df_filtrado = filtrar_usuarios(
        df,
        fecha_desde=fecha_corte
    )

    print(f"\n  Resultados del filtro:")
    print(f"     Total de usuarios en CSV     : {len(df)}")
    print(f"     Usuarios después del 01/07   : {len(df_filtrado)}")
    print(f"     Usuarios antes del 01/07     : {len(df) - len(df_filtrado)}")

    if len(df_filtrado) == 0:
        print("\n  No hay usuarios que cumplan el criterio.")
        print("  Fin de la automatización.\n")
        return

    print(f"\n  Se procesarán {len(df_filtrado)} usuarios.")

    print(f"\n  PASO 3-4: Generando y enviando correos...")
    print(f"  {'─'*45}")

    exitosos = 0
    fallidos = 0
    correos_procesados = []

    for i, (_, fila) in enumerate(df_filtrado.iterrows(), 1):

        usuario = fila.to_dict()

        print(f"\n  [{i}/{len(df_filtrado)}] Procesando: {usuario['nombre']} ({usuario['correo']})")

        try:
            print(f"     Generando correo con LLM...")

            from langchain_core.output_parsers import StrOutputParser
            chain_email = PROMPT_EMAIL_BIENVENIDA | llm_emails | StrOutputParser()

            correo_generado = chain_email.invoke({
                "nombre": usuario.get("nombre", ""),
                "empresa": usuario.get("empresa", ""),
                "cargo": usuario.get("cargo", ""),
                "pais": usuario.get("pais", ""),
                "fecha_registro": str(usuario.get("fecha_registro", ""))[:10],
            })

            print(f"     Correo generado ({len(correo_generado)} caracteres)")

            resultado = _enviar_correo_resend(
                destinatario=usuario["correo"],
                nombre=usuario["nombre"],
                asunto="Gracias por registrarte en el webinar de Freundt Labs",
                contenido=correo_generado
            )

            correos_procesados.append({
                "usuario": usuario["nombre"],
                "correo": usuario["correo"],
                "estado": "enviado",
                "resultado": resultado
            })
            exitosos += 1

        except Exception as e:
            print(f"     Error: {str(e)}")
            correos_procesados.append({
                "usuario": usuario.get("nombre", ""),
                "correo": usuario.get("correo", ""),
                "estado": "fallido",
                "resultado": str(e)
            })
            fallidos += 1

        if i < len(df_filtrado):
            time.sleep(0.5)

    print(f"\n  {'═'*45}")
    print(f"  RESUMEN DE LA AUTOMATIZACIÓN")
    print(f"  {'═'*45}")
    print(f"  Total procesados : {len(df_filtrado)}")
    print(f"  Exitosos         : {exitosos}")
    print(f"  Fallidos         : {fallidos}")

    if config.DEMO_MODE:
        print(f"\n  MODO DEMO: los correos no se enviaron realmente.")
        print(f"  Revisa logs/correos_simulados.txt para ver el contenido.")

    print(f"\n  ¿Por qué esto no es un agente?")
    print(f"  {'─'*45}")
    print(f"  1. El flujo es siempre el mismo (leer → filtrar → enviar)")
    print(f"  2. El LLM solo genera texto, no decide qué hacer")
    print(f"  3. No hay razonamiento sobre casos especiales")
    print(f"  4. No detecta problemas (sin teléfono, duplicados, etc.)")
    print(f"  5. Si hay un usuario sin email, es un error sin plan B")
    print(f"  {'═'*45}\n")


def _enviar_correo_resend(
    destinatario: str,
    nombre: str,
    asunto: str,
    contenido: str
) -> str:
    """Envía un correo con Resend, o lo simula si DEMO_MODE está activo."""
    print(f"     Enviando correo a: {destinatario}")

    if config.DEMO_MODE:
        from pathlib import Path
        import json

        archivo_log = Path(config.LOGS_DIR) / "automatizacion_log.json"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        registro = {
            "timestamp": timestamp,
            "tipo": "automatizacion_tradicional",
            "destinatario": destinatario,
            "nombre": nombre,
            "asunto": asunto,
            "contenido_preview": contenido[:200] + "...",
            "estado": "simulado_demo"
        }

        logs = []
        if archivo_log.exists():
            with open(archivo_log, "r", encoding="utf-8") as f:
                try:
                    logs = json.load(f)
                except json.JSONDecodeError:
                    logs = []

        logs.append(registro)

        with open(archivo_log, "w", encoding="utf-8") as f:
            json.dump(logs, f, ensure_ascii=False, indent=2)

        print(f"     [DEMO] Correo simulado, guardado en log")
        return "Simulado (DEMO_MODE=True)"

    try:
        import resend
        resend.api_key = config.RESEND_API_KEY

        contenido_html = contenido.replace("\n", "<br>")

        params = {
            "from": f"{config.FROM_NAME} <{config.FROM_EMAIL}>",
            "to": [destinatario],
            "subject": asunto,
            "html": f"""
            <div style="font-family: Georgia, serif; max-width: 600px; margin: 0 auto; padding: 20px;">
                <div style="background: #1a1a2e; color: white; padding: 20px; border-radius: 8px 8px 0 0; text-align: center;">
                    <h2 style="margin: 0;">Freundt Labs</h2>
                    <p style="margin: 5px 0 0 0; opacity: 0.8;">Comunidad de IA en Latinoamérica</p>
                </div>
                <div style="background: white; padding: 30px; border: 1px solid #e0e0e0;">
                    {contenido_html}
                </div>
                <div style="background: #f8f8f8; padding: 15px; border-radius: 0 0 8px 8px; text-align: center; font-size: 12px; color: #888;">
                    © 2026 Freundt Labs | freundtlabs.com
                </div>
            </div>
            """
        }

        response = resend.Emails.send(params)
        email_id = response.get("id", "N/A")
        print(f"     Correo enviado. ID: {email_id}")
        return f"Enviado. ID: {email_id}"

    except Exception as e:
        raise Exception(f"Error Resend API: {str(e)}")
