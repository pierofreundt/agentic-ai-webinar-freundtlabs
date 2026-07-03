"""
Herramientas (tools) que el agente de IA puede invocar (Parte 5).

Cada función decorada con @tool se convierte en algo que el LLM puede
llamar por sí mismo. El docstring es lo que el modelo lee para decidir
cuándo usar cada herramienta, así que debe ser claro y específico.
"""

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

import config
from csv_loader import cargar_csv, limpiar_datos, usuario_a_texto, actualizar_campo_csv


logger = logging.getLogger(__name__)


@tool
def buscar_usuario(busqueda: str) -> str:
    """
    Busca un usuario en el CSV por nombre, correo, empresa o cualquier dato.
    Devuelve todos los campos del usuario encontrado como texto.
    Si hay múltiples coincidencias, devuelve todas.
    Úsala cuando necesites saber los datos completos de un usuario específico.

    Args:
        busqueda: Nombre, correo, empresa o cualquier dato del usuario a buscar.

    Returns:
        Información completa del usuario (o usuarios) encontrado.
    """
    logger.info(f"[TOOL] buscar_usuario llamada con: '{busqueda}'")
    print(f"\n  TOOL: buscar_usuario('{busqueda}')")

    try:
        df = limpiar_datos(cargar_csv())

        mascara = (
            df["nombre"].str.contains(busqueda, case=False, na=False) |
            df["correo"].str.contains(busqueda, case=False, na=False) |
            df["empresa"].str.contains(busqueda, case=False, na=False) |
            df["pais"].str.contains(busqueda, case=False, na=False) |
            df["cargo"].str.contains(busqueda, case=False, na=False)
        )

        resultados = df[mascara]

        if resultados.empty:
            return f"No se encontró ningún usuario con '{busqueda}' en sus datos."

        textos = []
        for i, (_, fila) in enumerate(resultados.iterrows(), 1):
            usuario_dict = fila.to_dict()
            texto = usuario_a_texto(usuario_dict)
            textos.append(f"--- Resultado {i} ---\n{texto}")

        respuesta = f"Se encontraron {len(resultados)} usuario(s):\n\n" + "\n\n".join(textos)
        print(f"  Encontrados: {len(resultados)} resultado(s)")
        return respuesta

    except Exception as e:
        error_msg = f"Error al buscar usuario: {str(e)}"
        logger.error(error_msg)
        return error_msg


@tool
def consultar_vector_db(consulta: str) -> str:
    """
    Hace una consulta en lenguaje natural a la base de datos vectorial (FAISS).
    Ideal para preguntas semánticas como '¿quiénes son CTOs?', '¿quiénes son de Chile?',
    '¿quiénes trabajan en fintech?', '¿quiénes tienen experiencia en IA?'.
    Devuelve los documentos más relevantes encontrados por similitud semántica.
    Úsala cuando necesites hacer búsquedas amplias o semánticas sobre los usuarios.

    Args:
        consulta: Pregunta en lenguaje natural sobre los usuarios.

    Returns:
        Contexto relevante recuperado de la base de datos vectorial.
    """
    logger.info(f"[TOOL] consultar_vector_db llamada con: '{consulta}'")
    print(f"\n  TOOL: consultar_vector_db('{consulta}')")

    try:
        from vector_db import inicializar_vector_db, buscar_en_vectordb

        db = inicializar_vector_db()
        documentos = buscar_en_vectordb(db, consulta, k=5)

        if not documentos:
            return "No se encontraron resultados relevantes en la base vectorial."

        contexto = "\n\n---\n\n".join([
            f"Usuario encontrado:\n{doc.page_content}"
            for doc in documentos
        ])

        resultado = (
            f"Encontré {len(documentos)} usuarios relevantes para '{consulta}':\n\n"
            f"{contexto}"
        )
        print(f"  Recuperados: {len(documentos)} documentos relevantes")
        return resultado

    except Exception as e:
        error_msg = f"Error al consultar base vectorial: {str(e)}"
        logger.error(error_msg)
        return error_msg


@tool
def enviar_correo(destinatario: str, asunto: str, contenido: str) -> str:
    """
    Envía un correo electrónico a un usuario usando la API de Resend.
    Úsala cuando decidas que un usuario necesita recibir comunicación:
    bienvenida, solicitud de datos faltantes, confirmación de duplicados, etc.
    El contenido debe estar listo (ya generado) antes de llamar esta herramienta.

    Args:
        destinatario: Correo electrónico del destinatario.
        asunto: Asunto del correo electrónico.
        contenido: Cuerpo del correo (puede incluir HTML básico).

    Returns:
        Confirmación del envío o mensaje de error.
    """
    logger.info(f"[TOOL] enviar_correo a: {destinatario}, asunto: {asunto}")
    print(f"\n  TOOL: enviar_correo(destinatario='{destinatario}')")
    print(f"        asunto='{asunto}'")

    if config.DEMO_MODE:
        print(f"\n  [MODO DEMO] Simulando envío de correo:")
        print(f"  {'─'*45}")
        print(f"  Para     : {destinatario}")
        print(f"  Asunto   : {asunto}")
        print(f"  Contenido:")
        for linea in contenido.split("\n")[:10]:
            print(f"    {linea}")
        if len(contenido.split("\n")) > 10:
            print(f"    ... ({len(contenido.split(chr(10)))-10} líneas más)")
        print(f"  {'─'*45}")

        _guardar_correo_simulado(destinatario, asunto, contenido)

        return f"[MODO DEMO] Correo simulado enviado a {destinatario}. Se guardó en logs/correos_simulados.txt"

    try:
        import resend

        resend.api_key = config.RESEND_API_KEY

        contenido_html = contenido.replace("\n", "<br>")
        html_completo = f"""
        <div style="font-family: Arial, sans-serif; max-width: 600px; margin: 0 auto;">
            <div style="background: #1a1a2e; color: white; padding: 20px; text-align: center;">
                <h1>Freundt Labs</h1>
                <p>Comunidad de Inteligencia Artificial</p>
            </div>
            <div style="padding: 30px; color: #333;">
                {contenido_html}
            </div>
            <div style="background: #f4f4f4; padding: 15px; text-align: center; font-size: 12px; color: #666;">
                <p>Freundt Labs - Comunidad de IA en Latinoamérica</p>
            </div>
        </div>
        """

        params = {
            "from": f"{config.FROM_NAME} <{config.FROM_EMAIL}>",
            "to": [destinatario],
            "subject": asunto,
            "html": html_completo,
        }

        email_response = resend.Emails.send(params)

        resultado = f"Correo enviado exitosamente a {destinatario}. ID: {email_response.get('id', 'N/A')}"
        print(f"  {resultado}")
        return resultado

    except Exception as e:
        error_msg = f"Error al enviar correo a {destinatario}: {str(e)}"
        logger.error(error_msg)
        print(f"  {error_msg}")
        return error_msg


def _guardar_correo_simulado(destinatario: str, asunto: str, contenido: str) -> None:
    """Guarda un correo simulado en archivo para revisión durante demos."""
    archivo = Path(config.LOGS_DIR) / "correos_simulados.txt"
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with open(archivo, "a", encoding="utf-8") as f:
        f.write(f"\n{'='*60}\n")
        f.write(f"CORREO SIMULADO - {timestamp}\n")
        f.write(f"Para: {destinatario}\n")
        f.write(f"Asunto: {asunto}\n")
        f.write(f"{'─'*40}\n")
        f.write(f"{contenido}\n")


@tool
def guardar_log(accion: str, usuario: str, resultado: str, razonamiento: str = "") -> str:
    """
    Guarda un registro de las acciones tomadas por el agente.
    Úsala SIEMPRE después de tomar una decisión importante o ejecutar una acción.
    El log debe incluir qué hiciste y por qué (tu razonamiento).
    Esto crea un historial auditable de las decisiones del agente.

    Args:
        accion: Qué acción se realizó (ej: 'enviar_correo_telefono', 'detectar_duplicado').
        usuario: Nombre o correo del usuario afectado.
        resultado: Qué ocurrió (éxito, error, qué se envió).
        razonamiento: Por qué el agente tomó esta decisión (muy importante para auditoría).

    Returns:
        Confirmación de que el log fue guardado.
    """
    logger.info(f"[TOOL] guardar_log: accion={accion}, usuario={usuario}")
    print(f"\n  TOOL: guardar_log(accion='{accion}', usuario='{usuario}')")

    try:
        archivo_log = Path(config.LOGS_DIR) / "agente_decisiones.jsonl"
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        registro = {
            "timestamp": timestamp,
            "accion": accion,
            "usuario": usuario,
            "resultado": resultado,
            "razonamiento": razonamiento,
        }

        with open(archivo_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(registro, ensure_ascii=False) + "\n")

        print(f"  Log guardado:")
        print(f"     Acción      : {accion}")
        print(f"     Usuario     : {usuario}")
        print(f"     Resultado   : {resultado[:80]}...")
        if razonamiento:
            print(f"     Razonamiento: {razonamiento[:100]}...")

        return f"Log guardado en {archivo_log} para usuario '{usuario}'"

    except Exception as e:
        error_msg = f"Error al guardar log: {str(e)}"
        logger.error(error_msg)
        return error_msg


@tool
def actualizar_csv(correo: str, campo: str, valor: str) -> str:
    """
    Actualiza un campo específico de un usuario en el archivo CSV.
    Úsala cuando el agente tome una acción que deba quedar registrada en los datos.
    Por ejemplo: marcar 'telefono_pendiente=True' cuando se solicita el teléfono,
    o 'duplicado_detectado=True' cuando se encuentra un correo duplicado,
    o 'correo_bienvenida_enviado=True' después de enviar el correo inicial.

    Args:
        correo: Email del usuario a actualizar (identificador único).
        campo: Nombre del campo/columna a actualizar.
        valor: Nuevo valor para ese campo.

    Returns:
        Confirmación de la actualización o mensaje de error.
    """
    logger.info(f"[TOOL] actualizar_csv: correo={correo}, {campo}={valor}")
    print(f"\n  TOOL: actualizar_csv(correo='{correo}', {campo}='{valor}')")

    exito, mensaje = actualizar_campo_csv(correo, campo, valor)

    if exito:
        print(f"  {mensaje}")
    else:
        print(f"  {mensaje}")

    return mensaje


# Lista que se le pasa al agente: son las tools que puede decidir usar
TODAS_LAS_TOOLS = [
    buscar_usuario,
    consultar_vector_db,
    enviar_correo,
    guardar_log,
    actualizar_csv,
]
