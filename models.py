"""
Configura e inicializa el LLM del proyecto (Groq).

Groq es el proveedor que ejecuta el modelo, no el modelo en sí.
Separar esta configuración en su propio archivo permite cambiar de
proveedor (por ejemplo, a OpenAI) sin tocar el resto del proyecto.
"""

from langchain_groq import ChatGroq
from langchain_core.language_models import BaseChatModel

import config


def crear_llm(temperature: float = 0.7) -> BaseChatModel:
    """
    Crea una instancia de ChatGroq.

    temperature controla la creatividad: 0.0 es determinístico,
    1.0 es más variado. 0.7 es un buen balance para emails.
    """
    return ChatGroq(
        api_key=config.GROQ_API_KEY,
        model=config.GROQ_MODEL,
        temperature=temperature,
        max_tokens=1024,
    )


def crear_llm_deterministico() -> BaseChatModel:
    """LLM con temperatura 0, para decisiones y clasificaciones consistentes."""
    return crear_llm(temperature=0.0)


def crear_llm_creativo() -> BaseChatModel:
    """LLM con temperatura alta, para contenido variado como emails."""
    return crear_llm(temperature=0.9)


# Instancias compartidas por el resto del proyecto
llm = crear_llm(temperature=0.7)
llm_agente = crear_llm_deterministico()
llm_emails = crear_llm_creativo()
