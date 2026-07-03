"""
Configuración centralizada del proyecto.
Lee las variables de entorno del archivo .env y las expone como constantes.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# --- Groq API ---
GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

# --- Resend API (correos) ---
RESEND_API_KEY: str = os.getenv("RESEND_API_KEY", "")
FROM_EMAIL: str = os.getenv("FROM_EMAIL", "onboarding@resend.dev")
FROM_NAME: str = os.getenv("FROM_NAME", "Freundt Labs")

# --- Modo Demo ---
_demo_mode_str = os.getenv("DEMO_MODE", "True").strip().lower()
DEMO_MODE: bool = _demo_mode_str in ("true", "1", "yes", "si", "sí")

# --- Archivos y directorios ---
CSV_PATH: str = os.getenv("CSV_PATH", "usuarios.csv")
FAISS_INDEX_PATH: str = os.getenv("FAISS_INDEX_PATH", "./faiss_index")
LOGS_DIR: str = os.getenv("LOGS_DIR", "./logs")

Path(LOGS_DIR).mkdir(parents=True, exist_ok=True)
Path(FAISS_INDEX_PATH).mkdir(parents=True, exist_ok=True)


def validar_configuracion() -> None:
    """Verifica que las variables de entorno críticas estén configuradas."""
    errores = []

    if not GROQ_API_KEY:
        errores.append("GROQ_API_KEY no está configurada en el .env")
    elif not GROQ_API_KEY.startswith("gsk_"):
        errores.append("GROQ_API_KEY parece inválida (debería empezar con 'gsk_')")

    if not DEMO_MODE and not RESEND_API_KEY:
        errores.append("RESEND_API_KEY no está configurada (necesaria cuando DEMO_MODE=False)")

    if not Path(CSV_PATH).exists():
        errores.append(f"El archivo CSV '{CSV_PATH}' no existe")

    if errores:
        print("\n" + "="*60)
        print("  ERRORES DE CONFIGURACIÓN")
        print("="*60)
        for error in errores:
            print(f"  {error}")
        print("\n  Revisa tu archivo .env y vuelve a intentarlo.")
        print("  Copia .env.example como .env y rellena los valores.")
        print("="*60 + "\n")
        sys.exit(1)


def mostrar_configuracion() -> None:
    """Muestra la configuración actual sin revelar datos sensibles."""
    print("\n" + "─"*50)
    print("  CONFIGURACIÓN ACTIVA")
    print("─"*50)
    groq_key_preview = f"{GROQ_API_KEY[:8]}...{GROQ_API_KEY[-4:]}" if GROQ_API_KEY else "NO CONFIGURADA"
    print(f"  Modelo LLM   : {GROQ_MODEL}")
    print(f"  Groq API Key : {groq_key_preview}")
    print(f"  Modo Demo    : {'SÍ (no se enviarán correos reales)' if DEMO_MODE else 'NO (correos reales)'}")
    print(f"  CSV          : {CSV_PATH}")
    print(f"  FAISS Index  : {FAISS_INDEX_PATH}")
    print(f"  Logs Dir     : {LOGS_DIR}")
    print("─"*50 + "\n")
