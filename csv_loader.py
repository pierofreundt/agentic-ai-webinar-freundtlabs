"""Carga, limpieza y procesamiento del CSV de usuarios."""

import pandas as pd
from datetime import date
from typing import List, Dict, Optional, Tuple
from pathlib import Path

import config


def cargar_csv(ruta: str = config.CSV_PATH) -> pd.DataFrame:
    """Carga el CSV de usuarios y lo devuelve como DataFrame."""
    if not Path(ruta).exists():
        raise FileNotFoundError(
            f"No se encontró el archivo CSV en: {ruta}\n"
            f"Asegúrate de que '{ruta}' está en el directorio del proyecto."
        )

    df = pd.read_csv(
        ruta,
        encoding="utf-8",
        parse_dates=["fecha_registro"],
        dtype={
            "telefono": str,
            "correo": str,
            "observaciones": str,
        }
    )

    print(f"  CSV cargado: {len(df)} usuarios encontrados en '{ruta}'")
    return df


def limpiar_datos(df: pd.DataFrame) -> pd.DataFrame:
    """Limpia y normaliza el DataFrame: espacios, minúsculas, vacíos y booleanos."""
    df_limpio = df.copy()

    for columna in ["nombre", "correo", "empresa", "cargo", "pais", "observaciones"]:
        if columna in df_limpio.columns:
            df_limpio[columna] = df_limpio[columna].fillna("").str.strip()

    df_limpio["correo"] = df_limpio["correo"].str.lower()

    df_limpio["telefono"] = df_limpio["telefono"].apply(
        lambda x: "" if pd.isna(x) or str(x).strip().lower() in ("nan", "none", "") else str(x).strip()
    )

    df_limpio["observaciones"] = df_limpio["observaciones"].apply(
        lambda x: "" if pd.isna(x) or str(x).strip().lower() in ("nan", "none", "") else str(x).strip()
    )

    for col in ["asistio_webinar", "acepto_terminos"]:
        if col in df_limpio.columns:
            df_limpio[col] = df_limpio[col].apply(
                lambda x: str(x).strip().lower() in ("true", "1", "yes", "sí", "si")
            )

    return df_limpio


def filtrar_usuarios(
    df: pd.DataFrame,
    fecha_desde: Optional[date] = None,
    fecha_hasta: Optional[date] = None,
    pais: Optional[str] = None,
    asistio: Optional[bool] = None,
    acepto_terminos: Optional[bool] = None
) -> pd.DataFrame:
    """Filtra usuarios combinando cualquier subconjunto de criterios opcionales."""
    mascara = pd.Series([True] * len(df), index=df.index)

    if fecha_desde is not None:
        mascara = mascara & (df["fecha_registro"] > pd.Timestamp(fecha_desde))

    if fecha_hasta is not None:
        mascara = mascara & (df["fecha_registro"] <= pd.Timestamp(fecha_hasta))

    if pais is not None:
        mascara = mascara & (df["pais"].str.lower() == pais.lower())

    if asistio is not None:
        mascara = mascara & (df["asistio_webinar"] == asistio)

    if acepto_terminos is not None:
        mascara = mascara & (df["acepto_terminos"] == acepto_terminos)

    return df[mascara].copy()


def detectar_telefono_vacio(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve usuarios sin teléfono registrado."""
    return df[
        df["telefono"].isna() | (df["telefono"].str.strip() == "")
    ].copy()


def detectar_observaciones_vacias(df: pd.DataFrame) -> pd.DataFrame:
    """Devuelve usuarios sin observaciones en su registro."""
    return df[
        df["observaciones"].isna() | (df["observaciones"].str.strip() == "")
    ].copy()


def detectar_correos_duplicados(df: pd.DataFrame) -> List[Dict]:
    """Detecta correos que aparecen más de una vez y agrupa sus registros."""
    duplicados = []

    grupos_duplicados = df.groupby("correo").filter(lambda x: len(x) > 1)

    if grupos_duplicados.empty:
        return []

    for correo in grupos_duplicados["correo"].unique():
        registros = df[df["correo"] == correo].to_dict("records")
        duplicados.append({
            "correo": correo,
            "cantidad": len(registros),
            "registros": registros
        })

    return duplicados


def usuario_a_texto(usuario: Dict) -> str:
    """Convierte un registro de usuario a texto legible para el LLM."""
    texto = f"""
Nombre: {usuario.get('nombre', 'N/A')}
Correo: {usuario.get('correo', 'N/A')}
Teléfono: {usuario.get('telefono', '') or 'No proporcionado'}
Fecha de registro: {str(usuario.get('fecha_registro', 'N/A'))[:10]}
Hora de registro: {usuario.get('hora_registro', 'N/A')}
Empresa: {usuario.get('empresa', 'N/A')}
Cargo: {usuario.get('cargo', 'N/A')}
País: {usuario.get('pais', 'N/A')}
Asistió al webinar: {'Sí' if usuario.get('asistio_webinar') else 'No'}
Aceptó términos: {'Sí' if usuario.get('acepto_terminos') else 'No'}
Observaciones: {usuario.get('observaciones', '') or 'Sin observaciones'}
""".strip()

    return texto


def actualizar_campo_csv(
    correo: str,
    campo: str,
    valor: str,
    ruta: str = config.CSV_PATH
) -> Tuple[bool, str]:
    """
    Actualiza un campo de un usuario en el CSV.

    Reescribe el archivo completo, lo cual es aceptable para un CSV
    de este tamaño pero no escalaría a millones de registros.
    """
    try:
        df = pd.read_csv(ruta, encoding="utf-8", dtype=str)

        mascara = df["correo"].str.lower() == correo.lower()
        if not mascara.any():
            return False, f"No se encontró usuario con correo: {correo}"

        if campo not in df.columns:
            df[campo] = ""

        df.loc[mascara, campo] = valor
        df.to_csv(ruta, index=False, encoding="utf-8")

        nombre = df.loc[mascara, "nombre"].iloc[0]
        return True, f"Actualizado '{campo}' = '{valor}' para {nombre}"

    except Exception as e:
        return False, f"Error al actualizar CSV: {str(e)}"


def mostrar_resumen(df: pd.DataFrame) -> None:
    """Muestra un resumen estadístico del CSV en consola."""
    print("\n" + "─"*50)
    print("  RESUMEN DEL CSV DE USUARIOS")
    print("─"*50)
    print(f"  Total de registros    : {len(df)}")
    print(f"  Sin teléfono          : {len(detectar_telefono_vacio(df))}")
    print(f"  Sin observaciones     : {len(detectar_observaciones_vacias(df))}")
    print(f"  Correos duplicados    : {len(detectar_correos_duplicados(df))} grupos")
    print(f"  Asistieron webinar    : {df['asistio_webinar'].sum()}")
    print(f"  Aceptaron términos    : {df['acepto_terminos'].sum()}")

    print("\n  Distribución por país:")
    for pais, count in df["pais"].value_counts().items():
        barra = "█" * count
        print(f"    {pais:<12} {barra} ({count})")

    print(f"\n  Fechas: del {df['fecha_registro'].min().date()} "
          f"al {df['fecha_registro'].max().date()}")
    print("─"*50 + "\n")
