"""
Parte 3 del webinar: base de datos vectorial con FAISS (RAG).

Convierte los usuarios del CSV en documentos, genera embeddings y
permite buscarlos por significado en vez de por coincidencia exacta
de texto. Usamos un embedding local basado en hashing de palabras
(EmbeddingLocal) en lugar de un modelo neuronal como all-MiniLM-L6-v2:
así el demo funciona al instante y sin depender de una descarga de
HuggingFace, aunque el resultado es menos "semántico" que un modelo
real. En producción se recomienda un modelo neuronal.
"""

import os
import hashlib
import math
from typing import List, Optional
from pathlib import Path

import pandas as pd

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from langchain_community.vectorstores import FAISS

import config
from csv_loader import cargar_csv, limpiar_datos, usuario_a_texto


class EmbeddingLocal(Embeddings):
    """
    Embedding basado en hashing de palabras, sin descarga de modelos.

    Convierte cada palabra en un índice de un vector de 384 dimensiones
    vía hash MD5 y normaliza el resultado. No entiende sinónimos ni
    contexto como un modelo neuronal, pero encuentra coincidencias por
    palabra clave y es suficiente para mostrar el flujo completo de RAG
    sin depender de internet ni de una API key de embeddings.
    """

    def __init__(self, dimensiones: int = 384):
        self.dimensiones = dimensiones

    def _texto_a_vector(self, texto: str) -> List[float]:
        """Convierte un texto en un vector numérico usando word hashing."""
        palabras = texto.lower().split()
        vector = [0.0] * self.dimensiones

        for palabra in palabras:
            hash_hex = hashlib.md5(palabra.encode("utf-8")).hexdigest()
            indice = int(hash_hex, 16) % self.dimensiones
            vector[indice] += 1.0

        magnitud = math.sqrt(sum(x * x for x in vector))
        if magnitud > 0:
            vector = [x / magnitud for x in vector]

        return vector

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Genera embeddings para una lista de documentos."""
        return [self._texto_a_vector(texto) for texto in texts]

    def embed_query(self, text: str) -> List[float]:
        """Genera el embedding para una consulta de búsqueda."""
        return self._texto_a_vector(text)


def crear_modelo_embeddings() -> EmbeddingLocal:
    """
    Crea el modelo de embeddings local.

    Alternativas de producción: HuggingFaceEmbeddings("all-MiniLM-L6-v2")
    (requiere descargar ~90MB la primera vez), OpenAIEmbeddings o
    CohereEmbeddings (de pago).
    """
    print("  Modelo de embeddings local listo (sin descarga requerida)")
    return EmbeddingLocal(dimensiones=384)


def csv_a_documentos(df: pd.DataFrame) -> List[Document]:
    """
    Convierte cada fila del CSV en un Document de LangChain: page_content
    es el texto que se vectoriza, metadata son los datos originales que
    se recuperan junto con el resultado de la búsqueda.
    """
    documentos = []

    for _, fila in df.iterrows():
        usuario_dict = fila.to_dict()
        texto_usuario = usuario_a_texto(usuario_dict)

        doc = Document(
            page_content=texto_usuario,
            metadata={
                "nombre": str(usuario_dict.get("nombre", "")),
                "correo": str(usuario_dict.get("correo", "")),
                "empresa": str(usuario_dict.get("empresa", "")),
                "pais": str(usuario_dict.get("pais", "")),
                "cargo": str(usuario_dict.get("cargo", "")),
                "fecha_registro": str(usuario_dict.get("fecha_registro", ""))[:10],
                "telefono": str(usuario_dict.get("telefono", "") or ""),
                "asistio": str(usuario_dict.get("asistio_webinar", False)),
            }
        )
        documentos.append(doc)

    print(f"  {len(documentos)} usuarios convertidos a documentos")
    return documentos


def crear_o_cargar_faiss(
    documentos: Optional[List[Document]] = None,
    modelo_embeddings: Optional[Embeddings] = None,
    forzar_recrear: bool = False
) -> FAISS:
    """
    Crea un índice FAISS nuevo o carga uno existente desde disco.

    Generar embeddings toma tiempo, así que el índice se guarda en
    index.faiss (vectores) e index.pkl (documentos y metadata) para
    cargarlo en segundos en próximas ejecuciones.
    """
    ruta_index = Path(config.FAISS_INDEX_PATH)
    archivo_index = ruta_index / "index.faiss"

    if modelo_embeddings is None:
        modelo_embeddings = crear_modelo_embeddings()

    if archivo_index.exists() and not forzar_recrear:
        print(f"  Cargando índice FAISS desde disco: {ruta_index}")

        # allow_dangerous_deserialization=True es necesario porque FAISS
        # serializa con pickle; solo se debe usar con archivos propios.
        db = FAISS.load_local(
            folder_path=str(ruta_index),
            embeddings=modelo_embeddings,
            allow_dangerous_deserialization=True
        )
        print(f"  Índice FAISS cargado desde disco")
        return db

    if documentos is None:
        raise ValueError(
            "Se necesitan 'documentos' para crear el índice FAISS por primera vez."
        )

    print(f"  Creando índice FAISS con {len(documentos)} documentos...")

    db = FAISS.from_documents(
        documents=documentos,
        embedding=modelo_embeddings
    )

    db.save_local(str(ruta_index))
    print(f"  Índice FAISS creado y guardado en: {ruta_index}")

    return db


def buscar_en_vectordb(
    db: FAISS,
    consulta: str,
    k: int = 5
) -> List[Document]:
    """Busca los k documentos más similares a una consulta en lenguaje natural."""
    print(f"\n  Buscando: '{consulta}'")
    print(f"  Recuperando los {k} documentos más relevantes...")

    resultados = db.similarity_search(
        query=consulta,
        k=k
    )

    print(f"  {len(resultados)} documentos recuperados")
    return resultados


def buscar_con_score(
    db: FAISS,
    consulta: str,
    k: int = 5
) -> List[tuple]:
    """
    Igual que buscar_en_vectordb() pero también devuelve el score de
    similitud (distancia: 0.0 es idéntico, valores más altos son menos similares).
    """
    resultados = db.similarity_search_with_score(query=consulta, k=k)
    return resultados


def inicializar_vector_db(forzar_recrear: bool = False) -> FAISS:
    """Orquesta el proceso completo de RAG: carga el CSV, lo convierte a documentos y crea/carga FAISS."""
    print("\n" + "="*50)
    print("  INICIALIZANDO BASE DE DATOS VECTORIAL (FAISS)")
    print("="*50)

    df = cargar_csv()
    from csv_loader import limpiar_datos
    df = limpiar_datos(df)

    ruta_index = Path(config.FAISS_INDEX_PATH)
    if not (ruta_index / "index.faiss").exists() or forzar_recrear:
        documentos = csv_a_documentos(df)
    else:
        documentos = None

    modelo = crear_modelo_embeddings()

    db = crear_o_cargar_faiss(
        documentos=documentos,
        modelo_embeddings=modelo,
        forzar_recrear=forzar_recrear
    )

    print("="*50 + "\n")
    return db


def explicar_rag() -> None:
    """Muestra una explicación visual del proceso RAG en consola, para el webinar."""
    explicacion = """
╔══════════════════════════════════════════════════════════════════╗
║                    ¿QUÉ ES RAG?                                  ║
╠══════════════════════════════════════════════════════════════════╣
║                                                                  ║
║  1. RETRIEVAL (Recuperación)                                     ║
║     Tu pregunta → embedding → busca vectores similares           ║
║     "¿Quiénes son de Chile?" → [0.12, -0.34, ...] → resultados  ║
║                                                                  ║
║  2. AUGMENTATION (Aumentar contexto)                             ║
║     Los documentos encontrados se agregan al prompt del LLM      ║
║     LLM ve: [pregunta] + [contexto recuperado]                   ║
║                                                                  ║
║  3. GENERATION (Generación)                                      ║
║     El LLM responde usando el contexto recuperado                ║
║     No "inventa", se basa en datos reales de tu CSV              ║
║                                                                  ║
╠══════════════════════════════════════════════════════════════════╣
║  RAG vs SQL:                                                     ║
║                                                                  ║
║  SQL: SELECT * FROM usuarios WHERE pais = 'Chile'                ║
║       → Busca texto EXACTO                                       ║
║                                                                  ║
║  RAG: "¿Quiénes son del cono sur?"                               ║
║       → Entiende SIGNIFICADO (puede incluir Chile y Argentina)   ║
║       → No necesita saber la estructura exacta de la tabla       ║
║       → Maneja lenguaje natural                                  ║
╚══════════════════════════════════════════════════════════════════╝
"""
    print(explicacion)
