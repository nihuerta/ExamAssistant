"""
Servicio de gestión de documentos PDF.

Maneja la ingestión de PDFs en la base de datos vectorial (ChromaDB),
la eliminación de documentos y la extracción de texto completo.
"""

import os
from typing import Any, List

from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import DATA_PATH, DB_PATH, get_logger

logger = get_logger(__name__)

# --- Constantes de Ingestión ---
CHUNK_SIZE: int = 1000
CHUNK_OVERLAP: int = 100
EMBEDDING_MODEL: str = "nomic-embed-text"


def get_pdf_files() -> List[str]:
    """Retorna la lista de archivos PDF en la carpeta de datos.

    Returns:
        Lista de nombres de archivo PDF.
    """
    if not os.path.exists(DATA_PATH):
        return []
    pdfs = [f for f in os.listdir(DATA_PATH) if f.lower().endswith(".pdf")]
    logger.debug("PDFs encontrados: %d", len(pdfs))
    return pdfs


def process_document(uploaded_file: Any) -> int:
    """Guarda un PDF subido y lo añade a la base de datos vectorial.

    Args:
        uploaded_file: Objeto ``UploadedFile`` de Streamlit.

    Returns:
        Número de fragmentos (chunks) generados e indexados.

    Raises:
        ValueError: Si el archivo no es un PDF válido.
    """
    if not uploaded_file.name.lower().endswith(".pdf"):
        raise ValueError(f"El archivo '{uploaded_file.name}' no es un PDF válido.")

    file_path = os.path.join(DATA_PATH, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())
    logger.info("Archivo guardado: %s", file_path)

    loader = PyPDFLoader(file_path)
    docs = loader.load()

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(docs)
    logger.info("Documento '%s' dividido en %d fragmentos.", uploaded_file.name, len(chunks))

    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
    vector_db.add_documents(chunks)
    logger.info("Fragmentos indexados en ChromaDB para '%s'.", uploaded_file.name)

    return len(chunks)


def delete_document(filename: str) -> None:
    """Elimina un PDF del sistema de archivos y sus fragmentos de ChromaDB.

    Args:
        filename: Nombre del archivo PDF a eliminar.
    """
    file_path = os.path.join(DATA_PATH, filename)

    # 1. Borrar fragmentos de ChromaDB
    try:
        embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
        vector_db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
        collection = vector_db._collection

        results = collection.get(where={"source": file_path})
        ids_to_delete: List[str] = results["ids"]

        # Intentar con barras normalizadas también
        alt_path = file_path.replace("\\", "/")
        if alt_path != file_path:
            alt_results = collection.get(where={"source": alt_path})
            if alt_results and "ids" in alt_results:
                ids_to_delete.extend(alt_results["ids"])

        if ids_to_delete:
            collection.delete(ids=ids_to_delete)
            logger.info(
                "Eliminados %d fragmentos de ChromaDB para '%s'.",
                len(ids_to_delete),
                filename,
            )
    except Exception as e:
        logger.error("Error al borrar fragmentos de ChromaDB: %s", e)

    # 2. Borrar archivo físico
    if os.path.exists(file_path):
        os.remove(file_path)
        logger.info("Archivo físico eliminado: %s", file_path)


def get_full_text_from_pdfs(selected_files: List[str]) -> str:
    """Extrae el texto completo de los PDFs seleccionados.

    Args:
        selected_files: Lista de nombres de archivo PDF.

    Returns:
        Texto concatenado de todos los documentos con separadores.
    """
    all_text = ""
    for filename in selected_files:
        file_path = os.path.join(DATA_PATH, filename)
        if os.path.exists(file_path):
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            file_text = "\n".join([doc.page_content for doc in docs])
            all_text += (
                f"\n\n{'=' * 60}\n"
                f"📄 DOCUMENTO: {filename}\n"
                f"{'=' * 60}\n"
                f"{file_text}"
            )
            logger.debug("Texto extraído de '%s': %d caracteres.", filename, len(file_text))
    return all_text
