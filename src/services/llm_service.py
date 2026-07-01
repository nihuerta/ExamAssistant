"""
Servicio de modelos de lenguaje y cadenas RAG.

Gestiona la inicialización de LLMs (Ollama local / Google Gemini),
la construcción de cadenas de Retrieval-Augmented Generation (RAG),
y las funciones de análisis y generación de guías de estudio.
"""

import requests
from typing import Any, List, Optional, Tuple

from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.retrievers import BM25Retriever
from langchain.retrievers import EnsembleRetriever
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

from src.config import DATA_PATH, DB_PATH, get_logger
from src.prompts import (
    RAG_TEMPLATE,
    LONG_CONTEXT_TEMPLATE,
    ANALYSIS_QUERY,
    STUDY_GUIDE_TEMPLATE,
)
from src.services.document_service import get_pdf_files, get_full_text_from_pdfs

logger = get_logger(__name__)

# --- Constantes ---
EMBEDDING_MODEL: str = "nomic-embed-text"
OLLAMA_API_URL: str = "http://localhost:11434/api/tags"
OLLAMA_TIMEOUT: int = 2


def get_local_ollama_models() -> List[str]:
    """Consulta la API local de Ollama para obtener los modelos instalados.

    Returns:
        Lista de nombres de modelos. Retorna ``["llama3"]`` como fallback.
    """
    try:
        response = requests.get(OLLAMA_API_URL, timeout=OLLAMA_TIMEOUT)
        if response.status_code == 200:
            models = response.json().get("models", [])
            names = [m.get("name") for m in models if m.get("name")]
            if names:
                logger.debug("Modelos Ollama detectados: %s", names)
                return names
    except Exception as e:
        logger.warning("No se pudo conectar a Ollama: %s", e)
    return ["llama3"]


def get_llm(
    provider: str,
    gemini_model: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    ollama_model: str = "llama3",
) -> Any:
    """Retorna una instancia del LLM según el proveedor seleccionado.

    Args:
        provider: Cadena que identifica al proveedor (contiene "Gemini" o "Ollama").
        gemini_model: Nombre del modelo de Gemini (si aplica).
        gemini_api_key: API key de Gemini (si aplica).
        ollama_model: Nombre del modelo local de Ollama.

    Returns:
        Instancia de LLM de LangChain lista para usar.
    """
    if "Gemini" in provider:
        from langchain_google_genai import ChatGoogleGenerativeAI

        logger.info("Inicializando LLM: Google Gemini (%s).", gemini_model)
        return ChatGoogleGenerativeAI(
            model=gemini_model,
            google_api_key=gemini_api_key,
            temperature=0,
            convert_system_message_to_human=True,
        )
    else:
        logger.info("Inicializando LLM: Ollama (%s).", ollama_model)
        return ChatOllama(model=ollama_model, temperature=0)


def _get_vector_db() -> Chroma:
    """Retorna una instancia de la base de datos vectorial ChromaDB."""
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)
    return Chroma(persist_directory=DB_PATH, embedding_function=embeddings)


def get_qa_chain(
    provider: str,
    gemini_model: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    ollama_model: str = "llama3",
) -> RetrievalQA:
    """Construye una cadena RAG con búsqueda semántica (MMR).

    Args:
        provider: Proveedor de IA seleccionado.
        gemini_model: Modelo de Gemini (si aplica).
        gemini_api_key: API key de Gemini (si aplica).
        ollama_model: Modelo de Ollama.

    Returns:
        Cadena ``RetrievalQA`` configurada con búsqueda MMR.
    """
    vector_db = _get_vector_db()
    llm = get_llm(provider, gemini_model, gemini_api_key, ollama_model)
    qa_prompt = PromptTemplate.from_template(RAG_TEMPLATE)

    logger.info("Cadena RAG (semántica) construida.")
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_db.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 15, "fetch_k": 40},
        ),
        return_source_documents=True,
        chain_type_kwargs={"prompt": qa_prompt},
    )


def get_hybrid_qa_chain(
    provider: str,
    gemini_model: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    ollama_model: str = "llama3",
) -> RetrievalQA:
    """Construye una cadena RAG con búsqueda híbrida (Vectores + BM25).

    Combina búsqueda semántica por vectores (ChromaDB/MMR) con búsqueda
    por palabras clave (BM25) para mayor precisión en documentos técnicos.

    Args:
        provider: Proveedor de IA seleccionado.
        gemini_model: Modelo de Gemini (si aplica).
        gemini_api_key: API key de Gemini (si aplica).
        ollama_model: Modelo de Ollama.

    Returns:
        Cadena ``RetrievalQA`` con retriever híbrido (50% BM25 + 50% semántico).
    """
    vector_db = _get_vector_db()
    llm = get_llm(provider, gemini_model, gemini_api_key, ollama_model)

    # Cargar todos los documentos para el índice BM25
    import os

    all_docs = []
    for filename in get_pdf_files():
        file_path = os.path.join(DATA_PATH, filename)
        loader = PyPDFLoader(file_path)
        all_docs.extend(loader.load())

    if not all_docs:
        logger.warning("No hay documentos para BM25, fallback a RAG semántico.")
        return get_qa_chain(provider, gemini_model, gemini_api_key, ollama_model)

    # Retriever por palabras clave (BM25)
    bm25_retriever = BM25Retriever.from_documents(all_docs)
    bm25_retriever.k = 10

    # Retriever semántico por vectores (ChromaDB MMR)
    vector_retriever = vector_db.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 10, "fetch_k": 30},
    )

    # Combinar ambos con pesos iguales
    ensemble_retriever = EnsembleRetriever(
        retrievers=[bm25_retriever, vector_retriever],
        weights=[0.5, 0.5],
    )

    qa_prompt = PromptTemplate.from_template(RAG_TEMPLATE)

    logger.info("Cadena RAG (híbrida BM25+Vectores) construida con %d documentos.", len(all_docs))
    return RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=ensemble_retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": qa_prompt},
    )


def ask_long_context(
    question: str,
    selected_files: List[str],
    gemini_model: str,
    gemini_api_key: str,
) -> Tuple[str, List[str]]:
    """Envía el texto completo de los PDFs al LLM con la pregunta (Long Context).

    Args:
        question: Pregunta del usuario.
        selected_files: Lista de nombres de archivos PDF a incluir.
        gemini_model: Modelo de Gemini a utilizar.
        gemini_api_key: API key de Gemini.

    Returns:
        Tupla con (respuesta del LLM, lista de archivos utilizados).
    """
    from langchain_google_genai import ChatGoogleGenerativeAI

    document_text = get_full_text_from_pdfs(selected_files)
    if not document_text.strip():
        return "⚠️ No se encontró texto en los documentos seleccionados.", []

    llm = ChatGoogleGenerativeAI(
        model=gemini_model,
        google_api_key=gemini_api_key,
        temperature=0,
        convert_system_message_to_human=True,
    )

    prompt = LONG_CONTEXT_TEMPLATE.format(
        document_text=document_text,
        question=question,
    )

    logger.info("Consulta Long Context: %d archivos, modelo '%s'.", len(selected_files), gemini_model)
    response = llm.invoke(prompt)
    return response.content, selected_files


def get_dynamic_analysis(
    provider: str,
    gemini_model: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    ollama_model: str = "llama3",
) -> str:
    """Ejecuta un análisis inteligente de todos los documentos indexados.

    Args:
        provider: Proveedor de IA seleccionado.
        gemini_model: Modelo de Gemini (si aplica).
        gemini_api_key: API key de Gemini (si aplica).
        ollama_model: Modelo de Ollama.

    Returns:
        Texto del análisis generado por el LLM.
    """
    vector_db = _get_vector_db()
    llm = get_llm(provider, gemini_model, gemini_api_key, ollama_model)

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_db.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 12, "fetch_k": 40},
        ),
    )

    logger.info("Ejecutando análisis dinámico de documentos.")
    return qa_chain.invoke({"query": ANALYSIS_QUERY})["result"]


def get_study_guide(
    provider: str,
    gemini_model: Optional[str] = None,
    gemini_api_key: Optional[str] = None,
    ollama_model: str = "llama3",
) -> str:
    """Genera una guía de estudio con fórmulas LaTeX a partir de los exámenes.

    Args:
        provider: Proveedor de IA seleccionado.
        gemini_model: Modelo de Gemini (si aplica).
        gemini_api_key: API key de Gemini (si aplica).
        ollama_model: Modelo de Ollama.

    Returns:
        Texto de la guía de estudio formateada en Markdown/LaTeX.
    """
    vector_db = _get_vector_db()
    llm = get_llm(provider, gemini_model, gemini_api_key, ollama_model)

    qa_prompt = PromptTemplate.from_template(STUDY_GUIDE_TEMPLATE)
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_db.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 25, "fetch_k": 50},
        ),
        chain_type_kwargs={"prompt": qa_prompt},
    )

    logger.info("Generando guía de estudio.")
    return qa_chain.invoke(
        {"query": "Extrae fórmulas de física en LaTeX y arma la guía."}
    )["result"]
