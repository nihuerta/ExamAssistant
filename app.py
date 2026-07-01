"""
ExamAssistant — Asistente RAG Multidocumento para Exámenes de Física.

Punto de entrada de la aplicación Streamlit.
Este archivo contiene exclusivamente la lógica de interfaz de usuario.
Toda la lógica de negocio está modularizada en ``src/services/``.
"""

import os
from datetime import datetime

import streamlit as st

from typing import List, Optional

from src.config import DB_PATH, get_logger
from src.services.chat_service import (
    save_chat,
    load_chat,
    list_chats,
    delete_chat_file,
)
from src.services.document_service import (
    get_pdf_files,
    process_document,
    delete_document,
    get_full_text_from_pdfs,
)
from src.services.llm_service import (
    get_local_ollama_models,
    get_llm,
    get_qa_chain,
    get_hybrid_qa_chain,
    get_dynamic_analysis,
    get_study_guide,
    ask_long_context,
)

logger = get_logger(__name__)

# ────────────────────────────────────────────────────────────
# 1. CONFIGURACIÓN DE PÁGINA
# ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ExamAssistant — Asistente RAG",
    page_icon="🎓",
    layout="wide",
)

# ────────────────────────────────────────────────────────────
# 2. SIDEBAR — Panel de Control
# ────────────────────────────────────────────────────────────
st.sidebar.title("⚙️ Panel de Control")

# --- Historial de Chats ---
st.sidebar.header("💬 Historial de Chats")

if "current_chat_id" not in st.session_state:
    st.session_state.current_chat_id = datetime.now().strftime("%Y%m%d_%H%M%S")
if "messages" not in st.session_state:
    st.session_state.messages = load_chat(st.session_state.current_chat_id)

col1, col2 = st.sidebar.columns([3, 1])
if col1.button("➕ Nuevo Chat"):
    new_id = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.session_state.current_chat_id = new_id
    st.session_state.messages = []
    save_chat(new_id, [])
    logger.info("Nuevo chat creado: %s", new_id)
    st.rerun()

chats_disponibles = list_chats()
if chats_disponibles:
    index_chat = (
        chats_disponibles.index(st.session_state.current_chat_id)
        if st.session_state.current_chat_id in chats_disponibles
        else 0
    )
    selected_chat = st.sidebar.selectbox(
        "Seleccionar sesión:",
        chats_disponibles,
        index=index_chat,
    )

    if selected_chat != st.session_state.current_chat_id:
        st.session_state.current_chat_id = selected_chat
        st.session_state.messages = load_chat(selected_chat)
        st.rerun()

    if col2.button("🗑️", key="del_chat", help="Eliminar chat actual"):
        delete_chat_file(st.session_state.current_chat_id)
        st.session_state.current_chat_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.session_state.messages = []
        st.rerun()

st.sidebar.divider()

# --- Proveedor de IA ---
st.sidebar.header("🤖 Proveedor de IA")

provider = st.sidebar.radio(
    "Seleccionar proveedor:",
    ["🏠 Ollama (Local)", "🌐 Google Gemini (Nube)"],
    help="Ollama ejecuta modelos en tu PC. Gemini usa la API de Google en la nube.",
)

gemini_api_key: Optional[str] = None
gemini_model: Optional[str] = None
query_mode: str = "RAG Inteligente (Chroma DB)"
selected_docs_for_lc: List[str] = []

# --- Modo de Búsqueda ---
st.sidebar.header("🔍 Modo de Búsqueda")
search_mode = st.sidebar.radio(
    "Estrategia de recuperación:",
    ["🧠 Semántica (Vectores)", "⚡ Híbrida (Vectores + BM25)"],
    help=(
        "Semántica busca por significado. Híbrida combina significado + "
        "palabras clave exactas. Recomendado para fórmulas y términos técnicos."
    ),
)

if provider == "🌐 Google Gemini (Nube)":
    env_key = os.getenv("GEMINI_API_KEY", "")
    gemini_api_key = st.sidebar.text_input(
        "🔑 Gemini API Key:",
        value=env_key,
        type="password",
        help="Obtené tu API Key gratis en https://aistudio.google.com/app/apikey",
    )

    if not gemini_api_key:
        st.sidebar.warning("⚠️ Ingresá tu API Key de Gemini para continuar.")
    else:
        if st.sidebar.button("🔌 Probar Conectividad"):
            with st.sidebar.spinner("Probando conexión..."):
                try:
                    import google.generativeai as genai

                    genai.configure(api_key=gemini_api_key)
                    available_models = []
                    for m in genai.list_models():
                        if "generateContent" in m.supported_generation_methods:
                            available_models.append(m.name.replace("models/", ""))
                    st.sidebar.success("✅ ¡Conectado con éxito!")
                    st.sidebar.write("**Modelos disponibles:**")
                    st.sidebar.code("\n".join(available_models))
                except Exception as e:
                    st.sidebar.error(f"Error al conectar: {e}")

    gemini_model_options = [
        "gemini-2.0-flash",
        "gemini-2.5-flash",
        "gemini-1.5-flash",
        "gemini-1.5-pro",
        "Otro (Escribir nombre...)",
    ]
    gemini_model_choice = st.sidebar.selectbox(
        "Modelo de Gemini:",
        gemini_model_options,
        index=0,
        help="Seleccioná el modelo de Gemini a utilizar.",
    )

    if gemini_model_choice == "Otro (Escribir nombre...)":
        gemini_model = st.sidebar.text_input("Especificar modelo:", value="gemini-2.0-flash")
    else:
        gemini_model = gemini_model_choice

    query_mode = st.sidebar.radio(
        "Modo de consulta:",
        ["RAG Inteligente (Chroma DB)", "📖 Contexto Completo (Long Context)"],
        help="RAG busca fragmentos relevantes. Contexto Completo envía el PDF entero a Gemini.",
    )

    if query_mode == "📖 Contexto Completo (Long Context)":
        available_pdfs = get_pdf_files()
        if available_pdfs:
            selected_docs_for_lc = st.sidebar.multiselect(
                "Documentos a incluir:",
                available_pdfs,
                default=available_pdfs,
                help="Seleccioná qué PDFs enviar completos a Gemini.",
            )
        else:
            st.sidebar.info("📁 No hay PDFs en la carpeta data/. Subí uno primero.")
else:
    # Proveedor es Ollama
    local_models = get_local_ollama_models()
    ollama_model = st.sidebar.selectbox(
        "Modelo de Ollama:",
        local_models,
        help="Modelos instalados localmente en tu PC.",
    )

st.sidebar.divider()

# --- Gestión de Documentos ---
st.sidebar.header("📄 Documentos")
uploaded_file = st.sidebar.file_uploader("Subir PDF", type="pdf")

if st.sidebar.button("Procesar Documento"):
    if uploaded_file:
        with st.spinner("Procesando..."):
            st.cache_resource.clear()
            num_chunks = process_document(uploaded_file)
            st.sidebar.success(f"✅ Añadido: {uploaded_file.name} ({num_chunks} fragmentos)")
            st.rerun()

pdf_files = get_pdf_files()
if pdf_files:
    with st.sidebar.expander(f"📚 Documentos cargados ({len(pdf_files)})"):
        for pdf in pdf_files:
            from src.config import DATA_PATH

            col_doc, col_del = st.columns([4, 1])
            file_size = os.path.getsize(os.path.join(DATA_PATH, pdf))
            size_kb = file_size / 1024
            col_doc.write(f"📄 **{pdf}**\n({size_kb:.0f} KB)")
            if col_del.button("🗑️", key=f"del_{pdf}"):
                with st.spinner(f"Eliminando {pdf}..."):
                    st.cache_resource.clear()
                    delete_document(pdf)
                    st.sidebar.success(f"Eliminado: {pdf}")
                    st.rerun()

if st.sidebar.button("🗑️ Limpiar Base de Datos"):
    st.cache_resource.clear()
    if os.path.exists(DB_PATH):
        try:
            from langchain_ollama import OllamaEmbeddings
            from langchain_chroma import Chroma

            embeddings = OllamaEmbeddings(model="nomic-embed-text")
            db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
            db.delete_collection()
            st.session_state.messages = []
            st.sidebar.success("¡Base de datos limpia!")
            logger.info("Base de datos ChromaDB limpiada por el usuario.")
            st.rerun()
        except Exception:
            st.sidebar.error("Error de acceso. Reiniciá la terminal.")

# ────────────────────────────────────────────────────────────
# 3. INTERFAZ PRINCIPAL
# ────────────────────────────────────────────────────────────
st.title("🎓 ExamAssistant — Asistente RAG Multidocumento")

# Indicador de estado
search_label = (
    "Híbrida BM25+Vectores"
    if search_mode == "⚡ Híbrida (Vectores + BM25)"
    else "Semántica"
)
if provider == "🌐 Google Gemini (Nube)":
    mode_label = (
        "Long Context"
        if query_mode == "📖 Contexto Completo (Long Context)"
        else f"RAG · Búsqueda {search_label}"
    )
    st.caption(f"☁️ Conectado a **{gemini_model}** (Google Gemini) · Modo: **{mode_label}**")
else:
    st.caption(f"🏠 Ejecutando **{ollama_model}** localmente con Ollama · Búsqueda: **{search_label}**")

# Sección de Análisis
if os.path.exists(DB_PATH):
    with st.expander("🚀 Resumen Inteligente y Guía de Estudio"):
        col_an, col_guia = st.columns(2)
        if col_an.button("Ejecutar Análisis Automático"):
            if provider == "🌐 Google Gemini (Nube)" and not gemini_api_key:
                st.error("⚠️ Configurá tu API Key de Gemini en la barra lateral.")
            else:
                with st.spinner("Escaneando archivos..."):
                    analysis = get_dynamic_analysis(
                        provider, gemini_model, gemini_api_key, ollama_model
                    )
                    st.info(analysis)

        if col_guia.button("📚 Generar Guía de Estudio y Fórmulas"):
            if provider == "🌐 Google Gemini (Nube)" and not gemini_api_key:
                st.error("⚠️ Configurá tu API Key de Gemini en la barra lateral.")
            else:
                with st.spinner("Generando guía con fórmulas matemáticas (LaTeX)..."):
                    guide = get_study_guide(
                        provider, gemini_model, gemini_api_key, ollama_model
                    )
                    st.success(guide)

st.divider()

# Chat
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("¿Qué quieres saber?"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    save_chat(st.session_state.current_chat_id, st.session_state.messages)

    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        # Validar API Key si usa Gemini
        if provider == "🌐 Google Gemini (Nube)" and not gemini_api_key:
            answer = (
                "⚠️ Necesitás configurar tu API Key de Gemini en la barra lateral "
                "para usar este proveedor."
            )
            st.warning(answer)

        # --- MODO: Contexto Completo (Long Context) ---
        elif (
            provider == "🌐 Google Gemini (Nube)"
            and query_mode == "📖 Contexto Completo (Long Context)"
        ):
            if not selected_docs_for_lc:
                answer = (
                    "⚠️ Seleccioná al menos un documento en la barra lateral "
                    "para usar el modo Contexto Completo."
                )
                st.warning(answer)
            else:
                try:
                    with st.spinner(
                        f"Leyendo {len(selected_docs_for_lc)} documento(s) completo(s) "
                        f"y consultando {gemini_model}..."
                    ):
                        answer, sources_list = ask_long_context(
                            prompt, selected_docs_for_lc, gemini_model, gemini_api_key
                        )
                        st.markdown(answer)
                        with st.expander("🔍 Documentos utilizados"):
                            for src in sources_list:
                                st.write(f"- {src}")
                except Exception as e:
                    error_str = str(e)
                    if "429" in error_str or "ResourceExhausted" in error_str:
                        answer = (
                            f"⚠️ **Cuota de Gemini agotada** para el modelo "
                            f"`{gemini_model}`.\n\n**Opciones:**\n"
                            "1. Probá con otro modelo (ej: `gemini-2.5-flash`).\n"
                            "2. Esperá unos minutos y reintentá.\n"
                            "3. Cambiá a **Ollama (Local)** que no tiene límites.\n"
                            "4. Habilitá facturación en "
                            "[Google AI Studio](https://aistudio.google.com)."
                        )
                    elif "404" in error_str or "NotFound" in error_str:
                        answer = (
                            f"⚠️ **Modelo no encontrado:** `{gemini_model}` no está "
                            "disponible.\n\nUsá el botón **🔌 Probar Conectividad** "
                            "en la barra lateral para ver los modelos disponibles."
                        )
                    else:
                        answer = f"⚠️ **Error de Gemini:** {error_str[:300]}"
                    st.error(answer)

        # --- MODO: RAG (Ollama o Gemini) ---
        else:
            try:
                if search_mode == "⚡ Híbrida (Vectores + BM25)":
                    spinner_msg = "Buscando con estrategia híbrida (BM25 + vectores)..."
                else:
                    spinner_msg = "Consultando..."
                with st.spinner(spinner_msg):
                    if search_mode == "⚡ Híbrida (Vectores + BM25)":
                        qa_chain = get_hybrid_qa_chain(
                            provider, gemini_model, gemini_api_key, ollama_model
                        )
                    else:
                        qa_chain = get_qa_chain(
                            provider, gemini_model, gemini_api_key, ollama_model
                        )
                    response = qa_chain.invoke({"query": prompt})
                    answer = response["result"]
                    st.markdown(answer)
                    with st.expander("🔍 Fuentes"):
                        sources = set(
                            doc.metadata["source"]
                            for doc in response["source_documents"]
                        )
                        for src in sources:
                            st.write(f"- {src}")
            except Exception as e:
                error_str = str(e)
                if "429" in error_str or "ResourceExhausted" in error_str:
                    answer = (
                        f"⚠️ **Cuota de Gemini agotada** para el modelo "
                        f"`{gemini_model}`.\n\n**Opciones:**\n"
                        "1. Probá con otro modelo (ej: `gemini-2.5-flash`).\n"
                        "2. Esperá unos minutos y reintentá.\n"
                        "3. Cambiá a **Ollama (Local)** que no tiene límites.\n"
                        "4. Habilitá facturación en "
                        "[Google AI Studio](https://aistudio.google.com)."
                    )
                elif "404" in error_str or "NotFound" in error_str:
                    answer = (
                        f"⚠️ **Modelo no encontrado:** `{gemini_model}` no está "
                        "disponible.\n\nUsá el botón **🔌 Probar Conectividad** "
                        "en la barra lateral para ver los modelos disponibles."
                    )
                elif "connection" in error_str.lower() or "refused" in error_str.lower():
                    answer = (
                        "⚠️ **Error de conexión.** Verificá que Ollama esté "
                        "corriendo (`ollama serve`) o que tenés conexión a "
                        "internet para Gemini."
                    )
                else:
                    answer = f"⚠️ **Error:** {error_str[:300]}"
                st.error(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    save_chat(st.session_state.current_chat_id, st.session_state.messages)