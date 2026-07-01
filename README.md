# 🎓 ExamAssistant — Asistente RAG Multidocumento para Exámenes

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://python.org)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.30+-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?logo=langchain&logoColor=white)](https://langchain.com)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?logo=docker&logoColor=white)](https://docker.com)
[![Tests](https://img.shields.io/badge/Tests-21%20passed-brightgreen?logo=pytest&logoColor=white)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

**ExamAssistant** es un asistente inteligente que utiliza **Retrieval-Augmented Generation (RAG)** para analizar exámenes en formato PDF y responder preguntas con precisión. Diseñado para estudiantes de Física e Ingeniería, combina búsqueda semántica por vectores con búsqueda por palabras clave (BM25) para encontrar información relevante en múltiples documentos simultáneamente.

---

## 🏗️ Arquitectura del Sistema

```mermaid
graph LR
    A["📄 PDF Upload"] --> B["📝 Text Extraction<br/>(PyPDF / Gemini OCR)"]
    B --> C["✂️ Text Splitting<br/>(1000 chars, 100 overlap)"]
    C --> D["🧮 Embeddings<br/>(nomic-embed-text)"]
    D --> E[("🗄️ ChromaDB<br/>Vector Store")]

    F["💬 User Question"] --> G{"🔍 Search Strategy"}
    G -->|Semantic| H["MMR Retriever"]
    G -->|Hybrid| I["BM25 + MMR<br/>Ensemble"]
    H --> E
    I --> E

    E --> J["📋 Context + Prompt"]
    J --> K{"🤖 LLM Provider"}
    K -->|Local| L["Ollama<br/>(llama3)"]
    K -->|Cloud| M["Google Gemini<br/>(2.0-flash)"]
    L --> N["📊 Answer<br/>(LaTeX formatted)"]
    M --> N
```

---

## ✨ Características

| Feature | Descripción |
|---------|------------|
| 🔍 **Búsqueda Híbrida** | Vectores semánticos (ChromaDB/MMR) + palabras clave (BM25) para máxima precisión |
| 📄 **Multi-Documento** | Analiza y cruza información entre múltiples PDFs simultáneamente |
| 🧮 **Fórmulas LaTeX** | Respuestas con ecuaciones matemáticas renderizadas correctamente |
| 📚 **Guía de Estudio** | Genera guías automáticas agrupadas por tema con fórmulas clave |
| 💾 **Historial Persistente** | Sesiones de chat guardadas en JSON con CRUD completo |
| 🏠 **100% Local** | Funciona offline con Ollama, sin enviar datos a la nube |
| ☁️ **Google Gemini** | Opcionalmente conecta a Gemini para mayor potencia (API key propia) |
| 🔎 **OCR Inteligente** | Script de extracción de texto desde PDFs escaneados vía Gemini Vision |

---

## 🛠️ Tech Stack

| Componente | Tecnología |
|-----------|-----------|
| **Frontend** | Streamlit |
| **Orquestación LLM** | LangChain |
| **Base de Datos Vectorial** | ChromaDB |
| **Embeddings** | Ollama (nomic-embed-text) |
| **LLM Local** | Ollama (llama3, mistral, etc.) |
| **LLM Cloud** | Google Gemini API |
| **Búsqueda Keyword** | rank-bm25 |
| **PDF Parsing** | PyPDF |
| **Testing** | pytest |
| **CI/CD** | GitHub Actions |
| **Containerización** | Docker + Docker Compose |

---

## 📂 Estructura del Proyecto

```text
ExamAssistant/
├── src/                          # Código fuente modular
│   ├── config.py                 # Configuración, rutas y logging
│   ├── prompts.py                # Templates de prompts del LLM
│   └── services/
│       ├── chat_service.py       # CRUD de historial de chats (JSON)
│       ├── document_service.py   # Ingestión y gestión de PDFs
│       └── llm_service.py        # Cadenas RAG, modelos, análisis
├── tests/                        # Tests unitarios (pytest)
│   ├── test_chat_service.py      # 11 tests — CRUD de chats
│   ├── test_document_service.py  # 4 tests — gestión de documentos
│   └── test_config.py           # 6 tests — configuración y logging
├── app.py                        # Punto de entrada (solo UI Streamlit)
├── extract_ocr.py                # Herramienta CLI de OCR con Gemini
├── requirements.txt              # Dependencias directas
├── Dockerfile                    # Imagen de producción
├── docker-compose.yml            # Orquestación de contenedores
├── .github/workflows/tests.yml   # CI/CD con GitHub Actions
├── .gitignore
└── LICENSE                       # MIT
```

---

## 🚀 Instalación

### Opción 1: Instalación Local (Recomendada para desarrollo)

**Prerrequisitos:**
- Python 3.9+
- [Ollama](https://ollama.ai) instalado y corriendo
- Modelos descargados: `ollama pull llama3 && ollama pull nomic-embed-text`

```bash
# 1. Clonar el repositorio
git clone https://github.com/nihuerta/ExamAssistant.git
cd ExamAssistant

# 2. Crear entorno virtual
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate

# 3. Instalar dependencias
pip install -r requirements.txt

# 4. (Opcional) Configurar Gemini — crear archivo .env
echo "GEMINI_API_KEY=tu_api_key_aqui" > .env

# 5. Ejecutar la aplicación
streamlit run app.py
```

### Opción 2: Docker

```bash
# Construir y levantar
docker-compose up --build

# La app estará disponible en http://localhost:8501
```

---

## 🧪 Tests

```bash
# Ejecutar todos los tests
pytest tests/ -v

# Resultado esperado: 21 passed ✅
```

---

## 📖 Uso

1. **Subir PDFs:** Usa el panel lateral para cargar exámenes en formato PDF.
2. **Procesar:** Clickeá "Procesar Documento" para indexar el contenido.
3. **Preguntar:** Escribí tu consulta en el chat (ej: *"¿Cuáles son las fórmulas de dinámica circular?"*).
4. **Explorar:** Usá "Generar Guía de Estudio" para obtener un resumen automático con fórmulas LaTeX.

---

## 📄 Licencia

Este proyecto está bajo la licencia [MIT](LICENSE).

---

<p align="center">
  Desarrollado por <a href="https://github.com/nihuerta">Nicolás Huerta</a> · 2026
</p>
