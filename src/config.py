"""
Configuración central de ExamAssistant.

Centraliza rutas de archivos, carga de variables de entorno
y configuración del sistema de logging.
"""

import os
import logging
from pathlib import Path
from dotenv import load_dotenv

# --- Carga de Variables de Entorno ---
load_dotenv()

# --- Rutas del Proyecto ---
BASE_DIR: Path = Path(__file__).resolve().parent.parent
DATA_PATH: str = os.path.join(BASE_DIR, "data")
DB_PATH: str = os.path.join(BASE_DIR, "chroma_db")
CHATS_PATH: str = os.path.join(BASE_DIR, "chats")

# --- Crear directorios necesarios si no existen ---
for directory in [DATA_PATH, CHATS_PATH]:
    os.makedirs(directory, exist_ok=True)

# --- Configuración de Logging ---
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO").upper()

logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s | %(name)-25s | %(levelname)-7s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)


def get_logger(name: str) -> logging.Logger:
    """Retorna un logger configurado con el nombre del módulo.

    Args:
        name: Nombre del módulo (usar ``__name__``).

    Returns:
        Logger configurado con el nivel global.
    """
    return logging.getLogger(name)
