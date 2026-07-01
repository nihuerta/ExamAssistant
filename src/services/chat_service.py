"""
Servicio de gestión de historial de chats.

Maneja la persistencia de conversaciones en archivos JSON,
incluyendo operaciones CRUD (crear, leer, listar, eliminar).
"""

import json
import os
from typing import Dict, List

from src.config import CHATS_PATH, get_logger

logger = get_logger(__name__)


def save_chat(chat_id: str, messages: List[Dict]) -> None:
    """Guarda el historial de mensajes de un chat en formato JSON.

    Args:
        chat_id: Identificador único del chat.
        messages: Lista de mensajes con formato ``{"role": ..., "content": ...}``.
    """
    file_path = os.path.join(CHATS_PATH, f"{chat_id}.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)
    logger.debug("Chat '%s' guardado (%d mensajes).", chat_id, len(messages))


def load_chat(chat_id: str) -> List[Dict]:
    """Carga el historial de mensajes desde un archivo JSON.

    Args:
        chat_id: Identificador único del chat.

    Returns:
        Lista de mensajes o lista vacía si el archivo no existe o está corrupto.
    """
    file_path = os.path.join(CHATS_PATH, f"{chat_id}.json")
    if not os.path.exists(file_path):
        logger.debug("Chat '%s' no encontrado, retornando lista vacía.", chat_id)
        return []
    try:
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        logger.debug("Chat '%s' cargado (%d mensajes).", chat_id, len(data))
        return data
    except (json.JSONDecodeError, ValueError) as e:
        logger.error("Chat '%s' corrupto, se descarta: %s", chat_id, e)
        return []


def list_chats() -> List[str]:
    """Retorna la lista de IDs de chats, ordenados por modificación (más reciente primero).

    Returns:
        Lista de strings con los IDs de chat disponibles.
    """
    if not os.path.exists(CHATS_PATH):
        return []
    files = [f for f in os.listdir(CHATS_PATH) if f.endswith(".json")]
    files.sort(
        key=lambda x: os.path.getmtime(os.path.join(CHATS_PATH, x)),
        reverse=True,
    )
    chat_ids = [f.replace(".json", "") for f in files]
    logger.debug("Chats disponibles: %d", len(chat_ids))
    return chat_ids


def delete_chat_file(chat_id: str) -> bool:
    """Elimina el archivo JSON de un chat.

    Args:
        chat_id: Identificador único del chat.

    Returns:
        ``True`` si se eliminó exitosamente, ``False`` si no existía.
    """
    file_path = os.path.join(CHATS_PATH, f"{chat_id}.json")
    if os.path.exists(file_path):
        os.remove(file_path)
        logger.info("Chat '%s' eliminado.", chat_id)
        return True
    logger.warning("Intento de eliminar chat inexistente: '%s'.", chat_id)
    return False
