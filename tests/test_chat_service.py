"""
Tests unitarios para el servicio de chat (chat_service).

Valida las operaciones CRUD de sesiones de chat:
guardar, cargar, listar y eliminar archivos JSON de historial.
"""

import json
import os
import pytest

# Monkey-patch CHATS_PATH antes de importar el servicio
import src.config


@pytest.fixture(autouse=True)
def _override_chats_path(tmp_path, monkeypatch):
    """Redirige CHATS_PATH a un directorio temporal para cada test."""
    monkeypatch.setattr(src.config, "CHATS_PATH", str(tmp_path))
    # También monkey-patch en el módulo del servicio (ya importado)
    import src.services.chat_service as cs
    monkeypatch.setattr(cs, "CHATS_PATH", str(tmp_path))


class TestSaveChat:
    """Tests para la función save_chat."""

    def test_save_creates_json_file(self, tmp_path):
        from src.services.chat_service import save_chat

        save_chat("test_001", [{"role": "user", "content": "hola"}])

        file_path = tmp_path / "test_001.json"
        assert file_path.exists(), "El archivo JSON debería haberse creado."

    def test_save_writes_correct_content(self, tmp_path):
        from src.services.chat_service import save_chat

        messages = [
            {"role": "user", "content": "pregunta"},
            {"role": "assistant", "content": "respuesta"},
        ]
        save_chat("test_002", messages)

        file_path = tmp_path / "test_002.json"
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert len(data) == 2
        assert data[0]["role"] == "user"
        assert data[1]["content"] == "respuesta"

    def test_save_handles_unicode(self, tmp_path):
        from src.services.chat_service import save_chat

        messages = [{"role": "user", "content": "¿Cuál es la fórmula de $F = ma$?"}]
        save_chat("unicode_test", messages)

        file_path = tmp_path / "unicode_test.json"
        with open(file_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        assert "fórmula" in data[0]["content"]


class TestLoadChat:
    """Tests para la función load_chat."""

    def test_load_existing_chat(self, tmp_path):
        from src.services.chat_service import save_chat, load_chat

        original = [{"role": "user", "content": "test"}]
        save_chat("load_test", original)

        loaded = load_chat("load_test")
        assert loaded == original

    def test_load_nonexistent_returns_empty(self):
        from src.services.chat_service import load_chat

        result = load_chat("inexistente_xyz")
        assert result == []

    def test_load_corrupt_json_returns_empty(self, tmp_path):
        from src.services.chat_service import load_chat

        # Crear un JSON corrupto manualmente
        corrupt_path = tmp_path / "corrupto.json"
        corrupt_path.write_text("{esto no es json válido", encoding="utf-8")

        result = load_chat("corrupto")
        assert result == []


class TestListChats:
    """Tests para la función list_chats."""

    def test_list_empty_directory(self):
        from src.services.chat_service import list_chats

        result = list_chats()
        assert result == []

    def test_list_returns_chat_ids(self, tmp_path):
        from src.services.chat_service import save_chat, list_chats

        save_chat("chat_a", [])
        save_chat("chat_b", [{"role": "user", "content": "x"}])

        result = list_chats()
        assert "chat_a" in result
        assert "chat_b" in result
        assert len(result) == 2

    def test_list_ignores_non_json_files(self, tmp_path):
        from src.services.chat_service import list_chats

        # Crear un archivo .txt que no debería aparecer
        (tmp_path / "notas.txt").write_text("no soy un chat")
        result = list_chats()
        assert "notas" not in result


class TestDeleteChat:
    """Tests para la función delete_chat_file."""

    def test_delete_existing_chat(self, tmp_path):
        from src.services.chat_service import save_chat, delete_chat_file

        save_chat("to_delete", [])
        assert (tmp_path / "to_delete.json").exists()

        result = delete_chat_file("to_delete")
        assert result is True
        assert not (tmp_path / "to_delete.json").exists()

    def test_delete_nonexistent_returns_false(self):
        from src.services.chat_service import delete_chat_file

        result = delete_chat_file("no_existe_abc")
        assert result is False
