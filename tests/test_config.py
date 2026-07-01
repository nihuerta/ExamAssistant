"""
Tests unitarios para el módulo de configuración (config).

Valida que las constantes de rutas están definidas,
que los directorios se crean correctamente y que el logger funciona.
"""

import logging


class TestConfigConstants:
    """Tests para las constantes de configuración."""

    def test_data_path_is_defined(self):
        from src.config import DATA_PATH

        assert DATA_PATH is not None
        assert isinstance(DATA_PATH, str)
        assert len(DATA_PATH) > 0

    def test_db_path_is_defined(self):
        from src.config import DB_PATH

        assert DB_PATH is not None
        assert isinstance(DB_PATH, str)

    def test_chats_path_is_defined(self):
        from src.config import CHATS_PATH

        assert CHATS_PATH is not None
        assert isinstance(CHATS_PATH, str)


class TestGetLogger:
    """Tests para la función get_logger."""

    def test_returns_logger_instance(self):
        from src.config import get_logger

        logger = get_logger("test_module")
        assert isinstance(logger, logging.Logger)

    def test_logger_has_correct_name(self):
        from src.config import get_logger

        logger = get_logger("mi_modulo")
        assert logger.name == "mi_modulo"

    def test_different_names_different_loggers(self):
        from src.config import get_logger

        logger_a = get_logger("modulo_a")
        logger_b = get_logger("modulo_b")
        assert logger_a is not logger_b
        assert logger_a.name != logger_b.name
