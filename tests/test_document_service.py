"""
Tests unitarios para el servicio de documentos (document_service).

Valida la detección de PDFs y la extracción de texto.
No requiere Ollama ni ChromaDB para ejecutarse.
"""

import os
import pytest

import src.config


@pytest.fixture(autouse=True)
def _override_data_path(tmp_path, monkeypatch):
    """Redirige DATA_PATH a un directorio temporal para cada test."""
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    monkeypatch.setattr(src.config, "DATA_PATH", str(data_dir))
    import src.services.document_service as ds
    monkeypatch.setattr(ds, "DATA_PATH", str(data_dir))


class TestGetPdfFiles:
    """Tests para la función get_pdf_files."""

    def test_empty_directory(self):
        from src.services.document_service import get_pdf_files

        result = get_pdf_files()
        assert result == []

    def test_returns_only_pdfs(self, tmp_path):
        from src.services.document_service import get_pdf_files

        data_dir = tmp_path / "data"
        # Crear archivos de distintos tipos
        (data_dir / "examen.pdf").write_bytes(b"%PDF-1.4 fake content")
        (data_dir / "notas.txt").write_text("no soy pdf")
        (data_dir / "foto.png").write_bytes(b"PNG fake")

        result = get_pdf_files()
        assert len(result) == 1
        assert "examen.pdf" in result

    def test_case_insensitive_extension(self, tmp_path):
        from src.services.document_service import get_pdf_files

        data_dir = tmp_path / "data"
        (data_dir / "EXAMEN.PDF").write_bytes(b"%PDF-1.4 fake")
        (data_dir / "otro.Pdf").write_bytes(b"%PDF-1.4 fake")

        result = get_pdf_files()
        assert len(result) == 2


class TestProcessDocument:
    """Tests para la validación de process_document."""

    def test_rejects_non_pdf(self):
        from src.services.document_service import process_document
        from unittest.mock import MagicMock

        fake_file = MagicMock()
        fake_file.name = "imagen.png"

        with pytest.raises(ValueError, match="no es un PDF válido"):
            process_document(fake_file)
