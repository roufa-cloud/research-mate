"""
Tests for configuration system.
"""

import pytest
from config.settings import settings, Settings


def test_settings_load():
    """Test that settings load correctly."""
    assert settings is not None
    assert settings.OLLAMA_HOST is not None
    assert settings.EMBEDDING_MODEL is not None


def test_directory_creation():
    """Test that directories are created."""
    assert settings.DATA_DIR.exists()
    assert settings.UPLOAD_DIR.exists()
    assert settings.VECTOR_DB_DIR.exists()
    assert settings.OUTPUTS_DIR.exists()


def test_chunk_overlap_validation():
    """Test chunk overlap validation."""
    # This should work
    valid_settings = Settings(CHUNK_SIZE=512, CHUNK_OVERLAP=50)
    assert valid_settings.CHUNK_OVERLAP == 50
    
    # This should fail
    with pytest.raises(ValueError):
        Settings(CHUNK_SIZE=512, CHUNK_OVERLAP=600)


def test_paths_are_absolute():
    """Test that all paths are absolute."""
    assert settings.PROJECT_ROOT.is_absolute()
    assert settings.DATA_DIR.is_absolute()
    assert settings.FAISS_INDEX_PATH.is_absolute()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])