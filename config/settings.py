
from pathlib import Path
from typing import Literal
from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """ Application settings with environment variable support """
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )
    
    # paths
    PROJECT_ROOT: Path = Field(default_factory=lambda: Path(__file__).parent.parent)
    DATA_DIR: Path = Field(default_factory=lambda: Path(__file__).parent.parent/"data")
    UPLOAD_DIR: Path = Field(default_factory=lambda: Path(__file__).parent.parent/"data"/"uploads")
    VECTOR_DB_DIR: Path = Field(default_factory=lambda: Path(__file__).parent.parent/"data"/"vector_db")
    OUTPUTS_DIR: Path = Field(default_factory=lambda: Path(__file__).parent.parent/"outputs"/"exports")
    
    # LLM configuration
    OLLAMA_HOST: str = Field(default="http://localhost:11434")
    OLLAMA_MODEL: str = Field(default="llama3.2:3b")
    OLLAMA_TIMEOUT: int = Field(default=500, description="Timeout in seconds")
    
    # Embedding configuration
    EMBEDDING_MODEL: str = Field(default="sentence-transformers/all-MiniLM-L6-v2")
    EMBEDDING_DIMENSION: int = Field(default=384)
    EMBEDDING_DEVICE: Literal["cpu", "cuda"] = Field(default="cpu")
    
    # Vector Database
    FAISS_INDEX_PATH: Path = Field(
        default_factory=lambda: Path(__file__).parent.parent/"data"/"vector_db"/"index.faiss"
    )
    METADATA_DB_PATH: Path = Field(
        default_factory=lambda: Path(__file__).parent.parent/"data"/"metadata.db"
    )
    
    # Text Chunking configuration
    CHUNK_SIZE: int = Field(default=512, ge=100, le=2000)
    CHUNK_OVERLAP: int = Field(default=50, ge=0, le=500)

    # Retrieval configuration
    TOP_K_RESULTS: int = Field(default=5, ge=1, le=20)
    SIMILARITY_THRESHOLD: float = Field(default=0.0, ge=0.0, le=1.0)
    
    # Application configuration
    APP_HOST: str = Field(default="127.0.0.1")
    APP_PORT: int = Field(default=7860, ge=1024, le=65535)
    DEBUG: bool = Field(default=True)
    
    # File Upload configuration
    MAX_FILE_SIZE_MB: int = Field(default=50, description="Maximum file size in MB")
    ALLOWED_EXTENSIONS: list[str] = Field(
        default=[".pdf"],
        description="Currently supporting PDF files only."
    )
    MAX_FILES_PER_UPLOAD: int = Field(default=5)

    # Logging configuration
    LOG_LEVEL: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = Field(default="INFO")
    LOG_FILE: Path = Field(default_factory=lambda: Path(__file__).parent.parent/"logs"/"app.log")
    
    @field_validator("CHUNK_OVERLAP")
    @classmethod
    def validate_chunk_overlap(cls, v: int, info) -> int:
        """ Ensure chunk overlap is less than chunk size """
        chunk_size = info.data.get("CHUNK_SIZE", 512)
        if v >= chunk_size:
            raise ValueError(f"CHUNK_OVERLAP ({v}) must be less than CHUNK_SIZE ({chunk_size})")
        return v
    
    def ensure_directories(self) -> None:
        """ Create necessary directories if they don't exist """
        directories = [
            self.DATA_DIR,
            self.UPLOAD_DIR,
            self.VECTOR_DB_DIR,
            self.OUTPUTS_DIR,
            self.LOG_FILE.parent,
        ]
        
        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)
    
    def get_faiss_index_path(self) -> Path:
        """ Get the FAISS index file path """
        return self.FAISS_INDEX_PATH
    
    def get_metadata_db_path(self) -> Path:
        """ Get the metadata database path """
        return self.METADATA_DB_PATH


# Global settings instance
settings = Settings()

# Ensure all directories exist
settings.ensure_directories()