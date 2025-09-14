"""
Pydantic Configuration Models for RAG System
Provides type-safe configuration with validation
"""

from typing import Dict, List, Optional, Any
from pydantic import BaseModel, Field, validator, SecretStr
from enum import Enum
import os
import yaml
from pathlib import Path


class SimilarityMetric(str, Enum):
    COSINE = "cosine"
    L2 = "l2"
    INNER_PRODUCT = "inner_product"


class Environment(str, Enum):
    DEVELOPMENT = "development"
    PRODUCTION = "production"
    TESTING = "testing"


class DatabaseConfig(BaseModel):
    """PostgreSQL database configuration"""
    host: str = Field(default="localhost")
    port: int = Field(default=5432, ge=1, le=65535)
    dbname: str
    user: str
    password: SecretStr
    pool_size: int = Field(default=10, ge=1)
    max_overflow: int = Field(default=20, ge=0)
    echo: bool = Field(default=False)
    
    @validator('password', pre=True)
    def get_password_from_env(cls, v):
        """Allow password from environment variable"""
        if isinstance(v, str) and v.startswith('${') and v.endswith('}'):
            env_var = v[2:-1].split(':')
            env_name = env_var[0]
            default = env_var[1] if len(env_var) > 1 else None
            return os.getenv(env_name, default)
        return v
    
    @property
    def connection_string(self) -> str:
        """Generate PostgreSQL connection string"""
        return f"postgresql://{self.user}:{self.password.get_secret_value()}@{self.host}:{self.port}/{self.dbname}"


class EmbeddingConfig(BaseModel):
    """Embedding model configuration"""
    model_name: str = Field(default="sentence-transformers/gbert-large")
    device: str = Field(default="cuda")
    batch_size: int = Field(default=32, ge=1)
    max_sequence_length: int = Field(default=512, ge=1)
    normalize_embeddings: bool = Field(default=True)
    show_progress_bar: bool = Field(default=True)
    
    @validator('device')
    def validate_device(cls, v):
        """Validate device is cuda or cpu"""
        if v not in ['cuda', 'cpu', 'mps']:
            raise ValueError(f"Device must be 'cuda', 'cpu', or 'mps', got {v}")
        return v


class VectorDBConfig(BaseModel):
    """pgvector configuration"""
    embedding_dimension: int = Field(default=1024, ge=1)
    similarity_metric: SimilarityMetric = Field(default=SimilarityMetric.COSINE)
    index_type: str = Field(default="ivfflat")
    lists: int = Field(default=100, ge=1)
    probes: int = Field(default=10, ge=1)


class LLMConfig(BaseModel):
    """Ollama LLM configuration"""
    base_url: str = Field(default="http://localhost:11434")
    model: str = Field(default="qwen2:7b")
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=2048, ge=1)
    timeout: int = Field(default=60, ge=1)
    stream: bool = Field(default=False)


class RedisConfig(BaseModel):
    """Redis cache configuration"""
    host: str = Field(default="localhost")
    port: int = Field(default=6379, ge=1, le=65535)
    db: int = Field(default=0, ge=0)
    password: Optional[SecretStr] = None
    decode_responses: bool = Field(default=True)
    socket_timeout: int = Field(default=5, ge=1)
    connection_pool_kwargs: Dict[str, Any] = Field(default_factory=lambda: {"max_connections": 50})
    cache_ttl: int = Field(default=3600, ge=0)


class ETLConfig(BaseModel):
    """ETL pipeline configuration"""
    max_rows_per_table: int = Field(default=100000, ge=1)
    chunk_size: int = Field(default=1000, ge=100)
    chunk_overlap: int = Field(default=200, ge=0)
    min_chunk_length: int = Field(default=50, ge=10)
    hash_algorithm: str = Field(default="sha256")
    parallel_workers: int = Field(default=4, ge=1)
    retry_attempts: int = Field(default=3, ge=1)
    retry_delay: float = Field(default=2.0, ge=0)


class RetrievalConfig(BaseModel):
    """Retrieval configuration"""
    top_k: int = Field(default=5, ge=1)
    rerank_top_k: int = Field(default=3, ge=1)
    min_similarity_score: float = Field(default=0.5, ge=0.0, le=1.0)
    use_mmr: bool = Field(default=True)
    mmr_lambda: float = Field(default=0.5, ge=0.0, le=1.0)
    fallback_collections: bool = Field(default=True)


class APIConfig(BaseModel):
    """FastAPI configuration"""
    host: str = Field(default="0.0.0.0")
    port: int = Field(default=8000, ge=1, le=65535)
    workers: int = Field(default=4, ge=1)
    reload: bool = Field(default=False)
    log_level: str = Field(default="info")
    cors_origins: List[str] = Field(default_factory=lambda: ["http://localhost:3000"])
    rate_limit: Dict[str, int] = Field(
        default_factory=lambda: {"requests_per_minute": 60, "burst_size": 10}
    )


class LoggingConfig(BaseModel):
    """Logging configuration"""
    level: str = Field(default="INFO")
    format: str = Field(default="%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file: str = Field(default="logs/rag_system.log")
    max_bytes: int = Field(default=10485760)
    backup_count: int = Field(default=5)
    console_output: bool = Field(default=True)


class TableConfig(BaseModel):
    """Table processing configuration"""
    excluded: List[str] = Field(default_factory=list)
    priority_tables: Dict[str, Dict[str, Any]] = Field(default_factory=dict)
    text_columns: Dict[str, List[str]] = Field(default_factory=dict)


class MonitoringConfig(BaseModel):
    """Monitoring configuration"""
    enable_metrics: bool = Field(default=True)
    metrics_port: int = Field(default=9090, ge=1, le=65535)
    health_check_interval: int = Field(default=30, ge=1)
    alert_on_error_rate: float = Field(default=0.05, ge=0.0, le=1.0)


class Config(BaseModel):
    """Main configuration class"""
    database: DatabaseConfig
    embedding: EmbeddingConfig
    vector_db: VectorDBConfig
    llm: LLMConfig
    redis: RedisConfig
    etl: ETLConfig
    retrieval: RetrievalConfig
    api: APIConfig
    logging: LoggingConfig
    tables: TableConfig
    monitoring: MonitoringConfig
    environment: Environment = Field(default=Environment.DEVELOPMENT)
    debug: bool = Field(default=False)
    
    @classmethod
    def from_yaml(cls, path: str = "config.yaml") -> "Config":
        """Load configuration from YAML file"""
        config_path = Path(path)
        if not config_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {path}")
        
        with open(config_path, 'r') as f:
            data = yaml.safe_load(f)
        
        return cls(**data)
    
    def is_production(self) -> bool:
        """Check if running in production mode"""
        return self.environment == Environment.PRODUCTION
    
    def get_log_level(self) -> str:
        """Get appropriate log level based on environment"""
        if self.debug:
            return "DEBUG"
        elif self.is_production():
            return "WARNING"
        return self.logging.level


# Singleton configuration instance
_config: Optional[Config] = None


def get_config(reload: bool = False) -> Config:
    """Get configuration singleton"""
    global _config
    if _config is None or reload:
        _config = Config.from_yaml()
    return _config