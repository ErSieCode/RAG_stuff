"""
Database connection and pgvector operations
Handles PostgreSQL connections, pgvector setup, and vector operations
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
from contextlib import contextmanager
import hashlib
import json

import psycopg2
from psycopg2.extras import RealDictCursor, execute_batch
from psycopg2.pool import ThreadedConnectionPool
import numpy as np
from pgvector.psycopg2 import register_vector

from config.models import get_config

logger = logging.getLogger(__name__)


class DatabaseManager:
    """Manages PostgreSQL connections with pgvector support"""
    
    def __init__(self, config=None):
        self.config = config or get_config()
        self.pool = None
        self._initialize_pool()
        self._ensure_pgvector()
        self._create_tables()
    
    def _initialize_pool(self):
        """Initialize connection pool"""
        try:
            self.pool = ThreadedConnectionPool(
                minconn=1,
                maxconn=self.config.database.pool_size,
                host=self.config.database.host,
                port=self.config.database.port,
                database=self.config.database.dbname,
                user=self.config.database.user,
                password=self.config.database.password.get_secret_value()
            )
            logger.info("Database connection pool initialized")
        except Exception as e:
            logger.error(f"Failed to initialize database pool: {e}")
            raise
    
    @contextmanager
    def get_connection(self):
        """Get connection from pool with automatic cleanup"""
        conn = None
        try:
            conn = self.pool.getconn()
            register_vector(conn)
            yield conn
            conn.commit()
        except Exception as e:
            if conn:
                conn.rollback()
            logger.error(f"Database operation failed: {e}")
            raise
        finally:
            if conn:
                self.pool.putconn(conn)
    
    def _ensure_pgvector(self):
        """Ensure pgvector extension is installed"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                try:
                    cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
                    logger.info("pgvector extension ready")
                except Exception as e:
                    logger.error(f"Failed to create pgvector extension: {e}")
                    raise
    
    def _create_tables(self):
        """Create necessary tables for RAG system"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # Main embeddings table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS embeddings (
                        id SERIAL PRIMARY KEY,
                        source_table VARCHAR(255) NOT NULL,
                        source_pk VARCHAR(255) NOT NULL,
                        content_hash VARCHAR(64) NOT NULL,
                        chunk_index INTEGER DEFAULT 0,
                        chunk_text TEXT NOT NULL,
                        embedding vector(%s) NOT NULL,
                        metadata JSONB,
                        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        UNIQUE(source_table, source_pk, chunk_index)
                    )
                """, (self.config.vector_db.embedding_dimension,))
                
                # Create index for vector similarity search
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS embeddings_vector_idx 
                    ON embeddings USING ivfflat (embedding vector_cosine_ops)
                    WITH (lists = %s)
                """, (self.config.vector_db.lists,))
                
                # Create index for metadata queries
                cur.execute("""
                    CREATE INDEX IF NOT EXISTS embeddings_metadata_idx 
                    ON embeddings USING GIN (metadata)
                """)
                
                # Processing history table for tracking ETL runs
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS processing_history (
                        id SERIAL PRIMARY KEY,
                        table_name VARCHAR(255) NOT NULL,
                        rows_processed INTEGER DEFAULT 0,
                        rows_embedded INTEGER DEFAULT 0,
                        errors INTEGER DEFAULT 0,
                        started_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        completed_at TIMESTAMP,
                        status VARCHAR(50) DEFAULT 'running',
                        error_details JSONB
                    )
                """)
                
                # Cache invalidation tracking
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS cache_invalidation (
                        id SERIAL PRIMARY KEY,
                        table_name VARCHAR(255) NOT NULL,
                        invalidated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                        reason TEXT
                    )
                """)
                
                logger.info("Database tables created/verified")
    
    def insert_embeddings(self, embeddings_data: List[Dict[str, Any]], batch_size: int = 100):
        """
        Insert embeddings in batches with duplicate detection
        
        Args:
            embeddings_data: List of dicts with keys:
                - source_table, source_pk, content_hash, chunk_text, 
                - embedding (numpy array), metadata (dict)
        """
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                # Prepare data for batch insert
                values = []
                for data in embeddings_data:
                    values.append((
                        data['source_table'],
                        data['source_pk'],
                        data['content_hash'],
                        data.get('chunk_index', 0),
                        data['chunk_text'],
                        data['embedding'].tolist() if isinstance(data['embedding'], np.ndarray) else data['embedding'],
                        json.dumps(data.get('metadata', {}))
                    ))
                
                # Batch insert with ON CONFLICT handling
                query = """
                    INSERT INTO embeddings 
                    (source_table, source_pk, content_hash, chunk_index, chunk_text, embedding, metadata)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (source_table, source_pk, chunk_index)
                    DO UPDATE SET
                        content_hash = EXCLUDED.content_hash,
                        chunk_text = EXCLUDED.chunk_text,
                        embedding = EXCLUDED.embedding,
                        metadata = EXCLUDED.metadata,
                        updated_at = CURRENT_TIMESTAMP
                    WHERE embeddings.content_hash != EXCLUDED.content_hash
                """
                
                execute_batch(cur, query, values, page_size=batch_size)
                affected = cur.rowcount
                logger.info(f"Inserted/updated {affected} embeddings")
                return affected
    
    def search_similar(self, 
                      query_embedding: np.ndarray,
                      top_k: int = 5,
                      source_tables: Optional[List[str]] = None,
                      metadata_filter: Optional[Dict] = None,
                      min_similarity: float = 0.0) -> List[Dict]:
        """
        Search for similar embeddings using pgvector
        
        Args:
            query_embedding: Query vector
            top_k: Number of results to return
            source_tables: Filter by source tables
            metadata_filter: JSONB filter conditions
            min_similarity: Minimum similarity score
        
        Returns:
            List of dicts with results and similarity scores
        """
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                # Build query with filters
                conditions = []
                params = []
                
                # Convert query embedding to list
                query_vec = query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding
                params.append(query_vec)
                
                if source_tables:
                    conditions.append(f"source_table = ANY(%s)")
                    params.append(source_tables)
                
                if metadata_filter:
                    conditions.append("metadata @> %s")
                    params.append(json.dumps(metadata_filter))
                
                where_clause = f"WHERE {' AND '.join(conditions)}" if conditions else ""
                
                # Use cosine similarity (1 - cosine distance)
                query = f"""
                    SELECT 
                        id,
                        source_table,
                        source_pk,
                        chunk_index,
                        chunk_text,
                        metadata,
                        1 - (embedding <=> %s::vector) as similarity
                    FROM embeddings
                    {where_clause}
                    WHERE 1 - (embedding <=> %s::vector) >= %s
                    ORDER BY embedding <=> %s::vector
                    LIMIT %s
                """
                
                # Add remaining parameters
                params.extend([query_vec, min_similarity, query_vec, top_k])
                
                cur.execute(query, params)
                results = cur.fetchall()
                
                return [dict(r) for r in results]
    
    def get_document_hashes(self, source_table: str, source_pks: List[str]) -> Dict[str, str]:
        """Get existing content hashes for documents"""
        with self.get_connection() as conn:
            with conn.cursor(cursor_factory=RealDictCursor) as cur:
                cur.execute("""
                    SELECT DISTINCT source_pk, content_hash
                    FROM embeddings
                    WHERE source_table = %s AND source_pk = ANY(%s)
                """, (source_table, source_pks))
                
                return {row['source_pk']: row['content_hash'] for row in cur.fetchall()}
    
    def delete_embeddings(self, source_table: str, source_pks: List[str] = None):
        """Delete embeddings for a source table"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                if source_pks:
                    cur.execute("""
                        DELETE FROM embeddings
                        WHERE source_table = %s AND source_pk = ANY(%s)
                    """, (source_table, source_pks))
                else:
                    cur.execute("""
                        DELETE FROM embeddings
                        WHERE source_table = %s
                    """, (source_table,))
                
                deleted = cur.rowcount
                logger.info(f"Deleted {deleted} embeddings from {source_table}")
                return deleted
    
    def log_processing(self, table_name: str, rows_processed: int, 
                      rows_embedded: int, errors: int = 0, 
                      status: str = "completed", error_details: Dict = None):
        """Log ETL processing history"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO processing_history 
                    (table_name, rows_processed, rows_embedded, errors, status, error_details, completed_at)
                    VALUES (%s, %s, %s, %s, %s, %s, CURRENT_TIMESTAMP)
                """, (table_name, rows_processed, rows_embedded, errors, status, 
                      json.dumps(error_details) if error_details else None))
    
    def invalidate_cache(self, table_name: str, reason: str = "Data updated"):
        """Mark cache as invalid for a table"""
        with self.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    INSERT INTO cache_invalidation (table_name, reason)
                    VALUES (%s, %s)
                """, (table_name, reason))
    
    def close(self):
        """Close all connections in pool"""
        if self.pool:
            self.pool.closeall()
            logger.info("Database connection pool closed")


# Singleton database manager
_db_manager: Optional[DatabaseManager] = None


def get_db_manager() -> DatabaseManager:
    """Get database manager singleton"""
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager


def compute_content_hash(content: str) -> str:
    """Compute SHA256 hash of content"""
    return hashlib.sha256(content.encode('utf-8')).hexdigest()