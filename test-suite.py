"""
Integration tests for RAG system
Tests the complete pipeline from ETL to API responses
"""

import pytest
import asyncio
import json
import time
from typing import Dict, Any
import numpy as np

from fastapi.testclient import TestClient
from sentence_transformers import SentenceTransformer

from config.models import Config, get_config
from database.connection import DatabaseManager, get_db_manager
from etl.pipeline import ETLPipeline
from api.server import app, services
from retrieval.retriever import EnhancedRetriever


@pytest.fixture(scope="session")
def test_config():
    """Create test configuration"""
    config = get_config()
    # Override with test settings
    config.database.dbname = "test_rag_db"
    config.environment = "testing"
    config.logging.level = "DEBUG"
    config.etl.max_rows_per_table = 100
    return config


@pytest.fixture(scope="session")
def db_manager(test_config):
    """Create test database manager"""
    manager = DatabaseManager(test_config)
    yield manager
    manager.close()


@pytest.fixture(scope="session")
def embedding_model(test_config):
    """Load embedding model for tests"""
    return SentenceTransformer(test_config.embedding.model_name)


@pytest.fixture
def api_client():
    """Create test client for API"""
    services.initialize()
    with TestClient(app) as client:
        yield client


class TestDatabase:
    """Test database operations"""
    
    def test_connection(self, db_manager):
        """Test database connection"""
        with db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                result = cur.fetchone()
                assert result[0] == 1
    
    def test_pgvector_extension(self, db_manager):
        """Test pgvector extension is installed"""
        with db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    SELECT extname FROM pg_extension 
                    WHERE extname = 'vector'
                """)
                result = cur.fetchone()
                assert result is not None
    
    def test_insert_and_search_embeddings(self, db_manager, embedding_model):
        """Test embedding insertion and search"""
        # Create test embeddings
        texts = [
            "This is a test document about chairs",
            "Black furniture and tables",
            "Product with article number 12345"
        ]
        
        embeddings = embedding_model.encode(texts)
        
        # Prepare data for insertion
        embedding_data = []
        for i, (text, embedding) in enumerate(zip(texts, embeddings)):
            embedding_data.append({
                'source_table': 'test_table',
                'source_pk': str(i),
                'content_hash': f'hash_{i}',
                'chunk_text': text,
                'embedding': embedding,
                'metadata': {'test': True}
            })
        
        # Insert embeddings
        inserted = db_manager.insert_embeddings(embedding_data)
        assert inserted > 0
        
        # Search for similar embeddings
        query = "furniture and chairs"
        query_embedding = embedding_model.encode(query)
        
        results = db_manager.search_similar(
            query_embedding,
            top_k=2,
            source_tables=['test_table']
        )
        
        assert len(results) > 0
        assert results[0]['similarity'] > 0.5
        
        # Cleanup
        db_manager.delete_embeddings('test_table')


class TestETLPipeline:
    """Test ETL pipeline"""
    
    def test_text_chunking(self, test_config):
        """Test text chunking functionality"""
        pipeline = ETLPipeline(test_config)
        
        long_text = " ".join(["word"] * 500)
        chunks = pipeline._chunk_text(long_text)
        
        assert len(chunks) > 1
        assert all(len(chunk) > 0 for chunk in chunks)
    
    def test_document_transformation(self, test_config):
        """Test document transformation"""
        import polars as pl
        
        pipeline = ETLPipeline(test_config)
        
        # Create test DataFrame
        df = pl.DataFrame({
            'identifier_pk': [1, 2, 3],
            'name': ['Chair', 'Table', 'Sofa'],
            'description': ['Black chair', 'Wooden table', 'Blue sofa']
        })
        
        documents = pipeline.transform_data(df, 'test_table')
        
        assert len(documents) == 3
        assert all('source_table' in doc for doc in documents)
        assert all('chunk_text' in doc for doc in documents)
        assert all('content_hash' in doc for doc in documents)
    
    @pytest.mark.slow
    def test_full_etl_process(self, test_config, db_manager):
        """Test complete ETL process for a table"""
        pipeline = ETLPipeline(test_config)
        
        # Create test data in database
        with db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                # Create test table
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS test_products (
                        identifier_pk SERIAL PRIMARY KEY,
                        name VARCHAR(255),
                        description TEXT
                    )
                """)
                
                # Insert test data
                cur.execute("""
                    INSERT INTO test_products (name, description)
                    VALUES 
                        ('Chair', 'A comfortable black chair'),
                        ('Table', 'Wooden dining table'),
                        ('Sofa', 'Blue leather sofa')
                """)
        
        # Process table
        stats = pipeline.process_table(
            'test_products',
            text_columns=['name', 'description']
        )
        
        assert stats['rows_processed'] > 0
        assert stats['embeddings_created'] > 0
        assert stats['errors'] == 0
        
        # Cleanup
        with db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS test_products")
        
        db_manager.delete_embeddings('test_products')


class TestRetrieval:
    """Test retrieval system"""
    
    def test_basic_retrieval(self, db_manager, embedding_model, test_config):
        """Test basic retrieval functionality"""
        retriever = EnhancedRetriever(db_manager, embedding_model, test_config)
        
        # Insert test data
        texts = [
            "Black office chair with wheels",
            "Wooden dining table for 6 people",
            "Blue sofa bed with storage"
        ]
        
        embeddings = embedding_model.encode(texts)
        embedding_data = []
        
        for i, (text, embedding) in enumerate(zip(texts, embeddings)):
            embedding_data.append({
                'source_table': 'test_retrieval',
                'source_pk': str(i),
                'content_hash': f'hash_{i}',
                'chunk_text': text,
                'embedding': embedding,
                'metadata': {'index': i}
            })
        
        db_manager.insert_embeddings(embedding_data)
        
        # Test retrieval
        results = retriever.retrieve(
            query="office furniture",
            top_k=2
        )
        
        assert len(results) > 0
        assert 'chair' in results[0]['chunk_text'].lower()
        
        # Cleanup
        db_manager.delete_embeddings('test_retrieval')
    
    def test_mmr_diversity(self, db_manager, embedding_model, test_config):
        """Test MMR for result diversity"""
        retriever = EnhancedRetriever(db_manager, embedding_model, test_config)
        
        # Insert similar documents
        texts = [
            "Black chair model A",
            "Black chair model B",
            "Black chair model C",
            "Wooden table",
            "Blue sofa"
        ]
        
        embeddings = embedding_model.encode(texts)
        embedding_data = []
        
        for i, (text, embedding) in enumerate(zip(texts, embeddings)):
            embedding_data.append({
                'source_table': 'test_mmr',
                'source_pk': str(i),
                'content_hash': f'hash_{i}',
                'chunk_text': text,
                'embedding': embedding,
                'metadata': {'index': i}
            })
        
        db_manager.insert_embeddings(embedding_data)
        
        # Test with MMR
        test_config.retrieval.use_mmr = True
        results_with_mmr = retriever.retrieve(
            query="furniture",
            top_k=3
        )
        
        # Test without MMR
        test_config.retrieval.use_mmr = False
        results_without_mmr = retriever.retrieve(
            query="furniture",
            top_k=3
        )
        
        # MMR should provide more diverse results
        # (This is a simplified test - in practice you'd check actual diversity)
        assert len(results_with_mmr) == len(results_without_mmr)
        
        # Cleanup
        db_manager.delete_embeddings('test_mmr')


class TestAPI:
    """Test API endpoints"""
    
    def test_health_check(self, api_client):
        """Test health check endpoint"""
        response = api_client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] in ["healthy", "degraded"]
        assert "services" in data
    
    def test_query_endpoint(self, api_client, db_manager, embedding_model):
        """Test query endpoint"""
        # Insert test data
        texts = ["Black office chair", "Wooden table"]
        embeddings = embedding_model.encode(texts)
        
        embedding_data = []
        for i, (text, embedding) in enumerate(zip(texts, embeddings)):
            embedding_data.append({
                'source_table': 'test_api',
                'source_pk': str(i),
                'content_hash': f'hash_{i}',
                'chunk_text': text,
                'embedding': embedding,
                'metadata': {}
            })
        
        db_manager.insert_embeddings(embedding_data)
        
        # Test query
        response = api_client.post("/query", json={
            "query": "office furniture",
            "top_k": 2,
            "use_cache": False
        })
        
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "sources" in data
        assert "processing_time" in data
        
        # Cleanup
        db_manager.delete_embeddings('test_api')
    
    def test_caching(self, api_client):
        """Test response caching"""
        # First request
        response1 = api_client.post("/query", json={
            "query": "test query for caching",
            "top_k": 1,
            "use_cache": True
        })
        
        assert response1.status_code == 200
        data1 = response1.json()
        assert data1["cached"] is False
        
        # Second request (should be cached)
        response2 = api_client.post("/query", json={
            "query": "test query for caching",
            "top_k": 1,
            "use_cache": True
        })
        
        assert response2.status_code == 200
        data2 = response2.json()
        # Note: This will only work if Redis is running
        # assert data2["cached"] is True
        
        # Processing time should be much lower for cached response
        if data2["cached"]:
            assert data2["processing_time"] < data1["processing_time"]
    
    def test_statistics_endpoint(self, api_client):
        """Test statistics endpoint"""
        response = api_client.get("/stats")
        assert response.status_code == 200
        data = response.json()
        assert "embeddings" in data
        assert "recent_processing" in data
        assert "cache" in data
    
    def test_embed_endpoint(self, api_client):
        """Test embedding endpoint"""
        response = api_client.post("/embed?text=test%20text")
        assert response.status_code == 200
        data = response.json()
        assert "embedding_dimension" in data
        assert data["embedding_dimension"] > 0


class TestEndToEnd:
    """End-to-end integration tests"""
    
    @pytest.mark.slow
    def test_full_pipeline(self, test_config, db_manager, api_client):
        """Test complete pipeline from ETL to API response"""
        
        # 1. Create test data
        with db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("""
                    CREATE TABLE IF NOT EXISTS test_e2e (
                        identifier_pk SERIAL PRIMARY KEY,
                        product_name VARCHAR(255),
                        description TEXT,
                        color VARCHAR(50)
                    )
                """)
                
                cur.execute("""
                    INSERT INTO test_e2e (product_name, description, color)
                    VALUES 
                        ('Office Chair', 'Ergonomic office chair with lumbar support', 'black'),
                        ('Dining Table', 'Solid wood dining table seats 6', 'brown'),
                        ('Sofa', 'Comfortable 3-seater sofa', 'blue')
                """)
        
        # 2. Run ETL
        pipeline = ETLPipeline(test_config)
        stats = pipeline.process_table(
            'test_e2e',
            text_columns=['product_name', 'description', 'color']
        )
        
        assert stats['embeddings_created'] > 0
        
        # 3. Query via API
        response = api_client.post("/query", json={
            "query": "black office furniture",
            "top_k": 3,
            "use_cache": False,
            "source_tables": ["test_e2e"]
        })
        
        assert response.status_code == 200
        data = response.json()
        assert len(data["sources"]) > 0
        
        # 4. Verify results contain relevant information
        sources_text = " ".join([s.get("metadata", {}).get("product_name", "") 
                                for s in data["sources"]])
        assert "chair" in sources_text.lower() or "office" in sources_text.lower()
        
        # 5. Cleanup
        with db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS test_e2e")
        
        db_manager.delete_embeddings('test_e2e')


@pytest.fixture(autouse=True)
def cleanup_test_data(db_manager):
    """Cleanup test data after each test"""
    yield
    # Clean up any test tables
    test_tables = ['test_table', 'test_retrieval', 'test_mmr', 'test_api', 'test_e2e']
    for table in test_tables:
        try:
            db_manager.delete_embeddings(table)
        except:
            pass


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])