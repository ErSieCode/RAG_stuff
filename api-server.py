"""
FastAPI server for RAG system
Handles API requests, caching, and response generation
"""

import logging
import json
import hashlib
from typing import List, Dict, Any, Optional
from datetime import datetime
import asyncio
import time

from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, validator
import redis
from redis.exceptions import RedisError
import numpy as np
from sentence_transformers import SentenceTransformer
import uvicorn

from langchain.prompts import PromptTemplate
from langchain.schema import Document
from langchain_community.llms import Ollama
from langchain.chains import LLMChain
from langchain.schema.output_parser import StrOutputParser

from config.models import get_config
from database.connection import get_db_manager
from retrieval.retriever import EnhancedRetriever

logger = logging.getLogger(__name__)


# Request/Response Models
class QueryRequest(BaseModel):
    """Query request model"""
    query: str = Field(..., min_length=1, max_length=1000)
    top_k: Optional[int] = Field(default=5, ge=1, le=20)
    source_tables: Optional[List[str]] = None
    use_cache: Optional[bool] = True
    metadata_filter: Optional[Dict[str, Any]] = None
    
    @validator('query')
    def clean_query(cls, v):
        return v.strip()


class QueryResponse(BaseModel):
    """Query response model"""
    answer: str
    sources: List[Dict[str, Any]]
    query: str
    processing_time: float
    cached: bool = False
    metadata: Optional[Dict[str, Any]] = None


class HealthResponse(BaseModel):
    """Health check response"""
    status: str
    timestamp: str
    services: Dict[str, str]


# Application setup
def create_app() -> FastAPI:
    """Create and configure FastAPI application"""
    config = get_config()
    
    app = FastAPI(
        title="RAG System API",
        description="Production-ready Retrieval Augmented Generation System",
        version="1.0.0"
    )
    
    # CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=config.api.cors_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    
    return app


app = create_app()


# Service dependencies
class Services:
    """Singleton services container"""
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance
    
    def initialize(self):
        """Initialize all services"""
        if self._initialized:
            return
        
        self.config = get_config()
        
        # Database
        self.db_manager = get_db_manager()
        
        # Redis cache
        try:
            self.redis_client = redis.Redis(
                host=self.config.redis.host,
                port=self.config.redis.port,
                db=self.config.redis.db,
                password=self.config.redis.password.get_secret_value() if self.config.redis.password else None,
                decode_responses=self.config.redis.decode_responses,
                socket_timeout=self.config.redis.socket_timeout,
                **self.config.redis.connection_pool_kwargs
            )
            self.redis_client.ping()
            logger.info("Redis connection established")
        except RedisError as e:
            logger.warning(f"Redis not available: {e}. Caching disabled.")
            self.redis_client = None
        
        # Embedding model
        logger.info(f"Loading embedding model: {self.config.embedding.model_name}")
        self.embedding_model = SentenceTransformer(
            self.config.embedding.model_name,
            device=self.config.embedding.device
        )
        
        # Retriever
        self.retriever = EnhancedRetriever(
            db_manager=self.db_manager,
            embedding_model=self.embedding_model,
            config=self.config
        )
        
        # LLM
        self.llm = Ollama(
            base_url=self.config.llm.base_url,
            model=self.config.llm.model,
            temperature=self.config.llm.temperature,
            num_predict=self.config.llm.max_tokens,
            timeout=self.config.llm.timeout
        )
        
        # Prompt template
        self.prompt_template = PromptTemplate(
            input_variables=["context", "question"],
            template="""Du bist ein hilfreicher Assistent für eine Produktdatenbank.
            
Basierend auf dem folgenden Kontext, beantworte die Frage präzise und vollständig.
Verwende nur Informationen aus dem Kontext. Wenn die Antwort nicht im Kontext gefunden werden kann, sage das klar.

Kontext:
{context}

Frage: {question}

Antwort:"""
        )
        
        self._initialized = True
        logger.info("All services initialized")
    
    def get_cache_key(self, query: str, **kwargs) -> str:
        """Generate cache key for query"""
        key_data = {
            'query': query,
            **kwargs
        }
        key_str = json.dumps(key_data, sort_keys=True)
        return f"rag:query:{hashlib.md5(key_str.encode()).hexdigest()}"
    
    async def get_cached_response(self, cache_key: str) -> Optional[Dict]:
        """Get response from cache"""
        if not self.redis_client:
            return None
        
        try:
            cached = self.redis_client.get(cache_key)
            if cached:
                return json.loads(cached)
        except Exception as e:
            logger.error(f"Cache retrieval error: {e}")
        
        return None
    
    async def cache_response(self, cache_key: str, response: Dict):
        """Cache response"""
        if not self.redis_client:
            return
        
        try:
            self.redis_client.setex(
                cache_key,
                self.config.redis.cache_ttl,
                json.dumps(response)
            )
        except Exception as e:
            logger.error(f"Cache storage error: {e}")


# Initialize services
services = Services()


@app.on_event("startup")
async def startup_event():
    """Initialize services on startup"""
    services.initialize()
    logger.info("API server started")


@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    if services.db_manager:
        services.db_manager.close()
    if services.redis_client:
        services.redis_client.close()
    logger.info("API server shutdown")


# API Endpoints
@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    health_status = {
        "status": "healthy",
        "timestamp": datetime.utcnow().isoformat(),
        "services": {}
    }
    
    # Check database
    try:
        with services.db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
        health_status["services"]["database"] = "healthy"
    except Exception as e:
        health_status["services"]["database"] = f"unhealthy: {str(e)}"
        health_status["status"] = "degraded"
    
    # Check Redis
    if services.redis_client:
        try:
            services.redis_client.ping()
            health_status["services"]["redis"] = "healthy"
        except Exception as e:
            health_status["services"]["redis"] = f"unhealthy: {str(e)}"
            health_status["status"] = "degraded"
    else:
        health_status["services"]["redis"] = "not configured"
    
    # Check LLM
    try:
        # Simple connectivity check
        import requests
        response = requests.get(f"{services.config.llm.base_url}/api/tags", timeout=5)
        if response.status_code == 200:
            health_status["services"]["llm"] = "healthy"
        else:
            health_status["services"]["llm"] = f"unhealthy: status {response.status_code}"
            health_status["status"] = "degraded"
    except Exception as e:
        health_status["services"]["llm"] = f"unhealthy: {str(e)}"
        health_status["status"] = "degraded"
    
    return health_status


@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """
    Main query endpoint for RAG system
    
    Process:
    1. Check cache
    2. Embed query
    3. Retrieve relevant documents
    4. Generate response with LLM
    5. Cache and return response
    """
    start_time = time.time()
    
    try:
        # Generate cache key
        cache_key = services.get_cache_key(
            request.query,
            top_k=request.top_k,
            source_tables=request.source_tables,
            metadata_filter=request.metadata_filter
        )
        
        # Check cache
        if request.use_cache:
            cached_response = await services.get_cached_response(cache_key)
            if cached_response:
                cached_response["cached"] = True
                cached_response["processing_time"] = time.time() - start_time
                return QueryResponse(**cached_response)
        
        # Retrieve relevant documents
        retrieved_docs = await asyncio.to_thread(
            services.retriever.retrieve,
            query=request.query,
            top_k=request.top_k,
            source_tables=request.source_tables,
            metadata_filter=request.metadata_filter
        )
        
        if not retrieved_docs:
            response_data = {
                "answer": "Ich konnte keine relevanten Informationen zu Ihrer Anfrage finden.",
                "sources": [],
                "query": request.query,
                "processing_time": time.time() - start_time,
                "cached": False
            }
            return QueryResponse(**response_data)
        
        # Prepare context from retrieved documents
        context_parts = []
        sources = []
        
        for i, doc in enumerate(retrieved_docs[:request.top_k]):
            context_parts.append(f"[{i+1}] {doc['chunk_text']}")
            sources.append({
                "source_table": doc["source_table"],
                "source_pk": doc["source_pk"],
                "similarity": doc["similarity"],
                "metadata": doc.get("metadata", {})
            })
        
        context = "\n\n".join(context_parts)
        
        # Generate response with LLM
        llm_chain = LLMChain(
            llm=services.llm,
            prompt=services.prompt_template,
            output_parser=StrOutputParser()
        )
        
        answer = await asyncio.to_thread(
            llm_chain.run,
            context=context,
            question=request.query
        )
        
        # Prepare response
        response_data = {
            "answer": answer.strip(),
            "sources": sources,
            "query": request.query,
            "processing_time": time.time() - start_time,
            "cached": False,
            "metadata": {
                "model": services.config.llm.model,
                "top_k": request.top_k,
                "retrieval_count": len(retrieved_docs)
            }
        }
        
        # Cache response
        if request.use_cache:
            await services.cache_response(cache_key, response_data)
        
        return QueryResponse(**response_data)
        
    except Exception as e:
        logger.error(f"Query processing error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/embed")
async def embed_text(text: str):
    """
    Endpoint to embed text (for testing/debugging)
    """
    try:
        embedding = await asyncio.to_thread(
            services.embedding_model.encode,
            text,
            normalize_embeddings=services.config.embedding.normalize_embeddings
        )
        
        return {
            "text": text,
            "embedding_dimension": len(embedding),
            "embedding": embedding.tolist()[:10] + ["..."]  # Return only first 10 dimensions
        }
    except Exception as e:
        logger.error(f"Embedding error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/stats")
async def get_statistics():
    """Get system statistics"""
    try:
        with services.db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                # Get embedding statistics
                cur.execute("""
                    SELECT 
                        source_table,
                        COUNT(*) as count,
                        COUNT(DISTINCT source_pk) as unique_documents
                    FROM embeddings
                    GROUP BY source_table
                """)
                
                table_stats = []
                for row in cur.fetchall():
                    table_stats.append({
                        "table": row[0],
                        "embeddings": row[1],
                        "documents": row[2]
                    })
                
                # Get total statistics
                cur.execute("SELECT COUNT(*) FROM embeddings")
                total_embeddings = cur.fetchone()[0]
                
                # Get recent processing history
                cur.execute("""
                    SELECT table_name, rows_processed, rows_embedded, status, completed_at
                    FROM processing_history
                    ORDER BY completed_at DESC
                    LIMIT 10
                """)
                
                recent_processing = []
                for row in cur.fetchall():
                    recent_processing.append({
                        "table": row[0],
                        "rows_processed": row[1],
                        "rows_embedded": row[2],
                        "status": row[3],
                        "completed_at": row[4].isoformat() if row[4] else None
                    })
        
        # Cache statistics
        cache_stats = {}
        if services.redis_client:
            try:
                info = services.redis_client.info()
                cache_stats = {
                    "connected": True,
                    "used_memory": info.get("used_memory_human", "N/A"),
                    "connected_clients": info.get("connected_clients", 0),
                    "total_keys": services.redis_client.dbsize()
                }
            except Exception as e:
                cache_stats = {"connected": False, "error": str(e)}
        
        return {
            "embeddings": {
                "total": total_embeddings,
                "by_table": table_stats
            },
            "recent_processing": recent_processing,
            "cache": cache_stats
        }
        
    except Exception as e:
        logger.error(f"Statistics error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.delete("/cache")
async def clear_cache():
    """Clear Redis cache"""
    if not services.redis_client:
        return {"message": "Cache not configured"}
    
    try:
        services.redis_client.flushdb()
        return {"message": "Cache cleared successfully"}
    except Exception as e:
        logger.error(f"Cache clear error: {e}")
        raise HTTPException(status_code=500, detail=str(e))


def main():
    """Main entry point for API server"""
    config = get_config()
    
    # Setup logging
    logging.basicConfig(
        level=getattr(logging, config.logging.level),
        format=config.logging.format
    )
    
    # Run server
    uvicorn.run(
        "api.server:app",
        host=config.api.host,
        port=config.api.port,
        workers=config.api.workers,
        reload=config.api.reload,
        log_level=config.api.log_level.lower()
    )


if __name__ == "__main__":
    main()