"""
Enhanced retrieval system with MMR, reranking, and fallback strategies
"""

import logging
from typing import List, Dict, Any, Optional, Tuple
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer

from config.models import Config
from database.connection import DatabaseManager

logger = logging.getLogger(__name__)


class EnhancedRetriever:
    """
    Enhanced retriever with advanced retrieval strategies
    - Similarity search with pgvector
    - Maximal Marginal Relevance (MMR)
    - Cross-encoder reranking
    - Fallback strategies
    """
    
    def __init__(self, db_manager: DatabaseManager, 
                 embedding_model: SentenceTransformer,
                 config: Config):
        self.db_manager = db_manager
        self.embedding_model = embedding_model
        self.config = config
    
    def retrieve(self, query: str, 
                top_k: int = None,
                source_tables: Optional[List[str]] = None,
                metadata_filter: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Main retrieval method with all enhancements
        
        Args:
            query: User query
            top_k: Number of results to return
            source_tables: Tables to search in
            metadata_filter: Metadata filters
        
        Returns:
            List of retrieved documents with scores
        """
        top_k = top_k or self.config.retrieval.top_k
        
        # Embed query
        query_embedding = self.embedding_model.encode(
            query,
            normalize_embeddings=self.config.embedding.normalize_embeddings
        )
        
        # Initial retrieval
        initial_results = self._similarity_search(
            query_embedding,
            top_k * 2,  # Retrieve more for reranking
            source_tables,
            metadata_filter
        )
        
        if not initial_results:
            logger.info("No results from primary search")
            
            # Try fallback if enabled
            if self.config.retrieval.fallback_collections and not source_tables:
                logger.info("Attempting fallback search across all tables")
                initial_results = self._similarity_search(
                    query_embedding,
                    top_k,
                    None,  # Search all tables
                    metadata_filter
                )
        
        if not initial_results:
            return []
        
        # Apply MMR if enabled
        if self.config.retrieval.use_mmr and len(initial_results) > 1:
            results = self._apply_mmr(
                query_embedding,
                initial_results,
                top_k,
                self.config.retrieval.mmr_lambda
            )
        else:
            results = initial_results[:top_k]
        
        # Rerank if we have a reranker (optional enhancement)
        # Note: Cross-encoder reranking could be added here if needed
        
        return results
    
    def _similarity_search(self, 
                          query_embedding: np.ndarray,
                          top_k: int,
                          source_tables: Optional[List[str]] = None,
                          metadata_filter: Optional[Dict] = None) -> List[Dict[str, Any]]:
        """
        Basic similarity search using pgvector
        
        Args:
            query_embedding: Query vector
            top_k: Number of results
            source_tables: Tables to search
            metadata_filter: Metadata filters
        
        Returns:
            List of documents with similarity scores
        """
        try:
            results = self.db_manager.search_similar(
                query_embedding,
                top_k,
                source_tables,
                metadata_filter,
                self.config.retrieval.min_similarity_score
            )
            
            logger.info(f"Retrieved {len(results)} documents from similarity search")
            return results
            
        except Exception as e:
            logger.error(f"Similarity search failed: {e}")
            return []
    
    def _apply_mmr(self, 
                   query_embedding: np.ndarray,
                   documents: List[Dict[str, Any]],
                   top_k: int,
                   lambda_param: float = 0.5) -> List[Dict[str, Any]]:
        """
        Apply Maximal Marginal Relevance for diversity
        
        Args:
            query_embedding: Query vector
            documents: Initial retrieved documents
            top_k: Number of results to return
            lambda_param: Balance between relevance and diversity (0-1)
        
        Returns:
            Reranked documents with MMR
        """
        if not documents:
            return []
        
        # Extract embeddings from documents
        doc_embeddings = []
        for doc in documents:
            # Need to retrieve the actual embeddings
            with self.db_manager.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute(
                        "SELECT embedding FROM embeddings WHERE id = %s",
                        (doc['id'],)
                    )
                    result = cur.fetchone()
                    if result:
                        doc_embeddings.append(np.array(result[0]))
        
        if not doc_embeddings:
            return documents[:top_k]
        
        doc_embeddings = np.array(doc_embeddings)
        query_embedding = query_embedding.reshape(1, -1)
        
        # Calculate similarities
        query_similarities = cosine_similarity(query_embedding, doc_embeddings)[0]
        doc_similarities = cosine_similarity(doc_embeddings)
        
        # MMR selection
        selected_indices = []
        remaining_indices = list(range(len(documents)))
        
        # Select first document (highest similarity to query)
        first_idx = np.argmax(query_similarities)
        selected_indices.append(first_idx)
        remaining_indices.remove(first_idx)
        
        # Select remaining documents
        while len(selected_indices) < min(top_k, len(documents)):
            mmr_scores = []
            
            for idx in remaining_indices:
                # Relevance score
                relevance = query_similarities[idx]
                
                # Diversity score (max similarity to already selected)
                if selected_indices:
                    max_sim = max(doc_similarities[idx][j] for j in selected_indices)
                else:
                    max_sim = 0
                
                # MMR score
                mmr = lambda_param * relevance - (1 - lambda_param) * max_sim
                mmr_scores.append((idx, mmr))
            
            # Select document with highest MMR score
            best_idx = max(mmr_scores, key=lambda x: x[1])[0]
            selected_indices.append(best_idx)
            remaining_indices.remove(best_idx)
        
        # Return selected documents
        return [documents[i] for i in selected_indices]
    
    def hybrid_search(self, 
                     query: str,
                     keyword_weight: float = 0.3,
                     semantic_weight: float = 0.7,
                     top_k: int = None) -> List[Dict[str, Any]]:
        """
        Hybrid search combining keyword and semantic search
        
        Args:
            query: User query
            keyword_weight: Weight for keyword search
            semantic_weight: Weight for semantic search
            top_k: Number of results
        
        Returns:
            Combined and reranked results
        """
        top_k = top_k or self.config.retrieval.top_k
        
        # Semantic search
        query_embedding = self.embedding_model.encode(
            query,
            normalize_embeddings=self.config.embedding.normalize_embeddings
        )
        
        semantic_results = self._similarity_search(
            query_embedding,
            top_k * 2,
            None,
            None
        )
        
        # Keyword search (using PostgreSQL full-text search)
        keyword_results = self._keyword_search(query, top_k * 2)
        
        # Combine results
        combined_results = self._combine_results(
            semantic_results,
            keyword_results,
            semantic_weight,
            keyword_weight
        )
        
        return combined_results[:top_k]
    
    def _keyword_search(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        """
        Keyword-based search using PostgreSQL full-text search
        
        Args:
            query: Search query
            top_k: Number of results
        
        Returns:
            List of documents with scores
        """
        with self.db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                # Use PostgreSQL's full-text search
                cur.execute("""
                    SELECT 
                        id,
                        source_table,
                        source_pk,
                        chunk_index,
                        chunk_text,
                        metadata,
                        ts_rank_cd(to_tsvector('german', chunk_text), 
                                  plainto_tsquery('german', %s)) as rank
                    FROM embeddings
                    WHERE to_tsvector('german', chunk_text) @@ plainto_tsquery('german', %s)
                    ORDER BY rank DESC
                    LIMIT %s
                """, (query, query, top_k))
                
                results = []
                for row in cur.fetchall():
                    results.append({
                        'id': row[0],
                        'source_table': row[1],
                        'source_pk': row[2],
                        'chunk_index': row[3],
                        'chunk_text': row[4],
                        'metadata': row[5],
                        'similarity': float(row[6])  # Use rank as similarity
                    })
                
                return results
    
    def _combine_results(self,
                        semantic_results: List[Dict],
                        keyword_results: List[Dict],
                        semantic_weight: float,
                        keyword_weight: float) -> List[Dict[str, Any]]:
        """
        Combine and rerank results from different search methods
        
        Args:
            semantic_results: Results from semantic search
            keyword_results: Results from keyword search
            semantic_weight: Weight for semantic scores
            keyword_weight: Weight for keyword scores
        
        Returns:
            Combined and reranked results
        """
        # Create score dictionaries
        semantic_scores = {r['id']: r['similarity'] for r in semantic_results}
        keyword_scores = {r['id']: r['similarity'] for r in keyword_results}
        
        # Get all unique document IDs
        all_ids = set(semantic_scores.keys()) | set(keyword_scores.keys())
        
        # Calculate combined scores
        combined = []
        for doc_id in all_ids:
            # Get document from either result set
            doc = None
            for r in semantic_results + keyword_results:
                if r['id'] == doc_id:
                    doc = r.copy()
                    break
            
            if doc:
                # Calculate weighted score
                sem_score = semantic_scores.get(doc_id, 0)
                key_score = keyword_scores.get(doc_id, 0)
                
                # Normalize scores
                max_sem = max(semantic_scores.values()) if semantic_scores else 1
                max_key = max(keyword_scores.values()) if keyword_scores else 1
                
                norm_sem = sem_score / max_sem if max_sem > 0 else 0
                norm_key = key_score / max_key if max_key > 0 else 0
                
                # Combined score
                doc['similarity'] = (semantic_weight * norm_sem + 
                                    keyword_weight * norm_key)
                doc['search_type'] = 'hybrid'
                combined.append(doc)
        
        # Sort by combined score
        combined.sort(key=lambda x: x['similarity'], reverse=True)
        
        return combined
    
    def get_similar_documents(self, document_id: int, top_k: int = 5) -> List[Dict[str, Any]]:
        """
        Find documents similar to a given document
        
        Args:
            document_id: ID of the reference document
            top_k: Number of similar documents to return
        
        Returns:
            List of similar documents
        """
        # Get the embedding of the reference document
        with self.db_manager.get_connection() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT embedding FROM embeddings WHERE id = %s",
                    (document_id,)
                )
                result = cur.fetchone()
                
                if not result:
                    return []
                
                ref_embedding = np.array(result[0])
        
        # Search for similar documents
        results = self.db_manager.search_similar(
            ref_embedding,
            top_k + 1,  # +1 because the document itself will be included
            None,
            None,
            0.0
        )
        
        # Filter out the reference document itself
        return [r for r in results if r['id'] != document_id][:top_k]