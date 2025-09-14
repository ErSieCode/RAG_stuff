"""
ETL Pipeline for processing and embedding data
Uses Polars for efficient data transformation and SentenceTransformers for embeddings
"""

import logging
import json
from typing import List, Dict, Any, Optional, Tuple
from datetime import datetime
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from functools import lru_cache

import polars as pl
import numpy as np
from sentence_transformers import SentenceTransformer
from tqdm import tqdm

from config.models import get_config
from database.connection import get_db_manager, compute_content_hash

logger = logging.getLogger(__name__)


class ETLPipeline:
    """ETL Pipeline for processing database tables and creating embeddings"""
    
    def __init__(self, config=None):
        self.config = config or get_config()
        self.db_manager = get_db_manager()
        self.embedding_model = None
        self._load_embedding_model()
    
    def _load_embedding_model(self):
        """Load SentenceTransformer model once"""
        try:
            logger.info(f"Loading embedding model: {self.config.embedding.model_name}")
            self.embedding_model = SentenceTransformer(
                self.config.embedding.model_name,
                device=self.config.embedding.device
            )
            self.embedding_model.max_seq_length = self.config.embedding.max_sequence_length
            logger.info("Embedding model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load embedding model: {e}")
            raise
    
    def extract_table_data(self, table_name: str, text_columns: List[str]) -> pl.DataFrame:
        """
        Extract data from PostgreSQL table using Polars
        
        Args:
            table_name: Name of the table to extract
            text_columns: Columns to extract for text processing
        
        Returns:
            Polars DataFrame with extracted data
        """
        with self.db_manager.get_connection() as conn:
            # Build query
            columns = ['identifier_pk'] + text_columns
            query = f"""
                SELECT {', '.join(columns)}
                FROM {table_name}
                LIMIT {self.config.etl.max_rows_per_table}
            """
            
            # Read directly into Polars DataFrame
            df = pl.read_database(query, connection=conn)
            logger.info(f"Extracted {len(df)} rows from {table_name}")
            return df
    
    def extract_json_table(self, table_name: str, json_column: str, 
                          extract_fields: List[str]) -> pl.DataFrame:
        """
        Extract and parse JSON data from a table
        
        Args:
            table_name: Table name
            json_column: Column containing JSON data
            extract_fields: Fields to extract from JSON
        
        Returns:
            Polars DataFrame with parsed JSON fields
        """
        with self.db_manager.get_connection() as conn:
            query = f"""
                SELECT identifier_pk, {json_column}
                FROM {table_name}
                WHERE {json_column} IS NOT NULL
                LIMIT {self.config.etl.max_rows_per_table}
            """
            
            df = pl.read_database(query, connection=conn)
            
            if df.is_empty():
                return df
            
            # Parse JSON and extract fields
            def parse_json_row(row):
                try:
                    data = json.loads(row[json_column])
                    extracted = {'identifier_pk': row['identifier_pk']}
                    for field in extract_fields:
                        extracted[field] = data.get(field, '')
                    return extracted
                except (json.JSONDecodeError, TypeError):
                    return None
            
            # Process rows and create new DataFrame
            parsed_data = []
            for row in df.iter_rows(named=True):
                parsed = parse_json_row(row)
                if parsed:
                    parsed_data.append(parsed)
            
            if parsed_data:
                df_parsed = pl.DataFrame(parsed_data)
                logger.info(f"Parsed {len(df_parsed)} JSON records from {table_name}")
                return df_parsed
            
            return pl.DataFrame()
    
    def transform_data(self, df: pl.DataFrame, table_name: str) -> List[Dict[str, Any]]:
        """
        Transform Polars DataFrame into chunks for embedding
        
        Args:
            df: Polars DataFrame with text data
            table_name: Source table name for metadata
        
        Returns:
            List of document chunks ready for embedding
        """
        if df.is_empty():
            return []
        
        documents = []
        
        # Get all columns except identifier_pk
        text_columns = [col for col in df.columns if col != 'identifier_pk']
        
        for row in df.iter_rows(named=True):
            pk = str(row['identifier_pk'])
            
            # Combine text from all columns
            text_parts = []
            metadata = {'source_table': table_name, 'pk': pk}
            
            for col in text_columns:
                value = row[col]
                if value and str(value).strip():
                    # Clean and normalize text
                    clean_value = str(value).strip().replace('\n', ' ').replace('\r', '')
                    text_parts.append(f"{col}: {clean_value}")
                    metadata[col] = clean_value[:100]  # Store first 100 chars in metadata
            
            if not text_parts:
                continue
            
            full_text = " | ".join(text_parts)
            
            # Check if text needs chunking
            if len(full_text) > self.config.etl.chunk_size:
                chunks = self._chunk_text(full_text)
                for i, chunk in enumerate(chunks):
                    if len(chunk) >= self.config.etl.min_chunk_length:
                        documents.append({
                            'source_table': table_name,
                            'source_pk': pk,
                            'chunk_index': i,
                            'chunk_text': chunk,
                            'content_hash': compute_content_hash(chunk),
                            'metadata': {**metadata, 'chunk_index': i, 'total_chunks': len(chunks)}
                        })
            else:
                documents.append({
                    'source_table': table_name,
                    'source_pk': pk,
                    'chunk_index': 0,
                    'chunk_text': full_text,
                    'content_hash': compute_content_hash(full_text),
                    'metadata': metadata
                })
        
        logger.info(f"Transformed {len(df)} rows into {len(documents)} chunks")
        return documents
    
    def _chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks
        
        Args:
            text: Text to chunk
        
        Returns:
            List of text chunks
        """
        words = text.split()
        chunks = []
        
        chunk_size_words = self.config.etl.chunk_size // 5  # Approximate words
        overlap_words = self.config.etl.chunk_overlap // 5
        
        for i in range(0, len(words), chunk_size_words - overlap_words):
            chunk = ' '.join(words[i:i + chunk_size_words])
            if chunk:
                chunks.append(chunk)
        
        return chunks
    
    def embed_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Generate embeddings for documents
        
        Args:
            documents: List of document chunks
        
        Returns:
            Documents with embeddings added
        """
        if not documents:
            return []
        
        # Extract texts for batch embedding
        texts = [doc['chunk_text'] for doc in documents]
        
        # Check for duplicates
        existing_hashes = set()
        if documents:
            source_table = documents[0]['source_table']
            source_pks = list(set(doc['source_pk'] for doc in documents))
            hash_map = self.db_manager.get_document_hashes(source_table, source_pks)
            existing_hashes = set(hash_map.values())
        
        # Filter out unchanged documents
        new_documents = []
        texts_to_embed = []
        
        for doc in documents:
            if doc['content_hash'] not in existing_hashes:
                new_documents.append(doc)
                texts_to_embed.append(doc['chunk_text'])
        
        if not texts_to_embed:
            logger.info("No new documents to embed")
            return []
        
        logger.info(f"Embedding {len(texts_to_embed)} new documents...")
        
        # Batch embedding with progress bar
        embeddings = []
        batch_size = self.config.embedding.batch_size
        
        for i in tqdm(range(0, len(texts_to_embed), batch_size), desc="Embedding batches"):
            batch = texts_to_embed[i:i + batch_size]
            batch_embeddings = self.embedding_model.encode(
                batch,
                normalize_embeddings=self.config.embedding.normalize_embeddings,
                show_progress_bar=False
            )
            embeddings.extend(batch_embeddings)
        
        # Add embeddings to documents
        for doc, embedding in zip(new_documents, embeddings):
            doc['embedding'] = embedding
        
        return new_documents
    
    def load_embeddings(self, documents: List[Dict[str, Any]]) -> int:
        """
        Load embeddings into PostgreSQL with pgvector
        
        Args:
            documents: Documents with embeddings
        
        Returns:
            Number of embeddings inserted
        """
        if not documents:
            return 0
        
        return self.db_manager.insert_embeddings(
            documents, 
            batch_size=self.config.etl.chunk_size // 10
        )
    
    def process_table(self, table_name: str, 
                     text_columns: Optional[List[str]] = None,
                     is_json_table: bool = False,
                     json_config: Optional[Dict] = None) -> Dict[str, Any]:
        """
        Complete ETL pipeline for a single table
        
        Args:
            table_name: Table to process
            text_columns: Columns to extract (for regular tables)
            is_json_table: Whether this is a JSON table
            json_config: Configuration for JSON extraction
        
        Returns:
            Processing statistics
        """
        start_time = time.time()
        stats = {
            'table': table_name,
            'rows_processed': 0,
            'documents_created': 0,
            'embeddings_created': 0,
            'errors': 0,
            'duration': 0
        }
        
        try:
            # Extract
            if is_json_table and json_config:
                df = self.extract_json_table(
                    table_name,
                    json_config['json_column'],
                    json_config['extract_fields']
                )
            else:
                if not text_columns:
                    logger.warning(f"No text columns defined for {table_name}")
                    return stats
                df = self.extract_table_data(table_name, text_columns)
            
            stats['rows_processed'] = len(df)
            
            if df.is_empty():
                logger.info(f"No data to process for {table_name}")
                return stats
            
            # Transform
            documents = self.transform_data(df, table_name)
            stats['documents_created'] = len(documents)
            
            # Embed
            embedded_documents = self.embed_documents(documents)
            
            # Load
            if embedded_documents:
                loaded = self.load_embeddings(embedded_documents)
                stats['embeddings_created'] = loaded
                
                # Invalidate cache for this table
                self.db_manager.invalidate_cache(table_name)
            
            stats['duration'] = time.time() - start_time
            
            # Log processing history
            self.db_manager.log_processing(
                table_name,
                stats['rows_processed'],
                stats['embeddings_created'],
                stats['errors'],
                'completed'
            )
            
            logger.info(f"Completed processing {table_name}: {stats}")
            
        except Exception as e:
            stats['errors'] = 1
            stats['error_message'] = str(e)
            logger.error(f"Error processing {table_name}: {e}")
            
            self.db_manager.log_processing(
                table_name,
                stats['rows_processed'],
                stats['embeddings_created'],
                1,
                'failed',
                {'error': str(e)}
            )
        
        return stats
    
    def process_all_tables(self) -> List[Dict[str, Any]]:
        """
        Process all configured tables
        
        Returns:
            List of processing statistics for each table
        """
        all_stats = []
        
        # Process priority tables first (JSON tables with rich data)
        for table_name, config in self.config.tables.priority_tables.items():
            logger.info(f"Processing priority table: {table_name}")
            stats = self.process_table(
                table_name,
                is_json_table=True,
                json_config=config
            )
            all_stats.append(stats)
        
        # Process regular tables
        for table_name, text_columns in self.config.tables.text_columns.items():
            if table_name not in self.config.tables.excluded:
                logger.info(f"Processing table: {table_name}")
                stats = self.process_table(table_name, text_columns)
                all_stats.append(stats)
        
        # Summary
        total_rows = sum(s['rows_processed'] for s in all_stats)
        total_embeddings = sum(s['embeddings_created'] for s in all_stats)
        total_errors = sum(s['errors'] for s in all_stats)
        
        logger.info(f"""
        ETL Pipeline Summary:
        - Tables processed: {len(all_stats)}
        - Total rows: {total_rows}
        - Total embeddings: {total_embeddings}
        - Total errors: {total_errors}
        """)
        
        return all_stats
    
    def run_parallel(self, max_workers: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Run ETL pipeline in parallel for multiple tables
        
        Args:
            max_workers: Maximum number of parallel workers
        
        Returns:
            List of processing statistics
        """
        max_workers = max_workers or self.config.etl.parallel_workers
        all_stats = []
        
        # Prepare table list
        tables_to_process = []
        
        # Priority tables
        for table_name, config in self.config.tables.priority_tables.items():
            tables_to_process.append((table_name, None, True, config))
        
        # Regular tables
        for table_name, text_columns in self.config.tables.text_columns.items():
            if table_name not in self.config.tables.excluded:
                tables_to_process.append((table_name, text_columns, False, None))
        
        # Process in parallel
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = []
            
            for table_name, text_cols, is_json, json_cfg in tables_to_process:
                future = executor.submit(
                    self.process_table,
                    table_name,
                    text_cols,
                    is_json,
                    json_cfg
                )
                futures.append(future)
            
            # Collect results
            for future in as_completed(futures):
                try:
                    stats = future.result()
                    all_stats.append(stats)
                except Exception as e:
                    logger.error(f"Error in parallel processing: {e}")
        
        return all_stats


def main():
    """Main entry point for ETL pipeline"""
    import argparse
    
    parser = argparse.ArgumentParser(description='Run ETL Pipeline')
    parser.add_argument('--parallel', action='store_true', help='Run in parallel mode')
    parser.add_argument('--workers', type=int, help='Number of parallel workers')
    parser.add_argument('--table', type=str, help='Process specific table only')
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Run pipeline
    pipeline = ETLPipeline()
    
    if args.table:
        # Process single table
        config = get_config()
        if args.table in config.tables.priority_tables:
            stats = pipeline.process_table(
                args.table,
                is_json_table=True,
                json_config=config.tables.priority_tables[args.table]
            )
        elif args.table in config.tables.text_columns:
            stats = pipeline.process_table(
                args.table,
                config.tables.text_columns[args.table]
            )
        else:
            logger.error(f"Table {args.table} not found in configuration")
            return
        
        print(f"Processing complete: {stats}")
    elif args.parallel:
        # Run parallel
        stats = pipeline.run_parallel(max_workers=args.workers)
        print(f"Parallel processing complete: {len(stats)} tables processed")
    else:
        # Run sequential
        stats = pipeline.process_all_tables()
        print(f"Sequential processing complete: {len(stats)} tables processed")


if __name__ == "__main__":
    main()