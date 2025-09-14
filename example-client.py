#!/usr/bin/env python3
"""
Example client for RAG System API
Demonstrates various API usage patterns
"""

import requests
import json
import time
from typing import Dict, Any, List
from datetime import datetime


class RAGClient:
    """Client for interacting with RAG System API"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = requests.Session()
    
    def health_check(self) -> Dict[str, Any]:
        """Check system health"""
        response = self.session.get(f"{self.base_url}/health")
        response.raise_for_status()
        return response.json()
    
    def query(self, 
             question: str,
             top_k: int = 5,
             use_cache: bool = True,
             source_tables: List[str] = None,
             metadata_filter: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Send query to RAG system
        
        Args:
            question: The question to ask
            top_k: Number of relevant documents to retrieve
            use_cache: Whether to use cached responses
            source_tables: Specific tables to search (optional)
            metadata_filter: Filter documents by metadata (optional)
        
        Returns:
            Response containing answer and sources
        """
        payload = {
            "query": question,
            "top_k": top_k,
            "use_cache": use_cache
        }
        
        if source_tables:
            payload["source_tables"] = source_tables
        
        if metadata_filter:
            payload["metadata_filter"] = metadata_filter
        
        response = self.session.post(
            f"{self.base_url}/query",
            json=payload
        )
        response.raise_for_status()
        return response.json()
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get system statistics"""
        response = self.session.get(f"{self.base_url}/stats")
        response.raise_for_status()
        return response.json()
    
    def clear_cache(self) -> Dict[str, Any]:
        """Clear the Redis cache"""
        response = self.session.delete(f"{self.base_url}/cache")
        response.raise_for_status()
        return response.json()
    
    def embed_text(self, text: str) -> Dict[str, Any]:
        """Get embedding for text"""
        response = self.session.post(
            f"{self.base_url}/embed",
            params={"text": text}
        )
        response.raise_for_status()
        return response.json()


def print_response(response: Dict[str, Any]):
    """Pretty print API response"""
    print("\n" + "="*60)
    print(f"Query: {response['query']}")
    print("-"*60)
    print(f"Answer: {response['answer']}")
    print("-"*60)
    
    if response.get('sources'):
        print(f"Sources ({len(response['sources'])} documents):")
        for i, source in enumerate(response['sources'], 1):
            print(f"  {i}. Table: {source['source_table']}")
            print(f"     PK: {source['source_pk']}")
            print(f"     Similarity: {source['similarity']:.3f}")
            if source.get('metadata'):
                print(f"     Metadata: {json.dumps(source['metadata'], indent=8)}")
    
    print("-"*60)
    print(f"Processing Time: {response['processing_time']:.3f}s")
    print(f"Cached: {response['cached']}")
    
    if response.get('metadata'):
        print(f"Metadata: {json.dumps(response['metadata'], indent=2)}")
    
    print("="*60)


def example_basic_usage():
    """Basic usage example"""
    print("\n🔍 BASIC USAGE EXAMPLE")
    print("="*60)
    
    client = RAGClient()
    
    # Check health
    print("Checking system health...")
    health = client.health_check()
    print(f"System status: {health['status']}")
    for service, status in health['services'].items():
        print(f"  {service}: {status}")
    
    # Simple query
    print("\nSending query...")
    response = client.query(
        question="Finde alle schwarzen Stühle und liste ihre Artikelnummern",
        top_k=5
    )
    
    print_response(response)


def example_advanced_queries():
    """Advanced query examples"""
    print("\n🚀 ADVANCED QUERY EXAMPLES")
    print("="*60)
    
    client = RAGClient()
    
    # Query with specific source tables
    print("\n1. Query specific tables:")
    response = client.query(
        question="Welche Produkte gibt es?",
        source_tables=["model_references"],
        top_k=3
    )
    print(f"Found {len(response['sources'])} results from specified tables")
    
    # Query with metadata filter
    print("\n2. Query with metadata filter:")
    response = client.query(
        question="Zeige mir Möbel",
        metadata_filter={"category": "furniture"},
        top_k=5
    )
    print(f"Found {len(response['sources'])} results with metadata filter")
    
    # Query without cache
    print("\n3. Query without cache:")
    start = time.time()
    response1 = client.query(
        question="Test query for cache",
        use_cache=False
    )
    time_no_cache = time.time() - start
    
    # Same query with cache
    start = time.time()
    response2 = client.query(
        question="Test query for cache",
        use_cache=True
    )
    time_with_cache = time.time() - start
    
    print(f"Without cache: {time_no_cache:.3f}s")
    print(f"With cache: {time_with_cache:.3f}s")
    print(f"Cache speedup: {time_no_cache/time_with_cache:.2f}x")


def example_batch_processing():
    """Batch processing example"""
    print("\n📦 BATCH PROCESSING EXAMPLE")
    print("="*60)
    
    client = RAGClient()
    
    questions = [
        "Finde alle schwarzen Möbel",
        "Welche Tische sind aus Holz?",
        "Zeige mir ergonomische Bürostühle",
        "Sofas mit Stauraum",
        "Klappbare Möbel für kleine Räume"
    ]
    
    results = []
    total_time = 0
    
    print(f"Processing {len(questions)} queries...")
    for i, question in enumerate(questions, 1):
        print(f"  [{i}/{len(questions)}] {question[:50]}...")
        
        start = time.time()
        response = client.query(question, top_k=3)
        elapsed = time.time() - start
        total_time += elapsed
        
        results.append({
            'question': question,
            'answer': response['answer'][:100] + "...",
            'sources': len(response['sources']),
            'time': elapsed,
            'cached': response['cached']
        })
    
    # Print summary
    print("\n" + "-"*60)
    print("BATCH PROCESSING SUMMARY:")
    print("-"*60)
    
    for result in results:
        print(f"\nQ: {result['question']}")
        print(f"A: {result['answer']}")
        print(f"   Sources: {result['sources']}, Time: {result['time']:.3f}s, Cached: {result['cached']}")
    
    print("\n" + "-"*60)
    print(f"Total processing time: {total_time:.2f}s")
    print(f"Average time per query: {total_time/len(questions):.3f}s")
    
    cached_count = sum(1 for r in results if r['cached'])
    print(f"Cache hit rate: {cached_count}/{len(questions)} ({cached_count/len(questions)*100:.1f}%)")


def example_statistics_monitoring():
    """System statistics and monitoring example"""
    print("\n📊 STATISTICS & MONITORING EXAMPLE")
    print("="*60)
    
    client = RAGClient()
    
    # Get current statistics
    stats = client.get_statistics()
    
    print("System Statistics:")
    print("-"*60)
    
    # Embeddings statistics
    print(f"\nEmbeddings:")
    print(f"  Total: {stats['embeddings']['total']}")
    print(f"  By table:")
    for table_stat in stats['embeddings']['by_table']:
        print(f"    - {table_stat['table']}: {table_stat['embeddings']} embeddings, {table_stat['documents']} documents")
    
    # Recent processing
    print(f"\nRecent ETL Processing:")
    for proc in stats['recent_processing'][:5]:
        print(f"  - {proc['table']}: {proc['rows_processed']} rows → {proc['rows_embedded']} embedded")
        print(f"    Status: {proc['status']}, Completed: {proc['completed_at']}")
    
    # Cache statistics
    if stats.get('cache'):
        print(f"\nCache Statistics:")
        cache = stats['cache']
        if cache.get('connected'):
            print(f"  Connected: Yes")
            print(f"  Memory used: {cache.get('used_memory', 'N/A')}")
            print(f"  Total keys: {cache.get('total_keys', 0)}")
            print(f"  Connected clients: {cache.get('connected_clients', 0)}")
        else:
            print(f"  Connected: No")


def example_embedding():
    """Embedding generation example"""
    print("\n🧮 EMBEDDING GENERATION EXAMPLE")
    print("="*60)
    
    client = RAGClient()
    
    texts = [
        "Schwarzer ergonomischer Bürostuhl",
        "Holztisch für 6 Personen",
        "Modernes Sofa mit USB-Anschluss"
    ]
    
    print("Generating embeddings for sample texts...")
    for text in texts:
        result = client.embed_text(text)
        print(f"\nText: '{text}'")
        print(f"  Embedding dimension: {result['embedding_dimension']}")
        print(f"  First 5 dimensions: {result['embedding'][:5]}")


def example_error_handling():
    """Error handling example"""
    print("\n⚠️ ERROR HANDLING EXAMPLE")
    print("="*60)
    
    client = RAGClient()
    
    # Test with invalid query
    print("Testing with empty query...")
    try:
        response = client.query("")
    except requests.exceptions.HTTPError as e:
        print(f"  Error (expected): {e}")
    
    # Test with very large top_k
    print("\nTesting with large top_k...")
    try:
        response = client.query("test", top_k=1000)
    except requests.exceptions.HTTPError as e:
        print(f"  Error: {e}")
    
    # Test connection error
    print("\nTesting connection to non-existent server...")
    bad_client = RAGClient("http://localhost:9999")
    try:
        bad_client.health_check()
    except requests.exceptions.ConnectionError:
        print("  Connection error (expected): Server not reachable")


def interactive_mode():
    """Interactive query mode"""
    print("\n💬 INTERACTIVE MODE")
    print("="*60)
    print("Enter your questions (type 'quit' to exit, 'stats' for statistics)")
    print("-"*60)
    
    client = RAGClient()
    
    while True:
        try:
            question = input("\n❓ Your question: ").strip()
            
            if question.lower() == 'quit':
                print("Goodbye!")
                break
            
            if question.lower() == 'stats':
                stats = client.get_statistics()
                print(f"Total embeddings: {stats['embeddings']['total']}")
                continue
            
            if question.lower() == 'clear cache':
                result = client.clear_cache()
                print(result['message'])
                continue
            
            if not question:
                continue
            
            # Send query
            print("\n🔍 Searching...")
            response = client.query(question)
            
            # Display results
            print("\n💡 Answer:")
            print("-"*60)
            print(response['answer'])
            
            if response['sources']:
                print(f"\n📚 Based on {len(response['sources'])} sources")
                print(f"⏱️ Response time: {response['processing_time']:.2f}s")
                print(f"💾 From cache: {'Yes' if response['cached'] else 'No'}")
            
        except KeyboardInterrupt:
            print("\n\nGoodbye!")
            break
        except Exception as e:
            print(f"\n❌ Error: {e}")


def main():
    """Main entry point"""
    import argparse
    
    parser = argparse.ArgumentParser(description='RAG System Client Examples')
    parser.add_argument('--example', 
                       choices=['basic', 'advanced', 'batch', 'stats', 'embedding', 'errors', 'all'],
                       default='basic',
                       help='Example to run')
    parser.add_argument('--interactive', '-i', 
                       action='store_true',
                       help='Run in interactive mode')
    parser.add_argument('--url',
                       default='http://localhost:8000',
                       help='API base URL')
    
    args = parser.parse_args()
    
    # Check if server is running
    client = RAGClient(args.url)
    try:
        health = client.health_check()
        print(f"✅ Connected to RAG System at {args.url}")
        print(f"   Status: {health['status']}")
    except Exception as e:
        print(f"❌ Cannot connect to RAG System at {args.url}")
        print(f"   Error: {e}")
        print("\nPlease ensure the API server is running:")
        print("  python main.py api")
        return
    
    if args.interactive:
        interactive_mode()
    elif args.example == 'all':
        example_basic_usage()
        example_advanced_queries()
        example_batch_processing()
        example_statistics_monitoring()
        example_embedding()
        example_error_handling()
    elif args.example == 'basic':
        example_basic_usage()
    elif args.example == 'advanced':
        example_advanced_queries()
    elif args.example == 'batch':
        example_batch_processing()
    elif args.example == 'stats':
        example_statistics_monitoring()
    elif args.example == 'embedding':
        example_embedding()
    elif args.example == 'errors':
        example_error_handling()


if __name__ == "__main__":
    main()