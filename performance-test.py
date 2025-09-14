"""
Performance and load testing for RAG system
Tests throughput, latency, and scalability
"""

import time
import asyncio
import statistics
from typing import List, Dict, Any
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import random

import requests
import aiohttp
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from datetime import datetime

from config.models import get_config


class PerformanceTester:
    """Performance testing suite for RAG system"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.config = get_config()
        self.results = {
            'latencies': [],
            'throughput': [],
            'errors': [],
            'cache_hits': 0,
            'cache_misses': 0
        }
        
        # Test queries
        self.test_queries = [
            "Finde alle schwarzen Stühle",
            "Welche Tische gibt es?",
            "Zeige mir Sofas mit Stauraum",
            "Produkte mit Artikelnummer 12345",
            "Büromöbel mit ergonomischen Features",
            "Holzmöbel für das Esszimmer",
            "Moderne Designermöbel",
            "Nachhaltige Möbel aus recycelten Materialien",
            "Klappbare Möbel für kleine Räume",
            "Outdoor-Möbel wetterfest"
        ]
    
    def health_check(self) -> bool:
        """Check if API is healthy"""
        try:
            response = requests.get(f"{self.base_url}/health")
            return response.status_code == 200
        except:
            return False
    
    def single_query_test(self, query: str, use_cache: bool = True) -> Dict[str, Any]:
        """Execute single query and measure performance"""
        start_time = time.time()
        
        try:
            response = requests.post(
                f"{self.base_url}/query",
                json={
                    "query": query,
                    "top_k": 5,
                    "use_cache": use_cache
                },
                timeout=30
            )
            
            latency = time.time() - start_time
            
            if response.status_code == 200:
                data = response.json()
                return {
                    'success': True,
                    'latency': latency,
                    'cached': data.get('cached', False),
                    'processing_time': data.get('processing_time', 0)
                }
            else:
                return {
                    'success': False,
                    'latency': latency,
                    'error': f"Status {response.status_code}"
                }
                
        except Exception as e:
            return {
                'success': False,
                'latency': time.time() - start_time,
                'error': str(e)
            }
    
    def throughput_test(self, 
                       num_requests: int = 100,
                       num_workers: int = 10) -> Dict[str, Any]:
        """Test system throughput with concurrent requests"""
        print(f"\n🚀 Running throughput test: {num_requests} requests with {num_workers} workers")
        
        results = []
        errors = 0
        start_time = time.time()
        
        with ThreadPoolExecutor(max_workers=num_workers) as executor:
            # Submit all tasks
            futures = []
            for i in range(num_requests):
                query = random.choice(self.test_queries)
                future = executor.submit(self.single_query_test, query, True)
                futures.append(future)
            
            # Collect results with progress bar
            for future in tqdm(as_completed(futures), total=num_requests, desc="Requests"):
                result = future.result()
                results.append(result)
                if not result['success']:
                    errors += 1
        
        total_time = time.time() - start_time
        successful_results = [r for r in results if r['success']]
        
        # Calculate statistics
        if successful_results:
            latencies = [r['latency'] for r in successful_results]
            cache_hits = sum(1 for r in successful_results if r.get('cached', False))
            
            stats = {
                'total_requests': num_requests,
                'successful_requests': len(successful_results),
                'failed_requests': errors,
                'total_time': total_time,
                'requests_per_second': num_requests / total_time,
                'avg_latency': statistics.mean(latencies),
                'median_latency': statistics.median(latencies),
                'p95_latency': np.percentile(latencies, 95),
                'p99_latency': np.percentile(latencies, 99),
                'min_latency': min(latencies),
                'max_latency': max(latencies),
                'cache_hit_rate': cache_hits / len(successful_results) if successful_results else 0
            }
        else:
            stats = {
                'total_requests': num_requests,
                'successful_requests': 0,
                'failed_requests': errors,
                'total_time': total_time,
                'error': 'All requests failed'
            }
        
        self.results['throughput'].append(stats)
        return stats
    
    async def async_query(self, session: aiohttp.ClientSession, 
                         query: str) -> Dict[str, Any]:
        """Async query for stress testing"""
        start_time = time.time()
        
        try:
            async with session.post(
                f"{self.base_url}/query",
                json={
                    "query": query,
                    "top_k": 5,
                    "use_cache": True
                },
                timeout=aiohttp.ClientTimeout(total=30)
            ) as response:
                latency = time.time() - start_time
                
                if response.status == 200:
                    data = await response.json()
                    return {
                        'success': True,
                        'latency': latency,
                        'cached': data.get('cached', False)
                    }
                else:
                    return {
                        'success': False,
                        'latency': latency,
                        'error': f"Status {response.status}"
                    }
        except Exception as e:
            return {
                'success': False,
                'latency': time.time() - start_time,
                'error': str(e)
            }
    
    async def stress_test_async(self, num_requests: int = 500) -> Dict[str, Any]:
        """Async stress test for maximum load"""
        print(f"\n💪 Running async stress test: {num_requests} concurrent requests")
        
        async with aiohttp.ClientSession() as session:
            tasks = []
            for _ in range(num_requests):
                query = random.choice(self.test_queries)
                tasks.append(self.async_query(session, query))
            
            start_time = time.time()
            results = await asyncio.gather(*tasks)
            total_time = time.time() - start_time
        
        successful = [r for r in results if r['success']]
        failed = [r for r in results if not r['success']]
        
        if successful:
            latencies = [r['latency'] for r in successful]
            stats = {
                'total_requests': num_requests,
                'successful': len(successful),
                'failed': len(failed),
                'total_time': total_time,
                'requests_per_second': num_requests / total_time,
                'avg_latency': statistics.mean(latencies),
                'p95_latency': np.percentile(latencies, 95),
                'p99_latency': np.percentile(latencies, 99)
            }
        else:
            stats = {
                'total_requests': num_requests,
                'successful': 0,
                'failed': len(failed),
                'error': 'All requests failed'
            }
        
        return stats
    
    def cache_performance_test(self) -> Dict[str, Any]:
        """Test cache performance impact"""
        print("\n💾 Testing cache performance...")
        
        query = "test query for cache performance"
        
        # First request (cache miss)
        result1 = self.single_query_test(query, use_cache=True)
        
        # Second request (cache hit)
        result2 = self.single_query_test(query, use_cache=True)
        
        # Request without cache
        result3 = self.single_query_test(query, use_cache=False)
        
        stats = {
            'cache_miss_latency': result1['latency'],
            'cache_hit_latency': result2['latency'],
            'no_cache_latency': result3['latency'],
            'cache_speedup': result1['latency'] / result2['latency'] if result2['latency'] > 0 else 0,
            'cache_hit': result2.get('cached', False)
        }
        
        return stats
    
    def scalability_test(self, max_workers: int = 50) -> List[Dict[str, Any]]:
        """Test system scalability with increasing load"""
        print("\n📈 Running scalability test...")
        
        worker_counts = [1, 5, 10, 20, 30, 40, max_workers]
        results = []
        
        for workers in worker_counts:
            print(f"\nTesting with {workers} workers...")
            stats = self.throughput_test(
                num_requests=workers * 10,
                num_workers=workers
            )
            stats['workers'] = workers
            results.append(stats)
        
        return results
    
    def plot_results(self, scalability_results: List[Dict[str, Any]]):
        """Plot performance test results"""
        if not scalability_results:
            return
        
        workers = [r['workers'] for r in scalability_results]
        throughput = [r.get('requests_per_second', 0) for r in scalability_results]
        avg_latency = [r.get('avg_latency', 0) for r in scalability_results]
        p95_latency = [r.get('p95_latency', 0) for r in scalability_results]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # Throughput plot
        ax1.plot(workers, throughput, 'b-o')
        ax1.set_xlabel('Number of Workers')
        ax1.set_ylabel('Requests per Second')
        ax1.set_title('System Throughput')
        ax1.grid(True, alpha=0.3)
        
        # Latency plot
        ax2.plot(workers, avg_latency, 'g-o', label='Average')
        ax2.plot(workers, p95_latency, 'r-o', label='P95')
        ax2.set_xlabel('Number of Workers')
        ax2.set_ylabel('Latency (seconds)')
        ax2.set_title('Response Latency')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Save plot
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'performance_test_{timestamp}.png'
        plt.savefig(filename)
        print(f"\n📊 Performance plot saved to {filename}")
        plt.show()
    
    def generate_report(self, all_results: Dict[str, Any]):
        """Generate performance test report"""
        report = []
        report.append("\n" + "="*60)
        report.append("RAG SYSTEM PERFORMANCE TEST REPORT")
        report.append("="*60)
        report.append(f"Timestamp: {datetime.now().isoformat()}")
        report.append(f"API Endpoint: {self.base_url}")
        report.append("")
        
        # Throughput test results
        if 'throughput' in all_results:
            report.append("📊 THROUGHPUT TEST RESULTS:")
            stats = all_results['throughput']
            report.append(f"  Total Requests: {stats['total_requests']}")
            report.append(f"  Successful: {stats['successful_requests']}")
            report.append(f"  Failed: {stats['failed_requests']}")
            report.append(f"  Requests/Second: {stats['requests_per_second']:.2f}")
            report.append(f"  Avg Latency: {stats['avg_latency']:.3f}s")
            report.append(f"  P95 Latency: {stats['p95_latency']:.3f}s")
            report.append(f"  P99 Latency: {stats['p99_latency']:.3f}s")
            report.append(f"  Cache Hit Rate: {stats['cache_hit_rate']:.2%}")
            report.append("")
        
        # Cache performance results
        if 'cache' in all_results:
            report.append("💾 CACHE PERFORMANCE:")
            cache = all_results['cache']
            report.append(f"  Cache Miss Latency: {cache['cache_miss_latency']:.3f}s")
            report.append(f"  Cache Hit Latency: {cache['cache_hit_latency']:.3f}s")
            report.append(f"  No Cache Latency: {cache['no_cache_latency']:.3f}s")
            report.append(f"  Cache Speedup: {cache['cache_speedup']:.2f}x")
            report.append("")
        
        # Stress test results
        if 'stress' in all_results:
            report.append("💪 STRESS TEST RESULTS:")
            stress = all_results['stress']
            report.append(f"  Total Requests: {stress['total_requests']}")
            report.append(f"  Successful: {stress['successful']}")
            report.append(f"  Failed: {stress['failed']}")
            report.append(f"  Requests/Second: {stress.get('requests_per_second', 0):.2f}")
            report.append("")
        
        # Scalability results
        if 'scalability' in all_results:
            report.append("📈 SCALABILITY TEST RESULTS:")
            for result in all_results['scalability']:
                report.append(f"  Workers: {result['workers']}")
                report.append(f"    RPS: {result.get('requests_per_second', 0):.2f}")
                report.append(f"    Avg Latency: {result.get('avg_latency', 0):.3f}s")
            report.append("")
        
        report.append("="*60)
        
        # Print report
        report_text = "\n".join(report)
        print(report_text)
        
        # Save report
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        filename = f'performance_report_{timestamp}.txt'
        with open(filename, 'w') as f:
            f.write(report_text)
        print(f"\n📄 Report saved to {filename}")
        
        return report_text
    
    def run_all_tests(self):
        """Run complete performance test suite"""
        print("\n🔬 Starting RAG System Performance Tests")
        print("="*60)
        
        # Check if system is running
        if not self.health_check():
            print("❌ API is not responding. Please start the server first.")
            return
        
        print("✅ API is healthy")
        
        all_results = {}
        
        # 1. Cache performance test
        cache_results = self.cache_performance_test()
        all_results['cache'] = cache_results
        
        # 2. Throughput test
        throughput_results = self.throughput_test(
            num_requests=100,
            num_workers=10
        )
        all_results['throughput'] = throughput_results
        
        # 3. Stress test (async)
        stress_results = asyncio.run(
            self.stress_test_async(num_requests=200)
        )
        all_results['stress'] = stress_results
        
        # 4. Scalability test
        scalability_results = self.scalability_test(max_workers=30)
        all_results['scalability'] = scalability_results
        
        # Generate visualizations
        self.plot_results(scalability_results)
        
        # Generate report
        self.generate_report(all_results)
        
        return all_results


def main():
    """Main entry point for performance testing"""
    import argparse
    
    parser = argparse.ArgumentParser(description='RAG System Performance Testing')
    parser.add_argument('--url', default='http://localhost:8000', 
                       help='API base URL')
    parser.add_argument('--test', choices=['all', 'throughput', 'stress', 'cache', 'scalability'],
                       default='all', help='Test type to run')
    parser.add_argument('--requests', type=int, default=100,
                       help='Number of requests for throughput test')
    parser.add_argument('--workers', type=int, default=10,
                       help='Number of concurrent workers')
    
    args = parser.parse_args()
    
    tester = PerformanceTester(base_url=args.url)
    
    if args.test == 'all':
        tester.run_all_tests()
    elif args.test == 'throughput':
        results = tester.throughput_test(args.requests, args.workers)
        print(json.dumps(results, indent=2))
    elif args.test == 'stress':
        results = asyncio.run(tester.stress_test_async(args.requests))
        print(json.dumps(results, indent=2))
    elif args.test == 'cache':
        results = tester.cache_performance_test()
        print(json.dumps(results, indent=2))
    elif args.test == 'scalability':
        results = tester.scalability_test(max_workers=args.workers)
        tester.plot_results(results)
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()