#!/usr/bin/env python3
"""
Main entry point for RAG System
Provides CLI for running ETL pipeline and API server
"""

import argparse
import sys
import logging
from pathlib import Path
import subprocess
import time
import signal
from typing import Optional

from config.models import get_config
from utils.logging import setup_logging
from etl.pipeline import ETLPipeline
from database.connection import get_db_manager


logger = logging.getLogger(__name__)


class RAGSystemManager:
    """Manages RAG system components"""
    
    def __init__(self):
        self.config = get_config()
        setup_logging(self.config)
        self.processes = {}
    
    def check_prerequisites(self) -> bool:
        """Check if all required services are running"""
        checks_passed = True
        
        # Check PostgreSQL
        try:
            db_manager = get_db_manager()
            with db_manager.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
            logger.info("✅ PostgreSQL is running")
        except Exception as e:
            logger.error(f"❌ PostgreSQL is not accessible: {e}")
            checks_passed = False
        
        # Check Redis (optional)
        try:
            import redis
            r = redis.Redis(
                host=self.config.redis.host,
                port=self.config.redis.port,
                db=self.config.redis.db
            )
            r.ping()
            logger.info("✅ Redis is running")
        except Exception as e:
            logger.warning(f"⚠️  Redis is not accessible (optional): {e}")
        
        # Check Ollama
        try:
            import requests
            response = requests.get(f"{self.config.llm.base_url}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get('models', [])
                model_names = [m['name'] for m in models]
                if self.config.llm.model in model_names:
                    logger.info(f"✅ Ollama is running with model {self.config.llm.model}")
                else:
                    logger.error(f"❌ Ollama model {self.config.llm.model} not found. Available: {model_names}")
                    checks_passed = False
            else:
                logger.error(f"❌ Ollama API returned status {response.status_code}")
                checks_passed = False
        except Exception as e:
            logger.error(f"❌ Ollama is not accessible: {e}")
            checks_passed = False
        
        return checks_passed
    
    def run_etl(self, table: Optional[str] = None, parallel: bool = False, workers: int = 4):
        """Run ETL pipeline"""
        logger.info("Starting ETL pipeline...")
        
        pipeline = ETLPipeline(self.config)
        
        if table:
            # Process single table
            if table in self.config.tables.priority_tables:
                stats = pipeline.process_table(
                    table,
                    is_json_table=True,
                    json_config=self.config.tables.priority_tables[table]
                )
            elif table in self.config.tables.text_columns:
                stats = pipeline.process_table(
                    table,
                    self.config.tables.text_columns[table]
                )
            else:
                logger.error(f"Table {table} not found in configuration")
                return False
            
            self._print_stats([stats])
        elif parallel:
            # Run parallel
            stats = pipeline.run_parallel(max_workers=workers)
            self._print_stats(stats)
        else:
            # Run sequential
            stats = pipeline.process_all_tables()
            self._print_stats(stats)
        
        logger.info("ETL pipeline completed")
        return True
    
    def _print_stats(self, stats_list):
        """Print ETL statistics"""
        print("\n" + "="*60)
        print("ETL Pipeline Statistics")
        print("="*60)
        
        for stats in stats_list:
            print(f"\nTable: {stats['table']}")
            print(f"  Rows processed: {stats['rows_processed']}")
            print(f"  Documents created: {stats['documents_created']}")
            print(f"  Embeddings created: {stats['embeddings_created']}")
            print(f"  Errors: {stats['errors']}")
            print(f"  Duration: {stats.get('duration', 0):.2f}s")
        
        print("\n" + "="*60)
        
        total_rows = sum(s['rows_processed'] for s in stats_list)
        total_embeddings = sum(s['embeddings_created'] for s in stats_list)
        total_errors = sum(s['errors'] for s in stats_list)
        
        print(f"Total rows processed: {total_rows}")
        print(f"Total embeddings created: {total_embeddings}")
        print(f"Total errors: {total_errors}")
        print("="*60 + "\n")
    
    def start_api(self):
        """Start API server"""
        logger.info("Starting API server...")
        
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "api.server:app",
            "--host", self.config.api.host,
            "--port", str(self.config.api.port),
            "--workers", str(self.config.api.workers),
            "--log-level", self.config.api.log_level.lower()
        ]
        
        if self.config.api.reload and not self.config.is_production():
            cmd.append("--reload")
        
        try:
            process = subprocess.Popen(cmd)
            self.processes['api'] = process
            
            logger.info(f"API server started on http://{self.config.api.host}:{self.config.api.port}")
            logger.info("Press Ctrl+C to stop")
            
            # Wait for interrupt
            process.wait()
            
        except KeyboardInterrupt:
            logger.info("Stopping API server...")
            self.stop_all()
        except Exception as e:
            logger.error(f"Failed to start API server: {e}")
            return False
        
        return True
    
    def start_all(self):
        """Start all services"""
        if not self.check_prerequisites():
            logger.error("Prerequisites check failed. Please ensure all services are running.")
            return False
        
        # Run initial ETL
        logger.info("Running initial ETL pipeline...")
        self.run_etl(parallel=True)
        
        # Start API server
        self.start_api()
        
        return True
    
    def stop_all(self):
        """Stop all managed processes"""
        for name, process in self.processes.items():
            if process.poll() is None:
                logger.info(f"Stopping {name}...")
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    logger.warning(f"Force killing {name}...")
                    process.kill()
    
    def print_status(self):
        """Print system status"""
        print("\n" + "="*60)
        print("RAG System Status")
        print("="*60)
        
        # Database status
        try:
            db_manager = get_db_manager()
            with db_manager.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT COUNT(*) FROM embeddings")
                    total_embeddings = cur.fetchone()[0]
                    
                    cur.execute("""
                        SELECT source_table, COUNT(*) 
                        FROM embeddings 
                        GROUP BY source_table
                    """)
                    table_counts = cur.fetchall()
            
            print(f"\n📊 Database:")
            print(f"  Total embeddings: {total_embeddings}")
            for table, count in table_counts:
                print(f"    {table}: {count}")
        except Exception as e:
            print(f"\n❌ Database error: {e}")
        
        # Service status
        print(f"\n🔧 Services:")
        print(f"  PostgreSQL: {'✅ Running' if self._check_postgres() else '❌ Not running'}")
        print(f"  Redis: {'✅ Running' if self._check_redis() else '⚠️ Not running (optional)'}")
        print(f"  Ollama: {'✅ Running' if self._check_ollama() else '❌ Not running'}")
        
        # Configuration
        print(f"\n⚙️ Configuration:")
        print(f"  Environment: {self.config.environment}")
        print(f"  Embedding model: {self.config.embedding.model_name}")
        print(f"  LLM model: {self.config.llm.model}")
        print(f"  API endpoint: http://{self.config.api.host}:{self.config.api.port}")
        
        print("="*60 + "\n")
    
    def _check_postgres(self) -> bool:
        try:
            db_manager = get_db_manager()
            with db_manager.get_connection() as conn:
                with conn.cursor() as cur:
                    cur.execute("SELECT 1")
            return True
        except:
            return False
    
    def _check_redis(self) -> bool:
        try:
            import redis
            r = redis.Redis(host=self.config.redis.host, port=self.config.redis.port)
            r.ping()
            return True
        except:
            return False
    
    def _check_ollama(self) -> bool:
        try:
            import requests
            response = requests.get(f"{self.config.llm.base_url}/api/tags", timeout=5)
            return response.status_code == 200
        except:
            return False


def main():
    """Main CLI entry point"""
    parser = argparse.ArgumentParser(
        description='RAG System Management CLI',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    subparsers = parser.add_subparsers(dest='command', help='Commands')
    
    # ETL command
    etl_parser = subparsers.add_parser('etl', help='Run ETL pipeline')
    etl_parser.add_argument('--table', type=str, help='Process specific table only')
    etl_parser.add_argument('--parallel', action='store_true', help='Run in parallel mode')
    etl_parser.add_argument('--workers', type=int, default=4, help='Number of parallel workers')
    
    # API command
    api_parser = subparsers.add_parser('api', help='Start API server')
    
    # Start command (run everything)
    start_parser = subparsers.add_parser('start', help='Start complete system')
    
    # Status command
    status_parser = subparsers.add_parser('status', help='Show system status')
    
    # Check command
    check_parser = subparsers.add_parser('check', help='Check prerequisites')
    
    args = parser.parse_args()
    
    if not args.command:
        parser.print_help()
        return
    
    manager = RAGSystemManager()
    
    if args.command == 'etl':
        success = manager.run_etl(
            table=args.table,
            parallel=args.parallel,
            workers=args.workers
        )
        sys.exit(0 if success else 1)
    
    elif args.command == 'api':
        success = manager.start_api()
        sys.exit(0 if success else 1)
    
    elif args.command == 'start':
        success = manager.start_all()
        sys.exit(0 if success else 1)
    
    elif args.command == 'status':
        manager.print_status()
    
    elif args.command == 'check':
        success = manager.check_prerequisites()
        sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()