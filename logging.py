"""
Centralized logging configuration for the RAG system
"""

import logging
import logging.handlers
import sys
from pathlib import Path
from typing import Optional
import json
from datetime import datetime

from config.models import get_config


class JSONFormatter(logging.Formatter):
    """JSON formatter for structured logging"""
    
    def format(self, record):
        log_obj = {
            'timestamp': datetime.utcnow().isoformat(),
            'level': record.levelname,
            'logger': record.name,
            'message': record.getMessage(),
            'module': record.module,
            'function': record.funcName,
            'line': record.lineno
        }
        
        if hasattr(record, 'extra_data'):
            log_obj['extra'] = record.extra_data
        
        if record.exc_info:
            log_obj['exception'] = self.formatException(record.exc_info)
        
        return json.dumps(log_obj)


class ColoredFormatter(logging.Formatter):
    """Colored formatter for console output"""
    
    COLORS = {
        'DEBUG': '\033[36m',    # Cyan
        'INFO': '\033[32m',     # Green
        'WARNING': '\033[33m',  # Yellow
        'ERROR': '\033[31m',    # Red
        'CRITICAL': '\033[35m'  # Magenta
    }
    RESET = '\033[0m'
    
    def format(self, record):
        log_color = self.COLORS.get(record.levelname, self.RESET)
        record.levelname = f"{log_color}{record.levelname}{self.RESET}"
        return super().format(record)


def setup_logging(config=None, log_file: Optional[str] = None):
    """
    Setup logging configuration for the entire application
    
    Args:
        config: Configuration object
        log_file: Optional override for log file path
    """
    if config is None:
        config = get_config()
    
    # Create logs directory if it doesn't exist
    log_file = log_file or config.logging.file
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Root logger configuration
    root_logger = logging.getLogger()
    root_logger.setLevel(getattr(logging, config.logging.level))
    
    # Remove existing handlers
    root_logger.handlers = []
    
    # File handler with rotation
    if config.is_production():
        # Use JSON formatter in production
        file_formatter = JSONFormatter()
    else:
        # Use standard formatter in development
        file_formatter = logging.Formatter(config.logging.format)
    
    file_handler = logging.handlers.RotatingFileHandler(
        log_file,
        maxBytes=config.logging.max_bytes,
        backupCount=config.logging.backup_count
    )
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)
    
    # Console handler
    if config.logging.console_output:
        console_handler = logging.StreamHandler(sys.stdout)
        
        if config.is_production():
            console_formatter = logging.Formatter(config.logging.format)
        else:
            # Use colored formatter in development
            console_formatter = ColoredFormatter(config.logging.format)
        
        console_handler.setFormatter(console_formatter)
        root_logger.addHandler(console_handler)
    
    # Set specific log levels for libraries
    logging.getLogger('urllib3').setLevel(logging.WARNING)
    logging.getLogger('sentence_transformers').setLevel(logging.WARNING)
    logging.getLogger('transformers').setLevel(logging.WARNING)
    
    # Log initial message
    root_logger.info(f"Logging initialized - Level: {config.logging.level}, Environment: {config.environment}")


class LoggerAdapter(logging.LoggerAdapter):
    """Logger adapter for adding context to log messages"""
    
    def process(self, msg, kwargs):
        # Add any extra context
        if 'extra' not in kwargs:
            kwargs['extra'] = {}
        
        # Add request ID if available
        if hasattr(self, 'request_id'):
            kwargs['extra']['request_id'] = self.request_id
        
        return msg, kwargs


def get_logger(name: str, **context) -> LoggerAdapter:
    """
    Get a logger with optional context
    
    Args:
        name: Logger name
        **context: Additional context to add to all log messages
    
    Returns:
        LoggerAdapter with context
    """
    logger = logging.getLogger(name)
    return LoggerAdapter(logger, context)


class PerformanceLogger:
    """Context manager for logging performance metrics"""
    
    def __init__(self, logger: logging.Logger, operation: str):
        self.logger = logger
        self.operation = operation
        self.start_time = None
    
    def __enter__(self):
        self.start_time = datetime.utcnow()
        self.logger.debug(f"Starting {self.operation}")
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        duration = (datetime.utcnow() - self.start_time).total_seconds()
        
        if exc_type is None:
            self.logger.info(
                f"Completed {self.operation}",
                extra={'extra_data': {'duration_seconds': duration}}
            )
        else:
            self.logger.error(
                f"Failed {self.operation}",
                extra={'extra_data': {
                    'duration_seconds': duration,
                    'error': str(exc_val)
                }}
            )


# Initialize logging on module import
setup_logging()