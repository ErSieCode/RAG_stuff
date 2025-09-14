#!/bin/bash

# RAG System Setup Script
# Automated installation and configuration

set -e

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# Configuration
PYTHON_VERSION="3.9"
POSTGRES_VERSION="14"
PROJECT_DIR=$(pwd)
VENV_DIR="venv"

# Functions
print_success() {
    echo -e "${GREEN}✓${NC} $1"
}

print_error() {
    echo -e "${RED}✗${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}⚠${NC} $1"
}

print_header() {
    echo ""
    echo "========================================="
    echo " $1"
    echo "========================================="
    echo ""
}

check_command() {
    if command -v $1 &> /dev/null; then
        print_success "$1 is installed"
        return 0
    else
        print_error "$1 is not installed"
        return 1
    fi
}

# Main setup process
print_header "RAG System Setup"

# 1. Check system requirements
print_header "Checking System Requirements"

# Check Python
if check_command python3; then
    PYTHON_VERSION_INSTALLED=$(python3 --version | cut -d' ' -f2 | cut -d'.' -f1,2)
    echo "  Python version: $PYTHON_VERSION_INSTALLED"
else
    print_error "Python 3 is required"
    exit 1
fi

# Check PostgreSQL
if check_command psql; then
    POSTGRES_VERSION_INSTALLED=$(psql --version | cut -d' ' -f3 | cut -d'.' -f1)
    echo "  PostgreSQL version: $POSTGRES_VERSION_INSTALLED"
else
    print_warning "PostgreSQL not found. Please install PostgreSQL $POSTGRES_VERSION+"
    echo "  Run: sudo apt-get install postgresql postgresql-contrib"
fi

# Check Redis
if check_command redis-cli; then
    REDIS_VERSION=$(redis-cli --version | cut -d' ' -f2)
    echo "  Redis version: $REDIS_VERSION"
else
    print_warning "Redis not found. Redis is optional but recommended for caching"
    echo "  Run: sudo apt-get install redis-server"
fi

# Check Ollama
if check_command ollama; then
    print_success "Ollama is installed"
else
    print_warning "Ollama not found. Installing Ollama..."
    read -p "Install Ollama now? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        curl -fsSL https://ollama.ai/install.sh | sh
        print_success "Ollama installed"
    fi
fi

# Check CUDA (optional)
if command -v nvidia-smi &> /dev/null; then
    print_success "NVIDIA GPU detected"
    nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
else
    print_warning "No NVIDIA GPU detected. Will use CPU for embeddings"
fi

# 2. Setup Python environment
print_header "Setting up Python Environment"

# Create virtual environment
if [ ! -d "$VENV_DIR" ]; then
    echo "Creating virtual environment..."
    python3 -m venv $VENV_DIR
    print_success "Virtual environment created"
else
    print_success "Virtual environment already exists"
fi

# Activate virtual environment
source $VENV_DIR/bin/activate
print_success "Virtual environment activated"

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip setuptools wheel > /dev/null 2>&1
print_success "pip upgraded"

# 3. Install Python dependencies
print_header "Installing Python Dependencies"

if [ -f "requirements.txt" ]; then
    echo "Installing requirements..."
    pip install -r requirements.txt
    print_success "Python dependencies installed"
else
    print_error "requirements.txt not found"
    exit 1
fi

# 4. Setup PostgreSQL
print_header "Setting up PostgreSQL"

if check_command psql; then
    read -p "Setup PostgreSQL database? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        # Check if database exists
        if sudo -u postgres psql -lqt | cut -d \| -f 1 | grep -qw pcat_db; then
            print_warning "Database 'pcat_db' already exists"
        else
            echo "Creating database..."
            sudo -u postgres psql <<EOF
CREATE DATABASE pcat_db;
CREATE USER rag_user WITH PASSWORD '1234';
GRANT ALL PRIVILEGES ON DATABASE pcat_db TO rag_user;
\c pcat_db
CREATE EXTENSION IF NOT EXISTS vector;
EOF
            print_success "Database created with pgvector extension"
        fi
    fi
fi

# 5. Setup configuration
print_header "Setting up Configuration"

if [ ! -f "config.yaml" ]; then
    if [ -f "config.yaml.example" ]; then
        cp config.yaml.example config.yaml
        print_success "config.yaml created from example"
    else
        # Create default config
        cat > config.yaml <<EOF
database:
  host: localhost
  port: 5432
  dbname: pcat_db
  user: postgres
  password: 1234
  pool_size: 10
  max_overflow: 20
  echo: false

embedding:
  model_name: sentence-transformers/gbert-large
  device: cpu
  batch_size: 32
  max_sequence_length: 512
  normalize_embeddings: true
  show_progress_bar: true

vector_db:
  embedding_dimension: 1024
  similarity_metric: cosine
  index_type: ivfflat
  lists: 100
  probes: 10

llm:
  base_url: http://localhost:11434
  model: qwen2:7b
  temperature: 0.7
  max_tokens: 2048
  timeout: 60
  stream: false

redis:
  host: localhost
  port: 6379
  db: 0
  password: null
  decode_responses: true
  socket_timeout: 5
  connection_pool_kwargs:
    max_connections: 50
  cache_ttl: 3600

environment: development
debug: false
EOF
        print_success "Default config.yaml created"
    fi
    
    # Check if CUDA is available and update config
    if command -v nvidia-smi &> /dev/null; then
        sed -i 's/device: cpu/device: cuda/' config.yaml
        print_success "Updated config to use CUDA"
    fi
else
    print_success "config.yaml already exists"
fi

# 6. Create necessary directories
print_header "Creating Project Directories"

mkdir -p logs
mkdir -p data
mkdir -p tests/unit
mkdir -p tests/integration
mkdir -p tests/performance

print_success "Project directories created"

# 7. Download Ollama model
print_header "Setting up Ollama Model"

if check_command ollama; then
    # Check if Ollama is running
    if ! pgrep -x "ollama" > /dev/null; then
        print_warning "Starting Ollama service..."
        ollama serve > /dev/null 2>&1 &
        sleep 5
    fi
    
    # Check if model exists
    if ollama list | grep -q "qwen2:7b"; then
        print_success "Model qwen2:7b already installed"
    else
        echo "Downloading qwen2:7b model (this may take a while)..."
        ollama pull qwen2:7b
        print_success "Model qwen2:7b downloaded"
    fi
fi

# 8. Initialize database schema
print_header "Initializing Database Schema"

python3 -c "
from database.connection import get_db_manager
try:
    db = get_db_manager()
    print('Database schema initialized')
except Exception as e:
    print(f'Database initialization failed: {e}')
" || print_warning "Could not initialize database schema. Please check your database configuration."

# 9. Run system check
print_header "Running System Check"

python3 main.py check || print_warning "System check failed. Please review the errors above."

# 10. Create systemd services (optional)
print_header "Systemd Service Setup (Optional)"

read -p "Create systemd services for production deployment? (y/n) " -n 1 -r
echo
if [[ $REPLY =~ ^[Yy]$ ]]; then
    # Create RAG API service
    sudo tee /etc/systemd/system/rag-api.service > /dev/null <<EOF
[Unit]
Description=RAG System API Server
After=network.target postgresql.service redis.service

[Service]
Type=simple
User=$USER
WorkingDirectory=$PROJECT_DIR
Environment="PATH=$PROJECT_DIR/$VENV_DIR/bin"
ExecStart=$PROJECT_DIR/$VENV_DIR/bin/python main.py api
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
EOF

    # Create RAG ETL timer
    sudo tee /etc/systemd/system/rag-etl.service > /dev/null <<EOF
[Unit]
Description=RAG System ETL Pipeline

[Service]
Type=oneshot
User=$USER
WorkingDirectory=$PROJECT_DIR
Environment="PATH=$PROJECT_DIR/$VENV_DIR/bin"
ExecStart=$PROJECT_DIR/$VENV_DIR/bin/python main.py etl --parallel
EOF

    sudo tee /etc/systemd/system/rag-etl.timer > /dev/null <<EOF
[Unit]
Description=Run RAG ETL Pipeline daily
Requires=rag-etl.service

[Timer]
OnCalendar=daily
Persistent=true

[Install]
WantedBy=timers.target
EOF

    sudo systemctl daemon-reload
    print_success "Systemd services created"
    echo "  To enable services:"
    echo "    sudo systemctl enable rag-api.service"
    echo "    sudo systemctl enable rag-etl.timer"
    echo "  To start services:"
    echo "    sudo systemctl start rag-api.service"
    echo "    sudo systemctl start rag-etl.timer"
fi

# Summary
print_header "Setup Complete!"

echo "Next steps:"
echo ""
echo "1. Review and adjust config.yaml as needed"
echo "2. Run initial ETL pipeline:"
echo "   python main.py etl --parallel"
echo ""
echo "3. Start the API server:"
echo "   python main.py api"
echo ""
echo "4. Or start everything at once:"
echo "   python main.py start"
echo ""
echo "5. Check system status:"
echo "   python main.py status"
echo ""
echo "API will be available at: http://localhost:8000"
echo "Documentation at: http://localhost:8000/docs"
echo ""

print_success "Setup completed successfully!"