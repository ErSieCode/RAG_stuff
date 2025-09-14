# RAG System - Production-Ready Implementation

Ein produktionsreifes Retrieval-Augmented Generation (RAG) System basierend auf FastAPI, PostgreSQL mit pgvector, Redis, und Ollama.

## 🏗️ Architektur

### Komponenten

- **PostgreSQL + pgvector**: Vektordatenbank für Embeddings
- **Redis**: In-Memory Cache für schnelle Antworten
- **Ollama**: Lokaler LLM-Server (Qwen2:7b)
- **SentenceTransformers**: Embedding-Modell (gbert-large)
- **FastAPI**: Hochperformante API
- **Polars**: Effiziente ETL-Pipeline
- **Langchain**: RAG-Orchestrierung

### Prozesse

1. **Offline ETL-Pipeline**: Datenverarbeitung und Embedding-Generierung
2. **Online API-Server**: Echtzeit-Anfrageverarbeitung mit Caching

## 📋 Voraussetzungen

### System-Requirements

- Python 3.9+
- PostgreSQL 14+ mit pgvector Extension
- Redis 6+
- Ollama mit Qwen2:7b Modell
- CUDA-fähige GPU (optional, aber empfohlen)
- 16GB+ RAM
- 50GB+ freier Speicherplatz

### Service-Installation

#### PostgreSQL mit pgvector

```bash
# PostgreSQL installieren
sudo apt-get update
sudo apt-get install postgresql postgresql-contrib

# pgvector Extension installieren
sudo apt-get install postgresql-14-pgvector

# Datenbank erstellen
sudo -u postgres psql
CREATE DATABASE pcat_db;
CREATE USER postgres WITH PASSWORD '1234';
GRANT ALL PRIVILEGES ON DATABASE pcat_db TO postgres;
\c pcat_db
CREATE EXTENSION vector;
\q
```

#### Redis

```bash
# Redis installieren
sudo apt-get install redis-server

# Redis starten
sudo systemctl start redis-server
sudo systemctl enable redis-server

# Testen
redis-cli ping
```

#### Ollama

```bash
# Ollama installieren
curl -fsSL https://ollama.ai/install.sh | sh

# Ollama Service starten
ollama serve

# Qwen2:7b Modell herunterladen (in neuem Terminal)
ollama pull qwen2:7b

# Modell testen
ollama run qwen2:7b "Hallo Welt"
```

## 🚀 Installation

### 1. Repository klonen

```bash
git clone <repository-url>
cd rag-system
```

### 2. Python-Umgebung einrichten

```bash
# Virtuelle Umgebung erstellen
python -m venv venv

# Aktivieren (Linux/Mac)
source venv/bin/activate

# Aktivieren (Windows)
venv\Scripts\activate

# Dependencies installieren
pip install -r requirements.txt
```

### 3. Konfiguration anpassen

```bash
# Kopiere Beispiel-Konfiguration
cp config.yaml.example config.yaml

# Bearbeite config.yaml mit deinen Einstellungen
nano config.yaml
```

Wichtige Konfigurationsparameter:

- `database.password`: PostgreSQL Passwort
- `embedding.device`: 'cuda' oder 'cpu'
- `llm.model`: Ollama Modell (z.B. 'qwen2:7b')
- `redis.host`: Redis Server (default: localhost)

### 4. System initialisieren

```bash
# Voraussetzungen prüfen
python main.py check

# Datenbank-Schema erstellen (automatisch beim ersten Start)
python -c "from database.connection import get_db_manager; get_db_manager()"
```

## 📊 ETL-Pipeline ausführen

### Alle Tabellen verarbeiten (sequentiell)

```bash
python main.py etl
```

### Parallel verarbeiten (empfohlen)

```bash
python main.py etl --parallel --workers 4
```

### Einzelne Tabelle verarbeiten

```bash
python main.py etl --table model_references
```

### ETL-Pipeline direkt ausführen

```bash
python -m etl.pipeline --parallel
```

## 🌐 API-Server starten

### Entwicklungsmodus

```bash
python main.py api
# oder
uvicorn api.server:app --reload --host 0.0.0.0 --port 8000
```

### Produktionsmodus

```bash
python main.py api
# oder mit mehr Workern
uvicorn api.server:app --workers 4 --host 0.0.0.0 --port 8000
```

## 🎯 System komplett starten

```bash
# Startet ETL und dann API
python main.py start
```

## 📡 API-Nutzung

### Health Check

```bash
curl http://localhost:8000/health
```

### Query ausführen

```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "query": "Finde alle schwarzen Stühle",
    "top_k": 5,
    "use_cache": true
  }'
```

### Python Client Beispiel

```python
import requests

# Query senden
response = requests.post(
    "http://localhost:8000/query",
    json={
        "query": "Welche Produkte gibt es in schwarz?",
        "top_k": 5,
        "use_cache": True
    }
)

result = response.json()
print(f"Antwort: {result['answer']}")
print(f"Quellen: {result['sources']}")
print(f"Verarbeitungszeit: {result['processing_time']}s")
```

### Statistiken abrufen

```bash
curl http://localhost:8000/stats
```

### Cache löschen

```bash
curl -X DELETE http://localhost:8000/cache
```

## 🧪 Testing

### Unit Tests ausführen

```bash
pytest tests/unit -v
```

### Integration Tests

```bash
pytest tests/integration -v
```

### Performance Tests

```bash
python tests/performance/load_test.py
```

## 📈 Monitoring

### System Status

```bash
python main.py status
```

### Logs überwachen

```bash
# API Logs
tail -f logs/rag_system.log

# Nur Fehler
tail -f logs/rag_system.log | grep ERROR

# JSON Logs parsen (Produktion)
tail -f logs/rag_system.log | jq '.'
```

### Metriken

Die API stellt Metriken unter `/stats` bereit:

- Anzahl der Embeddings
- Verarbeitete Tabellen
- Cache-Statistiken
- Letzte ETL-Läufe

## 🔧 Wartung

### Datenbank-Wartung

```bash
# Backup erstellen
pg_dump -U postgres -d pcat_db > backup_$(date +%Y%m%d).sql

# Vacuum und Reindex
psql -U postgres -d pcat_db -c "VACUUM ANALYZE embeddings;"
psql -U postgres -d pcat_db -c "REINDEX INDEX embeddings_vector_idx;"
```

### Cache-Wartung

```bash
# Cache-Größe prüfen
redis-cli INFO memory

# Cache leeren
redis-cli FLUSHDB

# Cache-Keys anzeigen
redis-cli KEYS "rag:*"
```

### Embeddings aktualisieren

```bash
# Einzelne Tabelle neu verarbeiten
python main.py etl --table model_references

# Alle Embeddings löschen und neu erstellen
psql -U postgres -d pcat_db -c "TRUNCATE embeddings CASCADE;"
python main.py etl --parallel
```

## 🚨 Troubleshooting

### PostgreSQL Verbindungsfehler

```bash
# PostgreSQL Status prüfen
sudo systemctl status postgresql

# Verbindung testen
psql -U postgres -d pcat_db -c "SELECT 1;"

# pg_hba.conf prüfen
sudo nano /etc/postgresql/14/main/pg_hba.conf
```

### Ollama nicht erreichbar

```bash
# Ollama Status prüfen
systemctl status ollama

# Manuell starten
ollama serve

# Modelle auflisten
ollama list
```

### Speicherprobleme

```bash
# GPU-Speicher prüfen
nvidia-smi

# CPU/RAM prüfen
htop

# Batch-Größe in config.yaml reduzieren
embedding.batch_size: 16  # statt 32
```

### Performance-Optimierung

1. **Embedding-Batch-Größe anpassen**:
   - GPU: 32-64
   - CPU: 8-16

2. **pgvector Index optimieren**:
   ```sql
   -- Mehr Listen für bessere Performance
   DROP INDEX embeddings_vector_idx;
   CREATE INDEX embeddings_vector_idx ON embeddings 
   USING ivfflat (embedding vector_cosine_ops) 
   WITH (lists = 200);
   ```

3. **Redis Cache-TTL erhöhen**:
   ```yaml
   redis.cache_ttl: 7200  # 2 Stunden
   ```

## 📝 Projekt-Struktur

```
rag-system/
├── api/
│   ├── __init__.py
│   └── server.py          # FastAPI Server
├── config/
│   ├── __init__.py
│   └── models.py          # Pydantic Konfiguration
├── database/
│   ├── __init__.py
│   └── connection.py      # PostgreSQL + pgvector
├── etl/
│   ├── __init__.py
│   └── pipeline.py        # ETL Pipeline mit Polars
├── retrieval/
│   ├── __init__.py
│   └── retriever.py       # Enhanced Retrieval
├── utils/
│   ├── __init__.py
│   └── logging.py         # Logging Konfiguration
├── tests/
│   ├── unit/
│   ├── integration/
│   └── performance/
├── logs/                   # Log-Dateien
├── config.yaml            # Hauptkonfiguration
├── requirements.txt       # Python Dependencies
├── main.py               # CLI Hauptprogramm
└── README.md             # Diese Datei
```

## 🔐 Sicherheit

### Produktions-Checkliste

- [ ] Passwörter in Umgebungsvariablen
- [ ] PostgreSQL Zugriff beschränken
- [ ] Redis Passwort setzen
- [ ] API Rate-Limiting aktivieren
- [ ] HTTPS für API aktivieren
- [ ] Logging auf WARNING in Produktion
- [ ] Sensitive Daten in Logs maskieren
- [ ] Regelmäßige Backups einrichten

### Umgebungsvariablen

```bash
export DB_PASSWORD="sicheres_passwort"
export REDIS_PASSWORD="redis_passwort"
export API_KEY="geheimer_api_schlüssel"
```

## 📚 Weiterführende Dokumentation

- [pgvector Dokumentation](https://github.com/pgvector/pgvector)
- [FastAPI Dokumentation](https://fastapi.tiangolo.com/)
- [Sentence Transformers](https://www.sbert.net/)
- [Ollama Dokumentation](https://ollama.ai/docs)
- [Langchain Dokumentation](https://python.langchain.com/)

## 🤝 Support

Bei Fragen oder Problemen:

1. Logs prüfen: `logs/rag_system.log`
2. System-Status: `python main.py status`
3. Prerequisites: `python main.py check`

## 📄 Lizenz

[Ihre Lizenz hier]