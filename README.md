# EvalRAG

**Autonomous RAG Evaluation & Self-Improving Retrieval System**

EvalRAG is a closed-loop control system for RAG quality. It generates synthetic evaluation datasets, scores your RAG pipeline on three core metrics, clusters failure modes, and suggests targeted optimizations — continuously, without manual tuning.

---

## Architecture

```
Documents → Dataset Generator → Evaluation Engine → Failure Analyzer → Optimizer
                ↑                                                           ↓
                └──────────────── LangGraph Loop ────────────────────────────┘
```

**Core Modules**

| Module | Role |
|---|---|
| Dataset Generator | Synthetic QA pairs (simple, multi-hop, adversarial) via Claude |
| Evaluation Engine | Precision@K, Faithfulness, Answer Relevance via LLM judge |
| Failure Analyzer | Rule-based clustering: retrieval / ranking / chunking / hallucination |
| Optimizer | Deterministic suggestion engine (MVP) |
| Orchestrator | LangGraph loop: generate → evaluate → analyze → suggest → loop |

**Tech Stack**: FastAPI · Celery/Redis · SQLite · LlamaIndex · LangGraph · Claude API · Streamlit

---

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — set ANTHROPIC_API_KEY at minimum
```

### 3. Start services

```bash
# Terminal 1: Redis
docker run -p 6379:6379 redis:7-alpine

# Terminal 2: API
uvicorn src.main:app --reload

# Terminal 3: Celery worker
celery -A src.tasks.celery_app worker --loglevel=info --pool=solo

# Terminal 4: Dashboard (optional)
streamlit run dashboard/app.py
```

### 4. Run via CLI

```bash
export PYTHONPATH=.

# Generate dataset from documents
python -m cli.main generate --docs ./tests/fixtures/ --num-questions 20

# Evaluate (uses internal LlamaIndex pipeline)
python -m cli.main evaluate --run-id <run-id>

# Analyze failures
python -m cli.main analyze --run-id <run-id>

# Get optimization suggestions
python -m cli.main optimize --run-id <run-id>

# Full autonomous loop
python -m cli.main run-loop --docs ./tests/fixtures/ --num-questions 20 --max-iter 3

# View report
python -m cli.main report
```

### 5. Docker Compose (all-in-one)

```bash
cp .env.example .env   # fill in ANTHROPIC_API_KEY
docker compose up
```

Services:
- API: http://localhost:8000
- Docs: http://localhost:8000/docs
- Dashboard: http://localhost:8501
- Flower (task monitor): http://localhost:5555

---

## API Reference

| Endpoint | Method | Description |
|---|---|---|
| `POST /api/v1/generate-dataset` | POST | Queue dataset generation |
| `GET /api/v1/generate-dataset/{task_id}/status` | GET | Poll generation status |
| `POST /api/v1/evaluate` | POST | Queue evaluation run |
| `GET /api/v1/evaluate/{run_id}/summary` | GET | Get evaluation results |
| `POST /api/v1/evaluate/inline` | POST | Evaluate samples directly (no queue) |
| `POST /api/v1/analyze` | POST | Analyze failure clusters |
| `GET /api/v1/analyze/{run_id}` | GET | Get failure report |
| `POST /api/v1/optimize` | POST | Get optimization suggestions |
| `GET /api/v1/report` | GET | Aggregated dashboard report |
| `POST /api/v1/run-loop` | POST | Queue full autonomous loop |
| `GET /api/v1/run-loop/{task_id}/status` | GET | Poll loop status |

---

## Metrics

| Metric | Implementation | Range |
|---|---|---|
| **Retrieval Precision@K** | `|retrieved ∩ relevant| / K` | 0–1 |
| **Faithfulness** | Claude LLM judge — is answer grounded in context? | 0–1 |
| **Answer Relevance** | Claude LLM judge — does answer address the question? | 0–1 |

Failure thresholds (configurable in `.env`):
- Retrieval failure: Precision@K < 0.40
- Ranking issue: Precision@K ≥ 0.40 AND Faithfulness < 0.50
- Hallucination: Faithfulness < 0.40 AND Relevance > 0.70
- Chunking issue: High faithfulness variance (std > 0.30)

---

## Running Tests

```bash
pytest tests/ -v --cov=src --cov-report=term-missing
```

Unit tests cover: precision metric, failure analyzer rules, generator (mocked LLM).
Integration tests cover: all API endpoints with in-memory SQLite.

---

## Roadmap

- **Phase 2**: Auto-optimization engine (apply config changes automatically)
- **Phase 3**: CI/CD integration, regression testing hooks
- **Phase 4**: Multi-dataset benchmarking, optimization strategy marketplace
