# EvalRAG — Product Requirements Document

**Version:** 1.0  **Status:** MVP In Development

## 1. Core Function
A system that continuously evaluates, diagnoses, and improves RAG pipelines by generating test data, scoring outputs, identifying failure modes, and automatically tuning retrieval strategies. This is a **control system for RAG quality**, not a chatbot layer.

## 2. Problem
RAG systems fail in production due to: retrieval mismatch, context dilution, hallucinations, no ground truth datasets, and no continuous evaluation loop.

## 3. Architecture
| Module | Role |
|---|---|
| Dataset Generator | Synthetic QA pairs (simple / multi-hop / adversarial) via Claude |
| Evaluation Engine | Precision@K, Faithfulness, Answer Relevance |
| Failure Analyzer | Clusters: retrieval / ranking / chunking / hallucination |
| Optimizer | Rule-based suggestions (MVP); auto-apply in Phase 2 |
| Orchestrator | LangGraph closed-loop |

## 4. Tech Stack
FastAPI · Celery/Redis · SQLite → PostgreSQL · LlamaIndex · LangGraph · Claude API · Streamlit · Typer

## 5. MVP Scope
- [x] Dataset generator
- [x] 3-metric evaluation engine
- [x] Failure clustering
- [x] Manual optimization suggestions
- [x] CLI + Streamlit dashboard

## 6. Roadmap
- **Phase 2**: Auto-apply optimizations, multi-dataset benchmarking
- **Phase 3**: CI/CD integration, RAG regression testing
- **Phase 4**: Strategy marketplace, EU on-prem deployment

## 7. Monetization
SaaS (per volume/run) + Enterprise (on-prem, GDPR)
