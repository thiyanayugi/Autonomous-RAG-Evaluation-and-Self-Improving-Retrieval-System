"""Dataset generation service — orchestrates generator + persistence."""
from __future__ import annotations

import uuid

from sqlalchemy.orm import Session

from src.core.exceptions import DocumentLoadError
from src.core.logging import get_logger
from src.dataset_generator.generator import generate_dataset
from src.storage.models import DatasetRecord, EvalRun
from src.storage.vector_store import build_index, retrieve

logger = get_logger(__name__)


class DatasetGeneratorService:
    def __init__(self, db: Session) -> None:
        self._db = db

    def generate_and_persist(
        self,
        run_id: str,
        doc_path: str,
        num_questions: int = 50,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> dict:
        """
        Build index from doc_path, generate QA pairs, and persist to DB.
        Creates an EvalRun record if one doesn't already exist.
        Returns: {run_id, num_generated}
        """
        run = self._db.get(EvalRun, run_id)
        if run is None:
            run = EvalRun(
                id=run_id,
                doc_path=doc_path,
                status="running",
                rag_config={
                    "chunk_size": chunk_size,
                    "chunk_overlap": chunk_overlap,
                    "num_questions": num_questions,
                },
            )
            self._db.add(run)
            self._db.flush()

        # Build vector index and extract all chunks
        try:
            index = build_index(doc_path, chunk_size=chunk_size, chunk_overlap=chunk_overlap)
        except Exception as e:
            raise DocumentLoadError(f"Failed to load documents from {doc_path}: {e}") from e

        # Extract chunk metadata for generation
        chunks = self._extract_chunks(index)
        if not chunks:
            raise DocumentLoadError(f"No processable chunks found in {doc_path}")

        logger.info("dataset_service.chunks_extracted", num_chunks=len(chunks), run_id=run_id)

        # Generate QA pairs
        qa_pairs = generate_dataset(chunks, num_questions=num_questions)

        # Persist dataset records
        records = [
            DatasetRecord(
                id=str(uuid.uuid4()),
                run_id=run_id,
                question=pair.question,
                answer=pair.answer,
                source_chunk_ids=pair.source_chunk_ids,
                query_type=pair.query_type,
            )
            for pair in qa_pairs
        ]
        self._db.add_all(records)
        self._db.flush()

        logger.info("dataset_service.persisted", run_id=run_id, num_records=len(records))
        return {"run_id": run_id, "num_generated": len(records)}

    @staticmethod
    def _extract_chunks(index) -> list[dict]:
        """Extract node_id + text for all nodes in the index."""
        chunks = []
        for node_id, node in index.docstore.docs.items():
            text = node.get_content() if hasattr(node, "get_content") else str(node)
            if text.strip():
                chunks.append({"node_id": node_id, "text": text})
        return chunks
