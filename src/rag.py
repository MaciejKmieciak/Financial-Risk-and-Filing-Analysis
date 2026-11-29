import argparse
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI, RateLimitError
from pypdf import PdfReader

from src.db import replace_document_chunks, search_policy_chunks

load_dotenv()

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "gemini-embedding-001")


def get_gemini_client() -> OpenAI:
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError("Missing GEMINI_API_KEY environment variable in .env")
    return OpenAI(api_key=api_key, base_url=GEMINI_OPENAI_BASE_URL)


def extract_pdf_pages(pdf_path: Path) -> list[tuple[int, str]]:
    reader = PdfReader(str(pdf_path))
    pages: list[tuple[int, str]] = []
    for index, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        cleaned = " ".join(text.split())
        if cleaned:
            pages.append((index, cleaned))
    return pages


def chunk_text(text: str, chunk_size: int = 800, overlap: int = 150) -> list[str]:
    if not text:
        return []
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    step = max(1, chunk_size - overlap)
    while start < len(text):
        end = min(start + chunk_size, len(text))
        if end < len(text):
            space_idx = text.rfind(" ", start + step // 2, end)
            if space_idx != -1:
                end = space_idx
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap)
    return chunks


def normalize_vector(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if norm == 0.0:
        return arr.tolist()
    return (arr / norm).tolist()


def embed_texts(
    texts: list[str],
    dimensions: int = 1536,
    batch_size: int = 32,
    pause_seconds: float = 1.0,
) -> list[list[float]]:
    client = get_gemini_client()
    all_embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        for attempt in range(4):
            try:
                response = client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=batch,
                    dimensions=dimensions,
                )
                break
            except RateLimitError:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))

        for item in response.data:
            all_embeddings.append(normalize_vector(item.embedding))

        if i + batch_size < len(texts):
            time.sleep(pause_seconds)

    return all_embeddings


def ingest_directory(docs_dir: Path) -> None:
    pdf_files = sorted(docs_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {docs_dir}")
        return

    for pdf_path in pdf_files:
        pages = extract_pdf_pages(pdf_path)
        prepared_chunks: list[dict[str, Any]] = []
        for page_number, page_text in pages:
            for piece in chunk_text(page_text):
                prepared_chunks.append(
                    {
                        "page_number": page_number,
                        "chunk_text": piece,
                    }
                )

        if not prepared_chunks:
            print(f"Skipped empty document {pdf_path.name}")
            continue

        embeddings = embed_texts(
            [c["chunk_text"] for c in prepared_chunks],
            dimensions=1536,
        )
        for chunk, emb in zip(prepared_chunks, embeddings):
            chunk["embedding"] = emb

        saved = replace_document_chunks(pdf_path.name, prepared_chunks)
        print(f"Indexed {saved} chunks from {pdf_path.name}")


def retrieve_relevant_chunks(query: str, top_k: int = 5) -> list[dict[str, Any]]:
    query_embedding = embed_texts([query], dimensions=1536)[0]
    return search_policy_chunks(query_embedding=query_embedding, top_k=top_k)


def main() -> None:
    parser = argparse.ArgumentParser(description="PDF ingestion and RAG semantic search")
    parser.add_argument("--ingest", action="store_true", help="Index PDF files from the docs directory")
    parser.add_argument("--query", type=str, help="Test query for semantic search")
    parser.add_argument("--top-k", type=int, default=3, help="Number of chunks to return")
    args = parser.parse_args()

    if args.ingest:
        ingest_directory(Path("docs"))

    if args.query:
        matches = retrieve_relevant_chunks(args.query, top_k=args.top_k)
        for match in matches:
            print(
                f"[id={match['id']} | {match['document_name']} | page {match['page_number']} | "
                f"sim={match['similarity']}]\n{match['chunk_text']}\n"
            )


if __name__ == "__main__":
    main()