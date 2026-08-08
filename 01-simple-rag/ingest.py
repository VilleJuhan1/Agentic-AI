"""
Document ingestion — loads files from ./docs, chunks them, and stores
embeddings in pgvector.

Usage:
    python ingest.py                     # ingest all files in ./docs
    python ingest.py path/to/file.txt    # ingest a single file
"""
import sys
import os
from pathlib import Path

from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_postgres.vectorstores import PGVector
from rich.console import Console
from rich.progress import Progress

import config

console = Console()

DOCS_DIR = Path(__file__).parent / "docs"


def get_embeddings() -> OllamaEmbeddings:
    """Initialise the Ollama embedding model."""
    return OllamaEmbeddings(
        model=config.EMBEDDING_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )


def get_vector_store(embeddings: OllamaEmbeddings) -> PGVector:
    """Connect to (or create) the pgvector collection."""
    return PGVector(
        embeddings=embeddings,
        collection_name=config.COLLECTION_NAME,
        connection=config.DATABASE_URL,
        use_jsonb=True,
    )


def load_documents(path: str | None = None):
    """Load documents from a file or the default docs/ directory."""
    if path and os.path.isfile(path):
        console.print(f"[cyan]Loading single file:[/] {path}")
        loader = TextLoader(path, encoding="utf-8")
        return loader.load()

    if not DOCS_DIR.exists():
        DOCS_DIR.mkdir(parents=True, exist_ok=True)
        console.print(
            f"[yellow]Created empty docs directory:[/] {DOCS_DIR}\n"
            "  → Place .txt or .md files there and re-run this script."
        )
        sys.exit(0)

    console.print(f"[cyan]Loading documents from:[/] {DOCS_DIR}")
    loader = DirectoryLoader(
        str(DOCS_DIR),
        glob="**/*.*",
        loader_cls=TextLoader,
        loader_kwargs={"encoding": "utf-8"},
        show_progress=True,
    )
    docs = loader.load()

    if not docs:
        console.print("[yellow]No documents found in docs/ — nothing to ingest.")
        sys.exit(0)

    return docs


def ingest(path: str | None = None) -> int:
    """Full ingestion pipeline. Returns number of chunks stored."""
    # 1. Load
    documents = load_documents(path)
    console.print(f"  [green]✓[/] Loaded {len(documents)} document(s)")

    # 2. Split
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    console.print(f"  [green]✓[/] Split into {len(chunks)} chunk(s)")

    # 3. Embed & store
    embeddings = get_embeddings()
    vector_store = get_vector_store(embeddings)

    with Progress() as progress:
        task = progress.add_task("[cyan]Embedding & storing…", total=len(chunks))
        batch_size = 50
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]
            vector_store.add_documents(batch)
            progress.advance(task, len(batch))

    console.print(f"  [green]✓[/] Stored {len(chunks)} chunks in pgvector")
    return len(chunks)


if __name__ == "__main__":
    file_arg = sys.argv[1] if len(sys.argv) > 1 else None
    console.rule("[bold magenta]Document Ingestion[/]")
    total = ingest(file_arg)
    console.rule(f"[bold green]Done — {total} chunks ingested[/]")
