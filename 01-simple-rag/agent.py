"""
Simple Agentic RAG — interactive terminal loop.

Features:
  • Retrieval-augmented generation via pgvector + Ollama
  • Customisable agent role via preprompt template
  • Conversation memory within the session
  • Graceful exit with 'exit' or 'quit'

Usage:
    python agent.py                                          # default role
    python agent.py --role "Data Engineer" \
                    --expertise "SQL, dbt, Airflow" \
                    --personality "precise and detail-oriented"
"""
import argparse

from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_postgres.vectorstores import PGVector
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_core.messages import HumanMessage, AIMessage
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel

import config
from prompt_templates import (
    RAG_PROMPT,
    STANDALONE_PROMPT,
    build_system_prompt,
    DEFAULT_ROLE,
    DEFAULT_EXPERTISE,
    DEFAULT_PERSONALITY,
)

console = Console()

EXIT_COMMANDS = {"exit", "quit"}


# ── Setup helpers ───────────────────────────────────────

def create_llm() -> ChatOllama:
    """Instantiate the Ollama chat model."""
    return ChatOllama(
        model=config.LLM_MODEL,
        base_url=config.OLLAMA_BASE_URL,
        temperature=0.3,
    )


def create_vector_store() -> PGVector:
    """Connect to the pgvector store."""
    embeddings = OllamaEmbeddings(
        model=config.EMBEDDING_MODEL,
        base_url=config.OLLAMA_BASE_URL,
    )
    return PGVector(
        embeddings=embeddings,
        collection_name=config.COLLECTION_NAME,
        connection=config.DATABASE_URL,
        use_jsonb=True,
    )


def format_docs(docs) -> str:
    """Concatenate retrieved document contents."""
    if not docs:
        return "No relevant context found in the knowledge base."
    return "\n\n---\n\n".join(
        f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
        for d in docs
    )


# ── Chain builders ──────────────────────────────────────

def build_rag_chain(llm, retriever, role_kwargs: dict):
    """Build the RAG chain (retriever → prompt → LLM → parse)."""
    return (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough(),
            "chat_history": lambda _: [],  # placeholder; we inject per-call
            **role_kwargs,
        }
        | RAG_PROMPT
        | llm
        | StrOutputParser()
    )


def build_standalone_chain(llm, role_kwargs: dict):
    """Fallback chain when no documents are ingested."""
    return (
        {
            "question": RunnablePassthrough(),
            "chat_history": lambda _: [],
            **role_kwargs,
        }
        | STANDALONE_PROMPT
        | llm
        | StrOutputParser()
    )


# ── Main loop ──────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Simple Agentic RAG")
    parser.add_argument("--role",        default=DEFAULT_ROLE,        help="Agent role")
    parser.add_argument("--expertise",   default=DEFAULT_EXPERTISE,   help="Areas of expertise")
    parser.add_argument("--personality", default=DEFAULT_PERSONALITY,  help="Communication style")
    args = parser.parse_args()

    role_kwargs = {
        "role":        lambda _: args.role,
        "expertise":   lambda _: args.expertise,
        "personality": lambda _: args.personality,
    }

    # ── Banner ──────────────────────────────────────────
    console.print()
    console.print(
        Panel.fit(
            f"[bold cyan]Simple Agentic RAG[/]\n\n"
            f"[dim]Model:[/]       {config.LLM_MODEL}\n"
            f"[dim]Embeddings:[/]  {config.EMBEDDING_MODEL}\n"
            f"[dim]Role:[/]        {args.role}\n"
            f"[dim]Expertise:[/]   {args.expertise}\n"
            f"[dim]Style:[/]       {args.personality}",
            border_style="bright_magenta",
            padding=(1, 2),
        )
    )
    console.print("[dim]Type 'exit' or 'quit' to end the session.[/]\n")

    # ── Initialise components ───────────────────────────
    llm = create_llm()

    try:
        vector_store = create_vector_store()
        retriever = vector_store.as_retriever(search_kwargs={"k": 4})
        chain = build_rag_chain(llm, retriever, role_kwargs)
        mode = "RAG"
    except Exception as e:
        console.print(f"[yellow]⚠  Could not connect to pgvector:[/] {e}")
        console.print("[yellow]   Falling back to standalone mode (no retrieval).[/]\n")
        chain = build_standalone_chain(llm, role_kwargs)
        mode = "Standalone"

    console.print(f"[dim]Mode: {mode}[/]\n")

    chat_history: list = []

    # ── Conversation loop ───────────────────────────────
    while True:
        try:
            user_input = console.input("[bold green]You → [/]").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Session ended.[/]")
            break

        if not user_input:
            continue

        if user_input.lower() in EXIT_COMMANDS:
            console.print("[dim]Goodbye![/]")
            break

        # ── Invoke the chain ────────────────────────────
        with console.status("[cyan]Thinking…[/]", spinner="dots"):
            try:
                response = chain.invoke(user_input)
            except Exception as e:
                console.print(f"\n[red]Error:[/] {e}\n")
                continue

        # ── Display response ────────────────────────────
        console.print()
        console.print(
            Panel(
                Markdown(response),
                title="[bold cyan]Agent[/]",
                border_style="cyan",
                padding=(1, 2),
            )
        )
        console.print()

        # ── Update history ──────────────────────────────
        chat_history.append(HumanMessage(content=user_input))
        chat_history.append(AIMessage(content=response))


if __name__ == "__main__":
    main()
