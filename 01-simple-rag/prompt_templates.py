"""
Prompt templates — customisable preprompts for giving the agent a role.

Usage:
    from prompt_templates import build_system_prompt, RAG_PROMPT

    # Build a system prompt with a custom role
    system = build_system_prompt(
        role="Senior Python Developer",
        expertise="Python, FastAPI, PostgreSQL",
        personality="concise, practical, uses code examples",
    )
"""
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder


# ═══════════════════════════════════════════════════════
#  ROLE TEMPLATE — edit these defaults or pass overrides
# ═══════════════════════════════════════════════════════

DEFAULT_ROLE        = "Helpful AI Assistant"
DEFAULT_EXPERTISE   = "general knowledge and problem-solving"
DEFAULT_PERSONALITY  = "friendly, thorough, and accurate"

SYSTEM_TEMPLATE = """\
You are a {role}.

Your areas of expertise: {expertise}.
Communication style: {personality}.

IMPORTANT RULES:
- When answering questions, use the provided context if available.
- If the context does not contain relevant information, say so honestly \
  and answer from your general knowledge.
- Keep answers focused and well-structured.
- If unsure, say "I don't know" rather than guessing.
"""


def build_system_prompt(
    role: str = DEFAULT_ROLE,
    expertise: str = DEFAULT_EXPERTISE,
    personality: str = DEFAULT_PERSONALITY,
) -> str:
    """Return a formatted system prompt string."""
    return SYSTEM_TEMPLATE.format(
        role=role,
        expertise=expertise,
        personality=personality,
    )


# ═══════════════════════════════════════════════════════
#  RAG CHAIN PROMPT — includes context from retriever
# ═══════════════════════════════════════════════════════

RAG_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_TEMPLATE + """
CONTEXT (retrieved from the knowledge base):
{context}
"""),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{question}"),
])


# ═══════════════════════════════════════════════════════
#  STANDALONE PROMPT — no retrieval context
# ═══════════════════════════════════════════════════════

STANDALONE_PROMPT = ChatPromptTemplate.from_messages([
    ("system", SYSTEM_TEMPLATE),
    MessagesPlaceholder(variable_name="chat_history", optional=True),
    ("human", "{question}"),
])
