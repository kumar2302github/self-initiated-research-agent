from langchain_groq import ChatGroq
from app.config import settings


def get_llm() -> ChatGroq:
    """Initialize and return a ChatGroq LLM instance."""
    return ChatGroq(
        api_key=settings.GROQ_API_KEY,
        model_name=settings.LLM_MODEL_NAME,
        temperature=settings.LLM_TEMPERATURE,
        max_tokens=settings.LLM_MAX_TOKENS,
        timeout=settings.LLM_TIMEOUT,
    )


llm = get_llm()
