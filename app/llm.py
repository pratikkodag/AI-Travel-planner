from __future__ import annotations
import logging
from langchain_groq import ChatGroq
from app.config import settings

logger = logging.getLogger(__name__)


def get_groq_client() -> ChatGroq:
    """Initialize and return a Groq client with LangChain."""
    if not settings.groq_api_key:
        logger.warning("Groq API key missing")
    
    return ChatGroq(
        api_key=settings.groq_api_key,
        model=settings.groq_model,
        temperature=0.2,
    )