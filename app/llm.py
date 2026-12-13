"""Chat and embedding models: an open-source model through Ollama, or the OpenAI API."""

from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel

from app.config import Provider, Settings


def chat_model(settings: Settings, provider: Provider) -> BaseChatModel:
    if provider == "openai":
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.openai_chat_model,
            api_key=settings.openai_api_key,
            temperature=settings.temperature,
        )
    from langchain_ollama import ChatOllama

    return ChatOllama(
        model=settings.ollama_chat_model,
        base_url=settings.ollama_base_url,
        temperature=settings.temperature,
    )


def embedding_model(settings: Settings) -> Embeddings:
    if settings.embedding_provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(model=settings.openai_embedding_model, api_key=settings.openai_api_key)
    from langchain_ollama import OllamaEmbeddings

    return OllamaEmbeddings(model=settings.ollama_embedding_model, base_url=settings.ollama_base_url)
