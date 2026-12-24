"""LLM client configuration using Google Gemini (free tier)."""

import os

from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()

DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")


def get_llm(temperature: float | None = None, model: str | None = None) -> ChatGoogleGenerativeAI:
    """Return a configured Gemini chat model instance."""
    api_key = os.getenv("GOOGLE_API_KEY", "").strip()
    if not api_key or api_key == "your_google_api_key_here":
        raise ValueError(
            "GOOGLE_API_KEY is missing or still set to the placeholder. "
            "Set a valid key in .env or environment variables."
        )

    kwargs: dict = {
        "model": model or DEFAULT_GEMINI_MODEL,
        "google_api_key": api_key,
    }
    if temperature is not None:
        kwargs["temperature"] = temperature

    return ChatGoogleGenerativeAI(**kwargs)


def extract_text(content: str | list) -> str:
    """Extract plain text from a LangChain message content (string or content blocks)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            block.get("text", "")
            for block in content
            if isinstance(block, dict) and block.get("type") == "text"
        ]
        return "".join(parts).strip()
    return str(content)


if __name__ == "__main__":
    llm = get_llm()
    response = llm.invoke("Reply in one short sentence: confirm you are ready to help with customer refunds.")
    print("Model:", DEFAULT_GEMINI_MODEL)
    print("Response:", response.content)
