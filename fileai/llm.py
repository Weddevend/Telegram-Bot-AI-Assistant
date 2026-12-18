"""Connection to the language model. The provider follows from MODEL_NAME:

    gemini-...            Google Gemini    GEMINI_API_KEY
    claude-...            Anthropic        ANTHROPIC_API_KEY
    anything else         OpenRouter       OPENROUTER_API_KEY   (or another OpenAI-compatible LLM_BASE_URL)
"""
import os

from langchain_core.exceptions import (ModelAPIError, ModelAuthenticationError, ModelPermissionDeniedError,
                                       ModelRateLimitError)
from langchain_core.rate_limiters import InMemoryRateLimiter
from openai import APIConnectionError, AuthenticationError, InternalServerError, PermissionDeniedError, RateLimitError

OPENROUTER = 'https://openrouter.ai/api/v1'
KEYS = {'gemini': 'GEMINI_API_KEY', 'anthropic': 'ANTHROPIC_API_KEY', 'openai': 'OPENROUTER_API_KEY'}

# The same errors have different classes in the LangChain packages and in the OpenAI client.
RATE_LIMIT = (ModelRateLimitError, RateLimitError)
TEMPORARY = (*RATE_LIMIT, ModelAPIError, APIConnectionError, InternalServerError)
NO_ACCESS = (ModelAuthenticationError, ModelPermissionDeniedError, AuthenticationError, PermissionDeniedError)


def provider(model: str) -> str:
    if os.getenv('LLM_BASE_URL'):
        return 'openai'
    # OpenRouter names always contain a slash: google/gemini-..., anthropic/claude-...
    return 'gemini' if model.startswith('gemini-') else 'anthropic' if model.startswith('claude-') else 'openai'


def api_key(model: str) -> str:
    """Key for this model from the environment, or ValueError with the name of the missing variable."""
    name = KEYS[provider(model)]
    key = os.getenv(name, '').strip()
    if not key:
        raise ValueError(f'Set {name} in .env: MODEL_NAME={model} needs it.')
    return key


def make_llm(settings, timeout=180, max_retries=3, wrap=lambda chat: chat):
    """LLM_RPM limits the number of requests per minute. `wrap` can extend the chat class."""
    rpm = float(os.getenv('LLM_RPM') or 0)
    limiter = InMemoryRateLimiter(requests_per_second=rpm / 60, max_bucket_size=1) if rpm > 0 else None
    common = {'model': settings.model, 'timeout': timeout, 'rate_limiter': limiter}
    kind = provider(settings.model)
    if kind == 'gemini':
        from langchain_google_genai import ChatGoogleGenerativeAI
        # Google advises the default temperature for Gemini 3 and newer. It counts attempts, not retries.
        return wrap(ChatGoogleGenerativeAI)(google_api_key=settings.api_key, max_output_tokens=8000,
                                            max_retries=max_retries + 1, **common)
    if kind == 'anthropic':
        from langchain_anthropic import ChatAnthropic
        # Claude 5.5 rejects a custom temperature.
        return wrap(ChatAnthropic)(anthropic_api_key=settings.api_key, max_tokens=8000,
                                   max_retries=max_retries, **common)
    from langchain_openai import ChatOpenAI
    base_url = os.getenv('LLM_BASE_URL') or OPENROUTER
    extra = {'provider': {'require_parameters': True}} if base_url == OPENROUTER else None
    return wrap(ChatOpenAI)(api_key=settings.api_key, base_url=base_url, temperature=0, max_tokens=8000,
                            max_retries=max_retries, extra_body=extra, **common)
