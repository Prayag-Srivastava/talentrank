"""
LLM initialization with retry logic and rate limiting.
"""

import time
from langchain.chat_models import init_chat_model
from src.config import (
    DEFAULT_MODEL,
    PARSING_TEMPERATURE,
    ANALYSIS_TEMPERATURE,
    CREATIVE_TEMPERATURE,
    DEFAULT_MAX_TOKENS,
)

# Define models
HEAVY_MODEL = "groq:llama-3.3-70b-versatile"
FAST_MODEL = "groq:llama-3.1-8b-instant"

LLM_DELAY_SECONDS = 2
MAX_RETRIES = 3


def get_llm(
    purpose: str = "analysis",
    temperature: float | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    model: str = None,
    use_heavy: bool = False,
):
    """Get an LLM instance."""
    if temperature is None:
        temp_map = {
            "parsing": PARSING_TEMPERATURE,
            "analysis": ANALYSIS_TEMPERATURE,
            "creative": CREATIVE_TEMPERATURE,
        }
        temperature = temp_map.get(purpose, ANALYSIS_TEMPERATURE)
    
    if model is None:
        model = HEAVY_MODEL if use_heavy else DEFAULT_MODEL
    
    return init_chat_model(
        model,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def get_structured_llm(schema, purpose: str = "parsing", use_heavy: bool = False, **kwargs):
    """Get LLM with structured output."""
    llm = get_llm(purpose=purpose, use_heavy=use_heavy, **kwargs)
    return llm.with_structured_output(schema)


def invoke_with_retry(llm_or_chain, input_data, max_retries: int = MAX_RETRIES):
    """Invoke with automatic retry on rate limits."""
    for attempt in range(max_retries):
        try:
            result = llm_or_chain.invoke(input_data)
            time.sleep(LLM_DELAY_SECONDS)
            return result
        except Exception as e:
            error_str = str(e).lower()
            if "rate limit" in error_str or "429" in error_str:
                wait_time = 30
                if "try again in" in error_str:
                    import re
                    match = re.search(r'try again in (\d+)m?(\d+)?', error_str)
                    if match:
                        if match.group(2):
                            wait_time = int(match.group(1)) * 60 + int(match.group(2))
                        else:
                            wait_time = int(match.group(1))
                wait_time = min(wait_time, 60)
                print(f"  ⏳ Rate limit hit. Waiting {wait_time}s (attempt {attempt + 1}/{max_retries})...")
                time.sleep(wait_time)
                continue
            raise
    raise RuntimeError(f"Failed after {max_retries} retries")