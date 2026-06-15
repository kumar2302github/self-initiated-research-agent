# app/services/structured.py

"""
Groq-friendly structured output helper.

Groq's tool-calling mode (the default for with_structured_output) often
rejects schemas with: "Failed to call a function. Please adjust your prompt."
JSON mode is far more reliable on Groq + Qwen. This helper forces JSON mode
and parses into the target Pydantic model, with a manual-parse fallback.
"""

import json
import logging
import re
from typing import Type, TypeVar

from pydantic import BaseModel, ValidationError

from app.services.llm import llm

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


async def structured_invoke(prompt: str, schema: Type[T]) -> T:
    """
    Invoke the LLM and coerce the response into `schema`.

    Strategy:
      1. Ask the model to emit JSON matching the schema (json_mode).
      2. Parse with Pydantic.
      3. If json_mode is unavailable, fall back to a plain call + regex
         JSON extraction.

    Raises the original ValidationError if the payload can't be coerced,
    so callers keep their existing try/except behavior.
    """
    schema_hint = json.dumps(schema.model_json_schema(), indent=2)
    full_prompt = (
        f"{prompt}\n\n"
        f"Respond with a single JSON object that conforms to this JSON schema:\n"
        f"{schema_hint}\n\n"
        f"Return ONLY the JSON object. No markdown, no prose."
    )

    # Try Groq JSON mode first
    try:
        json_llm = llm.with_structured_output(schema, method="json_mode")
        result = await json_llm.ainvoke(full_prompt)
        if isinstance(result, schema):
            return result
        # json_mode sometimes returns a dict
        return schema.model_validate(result)
    except Exception as e:
        logger.warning(f"structured_invoke: json_mode failed ({e}); manual fallback")

    # Manual fallback: plain call + extract JSON
    response = await llm.ainvoke(full_prompt)
    raw = getattr(response, "content", str(response))
    raw = re.sub(r"```json|```", "", raw).strip()

    match = re.search(r"\{.*\}", raw, re.DOTALL)
    payload = match.group() if match else raw

    try:
        return schema.model_validate(json.loads(payload))
    except (json.JSONDecodeError, ValidationError) as e:
        logger.error(f"structured_invoke: could not parse into {schema.__name__}: {e}")
        raise
