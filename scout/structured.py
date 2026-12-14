import json

from langchain_core.exceptions import OutputParserException
from pydantic import BaseModel, ValidationError


class MalformedStructuredOutputError(RuntimeError):
    """The model failed to return a schema-valid response after one retry."""


def invoke_structured(runnable, schema: type[BaseModel], messages, *, stage: str, validator=None) -> BaseModel:
    for attempt in range(2):
        try:
            result = schema.model_validate(runnable.invoke(messages))
            if validator is not None:
                validator(result)
            return result
        except (OutputParserException, ValidationError, json.JSONDecodeError, ValueError):
            if attempt == 1:
                raise MalformedStructuredOutputError(
                    f"The model returned malformed structured output for {stage} after one retry. Please try again."
                ) from None
    raise AssertionError("unreachable")
