"""Optional OpenAI SDK client wrapper implementing StructuredOutputClient."""

from __future__ import annotations

import importlib
import json
from typing import Protocol, runtime_checkable

from option_kernel.agent.openai_adapter import OpenAIResponsesPayload


@runtime_checkable
class _ResponsesTextResult(Protocol):
    output_text: str


@runtime_checkable
class _ResponsesCreator(Protocol):
    def create(
        self,
        *,
        model: str,
        instructions: str,
        input: str,
        text: dict[str, object],
    ) -> _ResponsesTextResult: ...


@runtime_checkable
class _OpenAIResponsesClient(Protocol):
    @property
    def responses(self) -> _ResponsesCreator: ...


class OpenAISDKStructuredClient:
    """Implements `StructuredOutputClient` over the official OpenAI Responses API SDK.

    Accepts any object matching `_OpenAIResponsesClient` (such as `openai.OpenAI`) or can be
    constructed lazily via `OpenAISDKStructuredClient.from_api_key(...)` when `[openai]` extra is
    installed.
    """

    def __init__(self, *, client: _OpenAIResponsesClient) -> None:
        self._client = client

    @classmethod
    def from_api_key(cls, *, api_key: str | None = None) -> OpenAISDKStructuredClient:
        """Create an adapter backed by `openai.OpenAI(api_key=...)`."""
        try:
            openai_mod = importlib.import_module("openai")
        except ImportError as exc:
            raise RuntimeError(
                "OpenAI SDK not installed. Install with `pip install 'option-kernel[openai]'`."
            ) from exc
        client_factory = openai_mod.OpenAI
        raw_client: object = client_factory(api_key=api_key) if api_key else client_factory()
        if not isinstance(raw_client, _OpenAIResponsesClient):
            raise TypeError("Constructed openai.OpenAI client does not expose .responses API.")
        return cls(client=raw_client)

    def generate_structured_json(self, payload: OpenAIResponsesPayload) -> str:
        schema_obj = json.loads(payload.text_format.json_schema_payload)
        text_spec: dict[str, object] = {
            "format": {
                "type": payload.text_format.type,
                "name": payload.text_format.name,
                "strict": payload.text_format.strict,
                "schema": schema_obj,
            }
        }
        response = self._client.responses.create(
            model=payload.model,
            instructions=payload.instructions,
            input=payload.input_json,
            text=text_spec,
        )
        return response.output_text
