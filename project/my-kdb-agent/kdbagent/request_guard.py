"""Check the context budget and detect possible truncation on each model request."""

from dataclasses import replace

from kdb_tools import guard
from pydantic_ai.capabilities import Hooks
from pydantic_ai.messages import (
    InstructionPart,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    RetryPromptPart,
    SystemPromptPart,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models import ModelRequestContext


MIN_TOKEN_SHORTFALL = 4096
MAX_REPORTED_SHARE = 0.60


class SuspectedPromptTruncation(guard.PromptTooLong):
    """The server reported far fewer tokens than the outgoing prompt text suggests."""


def _prompt_text_tokens(messages: list[ModelMessage], instructions: list[InstructionPart] | None) -> int:
    """Estimate the outgoing text without tool schemas or provider-specific framing."""
    text = [part.content for part in instructions or []]
    for message in messages:
        for part in message.parts:
            if isinstance(part, (SystemPromptPart, TextPart)):
                text.append(part.content)
            elif isinstance(part, UserPromptPart):
                if isinstance(part.content, str):
                    text.append(part.content)
                else:
                    text.extend(item for item in part.content if isinstance(item, str))
            elif isinstance(part, ToolReturnPart):
                text.append(part.model_response_str())
            elif isinstance(part, ToolCallPart):
                text.append(part.args_as_json_str())
            elif isinstance(part, RetryPromptPart):
                text.append(part.model_response())

    # PDF layout and padded tool text can contain long whitespace runs that tokenize cheaply.
    return guard.estimate(" ".join(" ".join(part.split()) for part in text))


def _compact_lookup_message(message: ModelMessage, tool_names: tuple[str, ...]) -> ModelMessage:
    if not isinstance(message, ModelRequest):
        return message

    parts = []
    for part in message.parts:
        if isinstance(part, ToolReturnPart) and part.tool_name in tool_names and isinstance(part.content, dict):
            rows = part.content.get("rows")
            if isinstance(rows, list):
                compact = {
                    **part.content,
                    "rows": [
                        {field: row[field] for field in ("iri", "title", "value", "metric", "evidence_count")
                         if field in row}
                        for row in rows
                    ],
                    "note": "Earlier lookup summarized. Use get_object with a row IRI for full fields and evidence.",
                }
                part = replace(part, content=compact)
        parts.append(part)
    return replace(message, parts=parts)


def _check(request: ModelRequestContext, context: int) -> None:
    # Request parameters include instructions and tool schemas.
    message_parts = [message.parts for message in request.messages]
    guard.check(repr(message_parts) + repr(request.model_request_parameters), context)


def request_size_guard(context: int, *, compact_lookups: tuple[str, ...] = ()) -> Hooks:
    hooks = Hooks()

    @hooks.on.before_model_request
    async def check_request_size(_ctx, request: ModelRequestContext) -> ModelRequestContext:
        try:
            _check(request, context)
        except guard.PromptTooLong:
            if not compact_lookups:
                raise
            earlier = [_compact_lookup_message(msg, compact_lookups) for msg in request.messages[:-1]]
            request = replace(request, messages=earlier + request.messages[-1:])
            _check(request, context)
        return request

    @hooks.on.after_model_request
    async def check_reported_size(
        _ctx, *, request_context: ModelRequestContext, response: ModelResponse,
    ) -> ModelResponse:
        # Scripted models may generate local usage estimates with no provider.
        # Some providers omit usage. Pydantic AI includes cached input in a reported total.
        reported = response.usage.input_tokens
        if response.provider_name is None or reported <= 0:
            return response
        estimated = _prompt_text_tokens(
            request_context.messages, request_context.model_request_parameters.instruction_parts,
        )
        if estimated - reported >= MIN_TOKEN_SHORTFALL and reported < MAX_REPORTED_SHARE * estimated:
            raise SuspectedPromptTruncation(
                f"The model server reported {reported:,} input tokens for about {estimated:,} tokens of prompt text. "
                "The prompt may have been truncated. Check the server's context window or shorten the prompt."
            )
        return response

    return hooks
