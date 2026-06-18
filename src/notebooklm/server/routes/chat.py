"""Chat route — ``POST /v1/notebooks/{id}/chat`` (blocking).

A single blocking ``POST`` that calls ``client.chat.ask`` and returns the full
:class:`~notebooklm.types.AskResult` (answer, references, conversation_id). There
is NO SSE — ``client.chat.ask`` returns a complete answer with no public token
stream, so real-token streaming is deferred until a public streaming surface
exists.

The request rides the client's long ``chat_timeout`` (no short server-imposed
ceiling), tolerant of the RPC-semaphore serialization under concurrency.

This module imports NO ``click`` / ``rich`` / ``cli``.
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends
from pydantic import BaseModel

from ..._app import chat as chat_core
from ..._app.serialize import to_jsonable
from ...client import NotebookLMClient
from ...exceptions import ValidationError
from .._context import get_client

__all__ = ["router"]

router = APIRouter(prefix="/notebooks/{notebook_id}/chat", tags=["chat"])

ClientDep = Annotated[NotebookLMClient, Depends(get_client)]

#: Accepted ``chat_mode`` / ``response_length`` values, validated up front so a
#: bad value returns a clean ``VALIDATION_ERROR`` rather than failing deeper in
#: the core (mirrors the MCP adapter's ``chat_configure`` guard). Derived from
#: the neutral ``_app.chat`` maps so the two never drift.
_CHAT_MODES: tuple[str, ...] = tuple(chat_core._MODE_MAP)
_RESPONSE_LENGTHS: tuple[str, ...] = tuple(chat_core._RESPONSE_LENGTH_MAP)


class ChatAsk(BaseModel):
    """Request body for asking a notebook's sources a question."""

    question: str
    conversation_id: str | None = None


class ChatConfigure(BaseModel):
    """Request body for configuring a notebook's chat behavior.

    Two mutually-exclusive ways to configure:

    * ``mode`` selects a predefined preset (``default`` / ``learning-guide`` /
      ``concise`` / ``detailed``) and ignores ``persona`` / ``response_length``.
    * Otherwise a non-empty ``persona`` sets a CUSTOM goal/instructions, and
      ``response_length`` (``default`` / ``longer`` / ``shorter``) sets verbosity.
    """

    mode: str | None = None
    persona: str | None = None
    response_length: str | None = None


@router.post("")
async def ask(notebook_id: str, body: ChatAsk, client: ClientDep) -> dict[str, Any]:
    """Ask the notebook's sources a question and return the full answer.

    Pass ``conversation_id`` to continue a specific conversation; omit it to
    continue the notebook's most-recent conversation (or start a new one).
    """
    result = await client.chat.ask(notebook_id, body.question, conversation_id=body.conversation_id)
    return to_jsonable(result)


@router.post("/configure")
async def configure(
    notebook_id: str, body: ChatConfigure, client: ClientDep
) -> dict[str, Any]:
    """Configure a notebook's chat persona and response settings.

    Pass ``mode`` for a predefined preset, or a free-text ``persona`` (selects
    the CUSTOM goal) with an optional ``response_length``. Validates the enum
    values up front so a bad choice is a clean 400 before the upstream call.
    """
    if body.mode is not None and body.mode not in _CHAT_MODES:
        raise ValidationError(
            f"Unknown mode {body.mode!r}; expected one of {list(_CHAT_MODES)}"
        )
    if body.response_length is not None and body.response_length not in _RESPONSE_LENGTHS:
        raise ValidationError(
            f"Unknown response_length {body.response_length!r}; "
            f"expected one of {list(_RESPONSE_LENGTHS)}"
        )
    result = await chat_core.execute_configure(
        client,
        notebook_id,
        chat_mode=body.mode,  # type: ignore[arg-type]
        persona=body.persona,
        response_length=body.response_length,  # type: ignore[arg-type]
    )
    return to_jsonable(result)
