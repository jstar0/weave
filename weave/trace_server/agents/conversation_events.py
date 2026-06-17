"""Pure transforms for the conversation events sequence and its feedback
markers.

These helpers shape raw ClickHouse output into the typed `AgentConversationEvent`
/ `AgentConversationEventFeedback` models surfaced when
`AgentSpansQueryReq.include_events` is set. They hold no database or `self`
state — the query execution lives in `clickhouse.py`, which imports from here —
so they can be reasoned about and tested in isolation.
"""

from typing import Any, get_args

import emoji

from weave.trace_server.agents.schema import StatusCodeLiteral
from weave.trace_server.agents.types import (
    AgentConversationEvent,
    AgentConversationEventFeedback,
    ConversationEventKind,
)
from weave.trace_server.emoji_util import detone_emojis
from weave.trace_server.interface.feedback_types import (
    AGENT_USER_FEEDBACK_TYPE,
    REACTION_FEEDBACK_TYPE,
)
from weave.trace_server.query_builder.agent_query_builder import (
    coerce_literal,
    safe_int,
    safe_str,
)

# Valid event kinds; unexpected SQL values coerce to "unknown".
_EVENT_KINDS: frozenset[ConversationEventKind] = frozenset(
    get_args(ConversationEventKind)
)

# Valid span status codes; unexpected SQL values coerce to "UNSET".
_STATUS_CODES: frozenset[StatusCodeLiteral] = frozenset(get_args(StatusCodeLiteral))


def parse_conversation_events(raw: object) -> list[AgentConversationEvent]:
    """Parse a conversation's `events` array into typed events.

    Defensive: skips malformed tuples and coerces unknown kinds to "unknown" so
    one bad row never breaks the best-effort events hydration. Tuple shape is
    `(started_at, kind, trace_id, span_id, status_code, duration_ms)`;
    `started_at` was only the sort key and is dropped here.
    """
    if not isinstance(raw, (list, tuple)):
        return []
    events: list[AgentConversationEvent] = []
    for item in raw:
        if not isinstance(item, (list, tuple)) or len(item) < 6:
            continue
        kind: ConversationEventKind = coerce_literal(
            safe_str(item[1]), _EVENT_KINDS, "unknown"
        )
        status: StatusCodeLiteral = coerce_literal(
            safe_str(item[4]), _STATUS_CODES, "UNSET"
        )
        events.append(
            AgentConversationEvent(
                kind=kind,
                trace_id=safe_str(item[2]),
                span_id=safe_str(item[3]),
                status=status,
                duration_ms=safe_int(item[5]),
            )
        )
    return events


def _feedback_reactions(feedback_type: str, raw: dict[str, Any]) -> list[str]:
    """Return the detoned emoji aliases on a feedback row (empty for non-emoji).

    A reaction has one emoji in its payload; agent user feedback can have
    several in `scorer_tags`. Both come back as a list of `:shortcode:` aliases.
    """
    if feedback_type == REACTION_FEEDBACK_TYPE:
        payload = raw.get("payload")
        alias = payload.get("detoned_alias") if isinstance(payload, dict) else None
        return [alias] if isinstance(alias, str) and alias else []
    if feedback_type == AGENT_USER_FEEDBACK_TYPE:
        tags = raw.get("scorer_tags")
        if not isinstance(tags, list):
            return []
        return [
            emoji.demojize(detone_emojis(tag))
            for tag in tags
            if isinstance(tag, str) and emoji.emoji_count(tag) == 1
        ]
    return []


def event_feedback_marker(
    raw: dict[str, Any], *, trace_id: str
) -> AgentConversationEventFeedback:
    """Shape a raw feedback row into a positioned events feedback marker."""
    feedback_type = safe_str(raw.get("feedback_type"))
    return AgentConversationEventFeedback(
        trace_id=trace_id,
        feedback_type=feedback_type,
        reactions=_feedback_reactions(feedback_type, raw),
    )
