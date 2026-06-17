"""Pure transforms for the conversation events sequence and its feedback
markers.

These helpers shape raw ClickHouse output into the typed `AgentConversationEvent`
/ `AgentConversationEventFeedback` models surfaced when
`AgentSpansQueryReq.include_events` is set. They hold no database or `self`
state — the query execution lives in `clickhouse.py`, which imports from here —
so they can be reasoned about and tested in isolation.
"""

from typing import Any, get_args

from weave.trace_server.agents.schema import StatusCodeLiteral
from weave.trace_server.agents.types import (
    AgentConversationEvent,
    AgentConversationEventFeedback,
    ConversationEventKind,
    ConversationEventSentiment,
)
from weave.trace_server.interface.feedback_types import (
    NOTE_FEEDBACK_TYPE,
    REACTION_FEEDBACK_TYPE,
    RUNNABLE_FEEDBACK_TYPE_PREFIX,
)
from weave.trace_server.query_builder.agent_query_builder import (
    coerce_literal,
    safe_int,
    safe_str,
)

# Set of valid events-event kinds, used to coerce unexpected SQL values to
# "unknown" rather than letting Pydantic reject a whole best-effort row.
_EVENT_KINDS: frozenset[ConversationEventKind] = frozenset(
    get_args(ConversationEventKind)
)

# Valid span status codes, used to coerce unexpected SQL values to "UNSET"
# rather than letting Pydantic reject a whole best-effort row.
_STATUS_CODES: frozenset[StatusCodeLiteral] = frozenset(get_args(StatusCodeLiteral))

# Reaction sentiment is asserted for emojis we're confident about; any
# other reaction is left neutral. Match on the `detoned_alias` so skin-tone variants
# collapse to one stable key and these sets never have to track them.
_NEGATIVE_REACTION_ALIASES: frozenset[str] = frozenset({":thumbs_down:"})
_POSITIVE_REACTION_ALIASES: frozenset[str] = frozenset({":thumbs_up:"})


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


def _event_feedback_sentiment(
    feedback_type: str, payload: object
) -> ConversationEventSentiment:
    """Map a feedback row to a coarse sentiment used to color its marker."""
    if feedback_type == REACTION_FEEDBACK_TYPE:
        alias = payload.get("detoned_alias") if isinstance(payload, dict) else None
        if alias in _NEGATIVE_REACTION_ALIASES:
            return "negative"
        if alias in _POSITIVE_REACTION_ALIASES:
            return "positive"
        return "neutral"
    if feedback_type == NOTE_FEEDBACK_TYPE:
        return "note"
    if feedback_type.startswith(RUNNABLE_FEEDBACK_TYPE_PREFIX):
        return "score"
    return "neutral"


def event_feedback_marker(
    raw: dict[str, Any], *, trace_id: str
) -> AgentConversationEventFeedback:
    """Shape a raw feedback row into a positioned events feedback marker."""
    feedback_type = safe_str(raw.get("feedback_type"))
    return AgentConversationEventFeedback(
        trace_id=trace_id,
        sentiment=_event_feedback_sentiment(feedback_type, raw.get("payload")),
        feedback_type=feedback_type,
    )
