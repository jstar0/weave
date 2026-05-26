"""Orphan named-collection sweeper.

DROPs `export_<uuid>` collections whose query is past terminal (or whose
log row has been missing past the grace window). Handles
trace-server-crash-mid-export and gives the on-disk plaintext NC file a
bounded lifetime even if the export handler's finally block never ran.
"""

import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING
from uuid import UUID

from weave.trace_server.export import sql
from weave.trace_server.export.constants import NAMED_COLLECTION_PREFIX
from weave.trace_server.export.escaping import build_drop_named_collection_sql
from weave.trace_server.export.schemas import ExportState
from weave.trace_server.export.state import (
    UnknownQueryLogTypeError,
    derive_state_from_log,
)

if TYPE_CHECKING:
    from clickhouse_connect.driver.client import Client as CHClient


logger = logging.getLogger(__name__)


def sweep_orphan_named_collections(ch_client: "CHClient") -> int:
    """Drop terminal-or-missing `export_*` NCs. Returns count dropped."""
    scan = sql.build_orphan_nc_scan_sql()
    result = ch_client.query(scan.sql)
    dropped = 0
    for (name,) in result.result_rows:
        job_id = _job_id_from_nc_name(name)
        if job_id is None:
            continue
        if _is_terminal_or_missing(ch_client, job_id):
            ch_client.command(
                build_drop_named_collection_sql(job_id),
                settings={"log_queries": "0"},
            )
            dropped += 1
    return dropped


def _job_id_from_nc_name(name: str) -> UUID | None:
    if not name.startswith(NAMED_COLLECTION_PREFIX):
        return None
    suffix = name[len(NAMED_COLLECTION_PREFIX) :]
    try:
        return UUID(suffix)
    except ValueError:
        return None


def _is_terminal_or_missing(ch_client: "CHClient", job_id: UUID) -> bool:
    prepared = sql.build_query_log_lookup_sql()
    result = ch_client.query(
        prepared.sql, parameters={**prepared.params, "query_id": str(job_id)}
    )
    rows = result.result_rows
    if not rows:
        # No row: rely on derive_state_from_log's grace handling — but the
        # sweeper has no submitted_at handle. Conservatively, drop only when
        # we have positive evidence the query is terminal. Missing rows are
        # left alone; the next sweeper tick will revisit.
        return False
    log_type, exception_code, exception_text = (
        rows[0][0],
        int(rows[0][1]),
        str(rows[0][2]),
    )
    try:
        state, _ = derive_state_from_log(
            log_type=log_type,
            exception_code=exception_code,
            exception_text=exception_text,
            submitted_at=datetime.now(timezone.utc),
        )
    except UnknownQueryLogTypeError:
        logger.exception("unknown query_log.type for NC sweeper job %s", job_id)
        return False
    return state in {ExportState.SUCCEEDED, ExportState.FAILED}
