"""Unit tests for the agent-spans Query DSL compiler.

Focus is on field resolution (semconv, direct columns, custom_attrs_string with
and without explicit prefix) and operator shape. End-to-end execution
against ClickHouse is exercised separately in
``tests/trace_server/test_genai_agent_queries.py``.
"""

import datetime

import pytest

from weave.trace_server.interface import query as tsi_query
from weave.trace_server.interface.query import Query
from weave.trace_server.orm import ParamBuilder
from weave.trace_server.query_builder.agent_query_compiler import (
    _ANY_IN_TRACE_WINDOW_SLACK,
    InvalidAgentFilterFieldError,
    compile_agent_query,
)


def _compile(expr: dict) -> tuple[str, dict]:
    """Compile ``{"$expr": <op>}`` and return (condition, params)."""
    pb = ParamBuilder("genai")
    condition = compile_agent_query(Query.model_validate({"$expr": expr}), pb)
    return condition, pb.get_params()


# ---------------------------------------------------------------------------
# Field resolution
# ---------------------------------------------------------------------------


class TestFieldResolution:
    def test_semconv_canonical_key(self) -> None:
        sql, params = _compile(
            {"$eq": [{"$getField": "weave.agent.name"}, {"$literal": "bot"}]}
        )
        assert sql == "(s.agent_name = {genai_0:String})"
        assert params == {"genai_0": "bot"}

    def test_semconv_gen_ai_alias(self) -> None:
        sql, _ = _compile(
            {"$eq": [{"$getField": "gen_ai.agent.name"}, {"$literal": "bot"}]}
        )
        assert "s.agent_name" in sql

    def test_semconv_short_form(self) -> None:
        sql, _ = _compile({"$eq": [{"$getField": "agent.name"}, {"$literal": "bot"}]})
        assert "s.agent_name" in sql

    def test_direct_column_name(self) -> None:
        sql, _ = _compile({"$eq": [{"$getField": "trace_id"}, {"$literal": "t1"}]})
        assert "s.trace_id" in sql

    def test_semconv_target_column_by_name(self) -> None:
        # `input_tokens` isn't a semconv key — the canonical key is
        # `weave.usage.input_tokens` — but the column should still resolve
        # because the compiler accepts any column that's a semconv target.
        sql, _ = _compile({"$gt": [{"$getField": "input_tokens"}, {"$literal": 100}]})
        assert "s.input_tokens" in sql

    def test_custom_attr_explicit_prefix_string(self) -> None:
        sql, params = _compile(
            {"$eq": [{"$getField": "custom_attrs_string.env"}, {"$literal": "prod"}]}
        )
        # key param added before value param
        assert (
            "if(mapContains(s.custom_attrs_string, {genai_0:String}), "
            "s.custom_attrs_string[{genai_0:String}], NULL) = {genai_1:String}"
        ) in sql
        assert params == {"genai_0": "env", "genai_1": "prod"}

    def test_custom_attr_explicit_prefix_int(self) -> None:
        sql, params = _compile(
            {"$gt": [{"$getField": "custom_attrs_int.retries"}, {"$literal": 3}]}
        )
        assert (
            "if(mapContains(s.custom_attrs_int, {genai_0:String}), "
            "s.custom_attrs_int[{genai_0:String}], NULL) > {genai_1:Int64}"
        ) in sql
        assert params == {"genai_0": "retries", "genai_1": 3}

    def test_custom_attr_explicit_prefix_float(self) -> None:
        sql, params = _compile(
            {
                "$lt": [
                    {"$getField": "custom_attrs_float.latency"},
                    {"$literal": 1.5},
                ]
            }
        )
        assert (
            "if(mapContains(s.custom_attrs_float, {genai_0:String}), "
            "s.custom_attrs_float[{genai_0:String}], NULL) < {genai_1:Float64}"
        ) in sql
        assert params == {"genai_0": "latency", "genai_1": 1.5}

    def test_custom_attr_unprefixed_sibling_int(self) -> None:
        sql, params = _compile({"$gt": [{"$getField": "retries"}, {"$literal": 3}]})
        # Unknown name + int sibling -> custom_attrs_int map
        assert (
            "if(mapContains(s.custom_attrs_int, {genai_0:String}), "
            "s.custom_attrs_int[{genai_0:String}], NULL) > {genai_1:Int64}"
        ) in sql
        assert params == {"genai_0": "retries", "genai_1": 3}

    def test_custom_attr_unprefixed_sibling_float(self) -> None:
        sql, _ = _compile({"$gt": [{"$getField": "latency_ms"}, {"$literal": 1.5}]})
        assert "s.custom_attrs_float[" in sql

    def test_custom_attr_unprefixed_sibling_str(self) -> None:
        sql, _ = _compile({"$eq": [{"$getField": "env"}, {"$literal": "prod"}]})
        assert "s.custom_attrs_string[" in sql

    def test_custom_attr_explicit_prefix_bool(self) -> None:
        sql, params = _compile(
            {
                "$eq": [
                    {"$getField": "custom_attrs_bool.is_streaming"},
                    {"$literal": True},
                ]
            }
        )
        assert (
            "if(mapContains(s.custom_attrs_bool, {genai_0:String}), "
            "s.custom_attrs_bool[{genai_0:String}], NULL) = {genai_1:Bool}"
        ) in sql
        assert params == {"genai_0": "is_streaming", "genai_1": True}

    def test_custom_attr_unprefixed_sibling_bool(self) -> None:
        # Bool sibling -> custom_attrs_bool (not custom_attrs_int, which
        # Python's isinstance(True, int) would suggest if ordering were wrong).
        sql, _ = _compile({"$eq": [{"$getField": "is_cached"}, {"$literal": False}]})
        assert "s.custom_attrs_bool[" in sql

    def test_custom_attr_rejected_field_vs_field(self) -> None:
        # No literal operand => no sibling hint => rejection.
        with pytest.raises(InvalidAgentFilterFieldError, match="cannot resolve"):
            _compile({"$eq": [{"$getField": "foo"}, {"$getField": "bar"}]})


# ---------------------------------------------------------------------------
# Operator shapes
# ---------------------------------------------------------------------------


class TestOperatorShapes:
    def test_eq_with_null(self) -> None:
        sql, _ = _compile({"$eq": [{"$getField": "agent_name"}, {"$literal": None}]})
        assert sql == "(s.agent_name IS NULL)"

    def test_rejects_invalid_table_alias(self) -> None:
        pb = ParamBuilder("genai")
        query = Query.model_validate(
            {"$expr": {"$eq": [{"$getField": "agent_name"}, {"$literal": "bot"}]}}
        )

        with pytest.raises(ValueError, match="Invalid SQL identifier"):
            compile_agent_query(query, pb, table_alias="s; DROP TABLE spans")

    def test_rejects_empty_not(self) -> None:
        pb = ParamBuilder("genai")
        query = Query.model_construct(
            expr_=tsi_query.NotOperation.model_construct(not_=())
        )

        with pytest.raises(ValueError, match="Empty \\$not"):
            compile_agent_query(query, pb)

    def test_not_wraps_in_negation(self) -> None:
        sql, _ = _compile(
            {"$not": [{"$eq": [{"$getField": "agent.name"}, {"$literal": "a"}]}]}
        )
        assert sql.startswith("(NOT (")

    def test_and_joins_with_and(self) -> None:
        sql, _ = _compile(
            {
                "$and": [
                    {"$eq": [{"$getField": "agent.name"}, {"$literal": "a"}]},
                    {"$gt": [{"$getField": "input_tokens"}, {"$literal": 10}]},
                ]
            }
        )
        assert " AND " in sql

    def test_or_joins_with_or(self) -> None:
        sql, _ = _compile(
            {
                "$or": [
                    {"$eq": [{"$getField": "agent.name"}, {"$literal": "a"}]},
                    {"$eq": [{"$getField": "agent.name"}, {"$literal": "b"}]},
                ]
            }
        )
        assert " OR " in sql

    def test_in_with_literal_list(self) -> None:
        sql, params = _compile(
            {
                "$in": [
                    {"$getField": "status_code"},
                    [{"$literal": "OK"}, {"$literal": "ERROR"}],
                ]
            }
        )
        assert "s.status_code IN (" in sql
        assert params == {"genai_0": "OK", "genai_1": "ERROR"}

    def test_rejects_null_non_eq_comparison(self) -> None:
        with pytest.raises(ValueError, match="Null values are not allowed"):
            _compile({"$gt": [{"$getField": "input_tokens"}, {"$literal": None}]})

    def test_rejects_mixed_in_literal_types(self) -> None:
        with pytest.raises(ValueError, match="same type"):
            _compile(
                {
                    "$in": [
                        {"$getField": "agent_name"},
                        [{"$literal": "bot"}, {"$literal": 1}],
                    ]
                }
            )

    def test_rejects_null_in_literal_list(self) -> None:
        with pytest.raises(ValueError, match="Null values are not allowed"):
            _compile(
                {
                    "$in": [
                        {"$getField": "agent_name"},
                        [{"$literal": "bot"}, {"$literal": None}],
                    ]
                }
            )

    def test_contains_emits_position_gt_zero(self) -> None:
        sql, _ = _compile(
            {
                "$contains": {
                    "input": {"$getField": "reasoning_content"},
                    "substr": {"$literal": "thought"},
                    "case_insensitive": False,
                }
            }
        )
        assert "position(s.reasoning_content, " in sql
        assert sql.endswith(") > 0")

    def test_contains_case_insensitive(self) -> None:
        sql, _ = _compile(
            {
                "$contains": {
                    "input": {"$getField": "reasoning_content"},
                    "substr": {"$literal": "thought"},
                    "case_insensitive": True,
                }
            }
        )
        assert "positionCaseInsensitive(" in sql

    def test_convert_forces_custom_attr_map(self) -> None:
        # ``to: "int"`` on a custom_attrs_string field routes to custom_attrs_int
        # and wraps in toInt64OrNull.
        sql, params = _compile(
            {
                "$gt": [
                    {
                        "$convert": {
                            "input": {"$getField": "retries"},
                            "to": "int",
                        }
                    },
                    {"$literal": 5},
                ]
            }
        )
        assert "toInt64OrNull(if(mapContains(s.custom_attrs_int" in sql
        assert params["genai_0"] == "retries"


# ---------------------------------------------------------------------------
# $anyInTrace (trace-scoped semi-join)
# ---------------------------------------------------------------------------


def _compile_with_project(expr: dict, project_id: str = "proj") -> tuple[str, dict]:
    pb = ParamBuilder("genai")
    condition = compile_agent_query(
        Query.model_validate({"$expr": expr}), pb, project_id=project_id
    )
    return condition, pb.get_params()


class TestAnyInTrace:
    def test_compiles_to_trace_scoped_semijoin(self) -> None:
        sql, params = _compile_with_project(
            {"$anyInTrace": {"$eq": [{"$getField": "agent_name"}, {"$literal": "X"}]}}
        )
        # Outer span row is matched by trace membership, not by its own column.
        assert sql == (
            "s.trace_id IN (SELECT s__t.trace_id FROM spans s__t "
            "WHERE s__t.project_id = {genai_1:String} "
            "AND ((s__t.agent_name = {genai_0:String})))"
        )
        # Inner literal first, then the injected project scope.
        assert params == {"genai_0": "X", "genai_1": "proj"}

    def test_inner_resolves_against_subquery_alias(self) -> None:
        # The inner operation reuses the normal compiler, so field resolution,
        # custom attrs, $and etc. all work — just bound to the fresh alias.
        sql, _ = _compile_with_project(
            {
                "$anyInTrace": {
                    "$and": [
                        {"$eq": [{"$getField": "agent.name"}, {"$literal": "X"}]},
                        {"$eq": [{"$getField": "operation_name"}, {"$literal": "chat"}]},
                    ]
                }
            }
        )
        assert "s__t.agent_name" in sql
        assert "s__t.operation_name" in sql
        assert "s.agent_name" not in sql

    def test_not_wraps_any_in_trace_for_not_involving(self) -> None:
        sql, _ = _compile_with_project(
            {
                "$not": [
                    {
                        "$anyInTrace": {
                            "$eq": [{"$getField": "agent_name"}, {"$literal": "X"}]
                        }
                    }
                ]
            }
        )
        assert sql.startswith("(NOT (")
        assert "s.trace_id IN (" in sql

    def test_requires_project_id(self) -> None:
        # Without project_id the subquery cannot be scoped; reject rather than
        # silently scanning every project.
        with pytest.raises(InvalidAgentFilterFieldError, match="requires a project_id"):
            _compile(
                {
                    "$anyInTrace": {
                        "$eq": [{"$getField": "agent_name"}, {"$literal": "X"}]
                    }
                }
            )

    def test_time_window_bounds_subquery(self) -> None:
        # When the outer query is time-bounded, the subquery is bounded to a
        # slack-widened copy of the same window so it stays partition-pruned.
        after = datetime.datetime(2026, 1, 10, tzinfo=datetime.timezone.utc)
        before = datetime.datetime(2026, 1, 11, tzinfo=datetime.timezone.utc)
        pb = ParamBuilder("genai")
        sql = compile_agent_query(
            Query.model_validate(
                {
                    "$expr": {
                        "$anyInTrace": {
                            "$eq": [{"$getField": "agent_name"}, {"$literal": "X"}]
                        }
                    }
                }
            ),
            pb,
            project_id="proj",
            started_after=after,
            started_before=before,
        )
        params = pb.get_params()
        assert "s__t.started_at >= " in sql
        assert "s__t.started_at < " in sql
        # Bounds are widened by the slack on each side.
        assert after - _ANY_IN_TRACE_WINDOW_SLACK in params.values()
        assert before + _ANY_IN_TRACE_WINDOW_SLACK in params.values()

    def test_no_time_window_leaves_subquery_unbounded(self) -> None:
        # Without a window the subquery carries only the project scope.
        sql, _ = _compile_with_project(
            {"$anyInTrace": {"$eq": [{"$getField": "agent_name"}, {"$literal": "X"}]}}
        )
        assert "started_at" not in sql

    def test_rejects_nesting(self) -> None:
        with pytest.raises(InvalidAgentFilterFieldError, match="cannot be nested"):
            _compile_with_project(
                {
                    "$anyInTrace": {
                        "$anyInTrace": {
                            "$eq": [{"$getField": "agent_name"}, {"$literal": "X"}]
                        }
                    }
                }
            )
