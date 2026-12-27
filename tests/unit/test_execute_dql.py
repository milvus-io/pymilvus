"""Unit tests for typed search and ExecuteDQL."""

import ast
import asyncio
import inspect
import math
import runpy
import subprocess
import sys
import time
import typing
from dataclasses import fields, is_dataclass
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import grpc
import numpy as np
import pymilvus
import pymilvus.client.dql as client_dql_mod
import pymilvus.client.search_request as client_search_req_mod
import pytest
from pymilvus import (
    AsyncMilvusClient,
    DQLRequest,
    DQLResult,
    FunctionChain,
    FunctionChainStage,
    FunctionScore,
    MilvusClient,
    MilvusException,
    SearchRequest,
)
from pymilvus.client.async_grpc_handler import AsyncGrpcHandler
from pymilvus.client.cache import GlobalCache
from pymilvus.client.call_context import CallContext
from pymilvus.client.connection_manager import ConnectionManager
from pymilvus.client.dql import (
    _PreparedBatch,
    prepare_execute_dql_batch,
    unpack_execute_dql_response,
    validate_execute_dql_params,
)
from pymilvus.client.embedding_list import EmbeddingList
from pymilvus.client.grpc_handler import GrpcHandler
from pymilvus.client.prepare import Prepare
from pymilvus.client.search_aggregation import SearchAggregation
from pymilvus.client.search_request import extract_search_request
from pymilvus.client.search_result import SearchResult
from pymilvus.client.types import DataType
from pymilvus.exceptions import ErrorCode, ParamError
from pymilvus.grpc_gen import common_pb2, milvus_pb2, schema_pb2
from pymilvus.milvus_client.async_milvus_client import AsyncMilvusClientSession
from pymilvus.milvus_client.milvus_client import MilvusClientSession


@pytest.fixture(autouse=True)
def _reset_global_cache():
    """Isolate GlobalCache before and after every test in this module."""
    GlobalCache._reset_for_testing()
    yield
    GlobalCache._reset_for_testing()


def _make_search_result_data(
    ids,
    scores,
    topks=None,
    pk_name="id",
    output_fields=None,
    fields_data=None,
):
    topks = topks if topks is not None else [len(ids)]
    if ids and isinstance(ids[0], str):
        id_proto = schema_pb2.IDs(str_id=schema_pb2.StringArray(data=list(ids)))
    else:
        id_proto = schema_pb2.IDs(int_id=schema_pb2.LongArray(data=list(ids)))
    return schema_pb2.SearchResultData(
        num_queries=len(topks),
        top_k=max(topks) if topks else 0,
        ids=id_proto,
        scores=list(scores),
        topks=list(topks),
        primary_field_name=pk_name,
        output_fields=list(output_fields or []),
        fields_data=list(fields_data or []),
    )


def _ok_status(extra_info=None):
    return common_pb2.Status(code=0, error_code=common_pb2.Success, extra_info=extra_info or {})


def _err_status(code, reason, error_code=common_pb2.UnexpectedError, retriable=False):
    return common_pb2.Status(
        code=code,
        error_code=error_code,
        reason=reason,
        retriable=retriable,
    )


class _FakeRpcError(grpc.RpcError):
    def __init__(self, status_code, details_str="rpc error"):
        super().__init__()
        self._code = status_code
        self._details = details_str

    def code(self):
        return self._code

    def details(self):
        return self._details


def _make_sync_handler():
    handler = GrpcHandler.__new__(GrpcHandler)
    handler._channel = MagicMock()
    handler._address = "localhost:19530"
    handler._stub = MagicMock()
    handler._get_schema = MagicMock()
    handler.set_onetime_loglevel = MagicMock()
    return handler


def _make_async_handler():
    handler = AsyncGrpcHandler.__new__(AsyncGrpcHandler)
    handler._channel = MagicMock()
    handler._address = "localhost:19530"
    handler._async_stub = MagicMock()
    handler._async_stub.ExecuteDQL = AsyncMock()
    handler._async_stub.Search = AsyncMock()
    handler._get_schema = AsyncMock()
    handler.set_onetime_loglevel = MagicMock()
    return handler


def _make_handler(is_async: bool):
    if is_async:
        handler = _make_async_handler()
        return handler, handler._async_stub.ExecuteDQL
    handler = _make_sync_handler()
    return handler, handler._stub.ExecuteDQL


async def _call_execute_dql(handler, is_async: bool, *args, **kwargs):
    if is_async:
        return await handler.execute_dql(*args, **kwargs)
    return handler.execute_dql(*args, **kwargs)


def _make_sync_client(db_name: str = "app", handler=None):
    handler = handler if handler is not None else _make_sync_handler()
    handler.get_server_type = MagicMock(return_value="milvus")
    with patch.object(ConnectionManager, "get_or_create", return_value=handler):
        client = MilvusClient(db_name=db_name)
    return client, handler


def _make_async_client(db_name: str = "app", handler=None):
    client = AsyncMilvusClient(db_name=db_name)
    if handler is not None:
        client._handler = handler
    return client, handler


def _extract_search_param_map(search_req: milvus_pb2.SearchRequest) -> dict:
    return {kv.key: kv.value for kv in search_req.search_params}


class _DummyDQLRequest(DQLRequest[str]):
    """Minimal concrete DQLRequest to verify base-class defaults."""

    def _validate_protocol(self) -> None:
        pass

    def _to_dql_proto(self, *, schema, server_address, context, call_kwargs):
        return milvus_pb2.DQLRequest()

    def _unpack_dql_result(self, dql_result):
        return DQLResult(result="ok")


class TestPublicExports:
    """Top-level pymilvus exports expose the public DQL models and enforce v1 API boundaries."""

    def test_top_level_exports_exact(self):
        for sym in ("SearchRequest", "DQLRequest", "DQLResult"):
            assert sym in pymilvus.__all__
            assert hasattr(pymilvus, sym)

        assert "DQL" not in pymilvus.__all__
        assert not hasattr(pymilvus, "DQL")

    def test_abstract_base_and_closed_api(self):
        with pytest.raises(TypeError):
            DQLRequest("papers")
        assert not hasattr(client_dql_mod, "DQL")
        assert not hasattr(SearchRequest, "replace")
        assert not hasattr(SearchRequest, "to_proto")
        assert DQLRequest.__parameters__[0].__covariant__
        assert DQLResult.__parameters__[0].__covariant__

    def test_dql_module_imports_without_typing_extensions_or_310_only_symbols(self):
        """Ensure Python 3.9 compatibility: runtime import never requires ParamSpec/Concatenate."""
        for mod in (client_dql_mod, client_search_req_mod):
            tree = ast.parse(Path(mod.__file__).read_text(encoding="utf-8"))
            for child in ast.walk(tree):
                if isinstance(child, ast.ImportFrom):
                    assert child.module != "typing_extensions"
                    imported = {alias.name for alias in child.names}
                    assert not (imported & {"ParamSpec", "Concatenate"})

        code = (
            "import sys, grpc\n"
            "sys.modules['typing_extensions'] = None\n"
            "import pymilvus.client.dql as dql_mod\n"
            "import pymilvus.client.search_request as sr_mod\n"
            "req = sr_mod.SearchRequest('col', data=[[0.1, 0.2]])\n"
            "assert isinstance(req, dql_mod.DQLRequest)\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"

    def test_execute_dql_example_imports_without_connecting(self):
        example_path = (
            Path(client_dql_mod.__file__).resolve().parents[2] / "examples" / "execute_dql.py"
        )
        assert example_path.is_file()
        namespace = runpy.run_path(str(example_path))
        assert namespace["SearchRequest"] is SearchRequest
        assert inspect.iscoroutinefunction(namespace["run_async_example"])


class TestSearchRequest:
    def test_closed_keyword_only_signature(self):
        params = inspect.signature(SearchRequest).parameters
        expected = {
            "collection_name",
            "db_name",
            "partition_names",
            "output_fields",
            "consistency_level",
            "function_chains",
            "data",
            "ids",
            "filter",
            "filter_params",
            "limit",
            "offset",
            "anns_field",
            "search_params",
            "round_decimal",
            "ranker",
            "highlighter",
            "search_aggregation",
            "group_by_field",
            "group_by_fields",
            "group_size",
            "strict_group_size",
            "order_by_fields",
            "ignore_growing",
            "page_retain_order",
            "json_path",
            "json_type",
            "strict_cast",
            "timezone",
            "time_fields",
            "schema",
        }
        assert set(params) == {field.name for field in fields(SearchRequest)} == expected
        assert params["collection_name"].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert params["collection_name"].default is inspect.Parameter.empty
        for name in expected - {"collection_name"}:
            assert params[name].kind == inspect.Parameter.KEYWORD_ONLY
            assert params[name].default == {"filter": "", "limit": 10, "round_decimal": -1}.get(
                name
            )
        with pytest.raises(TypeError):
            SearchRequest()
        with pytest.raises(TypeError):
            SearchRequest("papers", [[0.1]])

    @pytest.mark.parametrize(
        "key",
        [
            "timeout",
            "retry_times",
            "retry_on_rate_limit",
            "client_request_id",
            "cluster_id",
            "rls_principal",
            "skip_rls",
            "expr_params",
            "limti",
            "namespace",
            "is_iterator",
            "search_iter_id",
            "collection_id",
            "guarantee_timestamp",
        ],
    )
    def test_unknown_or_call_option_is_a_signature_error(self, key):
        with pytest.raises(TypeError, match=key):
            SearchRequest("papers", **{key: None})

    def test_frozen_request_retains_inputs_and_encoding_never_mutates_them(self):
        params = {"params": {"nprobe": 4}}
        template = {"year": 2020}
        output = ["title"]
        data = [[0.1, 0.2]]
        req = SearchRequest(
            collection_name="papers",
            data=data,
            search_params=params,
            filter="year >= {year}",
            filter_params=template,
            output_fields=output,
            page_retain_order=True,
            round_decimal=3,
            db_name="archive",
        )
        assert isinstance(req, DQLRequest)
        assert req.data is data and req.search_params is params
        assert req.filter_params is template and req.output_fields is output
        assert req.round_decimal == 3
        with pytest.raises(AttributeError):
            req.limit = 99
        assert req._to_proto() == req._to_dql_proto().search
        assert params == {"params": {"nprobe": 4}}
        assert template == {"year": 2020}
        assert output == ["title"]
        assert data == [[0.1, 0.2]]

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("collection_name", None),
            ("collection_name", 3),
            ("collection_name", ""),
            ("db_name", 42),
            ("partition_names", "p"),
            ("output_fields", [1]),
            ("consistency_level", True),
            ("consistency_level", 123),
            ("consistency_level", "bad"),
            ("function_chains", [object()]),
            ("function_chains", "bad"),
            ("data", 1),
            ("data", [object()]),
            ("data", []),
            ("data", np.empty((0, 2))),
            ("data", np.array(0.5)),
            ("data", EmbeddingList()),
            ("data", [EmbeddingList()]),
            ("data", (EmbeddingList(),)),
            ("data", [EmbeddingList(np.array([[0.1, 0.2]], dtype=np.float32)), EmbeddingList()]),
            ("data", [EmbeddingList(), "mixed"]),
            ("ids", np.array([1, 2])),
            ("search_params", {"params": "wrong"}),
            ("ids", True),
            ("ids", [1, "x"]),
            ("filter", None),
            ("filter_params", "x"),
            ("limit", 0),
            ("limit", True),
            ("offset", -1),
            ("offset", 0.2),
            ("anns_field", 1),
            ("search_params", []),
            ("round_decimal", 7),
            ("round_decimal", -2),
            ("round_decimal", False),
            ("ranker", object()),
            ("highlighter", "bad"),
            ("search_aggregation", {}),
            ("group_by_field", 2),
            ("group_by_fields", "city"),
            ("group_by_fields", [1]),
            ("group_size", 0),
            ("strict_group_size", "true"),
            ("ignore_growing", 1),
            ("page_retain_order", 1),
            ("json_path", 0),
            ("strict_cast", "true"),
            ("timezone", 1),
            ("schema", []),
        ],
    )
    def test_single_field_errors_are_eager(self, key, value):
        args = {"collection_name": "papers", key: value}
        with pytest.raises(ParamError):
            SearchRequest(**args)

    @pytest.mark.parametrize(
        "data",
        [
            [[0.1, 0.2]],
            ([0.1, 0.2],),
            np.array([[0.1, 0.2]], dtype=np.float32),
            [{1: 0.1, 3: 0.2}],
            ["text"],
            [b"raw"],
            "text",
            b"raw",
            EmbeddingList(np.array([[0.1, 0.2]], dtype=np.float32)),
        ],
    )
    def test_supported_search_data_is_preserved(self, data):
        req = SearchRequest("docs", data=data)
        assert req.data is data
        assert req._to_proto().nq == 1

    @pytest.mark.parametrize("ids", [0, "primary", [1, 2], ["first", "second"]])
    def test_search_by_id(self, ids):
        req = SearchRequest("papers", ids=ids)
        wire = req._to_proto()
        values = ids if isinstance(ids, list) else [ids]
        assert list(getattr(wire.ids, wire.ids.WhichOneof("id_field")).data) == values
        assert wire.nq == len(values)

    def test_search_options_mapped_to_wire(self):
        req = SearchRequest(
            "papers",
            ids=[1],
            filter="year > {y}",
            filter_params={"y": 1999},
            offset=0,
            page_retain_order=False,
            limit=4,
            ignore_growing=True,
            group_by_fields=["a", "b"],
            group_size=2,
            strict_group_size=False,
            order_by_fields=[{"field": "title"}],
            json_path="meta",
            json_type=DataType.INT64,
            strict_cast=False,
            timezone="UTC",
            time_fields=["date"],
            consistency_level="Strong",
        )
        wire = req._to_proto()
        params = _extract_search_param_map(wire)
        assert wire.dsl == req.filter and "y" in wire.expr_template_values
        assert not wire.use_default_consistency and wire.guarantee_timestamp == 0
        assert params["offset"] == "0"
        assert params["group_by_fields"] == "a,b"
        assert params["group_size"] == "2"
        assert params["order_by_fields"] == "title:asc"
        assert params["json_path"] == "meta" and params["json_type"] == "Int64"
        assert params["timezone"] == "UTC" and "date" in params["time_fields"]
        assert params["ignore_growing"].lower() == "true"
        assert params["strict_group_size"].lower() == params["strict_cast"].lower() == "false"
        assert "page_retain_order" in params["params"]

    def test_needs_schema_rules(self):
        assert _DummyDQLRequest("papers")._needs_schema() is False

        assert SearchRequest("c", data=b"raw", anns_field="vec")._needs_schema() is True
        assert SearchRequest("c", data=[b"raw"], anns_field="vec")._needs_schema() is True
        assert SearchRequest("c", data=(b"raw",), anns_field="vec")._needs_schema() is True

        for kwargs in (
            {"data": [b"raw"], "anns_field": "vec", "schema": {}},
            {"data": [b"raw"], "anns_field": None},
            {"data": [b"raw"], "anns_field": ""},
            {"data": [[0.1, 0.2]], "anns_field": "vec"},
            {"data": ["text"], "anns_field": "vec"},
            {"data": np.array([[0.1, 0.2]], dtype=np.float32), "anns_field": "vec"},
            {
                "data": EmbeddingList(np.array([[0.1, 0.2]], dtype=np.float32)),
                "anns_field": "vec",
            },
            {"ids": 1, "anns_field": "vec"},
            {"anns_field": "vec"},
        ):
            assert SearchRequest("c", **kwargs)._needs_schema() is False

    @pytest.mark.parametrize(
        "options",
        [
            {},
            {"ids": 1, "data": [[0.2]]},
            {
                "ids": 1,
                "search_aggregation": SearchAggregation(fields=["city"], size=2),
                "group_by_field": "city",
            },
            {
                "ids": 1,
                "search_aggregation": SearchAggregation(fields=["city"], size=2),
                "group_by_fields": ["city"],
            },
            {
                "ids": 1,
                "ranker": FunctionScore([]),
                "function_chains": FunctionChain(FunctionChainStage.L2_RERANK),
            },
            {"ids": 1, "offset": 0, "search_params": {"offset": 5}},
            {"ids": 1, "page_retain_order": False, "search_params": {"page_retain_order": True}},
        ],
    )
    def test_validate_protocol_rejects_cross_field_conflicts(self, options):
        req = SearchRequest("col_bad", **options)
        with pytest.raises(ParamError):
            req._validate_protocol()
        with pytest.raises(ParamError):
            req._to_proto()

    def test_search_aggregation_logs_limit_warning_via_shared_helper(self):
        req = SearchRequest(
            "col_agg",
            data=[[0.1, 0.2]],
            limit=7,
            search_aggregation=SearchAggregation(fields=["city"], size=2),
        )
        with patch("pymilvus.client.search_request.logger.warning") as mock_warn:
            req._to_proto()
        mock_warn.assert_called_once()
        assert mock_warn.call_args[0][1] == 7
        assert not SearchRequest("col_txt", data="hello", anns_field="txt")._needs_schema()


class TestDQLResult:
    """DQLResult models ok / result / error / unwrap with frozen immutability."""

    def test_success_result(self):
        sr = SearchResult(_make_search_result_data([1], [0.1]))
        item = DQLResult(result=sr)
        assert item.ok is True
        assert item.result is sr
        assert item.error is None
        assert item.unwrap() is sr
        with pytest.raises(AttributeError):
            item.result = None  # type: ignore[misc]

    def test_error_result_unwrap_raises_exact_exception(self):
        err = MilvusException(code=10001, message="timeout")
        item = DQLResult(error=err)
        assert item.ok is False
        assert item.result is None
        assert item.error is err
        with pytest.raises(MilvusException) as exc_info:
            item.unwrap()
        assert exc_info.value is err
        assert exc_info.value.code == 10001


class TestExtractSearchRequest:
    """Direct unit tests for dql.extract_search_request dispatch and conflict detection."""

    def test_non_request_returns_none_and_leaves_kwargs_intact(self):
        kwargs = {"collection_name": "docs", "filter": "a > 1"}
        assert extract_search_request(("docs", [[0.1]]), kwargs) is None
        assert extract_search_request((), kwargs) is None
        assert kwargs == {"collection_name": "docs", "filter": "a > 1"}

    def test_extracts_positional_and_keyword_request_preserving_call_options(self):
        req = SearchRequest("docs", ids=1)

        pos_kwargs = {"timeout": 2.5, "client_request_id": "cid"}
        assert extract_search_request((req,), pos_kwargs) is req
        assert pos_kwargs == {"timeout": 2.5, "client_request_id": "cid"}

        kw_kwargs = {"request": req, "timeout": 2.5, "retry_times": 2}
        assert extract_search_request((), kw_kwargs) is req
        assert kw_kwargs == {"timeout": 2.5, "retry_times": 2}

    def test_rejects_extra_positional_arguments(self):
        req = SearchRequest("docs", ids=1)
        with pytest.raises(ParamError, match="positional"):
            extract_search_request((req, 1.0), {})

    @pytest.mark.parametrize(
        "key", [field.name for field in fields(SearchRequest)] + ["expr_params"]
    )
    def test_rejects_all_query_option_conflicts_even_at_defaults(self, key):
        req = SearchRequest("docs", ids=1)
        conflict_val = getattr(req, key, None)
        with pytest.raises(ParamError, match=key):
            extract_search_request((req,), {key: conflict_val})
        with pytest.raises(ParamError, match=key):
            extract_search_request((), {"request": req, key: conflict_val})


class TestValidateAndPrepareExecuteDQL:
    """Local validation, batch preparation, and ExecuteDQLRequest wire serialization."""

    def test_validate_rejects_empty_and_bad_reqs(self):
        with pytest.raises(ParamError, match="empty"):
            validate_execute_dql_params([])
        with pytest.raises(ParamError, match="sequence"):
            validate_execute_dql_params("not-a-seq")
        with pytest.raises(ParamError, match="DQLRequest"):
            validate_execute_dql_params([object()])

        req = SearchRequest("papers", ids=1)
        for invalid in (req, b"abc", iter([req]), None):
            with pytest.raises(ParamError, match="sequence"):
                validate_execute_dql_params(invalid)

    def test_validate_rejects_batch_db_name(self):
        req = SearchRequest("papers", data=[[0.1, 0.2]])
        with pytest.raises(ParamError, match="db_name"):
            validate_execute_dql_params([req], batch_kwargs={"db_name": "archive"})
        with pytest.raises(ParamError, match="db_name"):
            validate_execute_dql_params([req], batch_kwargs={"db_name": None})

    @pytest.mark.parametrize("bad_conc", [-1, True, False, 1.5, "4", None, 2**32])
    def test_validate_rejects_invalid_max_concurrency(self, bad_conc):
        req = SearchRequest("papers", data=[[0.1, 0.2]])
        with pytest.raises(ParamError, match="max_concurrency"):
            validate_execute_dql_params([req], max_concurrency=bad_conc)

    @pytest.mark.parametrize(
        "bad_timeout",
        [
            -0.001,
            -5,
            math.nan,
            math.inf,
            -math.inf,
            True,
            "5",
            10_000_000_000_000.0,
            9223372036.855,
            1e308,
            10**400,
        ],
    )
    def test_validate_rejects_invalid_timeout(self, bad_timeout):
        req = SearchRequest("papers", data=[[0.1, 0.2]])
        with pytest.raises(ParamError, match="timeout"):
            validate_execute_dql_params([req], timeout=bad_timeout)

    def test_prepare_execute_dql_request_timeout_semantics(self):
        req = SearchRequest("c1", data=[[0.1, 0.2]])
        assert validate_execute_dql_params([req], max_concurrency=0, timeout=None) == (0, None)
        assert validate_execute_dql_params([req], max_concurrency=4, timeout=0) == (4, 0)
        assert validate_execute_dql_params([req], max_concurrency=2, timeout=0.0001) == (2, 1)
        assert validate_execute_dql_params([req], max_concurrency=2, timeout=2.5) == (2, 2500)

        assert validate_execute_dql_params(
            [req], max_concurrency=2**32 - 1, timeout=9223372036.854
        ) == (2**32 - 1, 9223372036854)

        sr = milvus_pb2.DQLRequest(search=milvus_pb2.SearchRequest(collection_name="c1"))

        req_none = Prepare.execute_dql_request([sr], max_concurrency=0, timeout_ms=None)
        assert req_none.max_concurrency == 0
        assert not req_none.HasField("timeout_ms")
        assert len(req_none.requests) == 1

        req_zero = Prepare.execute_dql_request([sr], max_concurrency=4, timeout_ms=0)
        assert req_zero.max_concurrency == 4
        assert req_zero.HasField("timeout_ms")
        assert req_zero.timeout_ms == 0

        req_small = Prepare.execute_dql_request([sr], max_concurrency=2, timeout_ms=1)
        assert req_small.HasField("timeout_ms")
        assert req_small.timeout_ms == 1

        req_sec = Prepare.execute_dql_request([sr], max_concurrency=2, timeout_ms=2500)
        assert req_sec.timeout_ms == 2500

    def test_prepare_batch_validates_items_and_rls_before_schema_targets(self):
        reqs = [
            SearchRequest("col_bytes", data=[b"\x01\x02\x03\x04"], anns_field="vec"),
            SearchRequest("col_bad", ids=1, data=[[0.1]]),
        ]
        with pytest.raises(ParamError):
            prepare_execute_dql_batch(
                reqs, max_concurrency=0, timeout=None, context=None, batch_kwargs={}
            )

        with pytest.raises(ParamError, match="rls_principal"):
            prepare_execute_dql_batch(
                [SearchRequest("c1", data=[[0.1, 0.2]])],
                max_concurrency=0,
                timeout=None,
                context=None,
                batch_kwargs={"rls_principal": 123},
            )

    def test_prepare_batch_resolves_db_contexts_and_deduplicates_schema_targets(self):
        ctx = CallContext(db_name="app", client_request_id="cid-99")
        reqs = [
            SearchRequest("shared_col", data=[b"\x01\x02\x03\x04"], anns_field="vec"),
            SearchRequest(
                "shared_col", data=[b"\x01\x02\x03\x04"], anns_field="vec", db_name="archive"
            ),
            SearchRequest("shared_col", data=[b"\x01\x02\x03\x04"], anns_field="vec"),
        ]
        batch = prepare_execute_dql_batch(
            reqs, max_concurrency=4, timeout=5.0, context=ctx, batch_kwargs={}
        )
        assert isinstance(batch, _PreparedBatch)
        assert isinstance(batch.reqs, tuple) and len(batch.reqs) == 3
        assert list(batch.schema_targets.keys()) == [
            ("app", "shared_col"),
            ("archive", "shared_col"),
        ]
        assert [c.get_db_name() for c in batch.schema_targets.values()] == ["app", "archive"]
        assert [
            dict(c.to_grpc_metadata())["client-request-id"] for c in batch.schema_targets.values()
        ] == ["cid-99", "cid-99"]

        # Implicit "" and explicit "default" share a single schema target
        default_batch = prepare_execute_dql_batch(
            [
                SearchRequest("c", data=[b"abcd"], anns_field="vec"),
                SearchRequest("c", data=[b"abcd"], anns_field="vec", db_name="default"),
            ],
            max_concurrency=0,
            timeout=None,
            context=CallContext(),
            batch_kwargs={},
        )
        assert list(default_batch.schema_targets.keys()) == [("default", "c")]
        wire_default = default_batch.to_proto({("default", "c"): {"fields": []}}, "", {})
        assert wire_default.requests[0].search.db_name == ""
        assert wire_default.requests[1].search.db_name == "default"

        # No parent context + explicit schema skips schema_targets and creates item CallContext
        no_ctx_batch = prepare_execute_dql_batch(
            [SearchRequest("c", db_name="other", schema={}, data=[b"test"], anns_field="vec")],
            max_concurrency=0,
            timeout=None,
            context=None,
            batch_kwargs={},
        )
        assert no_ctx_batch.schema_targets == {}
        assert no_ctx_batch.contexts[0].get_db_name() == "other"
        wire_no_ctx = no_ctx_batch.to_proto({}, "", {})
        assert wire_no_ctx.requests[0].search.db_name == "other"
        assert not wire_no_ctx.HasField("timeout_ms")

    def test_prepared_batch_to_proto_isolates_db_ts_and_propagates_call_kwargs(self):
        GlobalCache.collection_ts.set("localhost:19530", "app", "shared_col", 1111)
        GlobalCache.collection_ts.set("localhost:19530", "archive", "shared_col", 2222)

        schema_app = {
            "fields": [
                {"name": "id", "type": DataType.INT64},
                {"name": "vec", "type": DataType.FLOAT16_VECTOR},
            ]
        }
        schema_archive = {
            "fields": [
                {"name": "id", "type": DataType.INT64},
                {"name": "vec", "type": DataType.BFLOAT16_VECTOR},
            ]
        }
        reqs = [
            SearchRequest("shared_col", data=[b"\x01\x02\x03\x04"], anns_field="vec"),
            SearchRequest(
                "shared_col", data=[b"\x01\x02\x03\x04"], anns_field="vec", db_name="archive"
            ),
            SearchRequest("shared_col", data=[b"\x01\x02\x03\x04"], anns_field="vec"),
        ]
        call_kwargs = {"cluster_id": "cls-1", "rls_principal": "alice", "skip_rls": False}
        batch = prepare_execute_dql_batch(
            reqs,
            max_concurrency=4,
            timeout=5.0,
            context=CallContext(db_name="app", client_request_id="cid-99"),
            batch_kwargs=call_kwargs,
        )
        wire = batch.to_proto(
            {("app", "shared_col"): schema_app, ("archive", "shared_col"): schema_archive},
            "localhost:19530",
            call_kwargs,
        )
        assert wire.max_concurrency == 4
        assert wire.timeout_ms == 5000
        assert wire.requests[0].search.db_name == ""
        assert wire.requests[1].search.db_name == "archive"
        assert wire.requests[2].search.db_name == ""
        assert wire.requests[0].search.guarantee_timestamp == 1111
        assert wire.requests[1].search.guarantee_timestamp == 2222
        assert wire.requests[2].search.guarantee_timestamp == 1111
        for item in wire.requests:
            assert _extract_search_param_map(item.search)["cluster_id"] == "cls-1"
            assert item.search.rls_principal == "alice"
            assert item.search.skip_rls is False


class TestUnpackExecuteDQLResponse:
    """unpack_execute_dql_response preserves order, round_decimal, session_ts, and status authority."""

    def test_mixed_success_failure_and_order_preservation(self):
        sr1 = milvus_pb2.SearchResults(
            status=_ok_status({"report_value": "7"}),
            results=_make_search_result_data([10, 20], [0.12345, 0.98765]),
            session_ts=4242,
        )
        sr3 = milvus_pb2.SearchResults(
            status=_ok_status(),
            results=_make_search_result_data([], [], topks=[0]),
            session_ts=99,
        )
        resp = milvus_pb2.ExecuteDQLResponse(
            status=_ok_status(),
            results=[
                milvus_pb2.DQLResult(status=_ok_status(), search=sr1),
                milvus_pb2.DQLResult(status=_err_status(10001, "execution budget expired")),
                milvus_pb2.DQLResult(
                    status=_ok_status({"report_value": "3"}),
                    search=sr3,
                ),
            ],
        )

        unpacked = unpack_execute_dql_response(
            resp, [SearchRequest("a", round_decimal=2), SearchRequest("b"), SearchRequest("c")]
        )
        assert len(unpacked) == 3

        assert unpacked[0].ok is True
        assert isinstance(unpacked[0].result, SearchResult)
        assert unpacked[0].result[0].ids == [10, 20]
        assert unpacked[0].result[0].distances == [0.12, 0.99]
        assert unpacked[0].result.extra == {"cost": 7}
        assert unpacked[0].result.get_session_ts() == 4242

        assert unpacked[1].ok is False
        assert unpacked[1].result is None
        assert unpacked[1].error.code == 10001
        assert "execution budget expired" in unpacked[1].error.message

        assert unpacked[2].ok is True
        assert len(unpacked[2].result[0]) == 0
        assert unpacked[2].result.extra == {"cost": 3}
        assert unpacked[2].result.get_session_ts() == 99

    def test_none_and_outer_error_response_raise(self):
        with pytest.raises(MilvusException, match="None response"):
            unpack_execute_dql_response(None, [SearchRequest("a")])

        for code, reason in ((1102, "batch too large"), (3002, "canceled")):
            resp = milvus_pb2.ExecuteDQLResponse(status=_err_status(code, reason))
            with pytest.raises(MilvusException) as exc_info:
                unpack_execute_dql_response(resp, [SearchRequest("a")])
            assert exc_info.value.code == code

    def test_length_mismatch_raises(self):
        resp = milvus_pb2.ExecuteDQLResponse(status=_ok_status(), results=[])
        with pytest.raises(MilvusException, match="mismatch"):
            unpack_execute_dql_response(resp, [SearchRequest("a"), SearchRequest("b")])

    def test_ok_status_without_search_payload_becomes_item_error(self):
        resp = milvus_pb2.ExecuteDQLResponse(
            status=_ok_status(),
            results=[milvus_pb2.DQLResult(status=_ok_status())],
        )
        unpacked = unpack_execute_dql_response(resp, [SearchRequest("a")])
        assert len(unpacked) == 1
        assert unpacked[0].ok is False
        assert "without a search result payload" in unpacked[0].error.message


class TestClientAndSessionSignatures:
    """MilvusClient, AsyncMilvusClient, and both Sessions expose isomorphic execute_dql signatures."""

    @pytest.mark.parametrize(
        "cls",
        [MilvusClient, AsyncMilvusClient, MilvusClientSession, AsyncMilvusClientSession],
    )
    def test_isomorphic_signature_and_keyword_only_controls(self, cls):
        sig = inspect.signature(cls.execute_dql)
        params = list(sig.parameters.values())
        assert [p.name for p in params] == [
            "self",
            "reqs",
            "max_concurrency",
            "timeout",
            "kwargs",
        ]
        assert params[1].kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        assert params[2].kind == inspect.Parameter.KEYWORD_ONLY
        assert params[2].default == 0
        assert params[3].kind == inspect.Parameter.KEYWORD_ONLY
        assert params[3].default is None
        assert params[4].kind == inspect.Parameter.VAR_KEYWORD
        request_type = typing.get_args(params[1].annotation)[0]
        result_type = typing.get_args(sig.return_annotation)[0]
        assert typing.get_origin(request_type) is DQLRequest
        assert typing.get_origin(result_type) is DQLResult
        assert typing.get_args(request_type) == typing.get_args(result_type)

        if sys.version_info >= (3, 11):
            typed, flat = typing.get_overloads(cls.search)
            typed_sig = inspect.signature(typed)
            assert typed_sig.parameters["request"].annotation is SearchRequest
            assert typed_sig.parameters["timeout"].kind == inspect.Parameter.KEYWORD_ONLY
            assert typed_sig.return_annotation is SearchResult
            assert inspect.signature(flat) == inspect.signature(MilvusClient.search)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_client_rejects_positional_max_concurrency_and_batch_db_name(self, is_async):
        if is_async:
            handler = _make_async_handler()
            client, _ = _make_async_client(db_name="app", handler=handler)
            rpc = handler._async_stub.ExecuteDQL
        else:
            client, handler = _make_sync_client(db_name="app")
            rpc = handler._stub.ExecuteDQL

        req = SearchRequest("papers", data=[[0.1, 0.2]])
        with pytest.raises(TypeError):
            call = client.execute_dql([req], 4)  # type: ignore[misc]
            if is_async:
                await call
        with pytest.raises(ParamError, match="db_name"):
            call = client.execute_dql([req], db_name="archive")
            if is_async:
                await call
        if is_async:
            rpc.assert_not_awaited()
        else:
            rpc.assert_not_called()

    def test_sync_session_forwards_cluster_id_and_enforces_open(self):
        parent = MagicMock()
        parent.execute_dql.return_value = [DQLResult(result="ok")]
        session = MilvusClientSession(parent, "cluster-sync-1")

        req = SearchRequest("papers", data=[[0.1, 0.2]])
        out = session.execute_dql([req], max_concurrency=2, timeout=3.0)
        assert out[0].unwrap() == "ok"
        parent.execute_dql.assert_called_once_with(
            [req], max_concurrency=2, timeout=3.0, cluster_id="cluster-sync-1"
        )

        session.close()
        with pytest.raises(MilvusException, match="session is closed"):
            session.execute_dql([req])

    def test_session_cluster_id_and_rls_are_applied_to_each_item(self):
        client, handler = _make_sync_client(db_name="app")
        handler._stub.ExecuteDQL.return_value = milvus_pb2.ExecuteDQLResponse(
            results=[milvus_pb2.DQLResult(status=_err_status(10001, "budget expired"))] * 2
        )
        session = MilvusClientSession(client, "session-cls")
        session.execute_dql(
            [SearchRequest("a", ids=1), SearchRequest("b", ids=2)],
            cluster_id="other",
            rls_principal="alice",
            skip_rls=False,
        )
        for item in handler._stub.ExecuteDQL.call_args.args[0].requests:
            assert _extract_search_param_map(item.search)["cluster_id"] == "session-cls"
            assert item.search.rls_principal == "alice"
            assert item.search.skip_rls is False

    @pytest.mark.asyncio
    async def test_async_session_forwards_cluster_id_and_enforces_open(self):
        parent = MagicMock()
        parent.execute_dql = AsyncMock(return_value=[DQLResult(result="ok")])
        session = AsyncMilvusClientSession(parent, "cluster-async-1")

        req = SearchRequest("papers", data=[[0.1, 0.2]])
        out = await session.execute_dql([req], max_concurrency=3, timeout=4.0)
        assert out[0].unwrap() == "ok"
        parent.execute_dql.assert_awaited_once_with(
            [req], max_concurrency=3, timeout=4.0, cluster_id="cluster-async-1"
        )

        await session.close()
        with pytest.raises(MilvusException, match="session is closed"):
            await session.execute_dql([req])


class TestTypedSingleSearch:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_query_conflicts_precede_connection(self, is_async):
        if is_async:
            client = AsyncMilvusClient()
            get_conn = AsyncMock()
        else:
            client, _ = _make_sync_client()
            get_conn = MagicMock()
        client._get_connection = get_conn

        req = SearchRequest("docs", ids=1)
        for call_fn, match in (
            (lambda: client.session("s").search(req, 1.0), "positional"),
            (lambda: client.search(request=req, filter=""), "filter"),
            (lambda: client.session("s").search(req, expr_params={}), "expr_params"),
        ):
            with pytest.raises(ParamError, match=match):
                res = call_fn()
                if is_async:
                    await res

        if is_async:
            get_conn.assert_not_awaited()
        else:
            get_conn.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize("use_session", [False, True])
    async def test_single_reuses_batch_wire_format_and_database(self, is_async, use_session):
        if is_async:
            handler = _make_async_handler()
            client, _ = _make_async_client(db_name="app", handler=handler)
            stub = handler._async_stub
            describe = AsyncMock(
                return_value={"fields": [{"name": "vec", "type": DataType.FLOAT16_VECTOR}]}
            )
        else:
            client, handler = _make_sync_client(db_name="app")
            stub = handler._stub
            describe = MagicMock(
                return_value={"fields": [{"name": "vec", "type": DataType.FLOAT16_VECTOR}]}
            )

        caller = client.session("cluster") if use_session else client
        del handler._get_schema  # Exercise the real per-DB schema cache.
        handler.describe_collection = describe

        GlobalCache.schema.set("localhost:19530", "app", "shared", {"fields": []})
        GlobalCache.collection_ts.set("localhost:19530", "app", "shared", 11)
        GlobalCache.collection_ts.set("localhost:19530", "archive", "shared", 22)

        sr = milvus_pb2.SearchResults(
            results=_make_search_result_data([7], [0.1234]), session_ts=98
        )
        stub.Search.return_value = sr
        stub.ExecuteDQL.return_value = milvus_pb2.ExecuteDQLResponse(
            results=[milvus_pb2.DQLResult(search=sr)]
        )
        req = SearchRequest(
            "shared",
            data=[b"abcd"],
            anns_field="vec",
            db_name="archive",
            consistency_level="Session",
            round_decimal=2,
        )
        opts = {"timeout": 2.5, "client_request_id": "cid", "rls_principal": "alice"}
        if is_async:
            hits = await caller.search(req, **opts)
            batch = await caller.execute_dql([req], **opts)
            describe.assert_awaited_once()
        else:
            hits = caller.search(request=req, **opts)
            batch = caller.execute_dql([req], **opts)
            describe.assert_called_once()

        assert isinstance(hits, SearchResult)
        assert hits[0].distances == batch[0].unwrap()[0].distances == [0.12]
        assert hits.get_session_ts() == 98
        assert describe.call_args.kwargs["timeout"] == 2.5
        assert describe.call_args.kwargs["context"].get_db_name() == "archive"

        search_call = stub.Search.call_args
        batch_call = stub.ExecuteDQL.call_args
        wire = search_call.args[0]
        assert wire == batch_call.args[0].requests[0].search
        assert wire.db_name == "archive" and wire.guarantee_timestamp == 22
        assert wire.rls_principal == "alice"
        assert _extract_search_param_map(wire).get("cluster_id") == (
            "cluster" if use_session else None
        )
        assert dict(search_call.kwargs["metadata"])["dbname"] == "archive"
        assert dict(search_call.kwargs["metadata"])["client-request-id"] == "cid"
        assert dict(batch_call.kwargs["metadata"])["dbname"] == "app"
        assert dict(batch_call.kwargs["metadata"])["client-request-id"] == "cid"
        assert search_call.kwargs["timeout"] == 2.5
        assert "timeout" not in batch_call.kwargs
        assert client._config.db_name == "app"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_single_protocol_error_precedes_schema_lookup(self, is_async):
        handler = _make_async_handler() if is_async else _make_sync_handler()
        req = SearchRequest(
            "shared", data=[b"abcd"], anns_field="vec", offset=0, search_params={"offset": 1}
        )
        with pytest.raises(ParamError, match="offset"):
            if is_async:
                await handler.search_with_request(req)
            else:
                handler.search_with_request(req)
        if is_async:
            handler._get_schema.assert_not_awaited()
            handler._async_stub.Search.assert_not_awaited()
        else:
            handler._get_schema.assert_not_called()
            handler._stub.Search.assert_not_called()


class TestSharedPrepareAndLocalValidation:
    """Shared search preparation between single search() and execute_dql()."""

    def test_single_search_and_execute_dql_produce_matching_search_request(self):
        """Regression: single GrpcHandler.search and execute_dql share identical preparation."""
        handler = _make_sync_handler()
        ctx = CallContext(db_name="app", client_request_id="req-1")

        sr_proto = milvus_pb2.SearchResults(
            status=_ok_status(),
            results=_make_search_result_data([1], [0.5]),
            session_ts=10,
        )
        handler._stub.Search.return_value = sr_proto
        handler._stub.ExecuteDQL.return_value = milvus_pb2.ExecuteDQLResponse(
            status=_ok_status(),
            results=[milvus_pb2.DQLResult(status=_ok_status(), search=sr_proto)],
        )

        emb = EmbeddingList()
        emb.add([0.1, 0.2])
        agg = SearchAggregation(fields=["category"], size=5)

        handler.search(
            collection_name="docs",
            anns_field="emb",
            param={"metric_type": "COSINE"},
            limit=7,
            data=[emb],
            expression="year >= {y}",
            partition_names=["p1"],
            output_fields=["title"],
            round_decimal=2,
            expr_params={"y": 2024},
            search_aggregation=agg,
            context=ctx,
        )
        single_req = handler._stub.Search.call_args.args[0]

        handler.execute_dql(
            [
                SearchRequest(
                    "docs",
                    data=[emb],
                    anns_field="emb",
                    search_params={"metric_type": "COSINE"},
                    limit=7,
                    filter="year >= {y}",
                    partition_names=["p1"],
                    output_fields=["title"],
                    search_aggregation=agg,
                    round_decimal=2,
                    filter_params={"y": 2024},
                )
            ],
            context=ctx,
        )
        batch_req = handler._stub.ExecuteDQL.call_args.args[0].requests[0].search

        assert batch_req.SerializeToString() == single_req.SerializeToString()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize(
        "bad_data,match",
        [
            ([EmbeddingList()], "empty"),
            (
                [EmbeddingList(np.array([[0.1, 0.2]], dtype=np.float32)), EmbeddingList()],
                "empty",
            ),
            (
                [EmbeddingList(np.array([[0.1, 0.2]], dtype=np.float32)), "mixed"],
                "only EmbeddingList",
            ),
        ],
    )
    async def test_flat_search_rejects_invalid_embedding_lists_before_rpc(
        self, is_async, bad_data, match
    ):
        handler = _make_async_handler() if is_async else _make_sync_handler()
        client, _ = (
            _make_async_client(handler=handler) if is_async else _make_sync_client(handler=handler)
        )
        with pytest.raises(ParamError, match=match):
            if is_async:
                await client.search("docs", data=bad_data, anns_field="emb")
            else:
                client.search("docs", data=bad_data, anns_field="emb")
        handler._get_schema.assert_not_called()
        if is_async:
            handler._async_stub.Search.assert_not_awaited()
        else:
            handler._stub.Search.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_cleared_embedding_list_raises_param_error_before_rpc(self, is_async):
        emb = EmbeddingList(np.array([[0.1, 0.2]], dtype=np.float32))
        req = SearchRequest("docs", data=[emb], anns_field="emb")
        emb.clear()
        handler = _make_async_handler() if is_async else _make_sync_handler()
        client, _ = (
            _make_async_client(handler=handler) if is_async else _make_sync_client(handler=handler)
        )
        with pytest.raises(ParamError, match="empty"):
            if is_async:
                await client.search(req)
            else:
                client.search(req)
        handler._get_schema.assert_not_called()
        if is_async:
            handler._async_stub.Search.assert_not_awaited()
        else:
            handler._stub.Search.assert_not_called()

        # In an execute_dql batch, two-phase validation must reject a cleared
        # EmbeddingList before issuing DescribeCollection for other items.
        batch_handler, batch_rpc = _make_handler(is_async)
        batch_reqs = [
            SearchRequest("col_bytes", data=[b"\x01\x02\x03\x04"], anns_field="vec"),
            req,
        ]
        with pytest.raises(ParamError, match="empty"):
            await _call_execute_dql(batch_handler, is_async, batch_reqs)
        batch_handler._get_schema.assert_not_called()
        batch_rpc.assert_not_called()

        options = {}
        with pytest.raises(ParamError, match="empty"):
            client_search_req_mod.flatten_embedding_list([emb], options)
        assert options == {}

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_two_phase_validation_prevents_schema_or_dql_rpc(self, is_async):
        handler, rpc = _make_handler(is_async)
        reqs = [
            SearchRequest("col_bytes", data=[b"\x01\x02\x03\x04"], anns_field="vec"),
            SearchRequest("col_bad", data=None, ids=None),
        ]
        with pytest.raises(ParamError):
            await _call_execute_dql(handler, is_async, reqs)
        if is_async:
            handler._get_schema.assert_not_awaited()
            rpc.assert_not_awaited()
        else:
            handler._get_schema.assert_not_called()
            rpc.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_flat_search_bytes_without_anns_field_skips_schema_fetch(self, is_async):
        handler = _make_async_handler() if is_async else _make_sync_handler()
        sr = milvus_pb2.SearchResults(
            status=_ok_status(), results=_make_search_result_data([1], [0.1])
        )
        if is_async:
            handler._async_stub.Search.return_value = sr
            await handler.search(
                collection_name="c1",
                anns_field="",
                param={"metric_type": "L2"},
                limit=5,
                data=[b"\x01\x02\x03\x04"],
            )
            handler._get_schema.assert_not_awaited()
        else:
            handler._stub.Search.return_value = sr
            handler.search(
                collection_name="c1",
                anns_field="",
                param={"metric_type": "L2"},
                limit=5,
                data=[b"\x01\x02\x03\x04"],
            )
            handler._get_schema.assert_not_called()


class TestExecuteDQLHandler:
    """Sync and async GrpcHandler.execute_dql transport wiring, budget, and retry boundaries."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_schema_dedup_kwargs_passthrough_and_wire_metadata(self, is_async):
        handler, rpc = _make_handler(is_async)
        GlobalCache.collection_ts.set("localhost:19530", "app", "shared_col", 1111)
        GlobalCache.collection_ts.set("localhost:19530", "archive", "shared_col", 2222)
        schema = {
            "fields": [
                {"name": "id", "type": DataType.INT64},
                {"name": "vec", "type": DataType.FLOAT16_VECTOR},
            ]
        }
        handler._get_schema.return_value = (schema, 0)
        sr = milvus_pb2.SearchResults(
            status=_ok_status(), results=_make_search_result_data(["k1"], [0.4])
        )
        rpc.return_value = milvus_pb2.ExecuteDQLResponse(
            status=_ok_status(),
            results=[milvus_pb2.DQLResult(status=_ok_status(), search=sr)] * 3,
        )

        ctx = CallContext(db_name="app", client_request_id="cid-99")
        reqs = [
            SearchRequest("shared_col", data=[b"\x01\x02\x03\x04"], anns_field="vec"),
            SearchRequest(
                "shared_col", data=[b"\x01\x02\x03\x04"], anns_field="vec", db_name="archive"
            ),
            SearchRequest("shared_col", data=[b"\x01\x02\x03\x04"], anns_field="vec"),
        ]
        out = await _call_execute_dql(
            handler,
            is_async,
            reqs,
            max_concurrency=4,
            timeout=5.0,
            context=ctx,
            cluster_id="cls-1",
            retry_times=2,
            log_level="info",
            custom_decorator_opt="passthrough",
        )
        assert len(out) == 3
        assert out[0].unwrap()[0].ids == ["k1"]

        assert handler._get_schema.call_count == 2
        fetched_dbs = [
            c.kwargs["context"].get_db_name() for c in handler._get_schema.call_args_list
        ]
        assert fetched_dbs == ["app", "archive"]
        schema_kwargs = handler._get_schema.call_args.kwargs
        assert schema_kwargs["timeout"] is None
        assert schema_kwargs["retry_times"] == 2
        assert schema_kwargs["log_level"] == "info"
        assert schema_kwargs["custom_decorator_opt"] == "passthrough"

        wire_req = rpc.call_args.args[0]
        assert wire_req.max_concurrency == 4
        assert wire_req.timeout_ms == 5000
        assert wire_req.requests[0].search.guarantee_timestamp == 1111
        assert wire_req.requests[1].search.guarantee_timestamp == 2222
        rpc_md = dict(rpc.call_args.kwargs["metadata"])
        assert rpc_md["dbname"] == "app"
        assert rpc_md["client-request-id"] == "cid-99"

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_timeout_is_execution_budget_not_grpc_deadline(self, is_async):
        handler, rpc = _make_handler(is_async)
        sr = milvus_pb2.SearchResults(
            status=_ok_status(), results=_make_search_result_data([7], [0.2])
        )
        partial_resp = milvus_pb2.ExecuteDQLResponse(
            status=_ok_status(),
            results=[
                milvus_pb2.DQLResult(status=_ok_status(), search=sr),
                milvus_pb2.DQLResult(status=_err_status(10001, "budget expired")),
            ],
        )

        if is_async:

            async def slow_rpc(request, **kwargs):
                assert "timeout" not in kwargs
                assert request.HasField("timeout_ms") and request.timeout_ms == 10
                await asyncio.sleep(0.04)
                return partial_resp

        else:

            def slow_rpc(request, **kwargs):
                assert "timeout" not in kwargs
                assert request.HasField("timeout_ms") and request.timeout_ms == 10
                time.sleep(0.03)
                return partial_resp

        rpc.side_effect = slow_rpc
        reqs = [
            SearchRequest("c1", data=[[0.1, 0.2]]),
            SearchRequest("c2", data=[[0.3, 0.4]]),
        ]
        res = await _call_execute_dql(handler, is_async, reqs, timeout=0.01)
        assert res[0].ok is True
        assert res[0].unwrap()[0].ids == [7]
        assert res[1].ok is False
        assert res[1].error.code == 10001

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    @pytest.mark.parametrize("code,reason", [(1102, "batch too large"), (3002, "request canceled")])
    async def test_non_retriable_1102_and_3002_do_not_retry(self, is_async, code, reason):
        handler, rpc = _make_handler(is_async)
        rpc.return_value = milvus_pb2.ExecuteDQLResponse(
            status=_err_status(code, reason, retriable=False),
        )
        with pytest.raises(MilvusException) as exc_info:
            await _call_execute_dql(
                handler, is_async, [SearchRequest("c1", data=[[0.1, 0.2]])], retry_times=3
            )
        assert exc_info.value.code == code
        assert rpc.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_unimplemented_propagates_rpc_error_without_retry(self, is_async):
        handler, rpc = _make_handler(is_async)
        rpc.side_effect = _FakeRpcError(
            grpc.StatusCode.UNIMPLEMENTED, "unknown service method ExecuteDQL"
        )
        with pytest.raises(grpc.RpcError) as exc_info:
            await _call_execute_dql(
                handler, is_async, [SearchRequest("c1", data=[[0.1, 0.2]])], retry_times=3
            )
        assert exc_info.value.code() == grpc.StatusCode.UNIMPLEMENTED
        assert rpc.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_error_handler_wraps_unexpected_exception(self, is_async):
        handler, _ = _make_handler(is_async)
        handler._get_schema.side_effect = RuntimeError("unexpected boom")
        with pytest.raises(MilvusException, match="unexpected boom"):
            await _call_execute_dql(
                handler,
                is_async,
                [SearchRequest("c1", data=[b"\x01\x02\x03\x04"], anns_field="vec")],
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_partial_item_failures_never_resend_batch(self, is_async):
        handler, rpc = _make_handler(is_async)
        sr = milvus_pb2.SearchResults(
            status=_ok_status(), results=_make_search_result_data([1], [0.1])
        )
        rpc.return_value = milvus_pb2.ExecuteDQLResponse(
            status=_ok_status(),
            results=[
                milvus_pb2.DQLResult(status=_ok_status(), search=sr),
                milvus_pb2.DQLResult(
                    status=_err_status(
                        ErrorCode.RATE_LIMIT,
                        "rate limited",
                        error_code=common_pb2.RateLimit,
                        retriable=True,
                    )
                ),
            ],
        )
        out = await _call_execute_dql(
            handler,
            is_async,
            [SearchRequest("c1", data=[[0.1, 0.2]]), SearchRequest("c2", data=[[0.3, 0.4]])],
            retry_times=5,
            retry_on_rate_limit=True,
        )
        assert rpc.call_count == 1
        assert out[0].ok is True
        assert out[1].ok is False
        assert out[1].error.code == ErrorCode.RATE_LIMIT

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_no_resend_if_decoding_an_outer_success_raises(self, is_async):
        handler, rpc = _make_handler(is_async)
        rpc.return_value = milvus_pb2.ExecuteDQLResponse(
            results=[milvus_pb2.DQLResult(search=milvus_pb2.SearchResults())],
        )
        with patch.object(
            SearchRequest,
            "_unpack_dql_result",
            side_effect=MilvusException(code=ErrorCode.RATE_LIMIT, message="local error"),
        ), pytest.raises(MilvusException, match="local error"):
            await _call_execute_dql(handler, is_async, [SearchRequest("c", ids=1)], retry_times=1)
        assert rpc.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_none_response_raises_milvus_exception(self, is_async):
        handler, rpc = _make_handler(is_async)
        rpc.return_value = None
        with pytest.raises(MilvusException, match="None response"):
            await _call_execute_dql(handler, is_async, [SearchRequest("c1", data=[[0.1, 0.2]])])
        assert rpc.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("is_async", [False, True])
    async def test_transient_unavailable_retries_and_recovers(self, is_async):
        handler, rpc = _make_handler(is_async)
        sr = milvus_pb2.SearchResults(
            status=_ok_status(), results=_make_search_result_data([5], [0.2])
        )
        ok_resp = milvus_pb2.ExecuteDQLResponse(
            status=_ok_status(),
            results=[milvus_pb2.DQLResult(status=_ok_status(), search=sr)],
        )
        rpc.side_effect = [
            _FakeRpcError(grpc.StatusCode.UNAVAILABLE, "transient"),
            ok_resp,
        ]
        sleep_patch = (
            patch("pymilvus.decorators.asyncio.sleep", new_callable=AsyncMock)
            if is_async
            else patch("pymilvus.decorators.time.sleep")
        )
        with sleep_patch:
            out = await _call_execute_dql(
                handler, is_async, [SearchRequest("c1", ids=123)], retry_times=3, log_level="debug"
            )
        assert out[0].unwrap()[0].ids == [5]
        assert rpc.call_count == 2
        if not is_async:
            handler.set_onetime_loglevel.assert_called_with("debug")

    def test_sync_outer_rate_limit_retries_when_enabled_and_stops_when_disabled(self):
        handler = _make_sync_handler()
        sr = milvus_pb2.SearchResults(
            status=_ok_status(), results=_make_search_result_data([1], [0.1])
        )
        rate_limited = milvus_pb2.ExecuteDQLResponse(
            status=_err_status(
                ErrorCode.RATE_LIMIT, "queue full", error_code=common_pb2.RateLimit, retriable=True
            )
        )
        ok_resp = milvus_pb2.ExecuteDQLResponse(
            status=_ok_status(),
            results=[milvus_pb2.DQLResult(status=_ok_status(), search=sr)],
        )
        handler._stub.ExecuteDQL.side_effect = [rate_limited, ok_resp]
        with patch("pymilvus.decorators.time.sleep"):
            out = handler.execute_dql([SearchRequest("c1", data=[[0.1, 0.2]])], retry_times=3)
        assert len(out) == 1
        assert out[0].ok is True
        assert handler._stub.ExecuteDQL.call_count == 2

        handler._stub.ExecuteDQL.reset_mock()
        handler._stub.ExecuteDQL.side_effect = [rate_limited]
        with pytest.raises(MilvusException) as exc_info:
            handler.execute_dql(
                [SearchRequest("c1", data=[[0.1, 0.2]])],
                retry_times=3,
                retry_on_rate_limit=False,
            )
        assert exc_info.value.code == ErrorCode.RATE_LIMIT
        assert handler._stub.ExecuteDQL.call_count == 1

    @pytest.mark.asyncio
    @pytest.mark.parametrize("retry", [True, False])
    async def test_async_zero_budget_is_not_a_retry_deadline(self, retry):
        handler = _make_async_handler()
        rpc = handler._async_stub.ExecuteDQL
        rpc.side_effect = [
            milvus_pb2.ExecuteDQLResponse(status=_err_status(ErrorCode.RATE_LIMIT, "busy")),
            milvus_pb2.ExecuteDQLResponse(
                results=[milvus_pb2.DQLResult(status=_err_status(10001, "budget expired"))]
            ),
        ]
        with patch("asyncio.wait_for") as wait_for:
            call = handler.execute_dql(
                [SearchRequest("c", ids=1)], timeout=0, retry_on_rate_limit=retry, retry_times=1
            )
            if retry:
                assert (await call)[0].error.code == 10001
                assert rpc.await_count == 2
            else:
                with pytest.raises(MilvusException, match="busy"):
                    await call
                rpc.assert_awaited_once()
            wait_for.assert_not_called()
        for args in rpc.await_args_list:
            assert args.args[0].HasField("timeout_ms") and args.args[0].timeout_ms == 0
            assert "timeout" not in args.kwargs


class TestDQLArchitectureGuards:
    """Contract guards keeping flat search, Prepare, handlers, and DQLRequest subclasses aligned."""

    def test_flat_search_and_prepare_params_stay_in_sync_with_search_request(self):
        sr_fields = {f.name for f in fields(SearchRequest)}

        # Client flat search methods -> SearchRequest
        for cls in (MilvusClient, AsyncMilvusClient):
            flat_params = set(inspect.signature(cls._search_flat).parameters) - {
                "self",
                "timeout",
                "kwargs",
            }
            missing = flat_params - sr_fields
            assert not missing, (
                f"{cls.__name__}._search_flat has query param(s) missing from SearchRequest: "
                f"{sorted(missing)}. Add them to SearchRequest and SearchRequest._to_proto()."
            )

        # Handler flat search methods -> SearchRequest
        handler_aliases = {"param": "search_params", "expression": "filter"}
        for cls in (GrpcHandler, AsyncGrpcHandler):
            raw_params = set(inspect.signature(cls.search).parameters) - {
                "self",
                "timeout",
                "context",
                "kwargs",
            }
            mapped = {handler_aliases.get(p, p) for p in raw_params}
            missing = mapped - sr_fields
            assert not missing, (
                f"{cls.__name__}.search has query param(s) missing from SearchRequest: "
                f"{sorted(missing)}. Add them to SearchRequest and SearchRequest._to_proto()."
            )

        # Prepare.search_requests_with_expr -> SearchRequest
        prepare_aliases = {"param": "search_params", "expr": "filter"}
        raw_prepare = set(inspect.signature(Prepare.search_requests_with_expr).parameters) - {
            "cls",
            "use_default_consistency",
            "kwargs",
        }
        mapped_prepare = {prepare_aliases.get(p, p) for p in raw_prepare}
        missing_prepare = mapped_prepare - sr_fields
        assert not missing_prepare, (
            f"Prepare.search_requests_with_expr has param(s) missing from SearchRequest: "
            f"{sorted(missing_prepare)}. Add them to SearchRequest and SearchRequest._to_proto()."
        )

    def test_all_dql_request_subclasses_follow_contract(self):
        forbidden_fields = {
            "timeout",
            "retry_times",
            "retry_on_rate_limit",
            "client_request_id",
            "cluster_id",
            "rls_principal",
            "skip_rls",
            "expr_params",
        }
        subclasses = [
            cls for cls in DQLRequest.__subclasses__() if cls.__module__.startswith("pymilvus.")
        ]
        assert subclasses, "Expected at least one concrete DQLRequest subclass under pymilvus.*"

        for cls in subclasses:
            assert (
                is_dataclass(cls) and cls.__dataclass_params__.frozen
            ), f"{cls.__name__} must be a frozen dataclass"
            sig = inspect.signature(cls.__init__)
            params = [p for name, p in sig.parameters.items() if name != "self"]
            for idx, param in enumerate(params):
                assert param.kind not in (
                    inspect.Parameter.VAR_POSITIONAL,
                    inspect.Parameter.VAR_KEYWORD,
                ), f"{cls.__name__}.__init__ must have a closed signature (no *args/**kwargs)"
                if idx == 0:
                    assert param.name == "collection_name"
                else:
                    assert (
                        param.kind is inspect.Parameter.KEYWORD_ONLY
                    ), f"{cls.__name__}.__init__ parameter {param.name!r} must be keyword-only"
            field_names = {f.name for f in fields(cls)}
            leaked = field_names & forbidden_fields
            assert (
                not leaked
            ), f"{cls.__name__} must not include call/session option(s): {sorted(leaked)}"
            assert not hasattr(cls, "replace")
            assert not hasattr(cls, "to_proto")

    def test_dql_module_has_no_reverse_import_on_concrete_requests(self):
        tree = ast.parse(Path(client_dql_mod.__file__).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.endswith(
                    "_request"
                ), f"dql.py must not reverse-import concrete request module {node.module!r}"
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.endswith(
                        "_request"
                    ), f"dql.py must not reverse-import concrete request module {alias.name!r}"

    def test_handler_search_with_request_and_execute_dql_are_symmetric(self):
        for method_name in ("search_with_request", "execute_dql"):
            sync_sig = inspect.signature(getattr(GrpcHandler, method_name))
            async_sig = inspect.signature(getattr(AsyncGrpcHandler, method_name))
            assert list(sync_sig.parameters) == list(
                async_sig.parameters
            ), f"GrpcHandler.{method_name} and AsyncGrpcHandler.{method_name} parameters diverged"
            for name in sync_sig.parameters:
                assert sync_sig.parameters[name].kind == async_sig.parameters[name].kind
                assert sync_sig.parameters[name].default == async_sig.parameters[name].default
