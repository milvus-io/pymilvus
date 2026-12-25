from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pymilvus import (
    AnnSearchRequest,
    AsyncMilvusClient,
    ExplainFormat,
    ExplainLevel,
    ExplainResult,
    MilvusClient,
    RRFRanker,
    SearchRequest,
)
from pymilvus.client.async_grpc_handler import AsyncGrpcHandler
from pymilvus.client.asynch import SearchFuture
from pymilvus.client.constants import (
    COLLECTION_ID,
    EXPLAIN,
    EXPLAIN_FORMAT,
    INDEX_HINT_STRICT,
    INDEX_HINTS,
)
from pymilvus.client.grpc_handler import GrpcHandler
from pymilvus.client.iterator import (
    AsyncQueryIterator,
    QueryIterator,
    SearchIterator,
    SearchIteratorV2,
)
from pymilvus.client.prepare import Prepare
from pymilvus.client.search_result import SearchResult
from pymilvus.client.types import (
    DataType,
    ExtraList,
    HybridExtraList,
    Status,
    extract_explain_result,
)
from pymilvus.client.utils import get_params
from pymilvus.exceptions import ParamError
from pymilvus.grpc_gen import common_pb2, milvus_pb2, schema_pb2


def _kv_map(kvs) -> dict:
    return {kv.key: kv.value for kv in kvs}


def _make_sync_handler() -> GrpcHandler:
    channel = MagicMock()
    channel._unary_unary_interceptors = []
    handler = GrpcHandler(channel=channel)
    handler._stub = MagicMock()
    return handler


def _make_async_handler() -> AsyncGrpcHandler:
    channel = MagicMock()
    channel._unary_unary_interceptors = []
    handler = AsyncGrpcHandler(channel=channel)
    handler._is_channel_ready = True
    handler.ensure_channel_ready = AsyncMock()
    handler._async_stub = AsyncMock()
    return handler


def _make_search_results_pb(
    nq: int = 1,
    explain_pb: milvus_pb2.ExplainResult | None = None,
) -> milvus_pb2.SearchResults:
    topks = [1] * nq
    ids = list(range(1, nq + 1))
    scores = [0.1 * i for i in range(1, nq + 1)]
    res_data = schema_pb2.SearchResultData(
        num_queries=nq,
        top_k=1 if nq > 0 else 0,
        topks=topks,
        scores=scores,
        ids=schema_pb2.IDs(int_id=schema_pb2.LongArray(data=ids)) if nq > 0 else schema_pb2.IDs(),
        primary_field_name="id",
    )
    kwargs = {
        "status": common_pb2.Status(code=0),
        "results": res_data,
        "collection_name": "coll",
        "session_ts": 42,
    }
    if explain_pb is not None:
        kwargs["explain"] = explain_pb
    return milvus_pb2.SearchResults(**kwargs)


def _make_query_results_pb(
    explain_pb: milvus_pb2.ExplainResult | None = None,
) -> milvus_pb2.QueryResults:
    id_field = schema_pb2.FieldData(
        type=DataType.INT64,
        field_name="id",
        scalars=schema_pb2.ScalarField(long_data=schema_pb2.LongArray(data=[1, 2])),
    )
    kwargs = {
        "status": common_pb2.Status(code=0),
        "fields_data": [id_field],
        "collection_name": "coll",
        "output_fields": ["id"],
        "session_ts": 99,
    }
    if explain_pb is not None:
        kwargs["explain"] = explain_pb
    return milvus_pb2.QueryResults(**kwargs)


class TestHintsAndExplainRequestEncoding:
    def test_prepare_search_hints_and_explain_top_level_only(self):
        req = Prepare.search_requests_with_expr(
            collection_name="coll",
            anns_field="vec",
            param={"metric_type": "L2", "params": {"ef": 64}},
            limit=10,
            data=[[0.1, 0.2]],
            index_hints=["idx_a", "idx_b"],
            index_hint_strict=True,
            explain=ExplainLevel.DETAIL,
            explain_format=ExplainFormat.JSON,
        )
        sp = _kv_map(req.search_params)
        assert sp[INDEX_HINTS] == '["idx_a","idx_b"]'
        assert sp[INDEX_HINT_STRICT] == "true"
        assert sp[EXPLAIN] == "detail"
        assert sp[EXPLAIN_FORMAT] == "json"
        # Must NOT leak into nested search_params["params"] JSON!
        assert INDEX_HINTS not in sp["params"]
        assert INDEX_HINT_STRICT not in sp["params"]
        assert EXPLAIN not in sp["params"]
        assert EXPLAIN_FORMAT not in sp["params"]

    def test_prepare_search_param_dict_promotion_and_ambiguity(self):
        # Empty list opt-out and False booleans must be preserved accurately
        param_in = {
            "metric_type": "L2",
            "index_hints": [],
            "index_hint_strict": False,
            "explain": False,
        }
        req = Prepare.search_requests_with_expr(
            collection_name="coll",
            anns_field="vec",
            param=param_in,
            limit=5,
            data=[[0.1, 0.2]],
        )
        sp = _kv_map(req.search_params)
        assert sp[INDEX_HINTS] == "[]"
        assert sp[INDEX_HINT_STRICT] == "false"
        assert sp[EXPLAIN] == "false"
        assert INDEX_HINTS not in sp["params"]
        assert "index_hints" in param_in  # caller dict not mutated
        # Calling _extract_hint_and_explain_params directly must also leave param read-only
        direct_kvs = Prepare._extract_hint_and_explain_params({}, param=param_in)
        assert len(direct_kvs) == 3
        assert "index_hints" in param_in and "explain" in param_in

        with pytest.raises(ParamError, match="both in kwargs and param"):
            Prepare.search_requests_with_expr(
                collection_name="coll",
                anns_field="vec",
                param={"metric_type": "L2", "index_hints": ["a"]},
                limit=5,
                data=[[0.1, 0.2]],
                index_hints=["b"],
            )

    def test_prepare_validation_errors(self):
        with pytest.raises(ParamError, match="index_hints must be a list of strings"):
            Prepare.search_requests_with_expr(
                "coll", "vec", {}, 5, data=[[0.1]], index_hints="idx_a"
            )
        with pytest.raises(ParamError, match="index_hints must be a list of strings"):
            Prepare.search_requests_with_expr("coll", "vec", {}, 5, data=[[0.1]], index_hints=[123])
        with pytest.raises(ParamError, match="index_hint_strict must be a bool"):
            Prepare.search_requests_with_expr(
                "coll", "vec", {}, 5, data=[[0.1]], index_hint_strict="true"
            )
        with pytest.raises(ParamError, match="explain must be a bool or str"):
            Prepare.search_requests_with_expr("coll", "vec", {}, 5, data=[[0.1]], explain=123)
        with pytest.raises(ParamError, match="explain_format must be a str"):
            Prepare.search_requests_with_expr(
                "coll", "vec", {}, 5, data=[[0.1]], explain_format=123
            )

    def test_prepare_query_hints_and_explain(self):
        req = Prepare.query_request(
            "coll",
            "id > 0",
            ["id"],
            [],
            index_hints=["idx_sort"],
            index_hint_strict=True,
            explain=True,
            explain_format="json",
        )
        qp = _kv_map(req.query_params)
        assert qp[INDEX_HINTS] == '["idx_sort"]'
        assert qp[INDEX_HINT_STRICT] == "true"
        assert qp[EXPLAIN] == "true"
        assert qp[EXPLAIN_FORMAT] == "json"

    def test_ann_search_request_hints_and_defensive_copy(self):
        hints = ["idx_1"]
        req = AnnSearchRequest(
            data=[[0.1, 0.2]],
            anns_field="vec",
            param={"metric_type": "L2"},
            limit=5,
            index_hints=hints,
            index_hint_strict=False,
        )
        hints.append("mutated")
        assert req.index_hints == ["idx_1"]
        assert req.index_hint_strict is False

        with pytest.raises(ParamError, match="index_hints must be a list of strings"):
            AnnSearchRequest([[0.1]], "vec", {}, 5, index_hints="idx_1")
        with pytest.raises(ParamError, match="index_hint_strict must be a bool"):
            AnnSearchRequest([[0.1]], "vec", {}, 5, index_hint_strict=1)

    def test_typed_search_request_hints_explain_and_dql_unpack(self):
        req = SearchRequest(
            "coll",
            data=[[0.1, 0.2]],
            anns_field="vec",
            search_params={"metric_type": "L2", "params": {"ef": 32}},
            limit=5,
            index_hints=["idx_a"],
            index_hint_strict=True,
            explain=ExplainLevel.DETAIL,
            explain_format=ExplainFormat.JSON,
        )
        pb = req._to_proto()
        sp = _kv_map(pb.search_params)
        assert sp[INDEX_HINTS] == '["idx_a"]'
        assert sp[INDEX_HINT_STRICT] == "true"
        assert sp[EXPLAIN] == "detail"
        assert sp[EXPLAIN_FORMAT] == "json"
        assert INDEX_HINTS not in sp["params"]

        explain_pb = milvus_pb2.ExplainResult(format="json", text='{"op":"search"}')
        dql_item = milvus_pb2.DQLResult(
            status=common_pb2.Status(code=0),
            search=_make_search_results_pb(nq=1, explain_pb=explain_pb),
        )
        unpacked = req._unpack_dql_result(dql_item)
        assert unpacked.ok
        assert unpacked.unwrap().explain == ExplainResult(format="json", text='{"op":"search"}')

        with pytest.raises(ParamError, match="index_hints must be a list of strings"):
            SearchRequest("coll", data=[[0.1]], index_hints="idx_a")
        with pytest.raises(ParamError, match="index_hint_strict must be a bool"):
            SearchRequest("coll", data=[[0.1]], index_hint_strict="true")
        with pytest.raises(ParamError, match="explain must be a bool or str"):
            SearchRequest("coll", data=[[0.1]], explain=123)
        with pytest.raises(ParamError, match="explain_format must be a str"):
            SearchRequest("coll", data=[[0.1]], explain_format=123)

    def test_hybrid_search_isolates_outer_explain_and_hints_from_subrequests(self):
        handler = _make_sync_handler()
        explain_pb = milvus_pb2.ExplainResult(format="json", text='{"query_type":"hybrid_search"}')
        handler._stub.HybridSearch.return_value = _make_search_results_pb(
            nq=1, explain_pb=explain_pb
        )

        req_inherit = AnnSearchRequest([[0.1, 0.2]], "vec1", {"metric_type": "L2"}, 5)
        req_opt_out = AnnSearchRequest(
            [[0.1, 0.2]], "vec2", {"metric_type": "L2"}, 5, index_hints=[]
        )
        req_override = AnnSearchRequest(
            [[0.1, 0.2]],
            "vec3",
            {"metric_type": "L2"},
            5,
            index_hints=["idx_sub"],
            index_hint_strict=False,
        )

        with patch(
            "pymilvus.client.grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            res = handler.hybrid_search(
                "coll",
                [req_inherit, req_opt_out, req_override],
                RRFRanker(),
                limit=5,
                index_hints=["idx_outer"],
                index_hint_strict=True,
                explain=ExplainLevel.SUMMARY,
                explain_format=ExplainFormat.JSON,
            )

        sent = handler._stub.HybridSearch.call_args[0][0]
        rank_params = _kv_map(sent.rank_params)
        assert rank_params[INDEX_HINTS] == '["idx_outer"]'
        assert rank_params[INDEX_HINT_STRICT] == "true"
        assert rank_params[EXPLAIN] == "summary"
        assert rank_params[EXPLAIN_FORMAT] == "json"

        sub0 = _kv_map(sent.requests[0].search_params)
        assert INDEX_HINTS not in sub0
        assert INDEX_HINT_STRICT not in sub0
        assert EXPLAIN not in sub0
        assert EXPLAIN_FORMAT not in sub0

        sub1 = _kv_map(sent.requests[1].search_params)
        assert sub1[INDEX_HINTS] == "[]"
        assert INDEX_HINT_STRICT not in sub1
        assert EXPLAIN not in sub1
        assert EXPLAIN_FORMAT not in sub1

        sub2 = _kv_map(sent.requests[2].search_params)
        assert sub2[INDEX_HINTS] == '["idx_sub"]'
        assert sub2[INDEX_HINT_STRICT] == "false"
        assert EXPLAIN not in sub2
        assert EXPLAIN_FORMAT not in sub2

        assert res.explain == ExplainResult(format="json", text='{"query_type":"hybrid_search"}')
        assert res.explain.data == {"query_type": "hybrid_search"}
        assert res.explain.json() == {"query_type": "hybrid_search"}

    @pytest.mark.asyncio
    async def test_async_hybrid_search_isolates_outer_explain_and_hints(self):
        handler = _make_async_handler()
        explain_pb = milvus_pb2.ExplainResult(format="text", text="hybrid_search\n")
        handler._async_stub.HybridSearch = AsyncMock(
            return_value=_make_search_results_pb(nq=1, explain_pb=explain_pb)
        )

        req_opt_out = AnnSearchRequest(
            [[0.1, 0.2]], "vec1", {"metric_type": "L2"}, 5, index_hints=[]
        )
        req_sub_strict = AnnSearchRequest(
            [[0.1, 0.2]],
            "vec2",
            {"metric_type": "L2"},
            5,
            index_hints=["idx_sub"],
            index_hint_strict=False,
        )
        with patch(
            "pymilvus.client.async_grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            res = await handler.hybrid_search(
                "coll",
                [req_opt_out, req_sub_strict],
                RRFRanker(),
                limit=5,
                index_hints=["idx_outer"],
                index_hint_strict=True,
                explain="detail",
                explain_format="text",
            )

        sent = handler._async_stub.HybridSearch.call_args[0][0]
        rank_params = _kv_map(sent.rank_params)
        assert rank_params[INDEX_HINTS] == '["idx_outer"]'
        assert rank_params[INDEX_HINT_STRICT] == "true"
        assert rank_params[EXPLAIN] == "detail"
        assert rank_params[EXPLAIN_FORMAT] == "text"

        sub0 = _kv_map(sent.requests[0].search_params)
        assert sub0[INDEX_HINTS] == "[]"
        assert INDEX_HINT_STRICT not in sub0
        assert EXPLAIN not in sub0
        assert EXPLAIN_FORMAT not in sub0
        sub1 = _kv_map(sent.requests[1].search_params)
        assert sub1[INDEX_HINTS] == '["idx_sub"]'
        assert sub1[INDEX_HINT_STRICT] == "false"
        assert res.explain == ExplainResult(format="text", text="hybrid_search\n")


class TestExplainResultPropagation:
    def test_explain_result_helpers(self):
        assert str(ExplainLevel.SUMMARY) == "summary"
        assert str(ExplainFormat.JSON) == "json"

        json_res = ExplainResult(format="json", text='{"query_type":"search","segments":2}')
        assert bool(json_res) is True
        assert str(json_res) == '{"query_type":"search","segments":2}'
        assert "ExplainResult(" in repr(json_res)
        assert (json_res == "not_explain") is False
        assert json_res.json() == {"query_type": "search", "segments": 2}
        assert json_res.data == {"query_type": "search", "segments": 2}
        assert json_res.data is json_res.data  # cached

        text_res = ExplainResult(format="text", text="search (segments=2)\n")
        assert text_res.data is None
        with pytest.raises(ValueError, match="not 'json'"):
            text_res.json()

        assert ExplainResult.from_proto(None) is None
        assert ExplainResult.from_proto(milvus_pb2.ExplainResult()) is None
        assert ExplainResult.from_proto(SimpleNamespace(format=123, text=456)) is None
        assert extract_explain_result(None) is None
        assert extract_explain_result(SimpleNamespace(explain=text_res)) == text_res
        assert get_params({"index_hints": ["idx_a"], "ef": 64}) == {"ef": 64}

    def test_search_and_zero_nq_and_future_explain(self):
        handler = _make_sync_handler()
        explain_pb = milvus_pb2.ExplainResult(format="text", text="search (segments=1)\n")
        handler._stub.Search.return_value = _make_search_results_pb(nq=0, explain_pb=explain_pb)

        with patch(
            "pymilvus.client.grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            res = handler.search("coll", "vec", {}, 5, data=[[0.1]], explain="summary")
        assert len(res) == 0
        assert res.explain == ExplainResult(format="text", text="search (segments=1)\n")

        # Without explain in response -> res.explain is None
        handler._stub.Search.return_value = _make_search_results_pb(nq=2)
        with patch(
            "pymilvus.client.grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            res_no_explain = handler.search("coll", "vec", {}, 5, data=[[0.1], [0.2]])
        assert len(res_no_explain) == 2
        assert res_no_explain.explain is None

        # SearchFuture propagates explain
        grpc_future = MagicMock()
        grpc_future.result.return_value = _make_search_results_pb(nq=1, explain_pb=explain_pb)
        fut = SearchFuture(grpc_future)
        fut_res = fut.result()
        assert isinstance(fut_res, SearchResult)
        assert fut_res.explain == ExplainResult(format="text", text="search (segments=1)\n")

    @pytest.mark.asyncio
    async def test_async_search_and_query_explain(self):
        handler = _make_async_handler()
        explain_pb = milvus_pb2.ExplainResult(format="json", text='{"rows":2}')
        handler._async_stub.Search = AsyncMock(
            return_value=_make_search_results_pb(nq=1, explain_pb=explain_pb)
        )
        handler._async_stub.Query = AsyncMock(
            return_value=_make_query_results_pb(explain_pb=explain_pb)
        )
        with patch(
            "pymilvus.client.async_grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            search_res = await handler.search("coll", "vec", {}, 5, data=[[0.1]], explain="summary")
            query_res = await handler.query("coll", "id > 0", ["id"], explain="summary")
        assert search_res.explain.data == {"rows": 2}
        assert isinstance(query_res, HybridExtraList)
        assert query_res.explain.data == {"rows": 2}

    def test_sync_query_and_empty_collection_explain(self):
        handler = _make_sync_handler()
        explain_pb = milvus_pb2.ExplainResult(format="text", text="query (segments=0)\n")
        handler._stub.Query.return_value = _make_query_results_pb(explain_pb=explain_pb)

        with patch(
            "pymilvus.client.grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            res = handler.query("coll", "id > 0", ["id"], explain="summary")
        assert isinstance(res, HybridExtraList)
        assert res.explain == ExplainResult(format="text", text="query (segments=0)\n")

        # Empty collection preserves explain via ExtraList
        handler._stub.Query.return_value = milvus_pb2.QueryResults(
            status=common_pb2.Status(code=Status.EMPTY_COLLECTION),
            explain=explain_pb,
        )
        with patch(
            "pymilvus.client.grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            empty_res = handler.query("coll", "id > 0", ["id"], explain="summary")
        assert isinstance(empty_res, ExtraList)
        assert list(empty_res) == []
        assert empty_res.explain == ExplainResult(format="text", text="query (segments=0)\n")

        # Empty collection without explain stays plain []
        handler._stub.Query.return_value = milvus_pb2.QueryResults(
            status=common_pb2.Status(code=Status.EMPTY_COLLECTION),
        )
        with patch(
            "pymilvus.client.grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            plain_empty = handler.query("coll", "id > 0", ["id"])
        assert plain_empty == []
        assert type(plain_empty) is list


class TestIteratorsHintsAndRejectExplain:
    def test_search_iterator_v2_forwards_hints_and_rejects_explain(self):
        handler = MagicMock()
        handler.describe_collection.return_value = {COLLECTION_ID: 1001}
        probe_res = MagicMock()
        probe_res.get_search_iterator_v2_results_info.return_value = MagicMock(
            token="tok", last_bound=0.5, cursor=""
        )
        probe_res.get_session_ts.return_value = 12345
        handler.search.return_value = probe_res

        it = SearchIteratorV2(
            handler=handler,
            context=None,
            collection_name="coll",
            data=[[0.1, 0.2]],
            batch_size=10,
            search_params={"metric_type": "L2"},
            rpc_options={INDEX_HINTS: ["idx_a"], INDEX_HINT_STRICT: True},
        )
        assert it is not None
        search_kwargs = handler.search.call_args.kwargs
        assert search_kwargs[INDEX_HINTS] == ["idx_a"]
        assert search_kwargs[INDEX_HINT_STRICT] is True

        # Rejects explain in rpc_options, top-level search_params, and nested params before any RPC
        handler.reset_mock()
        for bad_rpc, bad_sp in [
            ({EXPLAIN: "summary"}, {"metric_type": "L2"}),
            ({EXPLAIN_FORMAT: "json"}, {"metric_type": "L2"}),
            ({}, {"metric_type": "L2", EXPLAIN: "summary"}),
            ({}, {"metric_type": "L2", "params": {EXPLAIN_FORMAT: "json"}}),
        ]:
            with pytest.raises(ParamError, match="not supported for search_iterator_v2"):
                SearchIteratorV2(
                    handler=handler,
                    context=None,
                    collection_name="coll",
                    data=[[0.1, 0.2]],
                    batch_size=10,
                    search_params=bad_sp,
                    rpc_options=bad_rpc,
                )
        handler.describe_collection.assert_not_called()
        handler.search.assert_not_called()

    def test_search_iterator_v1_rejects_explain(self):
        handler = MagicMock()
        schema = {"fields": [{"name": "id", "type": DataType.INT64, "is_primary": True}]}
        for bad_rpc, bad_sp in [
            ({EXPLAIN: "summary"}, {"metric_type": "L2"}),
            ({EXPLAIN_FORMAT: "json"}, {"metric_type": "L2"}),
            ({}, {"metric_type": "L2", EXPLAIN: True}),
            ({}, {"metric_type": "L2", "params": {EXPLAIN: "detail"}}),
        ]:
            with pytest.raises(ParamError, match="not supported for search_iterator"):
                SearchIterator(
                    handler=handler,
                    context=None,
                    collection_name="coll",
                    data=[[0.1, 0.2]],
                    ann_field="vec",
                    param=bad_sp,
                    batch_size=10,
                    schema=schema,
                    rpc_options=bad_rpc,
                )
        handler.describe_collection.assert_not_called()
        handler.search.assert_not_called()

    def test_query_iterator_forwards_hints_and_rejects_explain(self):
        handler = MagicMock()
        handler.describe_collection.return_value = {COLLECTION_ID: 1001}
        handler.query.return_value = HybridExtraList([], [], extra={"iterator_session_ts": 100})
        schema = {"fields": [{"name": "id", "type": DataType.INT64, "is_primary": True}]}

        it = QueryIterator(
            handler=handler,
            context=None,
            collection_name="coll",
            batch_size=10,
            expr="id > 0",
            schema=schema,
            rpc_options={INDEX_HINTS: ["idx_sort"], INDEX_HINT_STRICT: False},
        )
        it.next()
        query_kwargs = handler.query.call_args.kwargs
        assert query_kwargs[INDEX_HINTS] == ["idx_sort"]
        assert query_kwargs[INDEX_HINT_STRICT] is False

        handler.reset_mock()
        for bad_rpc in ({EXPLAIN: "summary"}, {EXPLAIN_FORMAT: "json"}):
            with pytest.raises(ParamError, match="not supported for query_iterator"):
                QueryIterator(
                    handler=handler,
                    context=None,
                    collection_name="coll",
                    batch_size=10,
                    expr="id > 0",
                    schema=schema,
                    rpc_options=bad_rpc,
                )
        handler.describe_collection.assert_not_called()
        handler.query.assert_not_called()

    @pytest.mark.asyncio
    async def test_async_query_iterator_forwards_hints_and_rejects_explain(self):
        handler = AsyncMock()
        handler.describe_collection = AsyncMock(return_value={COLLECTION_ID: 1001})
        handler.query = AsyncMock(
            return_value=HybridExtraList([], [], extra={"iterator_session_ts": 100})
        )
        schema = {
            COLLECTION_ID: 1001,
            "fields": [{"name": "id", "type": DataType.INT64, "is_primary": True}],
        }

        it = await AsyncQueryIterator.create(
            handler=handler,
            context=None,
            collection_name="coll",
            batch_size=10,
            expr="id > 0",
            schema=schema,
            rpc_options={INDEX_HINTS: ["idx_sort"], INDEX_HINT_STRICT: True},
        )
        await it.next()
        query_kwargs = handler.query.call_args.kwargs
        assert query_kwargs[INDEX_HINTS] == ["idx_sort"]
        assert query_kwargs[INDEX_HINT_STRICT] is True

        handler.reset_mock()
        for bad_rpc in ({EXPLAIN: "summary"}, {EXPLAIN_FORMAT: "json"}):
            with pytest.raises(ParamError, match="not supported for async_query_iterator"):
                await AsyncQueryIterator.create(
                    handler=handler,
                    context=None,
                    collection_name="coll",
                    batch_size=10,
                    expr="id > 0",
                    schema=schema,
                    rpc_options=bad_rpc,
                )
        handler.describe_collection.assert_not_called()
        handler.query.assert_not_called()


class TestMilvusClientForwarding:
    def test_sync_client_forwards_hints_and_explain(self):
        handler = MagicMock()
        handler._get_schema.return_value = (
            {"fields": [{"name": "id", "type": DataType.INT64, "is_primary": True}]},
            0,
        )
        client = MilvusClient.__new__(MilvusClient)
        client._get_connection = MagicMock(return_value=handler)
        client._generate_call_context = MagicMock(return_value=None)
        client._with_cluster_id = lambda kw: kw

        client.search(
            "coll",
            data=[[0.1, 0.2]],
            index_hints=["idx_a"],
            index_hint_strict=True,
            explain=ExplainLevel.SUMMARY,
            explain_format=ExplainFormat.JSON,
        )
        search_kw = handler.search.call_args.kwargs
        assert search_kw[INDEX_HINTS] == ["idx_a"]
        assert search_kw[INDEX_HINT_STRICT] is True
        assert search_kw[EXPLAIN] == ExplainLevel.SUMMARY
        assert search_kw[EXPLAIN_FORMAT] == ExplainFormat.JSON

        client.hybrid_search(
            "coll",
            [AnnSearchRequest([[0.1, 0.2]], "vec", {"metric_type": "L2"}, 5)],
            RRFRanker(),
            index_hints=["idx_b"],
            index_hint_strict=False,
            explain="detail",
            explain_format="text",
        )
        hs_kw = handler.hybrid_search.call_args.kwargs
        assert hs_kw[INDEX_HINTS] == ["idx_b"]
        assert hs_kw[INDEX_HINT_STRICT] is False
        assert hs_kw[EXPLAIN] == "detail"
        assert hs_kw[EXPLAIN_FORMAT] == "text"

        client.query(
            "coll",
            filter="id > 0",
            index_hints=["idx_q"],
            index_hint_strict=True,
            explain=True,
            explain_format="json",
        )
        q_kw = handler.query.call_args.kwargs
        assert q_kw[INDEX_HINTS] == ["idx_q"]
        assert q_kw[INDEX_HINT_STRICT] is True
        assert q_kw[EXPLAIN] is True
        assert q_kw[EXPLAIN_FORMAT] == "json"

        client.get(
            "coll",
            ids=[1, 2],
            index_hints=["idx_g"],
            index_hint_strict=False,
            explain="summary",
            explain_format="text",
        )
        get_kw = handler.query.call_args.kwargs
        assert get_kw[INDEX_HINTS] == ["idx_g"]
        assert get_kw[INDEX_HINT_STRICT] is False
        assert get_kw[EXPLAIN] == "summary"
        assert get_kw[EXPLAIN_FORMAT] == "text"

        with patch("pymilvus.milvus_client.milvus_client.SearchIteratorV2") as mock_si:
            client.search_iterator(
                "coll",
                data=[[0.1, 0.2]],
                anns_field="vec",
                index_hints=["idx_si"],
                index_hint_strict=True,
            )
            si_opts = mock_si.call_args.kwargs["rpc_options"]
            assert si_opts[INDEX_HINTS] == ["idx_si"]
            assert si_opts[INDEX_HINT_STRICT] is True

        with patch("pymilvus.milvus_client.milvus_client.QueryIterator") as mock_qi:
            client.query_iterator(
                "coll",
                filter="id > 0",
                index_hints=["idx_qi"],
                index_hint_strict=False,
            )
            qi_opts = mock_qi.call_args.kwargs["rpc_options"]
            assert qi_opts[INDEX_HINTS] == ["idx_qi"]
            assert qi_opts[INDEX_HINT_STRICT] is False

    @pytest.mark.asyncio
    async def test_async_client_forwards_hints_and_explain(self):
        handler = AsyncMock()
        handler._get_schema = AsyncMock(
            return_value=(
                {"fields": [{"name": "id", "type": DataType.INT64, "is_primary": True}]},
                0,
            )
        )
        client = AsyncMilvusClient.__new__(AsyncMilvusClient)
        client._get_connection = AsyncMock(return_value=handler)
        client._generate_call_context = MagicMock(return_value=None)
        client._with_cluster_id = lambda kw: kw

        await client.search(
            "coll",
            data=[[0.1, 0.2]],
            index_hints=["idx_a"],
            index_hint_strict=True,
            explain=ExplainLevel.DETAIL,
            explain_format=ExplainFormat.JSON,
        )
        assert handler.search.call_args.kwargs[INDEX_HINTS] == ["idx_a"]
        assert handler.search.call_args.kwargs[INDEX_HINT_STRICT] is True
        assert handler.search.call_args.kwargs[EXPLAIN] == ExplainLevel.DETAIL
        assert handler.search.call_args.kwargs[EXPLAIN_FORMAT] == ExplainFormat.JSON

        await client.hybrid_search(
            "coll",
            [AnnSearchRequest([[0.1, 0.2]], "vec", {"metric_type": "L2"}, 5)],
            RRFRanker(),
            index_hints=["idx_b"],
            index_hint_strict=False,
            explain="summary",
            explain_format="json",
        )
        assert handler.hybrid_search.call_args.kwargs[INDEX_HINTS] == ["idx_b"]
        assert handler.hybrid_search.call_args.kwargs[INDEX_HINT_STRICT] is False
        assert handler.hybrid_search.call_args.kwargs[EXPLAIN] == "summary"
        assert handler.hybrid_search.call_args.kwargs[EXPLAIN_FORMAT] == "json"

        await client.query(
            "coll",
            filter="id > 0",
            index_hints=["idx_q"],
            index_hint_strict=True,
            explain=True,
            explain_format="text",
        )
        assert handler.query.call_args.kwargs[INDEX_HINTS] == ["idx_q"]
        assert handler.query.call_args.kwargs[INDEX_HINT_STRICT] is True
        assert handler.query.call_args.kwargs[EXPLAIN] is True
        assert handler.query.call_args.kwargs[EXPLAIN_FORMAT] == "text"

        await client.get(
            "coll",
            ids=[1],
            index_hints=["idx_g"],
            index_hint_strict=False,
            explain="detail",
            explain_format="json",
        )
        assert handler.query.call_args.kwargs[INDEX_HINTS] == ["idx_g"]
        assert handler.query.call_args.kwargs[INDEX_HINT_STRICT] is False
        assert handler.query.call_args.kwargs[EXPLAIN] == "detail"
        assert handler.query.call_args.kwargs[EXPLAIN_FORMAT] == "json"

        with patch(
            "pymilvus.milvus_client.async_milvus_client.AsyncQueryIterator.create",
            new=AsyncMock(),
        ) as mock_aqi:
            await client.query_iterator(
                "coll",
                filter="id > 0",
                index_hints=["idx_aqi"],
                index_hint_strict=True,
            )
            aqi_opts = mock_aqi.call_args.kwargs["rpc_options"]
            assert aqi_opts[INDEX_HINTS] == ["idx_aqi"]
            assert aqi_opts[INDEX_HINT_STRICT] is True
