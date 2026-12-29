from __future__ import annotations

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pymilvus import (
    AsyncMilvusClient,
    Collection,
    MilvusClient,
    utility,
)
from pymilvus.client.async_grpc_handler import AsyncGrpcHandler
from pymilvus.client.call_context import CallContext
from pymilvus.client.constants import (
    INDEX_NAME,
    INDEX_VISIBLE,
)
from pymilvus.client.grpc_handler import GrpcHandler
from pymilvus.client.index_utils import (
    extract_created_index_name,
    resolve_index_state,
)
from pymilvus.client.prepare import Prepare
from pymilvus.client.types import (
    IndexState,
    Status,
)
from pymilvus.exceptions import AmbiguousIndexName, MilvusException, ParamError
from pymilvus.grpc_gen import common_pb2, milvus_pb2
from pymilvus.milvus_client.index import IndexParam, IndexParams
from pymilvus.orm.index import Index


def _kv_map(kvs) -> dict:
    return {kv.key: kv.value for kv in kvs}


def _make_index_desc(
    field_name: str,
    index_name: str,
    state: int = IndexState.Finished,
    fail_reason: str = "",
    params: dict | None = None,
) -> milvus_pb2.IndexDescription:
    kv_list = [common_pb2.KeyValuePair(key=str(k), value=str(v)) for k, v in (params or {}).items()]
    return milvus_pb2.IndexDescription(
        field_name=field_name,
        index_name=index_name,
        state=state,
        index_state_fail_reason=fail_reason,
        params=kv_list,
    )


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


class TestIndexVisibleProperty:
    def test_index_param_visible_serialization(self):
        params = IndexParams()
        params.add_index("category", index_type="INVERTED", index_name="idx_hidden", visible=False)
        params.add_index("category", index_type="STL_SORT", index_name="idx_shown", visible=True)
        params.add_index("category", index_type="BITMAP", index_name="idx_default")

        req_hidden = Prepare.create_index_request(
            "coll",
            params[0].field_name,
            params[0].get_index_configs(),
            index_name=params[0].index_name,
        )
        assert _kv_map(req_hidden.extra_params)[INDEX_VISIBLE] == "False"

        req_shown = Prepare.create_index_request(
            "coll",
            params[1].field_name,
            params[1].get_index_configs(),
            index_name=params[1].index_name,
        )
        assert _kv_map(req_shown.extra_params)[INDEX_VISIBLE] == "True"

        req_default = Prepare.create_index_request(
            "coll",
            params[2].field_name,
            params[2].get_index_configs(),
            index_name=params[2].index_name,
        )
        assert INDEX_VISIBLE not in _kv_map(req_default.extra_params)

    def test_index_param_visible_invalid_type(self):
        with pytest.raises(ParamError, match="visible must be a bool"):
            IndexParam("category", "INVERTED", "idx", visible=123)
        with pytest.raises(ParamError, match="visible must be a bool"):
            IndexParam("category", "INVERTED", "idx", visible="false")

    def test_alter_and_drop_visible_property(self):
        req_false = Prepare.alter_index_properties_request("coll", "idx_a", {INDEX_VISIBLE: False})
        assert _kv_map(req_false.extra_params)[INDEX_VISIBLE] == "False"

        req_true = Prepare.alter_index_properties_request("coll", "idx_a", {INDEX_VISIBLE: True})
        assert _kv_map(req_true.extra_params)[INDEX_VISIBLE] == "True"

        req_drop = Prepare.drop_index_properties_request("coll", "idx_a", [INDEX_VISIBLE])
        assert list(req_drop.delete_keys) == [INDEX_VISIBLE]


class TestCreateIndexPreciseWaiting:
    def test_sync_create_index_uses_extra_info_index_name(self):
        handler = _make_sync_handler()
        handler._stub.CreateIndex.future.return_value.result.return_value = common_pb2.Status(
            code=0, extra_info={INDEX_NAME: "idx_custom_auto"}
        )
        handler._stub.AllocTimestamp.return_value = milvus_pb2.AllocTimestampResponse(
            status=common_pb2.Status(code=0), timestamp=100
        )

        describe_calls = []

        def fake_describe(req, **_kwargs):
            describe_calls.append(req)
            state = IndexState.InProgress if len(describe_calls) == 1 else IndexState.Finished
            return milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=[
                    _make_index_desc("category", "idx_sibling_failed", IndexState.Failed, "boom"),
                    _make_index_desc("category", "idx_custom_auto", state),
                ],
            )

        handler._stub.DescribeIndex.side_effect = fake_describe
        with patch("time.sleep"):
            status = handler.create_index("coll", "category", {"index_type": "AUTOINDEX"})
        assert status.code == 0
        assert status.extra_info == {INDEX_NAME: "idx_custom_auto"}
        assert extract_created_index_name(status) == "idx_custom_auto"
        assert len(describe_calls) == 2
        assert all(req.index_name == "idx_custom_auto" for req in describe_calls)
        assert all(req.field_name == "" for req in describe_calls)

    def test_sync_create_index_async_future_uses_extra_info_index_name(self):
        handler = _make_sync_handler()
        grpc_future = MagicMock()
        grpc_future.result.return_value = common_pb2.Status(
            code=0, extra_info={INDEX_NAME: "idx_async_resolved"}
        )
        handler._stub.CreateIndex.future.return_value = grpc_future
        handler._stub.AllocTimestamp.return_value = milvus_pb2.AllocTimestampResponse(
            status=common_pb2.Status(code=0), timestamp=100
        )

        seen_calls = []

        def fake_describe(req, **call_kwargs):
            seen_calls.append((req.index_name, req.field_name, dict(call_kwargs["metadata"])))
            return milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=[
                    _make_index_desc("category", "idx_async_resolved", IndexState.Finished),
                ],
            )

        handler._stub.DescribeIndex.side_effect = fake_describe
        call_ctx = CallContext(db_name="db_a")
        with patch("time.sleep"):
            fut = handler.create_index(
                "coll", "category", {"index_type": "INVERTED"}, _async=True, context=call_ctx
            )
            res = fut.result()
        assert res.code == 0
        assert res.extra_info == {INDEX_NAME: "idx_async_resolved"}
        assert len(seen_calls) == 1
        assert seen_calls[0][0] == "idx_async_resolved"
        assert seen_calls[0][1] == ""
        assert seen_calls[0][2]["dbname"] == "db_a"

    @pytest.mark.asyncio
    async def test_async_create_index_uses_extra_info_index_name(self):
        handler = _make_async_handler()
        handler._async_stub.CreateIndex = AsyncMock(
            return_value=common_pb2.Status(code=0, extra_info={INDEX_NAME: "idx_async_auto"})
        )
        handler.alloc_timestamp = AsyncMock(return_value=100)

        describe_calls = []

        async def fake_describe(req, **_kwargs):
            describe_calls.append(req)
            state = IndexState.InProgress if len(describe_calls) == 1 else IndexState.Finished
            return milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=[
                    _make_index_desc("category", "idx_failed_other", IndexState.Failed, "err"),
                    _make_index_desc("category", "idx_async_auto", state),
                ],
            )

        handler._async_stub.DescribeIndex = AsyncMock(side_effect=fake_describe)
        with patch("asyncio.sleep", new=AsyncMock()):
            status = await handler.create_index("coll", "category", {"index_type": "AUTOINDEX"})
        assert status.code == 0
        assert status.extra_info == {INDEX_NAME: "idx_async_auto"}
        assert len(describe_calls) == 2
        assert all(req.index_name == "idx_async_auto" for req in describe_calls)
        assert all(req.field_name == "" for req in describe_calls)

    def test_fallback_unnamed_wait_waits_for_all_indexes_on_field(self):
        handler = _make_sync_handler()
        # Older server: no extra_info["index_name"]
        handler._stub.CreateIndex.future.return_value.result.return_value = common_pb2.Status(
            code=0
        )
        handler._stub.AllocTimestamp.return_value = milvus_pb2.AllocTimestampResponse(
            status=common_pb2.Status(code=0), timestamp=100
        )

        polls = 0

        def fake_describe(req, **_kwargs):
            nonlocal polls
            polls += 1
            assert req.field_name == "category"
            assert req.index_name == ""
            if polls == 1:
                # Poll 1: no matching index visible yet -> keep polling
                return milvus_pb2.DescribeIndexResponse(
                    status=common_pb2.Status(code=0),
                    index_descriptions=[],
                )
            if polls == 2:
                # Poll 2: one Finished, one InProgress on target field -> must wait for all
                return milvus_pb2.DescribeIndexResponse(
                    status=common_pb2.Status(code=0),
                    index_descriptions=[
                        _make_index_desc("other_field", "idx_other", IndexState.Failed, "ignored"),
                        _make_index_desc("category", "idx_inv", IndexState.Finished),
                        _make_index_desc("category", "idx_sort", IndexState.InProgress),
                    ],
                )
            return milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=[
                    _make_index_desc("other_field", "idx_other", IndexState.Failed, "ignored"),
                    _make_index_desc("category", "idx_inv", IndexState.Finished),
                    _make_index_desc("category", "idx_sort", IndexState.Finished),
                ],
            )

        handler._stub.DescribeIndex.side_effect = fake_describe
        with patch("time.sleep"):
            status = handler.create_index("coll", "category", {"index_type": "STL_SORT"})
        assert status.code == 0
        assert status.extra_info == {}
        assert "extra_info" not in repr(status)
        assert polls == 3

    def test_fallback_unnamed_wait_fails_when_any_index_on_field_fails(self):
        handler = _make_sync_handler()
        # Older server: no extra_info["index_name"]
        handler._stub.CreateIndex.future.return_value.result.return_value = common_pb2.Status(
            code=0
        )
        handler._stub.AllocTimestamp.return_value = milvus_pb2.AllocTimestampResponse(
            status=common_pb2.Status(code=0), timestamp=100
        )
        handler._stub.DescribeIndex.return_value = milvus_pb2.DescribeIndexResponse(
            status=common_pb2.Status(code=0),
            index_descriptions=[
                _make_index_desc("category", "idx_inv", IndexState.Finished),
                _make_index_desc("category", "idx_sort", IndexState.Failed, "build out of memory"),
            ],
        )

        with patch("time.sleep"), pytest.raises(MilvusException, match="build out of memory"):
            handler.create_index("coll", "category", {"index_type": "STL_SORT"})

    @pytest.mark.asyncio
    async def test_fallback_unnamed_wait_async_waits_for_all_indexes_on_field(self):
        handler = _make_async_handler()
        handler._async_stub.CreateIndex = AsyncMock(return_value=common_pb2.Status(code=0))
        handler.alloc_timestamp = AsyncMock(return_value=100)

        polls = 0

        async def fake_describe(req, **_kwargs):
            nonlocal polls
            polls += 1
            assert req.field_name == "category"
            assert req.index_name == ""
            second_state = IndexState.InProgress if polls == 1 else IndexState.Finished
            return milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=[
                    _make_index_desc("category", "idx_inv", IndexState.Finished),
                    _make_index_desc("category", "idx_sort", second_state),
                ],
            )

        handler._async_stub.DescribeIndex = AsyncMock(side_effect=fake_describe)
        with patch("asyncio.sleep", new=AsyncMock()):
            status = await handler.create_index("coll", "category", {"index_type": "STL_SORT"})
        assert status.code == 0
        assert polls == 2

    def test_resolve_index_state_edge_cases(self):
        # Named target not yet visible among 0, 1, or multiple descriptions -> Unissued
        # consistently, regardless of whether field_name is supplied.
        assert resolve_index_state([], index_name="idx_target") == (IndexState.Unissued, "")
        other_a = _make_index_desc("f1", "idx_a", IndexState.Finished)
        other_b = _make_index_desc("f2", "idx_b", IndexState.Finished)
        assert resolve_index_state([other_a], index_name="idx_target") == (IndexState.Unissued, "")
        assert resolve_index_state(
            [other_a, other_b], index_name="idx_target", field_name="f1"
        ) == (IndexState.Unissued, "")
        assert resolve_index_state([other_a, other_b], index_name="idx_target") == (
            IndexState.Unissued,
            "",
        )

        # No index_name and no field_name: 1 description returns its state, >1 raises AmbiguousIndexName.
        assert resolve_index_state([other_a]) == (IndexState.Finished, "")
        with pytest.raises(AmbiguousIndexName):
            resolve_index_state([other_a, other_b])

        # Unnamed fallback when field_name does not match (e.g. legacy server dynamic $meta -> key):
        # 1 description returns its state, >1 raises AmbiguousIndexName instead of polling forever.
        dyn_desc = _make_index_desc("color", "color", IndexState.Finished)
        assert resolve_index_state([dyn_desc], field_name="$meta") == (IndexState.Finished, "")
        with pytest.raises(AmbiguousIndexName):
            resolve_index_state([other_a, dyn_desc], field_name="$meta")

        # Exact field_name fallback preserves StructArray sub-fields and leading-'/' dynamic keys.
        struct_desc = _make_index_desc("structA[str_val]", "idx_struct", IndexState.Finished)
        slash_desc = _make_index_desc("/foo", "idx_slash", IndexState.Finished)
        assert resolve_index_state([struct_desc, slash_desc], field_name="structA[str_val]") == (
            IndexState.Finished,
            "",
        )
        assert resolve_index_state([struct_desc, slash_desc], field_name="/foo") == (
            IndexState.Finished,
            "",
        )

        # Status.extra_info is always a dict, omitted from repr when empty, included when populated.
        empty_status = Status()
        assert empty_status.extra_info == {}
        assert "extra_info" not in repr(empty_status)
        populated_status = Status(extra_info={INDEX_NAME: "idx_ok"})
        assert populated_status.extra_info == {INDEX_NAME: "idx_ok"}
        assert "extra_info" in repr(populated_status)

        # extract_created_index_name returns "" when missing or non-string.
        assert extract_created_index_name(empty_status) == ""
        assert extract_created_index_name(populated_status) == "idx_ok"
        assert extract_created_index_name(MagicMock()) == ""

    def test_wait_for_creating_index_supports_float_timeout(self):
        handler = _make_sync_handler()
        handler._stub.AllocTimestamp.return_value = milvus_pb2.AllocTimestampResponse(
            status=common_pb2.Status(code=0), timestamp=100
        )
        now = 100.0

        def fake_describe(*_args, **_kwargs):
            nonlocal now
            now = 100.2
            return milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=[_make_index_desc("col", "idx_a", IndexState.InProgress)],
            )

        handler._stub.DescribeIndex.side_effect = fake_describe

        with patch("pymilvus.client.grpc_handler.time.sleep"), patch(
            "pymilvus.client.grpc_handler.time.time", side_effect=lambda: now
        ):
            with pytest.raises(MilvusException, match=r"create index idx_a timeout in 0\.1s"):
                handler.wait_for_creating_index("coll", "idx_a", timeout=0.1)
        assert handler._stub.DescribeIndex.call_count == 1

    def test_sync_wait_for_creating_index_legacy_dynamic_field_fallback(self):
        handler = _make_sync_handler()
        handler._stub.CreateIndex.future.return_value.result.return_value = common_pb2.Status(
            code=0
        )
        handler._stub.AllocTimestamp.return_value = milvus_pb2.AllocTimestampResponse(
            status=common_pb2.Status(code=0), timestamp=100
        )

        # Older server (no extra_info["index_name"]) reports dynamic key "color" instead of "$meta".
        # With a single description and timeout=None, wait_for_creating_index must finish cleanly.
        handler._stub.DescribeIndex.return_value = milvus_pb2.DescribeIndexResponse(
            status=common_pb2.Status(code=0),
            index_descriptions=[_make_index_desc("color", "color", IndexState.Finished)],
        )
        with patch("pymilvus.client.grpc_handler.time.sleep"):
            status = handler.create_index(
                "coll",
                "$meta",
                {
                    "index_type": "INVERTED",
                    "json_path": '$meta["color"]',
                    "json_cast_type": "varchar",
                },
                timeout=None,
            )
        assert status.code == 0
        assert handler._stub.DescribeIndex.call_count == 1

        # With multiple descriptions and no exact field_name match, raise AmbiguousIndexName
        # instead of hanging forever when timeout=None.
        handler._stub.DescribeIndex.reset_mock()
        handler._stub.DescribeIndex.return_value = milvus_pb2.DescribeIndexResponse(
            status=common_pb2.Status(code=0),
            index_descriptions=[
                _make_index_desc("vec", "vec_idx", IndexState.Finished),
                _make_index_desc("color", "color", IndexState.Finished),
            ],
        )
        with patch("pymilvus.client.grpc_handler.time.sleep"):
            with pytest.raises(AmbiguousIndexName):
                handler.wait_for_creating_index("coll", "", timeout=None, field_name="$meta")
        assert handler._stub.DescribeIndex.call_count == 1

    @pytest.mark.asyncio
    async def test_async_wait_for_creating_index_legacy_dynamic_field_fallback(self):
        handler = _make_async_handler()
        handler._async_stub.CreateIndex = AsyncMock(return_value=common_pb2.Status(code=0))
        handler.alloc_timestamp = AsyncMock(return_value=100)

        handler._async_stub.DescribeIndex = AsyncMock(
            return_value=milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=[_make_index_desc("color", "color", IndexState.Finished)],
            )
        )
        with patch("asyncio.sleep", new=AsyncMock()):
            status = await handler.create_index(
                "coll",
                "$meta",
                {
                    "index_type": "INVERTED",
                    "json_path": '$meta["color"]',
                    "json_cast_type": "varchar",
                },
                timeout=None,
            )
        assert status.code == 0
        assert handler._async_stub.DescribeIndex.call_count == 1

        handler._async_stub.DescribeIndex = AsyncMock(
            return_value=milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=[
                    _make_index_desc("vec", "vec_idx", IndexState.Finished),
                    _make_index_desc("color", "color", IndexState.Finished),
                ],
            )
        )
        with patch("asyncio.sleep", new=AsyncMock()):
            with pytest.raises(AmbiguousIndexName):
                await handler.wait_for_creating_index("coll", "", timeout=None, field_name="$meta")
        assert handler._async_stub.DescribeIndex.call_count == 1

    @pytest.mark.asyncio
    async def test_async_wait_for_creating_index_supports_float_timeout(self):
        handler = _make_async_handler()
        handler.alloc_timestamp = AsyncMock(return_value=100)
        now = 100.0

        async def fake_describe(*_args, **_kwargs):
            nonlocal now
            now = 100.2
            return milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=[_make_index_desc("col", "idx_a", IndexState.InProgress)],
            )

        handler._async_stub.DescribeIndex = AsyncMock(side_effect=fake_describe)

        with patch("asyncio.sleep", new=AsyncMock()), patch(
            "pymilvus.client.async_grpc_handler.time.time", side_effect=lambda: now
        ):
            with pytest.raises(MilvusException, match=r"create index idx_a timeout in 0\.1s"):
                await handler.wait_for_creating_index("coll", "idx_a", timeout=0.1)
        assert handler._async_stub.DescribeIndex.await_count == 1


class TestListIndexesAndOrmDropIndex:
    def test_list_indexes_exact_field_matching(self):
        handler = _make_sync_handler()
        client = MilvusClient.__new__(MilvusClient)
        client._get_connection = MagicMock(return_value=handler)
        client._generate_call_context = MagicMock(return_value=None)

        for field_name, descs, expected in (
            (
                "category",
                [
                    _make_index_desc("category", "idx_cat_inv"),
                    _make_index_desc("category", "idx_cat_sort"),
                    _make_index_desc("vec", "idx_vec"),
                ],
                ["idx_cat_inv", "idx_cat_sort"],
            ),
            (
                "structA[str_val]",
                [
                    _make_index_desc("structA[str_val]", "idx_struct"),
                    _make_index_desc("other", "idx_other"),
                ],
                ["idx_struct"],
            ),
            (
                "/foo",
                [
                    _make_index_desc("/foo", "idx_slash"),
                    _make_index_desc("other", "idx_other"),
                ],
                ["idx_slash"],
            ),
        ):
            handler._stub.DescribeIndex.return_value = milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=descs,
            )
            assert client.list_indexes("coll", field_name=field_name) == expected
            with patch("pymilvus.orm.utility._get_connection", return_value=handler), patch(
                "pymilvus.orm.utility.connections._generate_call_context", return_value=None
            ):
                assert utility.list_indexes("coll", field_name=field_name) == expected

    @pytest.mark.asyncio
    async def test_async_milvus_client_list_indexes_exact_field_matching(self):
        handler = _make_async_handler()
        handler._async_stub.DescribeIndex = AsyncMock(
            return_value=milvus_pb2.DescribeIndexResponse(
                status=common_pb2.Status(code=0),
                index_descriptions=[
                    _make_index_desc("category", "idx_cat_inv"),
                    _make_index_desc("category", "idx_cat_sort"),
                    _make_index_desc("vec", "idx_vec"),
                ],
            )
        )
        client = AsyncMilvusClient.__new__(AsyncMilvusClient)
        client._get_connection = AsyncMock(return_value=handler)
        client._generate_call_context = MagicMock(return_value=None)

        names = await client.list_indexes("coll", field_name="category")
        assert names == ["idx_cat_inv", "idx_cat_sort"]

    def test_orm_index_selects_exact_multi_scalar_index(self):
        # 1. Explicit index_name is preserved directly without falling back to list_indexes[0].
        conn = MagicMock()
        conn.create_index.return_value = Status(0, "Success")
        coll = MagicMock(spec=Collection)
        coll.name = "coll"
        coll._get_connection.return_value = (conn, None)

        idx = Index(coll, "category", {"index_type": "STL_SORT"}, index_name="idx_sort")
        assert idx.index_name == "idx_sort"
        conn.list_indexes.assert_not_called()

        # 2. Unnamed Index prefers server ExtraInfo["index_name"] over older list_indexes[0].
        conn2 = MagicMock()
        conn2.create_index.return_value = Status(
            0, "Success", extra_info={INDEX_NAME: "idx_sort_auto"}
        )
        conn2.list_indexes.return_value = [
            _make_index_desc("category", "idx_old_inv", params={"index_type": "INVERTED"}),
            _make_index_desc("category", "idx_sort_auto", params={"index_type": "STL_SORT"}),
        ]
        coll2 = MagicMock(spec=Collection)
        coll2.name = "coll"
        coll2._get_connection.return_value = (conn2, None)

        idx2 = Index(coll2, "category", {"index_type": "STL_SORT"})
        assert idx2.index_name == "idx_sort_auto"
        conn2.list_indexes.assert_not_called()

        # 3. Older server without ExtraInfo["index_name"] falls back to list_indexes.
        conn3 = MagicMock()
        conn3.create_index.return_value = Status(0, "Success")
        conn3.list_indexes.return_value = [
            _make_index_desc("category", "idx_legacy", params={"index_type": "INVERTED"}),
        ]
        coll3 = MagicMock(spec=Collection)
        coll3.name = "coll"
        coll3._get_connection.return_value = (conn3, None)

        idx3 = Index(coll3, "category", {"index_type": "INVERTED"})
        assert idx3.index_name == "idx_legacy"
        conn3.list_indexes.assert_called_once_with("coll", context=None)

        # 4. Deprecated orm.Index(..., _async=True) does not block or bind early via list_indexes.
        conn4 = MagicMock()
        conn4.create_index.return_value = MagicMock()
        coll4 = MagicMock(spec=Collection)
        coll4.name = "coll"
        coll4._get_connection.return_value = (conn4, None)

        idx4 = Index(coll4, "category", {"index_type": "STL_SORT"}, _async=True)
        assert idx4.index_name == ""
        conn4.list_indexes.assert_not_called()

    def test_orm_collection_drop_index_omitted_name_uses_described_index_name(self):
        for desc in (
            {"field_name": "meta", "index_name": "meta_a_idx", "json_path": "/a"},
            {
                "field_name": "dyn_parent",
                "index_name": "$meta/dyn_parent/leaf",
                "json_path": "/dyn_parent/leaf",
            },
        ):
            conn = MagicMock()
            conn.describe_index.return_value = desc
            coll = Collection.__new__(Collection)
            coll._name = "coll"
            coll._get_connection = MagicMock(return_value=(conn, None))

            coll.drop_index()

            conn.describe_index.assert_called_once_with("coll", "", timeout=None, context=None)
            conn.drop_index.assert_called_once_with(
                collection_name="coll",
                field_name=desc["field_name"],
                index_name=desc["index_name"],
                timeout=None,
                context=None,
            )

        # Explicit index_name continues to be forwarded directly.
        conn = MagicMock()
        conn.describe_index.return_value = {"field_name": "meta", "index_name": "idx_explicit"}
        coll = Collection.__new__(Collection)
        coll._name = "coll"
        coll._get_connection = MagicMock(return_value=(conn, None))

        coll.drop_index(index_name="idx_explicit")

        conn.drop_index.assert_called_once_with(
            collection_name="coll",
            field_name="meta",
            index_name="idx_explicit",
            timeout=None,
            context=None,
        )
