from unittest.mock import AsyncMock, Mock, patch

import pytest
from pymilvus import AsyncMilvusClient, DataType
from pymilvus.client.async_grpc_handler import AsyncGrpcHandler
from pymilvus.client.cache import GlobalCache, SchemaCache
from pymilvus.client.constants import (
    COLLECTION_ID,
    GUARANTEE_TIMESTAMP,
    ITERATOR_FIELD,
    ITERATOR_SESSION_CP_FILE,
    ITERATOR_SESSION_TS_FIELD,
    MAX_BATCH_SIZE,
    MILVUS_LIMIT,
    OFFSET,
    QUERY_ITER_LAST_ELEMENT_OFFSET,
    QUERY_ITER_LAST_PK,
    REDUCE_STOP_FOR_BEST,
)
from pymilvus.client.iterator import AsyncQueryIterator, QueryIterator, iterator_cache
from pymilvus.client.types import ExtraList
from pymilvus.exceptions import DataTypeNotMatchException, MilvusException, ParamError
from pymilvus.grpc_gen import milvus_pb2, schema_pb2

pytestmark = pytest.mark.asyncio

_SCHEMA = {"fields": [{"name": "pk", "type": DataType.INT64, "is_primary": True}]}
_ELEMENT_FILTER = "element_filter(items, $[score] > 0)"


def _handler(*pages):
    handler = AsyncMock()
    handler.describe_collection.return_value = {**_SCHEMA, COLLECTION_ID: 17}
    handler.query.side_effect = [ExtraList([], extra={ITERATOR_SESSION_TS_FIELD: 123}), *pages]
    return handler


async def _iterator(handler, *, schema=_SCHEMA, batch_size=2, expr="score > 0", **kwargs):
    return await AsyncQueryIterator.create(
        handler=handler,
        context=None,
        collection_name="items",
        batch_size=batch_size,
        expr=expr,
        schema=schema,
        **kwargs,
    )


@pytest.mark.parametrize(
    "pk_type,pk,field,expression",
    [
        (DataType.INT64, 0, "int_pk", "pk > 0"),
        (DataType.VARCHAR, "abc", "str_pk", 'pk > "abc"'),
    ],
)
async def test_cursor_before_and_after_first_page(pk_type, pk, field, expression):
    schema = {"fields": [{"name": "pk", "type": pk_type, "is_primary": True}]}
    handler = _handler([{"pk": pk}], [])
    iterator = await _iterator(handler, schema=schema)
    initial = iterator.get_cursor()
    assert initial.session_ts == 123
    assert initial.int_pk is None and initial.str_pk is None
    assert not initial.to_proto().HasField(field)

    assert await iterator.next() == [{"pk": pk}]
    cursor = iterator.get_cursor()
    assert getattr(cursor, field) == pk
    assert getattr(cursor.to_proto(), field) == pk
    assert await iterator.next() == []
    assert iterator.get_cursor().to_proto() == cursor.to_proto()
    await iterator.close()

    handler.describe_collection.assert_awaited_once()
    probe, first, last = handler.query.await_args_list
    assert probe.kwargs[MILVUS_LIMIT] == 1
    assert first.kwargs["expr"] == "score > 0"
    assert last.kwargs["expr"] == f"{expression} and (score > 0)"
    assert first.kwargs[GUARANTEE_TIMESTAMP] == last.kwargs[GUARANTEE_TIMESTAMP] == 123


@pytest.mark.parametrize("batch_size", [-1, MAX_BATCH_SIZE + 1])
async def test_invalid_batch_size_fails_before_any_rpc(batch_size):
    handler = _handler()
    with pytest.raises(ParamError, match="batch size"):
        await _iterator(handler, batch_size=batch_size)
    handler.describe_collection.assert_not_awaited()
    handler.query.assert_not_awaited()

    client = AsyncMilvusClient()
    client._get_connection = AsyncMock()
    with pytest.raises(ParamError, match="batch size"):
        await client.query_iterator("items", batch_size=batch_size)
    client._get_connection.assert_not_awaited()


async def test_invalid_filter_fails_before_connecting():
    client = AsyncMilvusClient()
    client._get_connection = AsyncMock()
    with pytest.raises(DataTypeNotMatchException):
        await client.query_iterator("items", filter=[])
    client._get_connection.assert_not_awaited()


async def test_async_for_matches_sync_batches_and_stops_at_limit():
    pages = [[{"pk": 1}, {"pk": 2}], [{"pk": 3}, {"pk": 4}], []]
    handler = _handler(*pages)
    iterator = await _iterator(handler, limit=3)
    batches = [batch async for batch in iterator]
    assert batches == [[{"pk": 1}, {"pk": 2}], [{"pk": 3}]]
    assert iterator.get_cursor().int_pk == 3
    assert await iterator.next() == []
    assert handler.query.await_count == 3
    await iterator.close()

    sync_handler = Mock()
    sync_handler.describe_collection.return_value = {COLLECTION_ID: 17}
    sync_handler.query.side_effect = [ExtraList([], extra={ITERATOR_SESSION_TS_FIELD: 123}), *pages]
    sync = QueryIterator(sync_handler, None, "items", 2, 3, "score > 0", schema=_SCHEMA)
    assert list(iter(sync.next, [])) == batches
    assert sync.next() == []
    assert sync_handler.query.call_args_list == handler.query.await_args_list
    sync.close()


async def test_cached_pages_advance_cursor_without_rpc_and_close_releases_cache():
    rows = [{"pk": i} for i in range(6)]
    handler = _handler(rows)
    iterator = await _iterator(handler)
    assert await iterator.next() == rows[:2]
    assert await iterator.next() == rows[2:4]
    assert handler.query.await_count == 2
    assert iterator.get_cursor().int_pk == 3
    cache_id = iterator._cache_id_in_use
    assert iterator_cache.fetch_cache(cache_id) == rows[4:]
    await iterator.close()
    assert iterator_cache.fetch_cache(cache_id) is None


async def test_offset_seek_stops_on_empty_response_and_carries_element_cursor():
    handler = _handler([{"pk": 9, OFFSET: 1}, {"pk": 10, OFFSET: 0}], [])
    iterator = await _iterator(
        handler,
        expr=_ELEMENT_FILTER,
        rpc_options={OFFSET: MAX_BATCH_SIZE + 1},
    )
    assert iterator.get_cursor().last_element_offset == 0
    assert await iterator.next() == []
    assert await iterator.next() == []
    await iterator.close()

    _, first, second = handler.query.await_args_list
    assert first.kwargs[MILVUS_LIMIT] == MAX_BATCH_SIZE
    assert second.kwargs[MILVUS_LIMIT] == MAX_BATCH_SIZE - 1
    assert QUERY_ITER_LAST_PK not in first.kwargs
    assert second.kwargs["expr"] == f"pk >= 10 and ({_ELEMENT_FILTER})"
    assert second.kwargs[QUERY_ITER_LAST_PK] == 10
    assert second.kwargs[QUERY_ITER_LAST_ELEMENT_OFFSET] == 0
    assert second.kwargs[OFFSET] == 0


@pytest.mark.parametrize(
    "expr,row,cursor_line",
    [
        ("", {"pk": 10}, "10"),
        (_ELEMENT_FILTER, {"pk": 10, OFFSET: 3}, '{"pk":10,"last_element_offset":3}'),
    ],
)
async def test_checkpoint_flush_resume_and_removal(tmp_path, expr, row, cursor_line):
    path = tmp_path / "iterator.cp"
    options = {ITERATOR_SESSION_CP_FILE: str(path)}
    iterator = await _iterator(_handler([row]), expr=expr, rpc_options=options)
    assert await iterator.next() == [row]
    saved = path.read_text()
    assert saved.splitlines() == ["123", cursor_line]
    await iterator.close()
    assert not path.exists()

    path.write_text(saved)
    handler = _handler()
    handler.query.side_effect = [[{"pk": 11}]]
    resumed = await _iterator(handler, expr=expr, rpc_options={**options, OFFSET: 4})
    handler.query.assert_not_awaited()
    cursor = resumed.get_cursor()
    assert cursor.session_ts == 123
    assert cursor.int_pk == 10
    assert cursor.last_element_offset == row.get(OFFSET)
    assert await resumed.next() == [{"pk": 11}]
    params = handler.query.await_args.kwargs
    assert params[GUARANTEE_TIMESTAMP] == 123
    if OFFSET in row:
        assert params["expr"] == f"pk >= 10 and ({expr})"
        assert params[QUERY_ITER_LAST_PK] == 10
        assert params[QUERY_ITER_LAST_ELEMENT_OFFSET] == 3
    else:
        assert params["expr"] == "pk > 10"
    await resumed.close()
    assert not path.exists()


async def test_checkpoint_read_failure_stops_setup_before_probing(tmp_path):
    path = tmp_path / "iterator.cp"
    path.write_text("123\n10\n")
    handler = _handler()
    with patch("pathlib.Path.open") as opened:
        opened.return_value.readlines.side_effect = OSError("read failed")
        with pytest.raises(MilvusException, match="Failed to read cp info"):
            await _iterator(handler, rpc_options={ITERATOR_SESSION_CP_FILE: str(path)})
    handler.query.assert_not_awaited()


@pytest.mark.parametrize("extra", [None, {}, {ITERATOR_SESSION_TS_FIELD: 0}])
async def test_missing_server_timestamp_uses_fallback(extra):
    handler = _handler()
    handler.query.side_effect = [Mock(extra=extra), []]
    with patch(
        "pymilvus.client.iterator.query_iterator.fall_back_to_latest_session_ts", return_value=77
    ):
        iterator = await _iterator(handler)
    assert iterator.get_cursor().session_ts == 77
    assert await iterator.next() == []
    assert handler.query.await_args.kwargs[GUARANTEE_TIMESTAMP] == 77
    await iterator.close()


async def test_missing_probe_response_raises():
    handler = _handler()
    handler.query.side_effect = [None]
    with pytest.raises(MilvusException, match="mvccTs"):
        await _iterator(handler)


async def test_page_error_propagates_without_advancing_cursor():
    failure = MilvusException(message="page failed")
    handler = _handler([{"pk": 1}], failure, [{"pk": 2}])
    iterator = await _iterator(handler, schema=None)
    assert await iterator.next() == [{"pk": 1}]
    with pytest.raises(MilvusException, match="page failed") as caught:
        await iterator.next()
    assert caught.value is failure
    assert iterator.get_cursor().int_pk == 1
    assert await iterator.next() == [{"pk": 2}]
    assert handler.query.await_args_list[-2] == handler.query.await_args_list[-1]
    await iterator.close()


def _query_results(*ids):
    return milvus_pb2.QueryResults(
        fields_data=[
            schema_pb2.FieldData(
                type=DataType.INT64,
                field_name="pk",
                scalars=schema_pb2.ScalarField(long_data=schema_pb2.LongArray(data=ids)),
            )
        ],
        session_ts=123,
    )


@pytest.mark.parametrize(
    "rls", [{}, {"rls_principal": "alice"}, {"skip_rls": False}, {"skip_rls": True}]
)
async def test_async_grpc_handler_probe_seek_and_page(mock_async_stub, monkeypatch, rls):
    """Exercise the schema cache and request builder, mocking only the async gRPC stub."""
    monkeypatch.setattr(GlobalCache, "schema", SchemaCache())
    mock_async_stub.DescribeCollection.return_value = milvus_pb2.DescribeCollectionResponse(
        collectionID=17,
        schema=schema_pb2.CollectionSchema(
            name="items",
            fields=[
                schema_pb2.FieldSchema(name="pk", data_type=DataType.INT64, is_primary_key=True)
            ],
        ),
    )
    mock_async_stub.Query.side_effect = [_query_results(5), _query_results(7, 8), _query_results(9)]
    handler = AsyncGrpcHandler(channel=Mock(_unary_unary_interceptors=[]))
    handler._async_stub = mock_async_stub
    handler._is_channel_ready = True
    client = AsyncMilvusClient(db_name="db")
    client._handler = handler
    iterator = await client.session("cluster").query_iterator(
        "items",
        batch_size=3,
        filter="pk > 4",
        output_fields=["pk"],
        partition_names=["part"],
        offset=2,
        timeout=4,
        client_request_id="request",
        **rls,
    )
    assert iterator.get_cursor().int_pk == 8
    assert await iterator.next() == [{"pk": 9}]
    await iterator.close()

    mock_async_stub.DescribeCollection.assert_awaited_once()
    calls = mock_async_stub.Query.await_args_list
    for call in [mock_async_stub.DescribeCollection.await_args, *calls]:
        assert call.kwargs["timeout"] == 4
        metadata = dict(call.kwargs["metadata"])
        assert metadata["dbname"] == "db"
        assert metadata["client-request-id"] == "request"

    probe, seek, page = [call.args[0] for call in calls]
    assert [request.guarantee_timestamp for request in (probe, seek, page)] == [0, 123, 123]
    assert not probe.partition_names
    assert list(seek.partition_names) == list(page.partition_names) == ["part"]
    assert not probe.output_fields and not seek.output_fields
    assert list(page.output_fields) == ["pk"]
    assert page.expr == "pk > 8 and (pk > 4)"
    for request, limit in ((probe, "1"), (seek, "2"), (page, "3")):
        assert request.rls_principal == rls.get("rls_principal", "")
        assert request.skip_rls is rls.get("skip_rls", False)
        params = {kv.key: kv.value for kv in request.query_params}
        assert params[COLLECTION_ID] == "17"
        assert params["cluster_id"] == "cluster"
        assert params[OFFSET] == "0"
        assert params[MILVUS_LIMIT] == limit
        assert params[REDUCE_STOP_FOR_BEST] == ("False" if request is seek else "True")
        assert params[ITERATOR_FIELD] == ("False" if request is seek and not rls else "True")


async def test_next_after_exhaustion_makes_no_further_queries():
    handler = _handler([{"pk": 1}], [])
    iterator = await _iterator(handler)
    assert await iterator.next() == [{"pk": 1}]
    assert await iterator.next() == []
    assert await iterator.next() == []
    assert await iterator.next() == []
    assert handler.query.await_count == 3
    await iterator.close()


async def test_empty_collection_yields_no_batches_and_stops_querying():
    handler = _handler([])
    iterator = await _iterator(handler)
    assert [batch async for batch in iterator] == []
    assert await iterator.next() == []
    assert handler.query.await_count == 2
    await iterator.close()


async def test_limit_zero_yields_no_batches_without_page_query():
    handler = _handler([{"pk": 1}])
    iterator = await _iterator(handler, limit=0, rpc_options={OFFSET: 5})
    assert [batch async for batch in iterator] == []
    assert await iterator.next() == []
    assert handler.query.await_count == 1
    await iterator.close()


async def test_offset_seek_carries_element_cursor_to_page():
    handler = _handler([{"pk": 9, OFFSET: 1}, {"pk": 10, OFFSET: 0}], [{"pk": 10, OFFSET: 1}])
    iterator = await _iterator(
        handler,
        expr=_ELEMENT_FILTER,
        rpc_options={OFFSET: 2},
    )
    assert iterator.get_cursor().last_element_offset == 0
    assert await iterator.next() == [{"pk": 10, OFFSET: 1}]
    await iterator.close()

    _, seek, page = handler.query.await_args_list
    assert seek.kwargs[MILVUS_LIMIT] == 2
    assert page.kwargs["expr"] == f"pk >= 10 and ({_ELEMENT_FILTER})"
    assert page.kwargs[QUERY_ITER_LAST_PK] == 10
    assert page.kwargs[QUERY_ITER_LAST_ELEMENT_OFFSET] == 0
    assert page.kwargs[OFFSET] == 0


async def test_hitting_limit_releases_cached_surplus_rows():
    rows = [{"pk": i} for i in range(6)]
    handler = _handler(rows)
    iterator = await _iterator(handler, batch_size=2, limit=2)
    assert await iterator.next() == rows[:2]
    assert iterator_cache.fetch_cache(iterator._cache_id_in_use) is None
    assert await iterator.next() == []
    assert handler.query.await_count == 2
    await iterator.close()
