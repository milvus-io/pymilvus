"""Tests for the async file resource calls."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pymilvus.client.async_grpc_handler import AsyncGrpcHandler
from pymilvus.client.call_context import CallContext


def _handler(stub_method):
    channel = MagicMock()
    channel._unary_unary_interceptors = []
    handler = AsyncGrpcHandler(channel=channel)
    handler._is_channel_ready = True
    handler.ensure_channel_ready = AsyncMock()
    stub = AsyncMock()
    status = MagicMock()
    status.code = 0
    status.error_code = 0
    status.reason = ""
    status.resources = []
    getattr(stub, stub_method).return_value = status
    handler._async_stub = stub
    return handler, stub


class TestAsyncFileResource:
    @pytest.mark.asyncio
    async def test_add_file_resource_accepts_extra_kwargs(self):
        handler, stub = _handler("AddFileResource")
        with patch("pymilvus.client.async_grpc_handler.check_status"):
            await handler.add_file_resource("res", "/data/a.csv", client_request_id="req-1")
        stub.AddFileResource.assert_called_once()
        assert stub.AddFileResource.call_args.kwargs["metadata"] is None

    @pytest.mark.asyncio
    async def test_remove_file_resource_forwards_context(self):
        handler, stub = _handler("RemoveFileResource")
        context = CallContext(db_name="db1", client_request_id="req-2")
        with patch("pymilvus.client.async_grpc_handler.check_status"):
            await handler.remove_file_resource("res", context=context, retry_times=2)
        metadata = stub.RemoveFileResource.call_args.kwargs["metadata"]
        assert ("dbname", "db1") in metadata
        assert ("client-request-id", "req-2") in metadata

    @pytest.mark.asyncio
    async def test_list_file_resources_forwards_context(self):
        handler, stub = _handler("ListFileResources")
        context = CallContext(db_name="db2", client_request_id="req-3")
        with patch("pymilvus.client.async_grpc_handler.check_status"):
            await handler.list_file_resources(context=context, retry_times=1)
        metadata = stub.ListFileResources.call_args.kwargs["metadata"]
        assert ("dbname", "db2") in metadata
        assert ("client-request-id", "req-3") in metadata
