"""Test cases for AsyncMilvusClient new features"""

import asyncio
import inspect
from typing import ClassVar
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from pymilvus import (
    AsyncMilvusClient,
    DataType,
    FieldSchema,
    Function,
    FunctionChain,
    FunctionChainStage,
    FunctionType,
    PyMilvusDeprecationWarning,
    SearchAggregation,
    SegmentState,
    TopHits,
)
from pymilvus.client.abstract import AnnSearchRequest
from pymilvus.client.async_grpc_handler import AsyncGrpcHandler
from pymilvus.client.connection_manager import AsyncConnectionManager
from pymilvus.client.types import (
    CompactionPlans,
    LoadState,
    RefreshExternalCollectionJobInfo,
    RestoreSnapshotJobInfo,
    SnapshotInfo,
)
from pymilvus.exceptions import MilvusException, ParamError
from pymilvus.grpc_gen import common_pb2, milvus_pb2
from pymilvus.milvus_client.async_milvus_client import AsyncMilvusClientSession
from pymilvus.orm.collection import Highlighter
from pymilvus.orm.schema import StructFieldSchema


@pytest.fixture(autouse=True)
def reset_async_connection_manager():
    """Reset AsyncConnectionManager singleton before and after each test."""
    AsyncConnectionManager._reset_instance()
    yield
    AsyncConnectionManager._reset_instance()


@pytest_asyncio.fixture
async def client_and_handler():
    """Yield (client, mock_handler) with channel ready and connected."""
    mock_handler = MagicMock()
    mock_handler.ensure_channel_ready = AsyncMock()
    with patch("pymilvus.client.async_grpc_handler.AsyncGrpcHandler", return_value=mock_handler):
        client = AsyncMilvusClient()
        await client._connect()
        yield client, mock_handler


@pytest_asyncio.fixture
async def client_with_grpc_handler():
    channel = MagicMock()
    channel._unary_unary_interceptors = []
    handler = AsyncGrpcHandler(channel=channel)
    handler._is_channel_ready = True
    handler._async_stub = AsyncMock()
    client = AsyncMilvusClient(db_name="test_db")
    client._handler = handler
    return client, handler


class TestAsyncMilvusClientNewFeatures:
    """Test cases for newly added features in AsyncMilvusClient"""

    @pytest.mark.asyncio
    async def test_get_server_type(self, client_and_handler):
        """Test get_server_type returns correct value"""
        client, mock_handler = client_and_handler
        mock_handler.get_server_type.return_value = "milvus"
        # get_server_type is called during __init__ for is_self_hosted, and again here
        assert mock_handler.get_server_type.call_count >= 1
        result = client.get_server_type()
        assert result == "milvus"
        # Verify it was called at least once more (during the explicit call)
        assert mock_handler.get_server_type.call_count >= 2

    @pytest.mark.asyncio
    async def test_session_search_adds_cluster_id(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.search = AsyncMock(return_value=[])

        search_cluster = client.session("in07-xxx")
        await search_cluster.search("test_collection", data=[[0.1, 0.2]])

        _, kwargs = mock_handler.search.call_args
        assert kwargs["cluster_id"] == "in07-xxx"

    def test_cluster_id_not_forwarded_to_handler_on_create(self):
        client = AsyncMilvusClient(cluster_id="in07-xxx")

        assert "cluster_id" not in client._config.get_handler_kwargs()

    @pytest.mark.asyncio
    async def test_session_query_adds_cluster_id(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.query = AsyncMock(return_value=[])

        search_cluster = client.session("in07-xxx")
        await search_cluster.query("test_collection", filter="id > 0")

        _, kwargs = mock_handler.query.call_args
        assert kwargs["cluster_id"] == "in07-xxx"

    @pytest.mark.asyncio
    async def test_session_close_does_not_close_parent(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.search = AsyncMock(return_value=[])

        search_cluster = client.session("in07-xxx")
        await search_cluster.close()

        with pytest.raises(MilvusException, match="session is closed"):
            await search_cluster.search("test_collection", data=[[0.1, 0.2]])

        await client.search("test_collection", data=[[0.1, 0.2]])
        mock_handler.search.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_load_state_with_progress_when_loading(self, client_and_handler):
        """Test get_load_state returns progress when state is Loading"""
        client, mock_handler = client_and_handler
        mock_handler.get_load_state = AsyncMock(return_value=LoadState.Loading)
        mock_handler.get_loading_progress = AsyncMock(return_value=75)

        result = await client.get_load_state("test_collection")

        assert result["state"] == LoadState.Loading
        assert result["progress"] == 75
        mock_handler.get_load_state.assert_called_once()
        mock_handler.get_loading_progress.assert_called_once()

    @pytest.mark.asyncio
    async def test_get_load_state_without_progress_when_not_loading(self, client_and_handler):
        """Test get_load_state does not return progress when state is not Loading"""
        client, mock_handler = client_and_handler
        mock_handler.get_load_state = AsyncMock(return_value=LoadState.Loaded)

        result = await client.get_load_state("test_collection")

        assert result["state"] == LoadState.Loaded
        assert "progress" not in result
        mock_handler.get_load_state.assert_called_once()
        mock_handler.get_loading_progress.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize("partition", [{"partition_name": "p1"}, {"partition_names": ["p1"]}])
    async def test_get_load_state_of_a_partition(self, client_and_handler, partition):
        """Test get_load_state asks for the given partition, not for the collection"""
        client, mock_handler = client_and_handler
        mock_handler.get_load_state = AsyncMock(return_value=LoadState.Loading)
        mock_handler.get_loading_progress = AsyncMock(return_value=75)

        await client.get_load_state("test_collection", **partition)

        assert mock_handler.get_load_state.call_args.args == ("test_collection", ["p1"])
        assert mock_handler.get_loading_progress.call_args.args == ("test_collection", ["p1"])

    @pytest.mark.asyncio
    async def test_get_load_state_rejects_both_partition_arguments(self, client_and_handler):
        """Test get_load_state rejects partition_name together with partition_names"""
        client, mock_handler = client_and_handler
        mock_handler.get_load_state = AsyncMock()

        with pytest.raises(ParamError, match="cannot be used together"):
            await client.get_load_state(
                "test_collection", partition_names=["p1"], partition_name="p2"
            )

        mock_handler.get_load_state.assert_not_called()

    @pytest.mark.asyncio
    async def test_describe_collection_with_struct_array_fields(self, client_and_handler):
        """Test describe_collection converts struct_array_fields to user-friendly format"""
        client, mock_handler = client_and_handler
        mock_result = {
            "fields": [{"name": "field1", "type": "INT64"}],
            "struct_array_fields": [
                {"name": "struct_field", "type": "STRUCT", "element_type": "INT64"}
            ],
        }
        mock_handler.describe_collection = AsyncMock(return_value=mock_result)

        result = await client.describe_collection("test_collection")

        # Verify struct_array_fields is converted and added to fields
        assert "struct_array_fields" not in result
        assert len(result["fields"]) == 2  # original field + converted struct field
        mock_handler.describe_collection.assert_called_once()

    @pytest.mark.asyncio
    async def test_list_persistent_segments(self):
        mock_handler = MagicMock()
        mock_handler.ensure_channel_ready = AsyncMock()

        # Create a mock segment info
        mock_segment_info = MagicMock()
        mock_segment_info.segmentID = 1001
        mock_segment_info.collectionID = 2001
        mock_segment_info.partitionID = 3001
        mock_segment_info.num_rows = 1000
        mock_segment_info.is_sorted = True
        mock_segment_info.state = common_pb2.SegmentState.Flushed
        mock_segment_info.level = 1
        mock_segment_info.storage_version = 1
        mock_segment_info.insert_channel = "test-channel"
        mock_segment_info.compaction_from = [10, 11]

        mock_handler.get_persistent_segment_infos = AsyncMock(return_value=[mock_segment_info])

        with patch(
            "pymilvus.client.async_grpc_handler.AsyncGrpcHandler", return_value=mock_handler
        ):
            # Initialize AsyncMilvusClient
            client = AsyncMilvusClient(uri="http://localhost:19530")

            await client._connect()

            # Call list_persistent_segments
            result = await client.list_persistent_segments("test_collection")

            # Verify the result
            assert len(result) == 1
            segment_info = result[0]
            assert segment_info.segment_id == 1001
            assert segment_info.collection_id == 2001
            assert segment_info.collection_name == "test_collection"
            assert segment_info.partition_id == 3001
            assert segment_info.num_rows == 1000
            assert segment_info.is_sorted is True
            assert segment_info.state is SegmentState.Flushed
            assert segment_info.level == 1
            assert segment_info.storage_version == 1
            assert segment_info.insert_channel == "test-channel"
            assert segment_info.compaction_from == [10, 11]
            segment_info.compaction_from.append(12)
            assert mock_segment_info.compaction_from == [10, 11]

            # Verify call arguments
            mock_handler.get_persistent_segment_infos.assert_called_once_with(
                "test_collection", states=None, timeout=None, context=ANY
            )

    @pytest.mark.asyncio
    async def test_list_segments_defaults_to_all_lifecycle_states(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.get_persistent_segment_infos = AsyncMock(return_value=[])

        assert await client.list_segments("test_collection") == []
        mock_handler.get_persistent_segment_infos.assert_awaited_once_with(
            "test_collection",
            states=(
                SegmentState.Growing,
                SegmentState.Sealed,
                SegmentState.Flushing,
                SegmentState.Flushed,
                SegmentState.Importing,
                SegmentState.Dropped,
            ),
            timeout=None,
            context=ANY,
        )

    @pytest.mark.asyncio
    async def test_describe_collection_without_struct_array_fields(self, client_and_handler):
        """Test describe_collection works normally when no struct_array_fields"""
        client, mock_handler = client_and_handler
        mock_result = {"fields": [{"name": "field1", "type": "INT64"}]}
        mock_handler.describe_collection = AsyncMock(return_value=mock_result)

        result = await client.describe_collection("test_collection")

        assert result == mock_result
        assert "struct_array_fields" not in result
        mock_handler.describe_collection.assert_called_once()

    @pytest.mark.asyncio
    async def test_search_with_ranker(self, client_and_handler):
        """Test search method accepts ranker parameter"""
        client, mock_handler = client_and_handler
        mock_handler.search = AsyncMock(return_value=[[{"id": 1, "distance": 0.1}]])
        mock_ranker = MagicMock(spec=Function)

        result = await client.search("test_collection", data=[[0.1, 0.2]], ranker=mock_ranker)

        assert result == [[{"id": 1, "distance": 0.1}]]
        # Verify ranker was passed to handler
        call_args = mock_handler.search.call_args
        # ranker is passed as keyword argument
        assert call_args.kwargs.get("ranker") == mock_ranker

    @pytest.mark.asyncio
    async def test_search_passes_search_aggregation(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.search = AsyncMock(return_value=[[{"id": 1, "distance": 0.1}]])
        agg = SearchAggregation(fields=["brand"], size=3, top_hits=TopHits(size=1))

        await client.search("test_collection", data=[[0.1, 0.2]], search_aggregation=agg)

        assert mock_handler.search.call_args.kwargs["search_aggregation"] is agg

    @pytest.mark.asyncio
    async def test_search_passes_group_by_fields(self, client_and_handler):
        # group_by_fields must be forwarded to the handler, not dropped at the
        # high-level client boundary. See milvus-io/milvus#50960.
        client, mock_handler = client_and_handler
        mock_handler.search = AsyncMock(return_value=[[{"id": 1, "distance": 0.1}]])

        await client.search("test_collection", data=[[0.1, 0.2]], group_by_fields=["brand"])

        assert mock_handler.search.call_args.kwargs["group_by_fields"] == ["brand"]

    @pytest.mark.asyncio
    async def test_search_passes_function_chains(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.search = AsyncMock(return_value=[[{"id": 1, "distance": 0.1}]])
        chain = FunctionChain(FunctionChainStage.L2_RERANK, name="score_rerank")

        await client.search("test_collection", data=[[0.1, 0.2]], function_chains=chain)

        assert mock_handler.search.call_args.kwargs["function_chains"] is chain

    @pytest.mark.asyncio
    async def test_search_passes_highlighter(self, client_and_handler):
        """Test search method accepts and forwards highlighter parameter"""
        sig = inspect.signature(AsyncMilvusClient.search)
        assert "highlighter" in sig.parameters
        assert sig.parameters["highlighter"].default is None

        client, mock_handler = client_and_handler
        mock_handler.search = AsyncMock(return_value=[[{"id": 1, "distance": 0.1}]])
        mock_highlighter = MagicMock(spec=Highlighter)

        result = await client.search(
            "test_collection",
            data=[[0.1, 0.2]],
            highlighter=mock_highlighter,
        )

        assert result == [[{"id": 1, "distance": 0.1}]]
        assert mock_handler.search.call_args.kwargs["highlighter"] is mock_highlighter

    @pytest.mark.asyncio
    async def test_hybrid_search_with_function_ranker(self, client_and_handler):
        """Test hybrid_search accepts Function type ranker"""
        client, mock_handler = client_and_handler
        mock_handler.hybrid_search = AsyncMock(return_value=[[{"id": 1}]])
        mock_function_ranker = MagicMock(spec=Function)
        mock_req = MagicMock(spec=AnnSearchRequest)

        result = await client.hybrid_search(
            "test_collection", reqs=[mock_req], ranker=mock_function_ranker
        )

        assert result == [[{"id": 1}]]
        # ranker is passed as positional argument (3rd arg), check args[2]
        call_args = mock_handler.hybrid_search.call_args
        assert call_args[0][2] == mock_function_ranker  # ranker is 3rd positional arg

    @pytest.mark.asyncio
    async def test_hybrid_search_passes_function_chains(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.hybrid_search = AsyncMock(return_value=[])
        chain = FunctionChain(FunctionChainStage.L2_RERANK).merge("rrf")

        await client.hybrid_search("test_collection", reqs=[], function_chains=chain)

        assert mock_handler.hybrid_search.call_args.kwargs["function_chains"] is chain

    @pytest.mark.asyncio
    async def test_compact_with_is_l0(self, client_and_handler):
        """Test compact method accepts is_l0 parameter"""
        client, mock_handler = client_and_handler
        mock_handler.compact = AsyncMock(return_value=123)

        result = await client.compact("test_collection", is_l0=True)

        assert result == 123
        call_args = mock_handler.compact.call_args
        assert call_args[1]["is_l0"] is True

    @pytest.mark.asyncio
    async def test_compact_target_size_mb_default(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.compact = AsyncMock(return_value=99)

        result = await client.compact("col", target_size=512)

        assert result == 99
        assert mock_handler.compact.call_args[1]["target_size"] == 512

    @pytest.mark.asyncio
    async def test_compact_target_size_gb(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.compact = AsyncMock(return_value=99)

        await client.compact("col", target_size=2, target_size_unit="gb")

        assert mock_handler.compact.call_args[1]["target_size"] == 2048

    @pytest.mark.asyncio
    async def test_compact_target_size_none_passes_none(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.compact = AsyncMock(return_value=99)

        await client.compact("col")

        assert mock_handler.compact.call_args[1]["target_size"] is None

    @pytest.mark.asyncio
    async def test_compact_target_size_zero_rejected(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.compact = AsyncMock(return_value=99)

        with pytest.raises(ParamError):
            await client.compact("col", target_size=0)

    @pytest.mark.asyncio
    async def test_compact_target_size_negative_rejected(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.compact = AsyncMock(return_value=99)

        with pytest.raises(ParamError):
            await client.compact("col", target_size=-1)

    @pytest.mark.asyncio
    async def test_compact_target_size_invalid_type(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.compact = AsyncMock(return_value=99)

        with pytest.raises(ParamError):
            await client.compact("col", target_size="512mb")

    @pytest.mark.asyncio
    async def test_compact_target_size_invalid_unit(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.compact = AsyncMock(return_value=99)

        with pytest.raises(ParamError):
            await client.compact("col", target_size=512, target_size_unit="zb")

    @pytest.mark.asyncio
    @pytest.mark.parametrize("timeout", [None, 10])
    async def test_flush_all(self, client_with_grpc_handler, timeout):
        client, handler = client_with_grpc_handler
        flush_rpc = handler._async_stub.FlushAll
        flush_rpc.return_value = milvus_pb2.FlushAllResponse(flush_all_ts=123)
        state_rpc = handler._async_stub.GetFlushAllState
        state_rpc.side_effect = [
            milvus_pb2.GetFlushAllStateResponse(flushed=False),
            milvus_pb2.GetFlushAllStateResponse(flushed=True),
        ]

        with patch(
            "pymilvus.client.async_grpc_handler.asyncio.sleep", new_callable=AsyncMock
        ) as sleep:
            result = await client.flush_all(
                timeout=timeout, db="test_db", client_request_id="flush-request"
            )

        assert result is None
        sleep.assert_awaited_once()
        flush_rpc.assert_awaited_once_with(
            milvus_pb2.FlushAllRequest(db_name="test_db"), timeout=timeout, metadata=ANY
        )
        assert state_rpc.await_count == 2
        for rpc_call in [flush_rpc.call_args, *state_rpc.call_args_list]:
            assert rpc_call.kwargs["timeout"] == timeout
            metadata = rpc_call.kwargs["metadata"]
            assert ("dbname", "test_db") in metadata
            assert ("client-request-id", "flush-request") in metadata
        for rpc_call in state_rpc.call_args_list:
            assert rpc_call.args[0] == milvus_pb2.GetFlushAllStateRequest(
                flush_all_ts=123, db_name="test_db"
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("blocked_at", ["FlushAll", "GetFlushAllState", "poll_delay"])
    async def test_flush_all_timeout(self, client_with_grpc_handler, blocked_at):
        client, handler = client_with_grpc_handler
        handler._async_stub.FlushAll.return_value = milvus_pb2.FlushAllResponse(flush_all_ts=123)
        handler._async_stub.GetFlushAllState.return_value = milvus_pb2.GetFlushAllStateResponse(
            flushed=False
        )

        async def wait_forever(*args, **kwargs):
            await asyncio.Future()

        if blocked_at != "poll_delay":
            getattr(handler._async_stub, blocked_at).side_effect = wait_forever

        with pytest.raises(MilvusException, match=r"\[flush_all\] Retry timeout"):
            await client.flush_all(timeout=0.05)

        handler._async_stub.FlushAll.assert_awaited_once()
        if blocked_at == "FlushAll":
            handler._async_stub.GetFlushAllState.assert_not_awaited()
        else:
            handler._async_stub.GetFlushAllState.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_flush_all_cancellation(self, client_with_grpc_handler):
        client, handler = client_with_grpc_handler
        handler._async_stub.FlushAll.return_value = milvus_pb2.FlushAllResponse(flush_all_ts=123)
        polling = asyncio.Event()
        poll_cancelled = asyncio.Event()

        async def wait_for_state(*args, **kwargs):
            polling.set()
            try:
                await asyncio.Future()
            finally:
                poll_cancelled.set()

        handler._async_stub.GetFlushAllState.side_effect = wait_for_state
        task = asyncio.create_task(client.flush_all())
        try:
            await asyncio.wait_for(polling.wait(), timeout=1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert poll_cancelled.is_set()
            handler._async_stub.FlushAll.assert_awaited_once()
            handler._async_stub.GetFlushAllState.assert_awaited_once()
        finally:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("flushed", [False, True])
    async def test_get_flush_all_state(self, client_with_grpc_handler, flushed):
        client, handler = client_with_grpc_handler
        rpc = handler._async_stub.GetFlushAllState
        rpc.return_value = milvus_pb2.GetFlushAllStateResponse(flushed=flushed)

        result = await client.get_flush_all_state(
            flush_all_ts=123, timeout=10, client_request_id="flush-state-request"
        )

        assert result is flushed
        rpc.assert_awaited_once_with(
            milvus_pb2.GetFlushAllStateRequest(flush_all_ts=123), timeout=10, metadata=ANY
        )
        metadata = rpc.call_args.kwargs["metadata"]
        assert ("dbname", "test_db") in metadata
        assert ("client-request-id", "flush-state-request") in metadata

    @pytest.mark.asyncio
    @pytest.mark.parametrize("with_plans", [False, True])
    async def test_get_compaction_plans(self, client_with_grpc_handler, with_plans):
        client, handler = client_with_grpc_handler
        merge_infos = (
            [
                milvus_pb2.CompactionMergeInfo(
                    plan_id=10,
                    sources=[1, 2],
                    target=3,
                    targets=[3, 4],
                    type=common_pb2.CompactionTypeMix,
                    state=common_pb2.CompactionTaskStateCompleted,
                )
            ]
            if with_plans
            else []
        )
        rpc = handler._async_stub.GetCompactionStateWithPlans
        rpc.return_value = milvus_pb2.GetCompactionPlansResponse(
            state=common_pb2.Completed, mergeInfos=merge_infos
        )

        result = await client.get_compaction_plans(
            job_id=123, timeout=10, client_request_id="plans-request"
        )

        assert isinstance(result, CompactionPlans)
        assert result.compaction_id == 123
        assert result.state.name == "Completed"
        assert result.collection_name == ""
        assert len(result.plans) == len(merge_infos)
        if with_plans:
            plan = result.plans[0]
            assert plan.plan_id == 10
            assert plan.sources == [1, 2]
            assert plan.targets == [3, 4]
            assert plan.compaction_type.name == "MixCompaction"
            assert plan.state.name == "Completed"
        rpc.assert_awaited_once_with(
            milvus_pb2.GetCompactionPlansRequest(compactionID=123), timeout=10, metadata=ANY
        )
        metadata = rpc.call_args.kwargs["metadata"]
        assert ("dbname", "test_db") in metadata
        assert ("client-request-id", "plans-request") in metadata

    @pytest.mark.asyncio
    async def test_list_compaction_tasks(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_plans = MagicMock(spec=CompactionPlans)
        mock_handler.get_compaction_tasks = AsyncMock(return_value=mock_plans)

        result = await client.list_compaction_tasks("test_collection", timeout=10)

        assert result is mock_plans
        mock_handler.get_compaction_tasks.assert_awaited_once_with(
            "test_collection", timeout=10, context=ANY
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize("force_promote", [False, True])
    async def test_update_replicate_configuration(self, client_with_grpc_handler, force_promote):
        client, handler = client_with_grpc_handler
        clusters = [
            {
                "cluster_id": "cluster1",
                "connection_param": {"uri": "http://localhost:19530", "token": "token1"},
                "pchannels": ["channel1"],
            }
        ]
        cross_cluster_topology = [
            {"source_cluster_id": "cluster1", "target_cluster_id": "cluster2"}
        ]
        status = common_pb2.Status()
        rpc = handler._async_stub.UpdateReplicateConfiguration
        rpc.return_value = status

        result = await client.update_replicate_configuration(
            clusters=clusters,
            cross_cluster_topology=cross_cluster_topology,
            force_promote=force_promote,
            timeout=10,
            client_request_id="replicate-request",
        )

        assert result is status
        rpc.assert_awaited_once()
        request = rpc.call_args.args[0]
        assert request.force_promote is force_promote
        config = request.replicate_configuration
        assert list(config.clusters) == [
            common_pb2.MilvusCluster(
                cluster_id="cluster1",
                connection_param=common_pb2.ConnectionParam(
                    uri="http://localhost:19530", token="token1"
                ),
                pchannels=["channel1"],
            )
        ]
        assert list(config.cross_cluster_topology) == [
            common_pb2.CrossClusterTopology(
                source_cluster_id="cluster1", target_cluster_id="cluster2"
            )
        ]
        assert rpc.call_args.kwargs["timeout"] == 10
        metadata = rpc.call_args.kwargs["metadata"]
        assert ("dbname", "test_db") in metadata
        assert ("client-request-id", "replicate-request") in metadata

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "method, kwargs, rpc_name, response_type",
        [
            (
                "get_compaction_plans",
                {"job_id": 123},
                "GetCompactionStateWithPlans",
                milvus_pb2.GetCompactionPlansResponse,
            ),
            (
                "get_flush_all_state",
                {"flush_all_ts": 123},
                "GetFlushAllState",
                milvus_pb2.GetFlushAllStateResponse,
            ),
            ("flush_all", {}, "FlushAll", milvus_pb2.FlushAllResponse),
            ("flush_all", {}, "GetFlushAllState", milvus_pb2.GetFlushAllStateResponse),
            (
                "update_replicate_configuration",
                {"clusters": []},
                "UpdateReplicateConfiguration",
                None,
            ),
        ],
    )
    async def test_utility_rpc_errors(
        self, client_with_grpc_handler, method, kwargs, rpc_name, response_type
    ):
        client, handler = client_with_grpc_handler
        handler._async_stub.FlushAll.return_value = milvus_pb2.FlushAllResponse(flush_all_ts=123)
        status = common_pb2.Status(code=1100, reason="request rejected")
        rpc = getattr(handler._async_stub, rpc_name)
        rpc.return_value = status if response_type is None else response_type(status=status)

        with pytest.raises(MilvusException, match="request rejected") as exc:
            await getattr(client, method)(**kwargs)

        assert exc.value.code == 1100
        rpc.assert_awaited_once()
        if rpc_name == "FlushAll":
            handler._async_stub.GetFlushAllState.assert_not_awaited()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "method, kwargs, rpc_name, message",
        [
            (
                "get_compaction_plans",
                {"job_id": "invalid"},
                "GetCompactionStateWithPlans",
                "compaction_id",
            ),
            (
                "update_replicate_configuration",
                {},
                "UpdateReplicateConfiguration",
                "'clusters' must be provided",
            ),
        ],
    )
    async def test_utility_rejects_invalid_input_before_rpc(
        self, client_with_grpc_handler, method, kwargs, rpc_name, message
    ):
        client, handler = client_with_grpc_handler

        with pytest.raises(ParamError, match=message):
            await getattr(client, method)(**kwargs)

        getattr(handler._async_stub, rpc_name).assert_not_awaited()

    @pytest.mark.asyncio
    async def test_get_replicate_configuration(self, client_and_handler):
        """Test get_replicate_configuration method"""
        client, mock_handler = client_and_handler
        mock_config = MagicMock()
        mock_handler.get_replicate_configuration = AsyncMock(return_value=mock_config)

        result = await client.get_replicate_configuration(timeout=10)

        assert result == mock_config
        mock_handler.get_replicate_configuration.assert_called_once_with(timeout=10, context=ANY)

    def test_create_struct_field_schema(self):
        """Test create_struct_field_schema class method"""
        result = AsyncMilvusClient.create_struct_field_schema()
        assert isinstance(result, StructFieldSchema)

    @pytest.mark.asyncio
    async def test_add_collection_field_vector_requires_nullable(self, client_and_handler):
        client, _ = client_and_handler

        with pytest.raises(
            ParamError,
            match="Adding vector field to existing collection requires nullable=True",
        ):
            await client.add_collection_field(
                "test_collection",
                "vector_field",
                DataType.FLOAT_VECTOR,
                dim=128,
            )

    @pytest.mark.asyncio
    async def test_add_collection_field_forwards_external_field(self, client_and_handler):
        """External field kwargs should reach the async handler FieldSchema."""
        client, mock_handler = client_and_handler
        mock_handler.add_collection_field = AsyncMock()

        await client.add_collection_field(
            "ext_coll",
            "score",
            DataType.DOUBLE,
            nullable=True,
            external_field="score",
        )

        mock_handler.add_collection_field.assert_awaited_once()
        assert mock_handler.add_collection_field.call_args.args[0] == "ext_coll"
        added_schema = mock_handler.add_collection_field.call_args.args[1]
        assert added_schema.name == "score"
        assert added_schema.dtype == DataType.DOUBLE
        assert added_schema.nullable is True
        assert added_schema.external_field == "score"

    @pytest.mark.asyncio
    async def test_add_collection_struct_field_requires_nullable(self, client_and_handler):
        """Test that adding struct field requires nullable=True."""
        client, _ = client_and_handler
        struct_schema = StructFieldSchema(description="schema desc")
        struct_schema.add_field("score", DataType.FLOAT)

        with pytest.raises(
            ParamError,
            match="Adding struct field to existing collection requires nullable=True",
        ):
            await client.add_collection_struct_field(
                "test_collection",
                "metadata",
                struct_schema,
                max_capacity=16,
                nullable=False,
            )

    @pytest.mark.asyncio
    async def test_add_collection_struct_field_requires_struct_schema(self, client_and_handler):
        """Test that adding struct field requires StructFieldSchema."""
        client, _ = client_and_handler

        with pytest.raises(ParamError, match="struct_schema must be StructFieldSchema"):
            await client.add_collection_struct_field(
                "test_collection",
                "metadata",
                object(),
                max_capacity=16,
            )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "mapping_kwargs, expected_mapping",
        [
            ({}, "template_source"),
            ({"external_field": "source_metadata"}, "source_metadata"),
            ({"external_field": ""}, ""),
        ],
    )
    async def test_add_collection_struct_field(
        self, client_and_handler, mapping_kwargs, expected_mapping
    ):
        """Test adding nullable struct field calls connection handler."""
        client, mock_handler = client_and_handler
        mock_handler.add_collection_struct_field = AsyncMock()
        struct_schema = client.create_struct_field_schema(
            description="schema desc", external_field="template_source"
        )
        struct_schema.add_field("score", DataType.FLOAT)

        await client.add_collection_struct_field(
            "test_collection",
            "metadata",
            struct_schema,
            max_capacity=16,
            desc="field desc",
            mmap_enabled=True,
            warmup={"policy": "async"},
            **mapping_kwargs,
        )

        mock_handler.add_collection_struct_field.assert_awaited_once()
        added_schema = mock_handler.add_collection_struct_field.call_args.args[1]
        assert added_schema.name == "metadata"
        assert added_schema.max_capacity == 16
        assert added_schema.nullable is True
        assert added_schema.description == "field desc"
        assert added_schema.params["mmap_enabled"] is True
        assert added_schema.params["warmup"] == {"policy": "async"}

        assert added_schema.external_field == expected_mapping
        assert struct_schema.external_field == "template_source"

    @pytest.mark.parametrize(
        "uri, db_name, expected_db_name",
        [
            # Issue #3236: db_name passed in URI path should be used when no explicit db_name
            ("http://localhost:19530/test_db", "", "test_db"),
            ("http://localhost:19530/production_db", "", "production_db"),
            ("https://localhost:19530/test_db", "", "test_db"),
            ("http://localhost:19530/mydb", "", "mydb"),
            # URI ending with slash should still extract db_name correctly
            ("http://localhost:19530/mydb/", "", "mydb"),
            ("https://localhost:19530/test_db/", "", "test_db"),
            # Mixed scenarios: explicit db_name takes precedence over URI path
            ("http://localhost:19530/uri_db", "explicit_db", "explicit_db"),
            ("http://localhost:19530/uri_db/", "explicit_db", "explicit_db"),
            # URI without path, no explicit db_name (should remain empty)
            ("http://localhost:19530", "", ""),
            ("https://localhost:19530", "", ""),
            # Multiple path segments - only first should be used as db_name
            ("http://localhost:19530/db1/collection1", "", "db1"),
            ("http://localhost:19530/db1/collection1/", "", "db1"),
            # Empty path segments should be handled correctly
            ("http://localhost:19530//", "", ""),
            ("http://localhost:19530///", "", ""),
        ],
    )
    @pytest.mark.asyncio
    async def test_async_milvus_client_extract_db_name_from_uri(
        self, uri: str, db_name: str, expected_db_name: str
    ):
        """
        Test that AsyncMilvusClient extracts db_name from URI path when db_name is not explicitly provided.
        This fixes issue #3236: v2.6.7 db name do not work
        """
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler.ensure_channel_ready = AsyncMock()

        with patch(
            "pymilvus.client.async_grpc_handler.AsyncGrpcHandler", return_value=mock_handler
        ):
            client = AsyncMilvusClient(uri=uri, db_name=db_name)
            await client._connect()
            assert client._config.db_name == expected_db_name, (
                f"Expected db_name to be '{expected_db_name}', "
                f"but got '{client._config.db_name}' for uri='{uri}' and db_name='{db_name}'"
            )


# ============================================================
# Simple delegation test table
# ============================================================
_SIMPLE_DELEGATION_CASES = [
    # Collection ops
    ("drop_collection", ("test_collection",), {}, "drop_collection"),
    ("rename_collection", ("old_name", "new_name"), {}, "rename_collection"),
    # Partition ops
    ("create_partition", ("test_collection", "test_partition"), {}, "create_partition"),
    ("drop_partition", ("test_collection", "test_partition"), {}, "drop_partition"),
    # Index ops
    ("drop_index", ("test_collection", "test_index"), {}, "drop_index"),
    # Alias ops
    ("create_alias", ("test_collection", "test_alias"), {}, "create_alias"),
    ("drop_alias", ("test_alias",), {}, "drop_alias"),
    ("alter_alias", ("test_collection", "test_alias"), {}, "alter_alias"),
    # User/role ops
    ("create_user", ("test_user", "password123"), {}, "create_user"),
    ("drop_user", ("test_user",), {}, "drop_user"),
    ("create_role", ("test_role",), {}, "create_role"),
    ("drop_role", ("test_role",), {}, "drop_role"),
    ("grant_role", ("test_user", "test_role"), {}, "grant_role"),
    ("revoke_role", ("test_user", "test_role"), {}, "revoke_role"),
    # Utility ops
    ("flush", ("test_collection",), {}, "flush"),
    ("load_collection", ("test_collection",), {}, "load_collection"),
    ("release_collection", ("test_collection",), {}, "release_collection"),
    ("load_partitions", ("test_collection", ["partition1", "partition2"]), {}, "load_partitions"),
    (
        "release_partitions",
        ("test_collection", ["partition1", "partition2"]),
        {},
        "release_partitions",
    ),
    # Database ops
    ("create_database", ("test_db",), {}, "create_database"),
    ("drop_database", ("test_db",), {}, "drop_database"),
]


class TestAsyncMilvusClientSession:
    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "method_name,args,kwargs",
        [
            ("search", ("col",), {"data": [[0.1, 0.2]]}),
            ("hybrid_search", ("col", [], MagicMock()), {"limit": 10}),
            ("query", ("col",), {"filter": "id > 0"}),
            ("query_iterator", ("col",), {"filter": "id > 0", "batch_size": 2}),
            ("get", ("col", [1, 2]), {"output_fields": ["id"]}),
        ],
    )
    async def test_dql_methods_delegate_to_parent_with_cluster_id(self, method_name, args, kwargs):
        parent = MagicMock()
        expected = MagicMock()
        parent_method = AsyncMock(return_value=expected)
        setattr(parent, method_name, parent_method)
        session = AsyncMilvusClientSession(parent, "in07-xxx")

        result = await getattr(session, method_name)(*args, cluster_id="ignored", **kwargs)

        assert result is expected
        parent_method.assert_awaited_once()
        call_args, call_kwargs = parent_method.call_args
        assert call_args == args
        assert call_kwargs["cluster_id"] == "in07-xxx"
        for key, value in kwargs.items():
            assert call_kwargs[key] == value

    @pytest.mark.asyncio
    @pytest.mark.parametrize("method", ["query", "query_iterator"])
    async def test_closed_session_rejects_dql_methods(self, method):
        session = AsyncMilvusClientSession(MagicMock(), "in07-xxx")
        await session.close()

        with pytest.raises(MilvusException, match="session is closed"):
            await getattr(session, method)("col", filter="id > 0")


class TestSimpleDelegation:
    """Parametrized tests for simple handler-delegation methods."""

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "client_method, args, kwargs, handler_method",
        _SIMPLE_DELEGATION_CASES,
        ids=[c[0] for c in _SIMPLE_DELEGATION_CASES],
    )
    async def test_delegation(
        self, client_and_handler, client_method, args, kwargs, handler_method
    ):
        client, mock_handler = client_and_handler
        setattr(mock_handler, handler_method, AsyncMock(return_value=None))

        await getattr(client, client_method)(*args, **kwargs)

        getattr(mock_handler, handler_method).assert_called_once()


# ============================================================
# Tests with return-value or non-trivial assertions
# ============================================================


class TestAsyncMilvusClientOps:
    """Tests for AsyncMilvusClient operations with return-value assertions."""

    @pytest.mark.asyncio
    async def test_has_collection(self, client_and_handler):
        """Test has_collection method."""
        client, mock_handler = client_and_handler
        mock_handler.has_collection = AsyncMock(return_value=True)

        result = await client.has_collection("test_collection")

        assert result is True
        mock_handler.has_collection.assert_called_once()

    @pytest.mark.asyncio
    async def test_list_collections(self, client_and_handler):
        """Test list_collections method."""
        client, mock_handler = client_and_handler
        mock_handler.list_collections = AsyncMock(return_value=["coll1", "coll2", "coll3"])

        result = await client.list_collections()

        assert result == ["coll1", "coll2", "coll3"]

    @pytest.mark.asyncio
    async def test_get_collection_stats(self, client_and_handler):
        """Test get_collection_stats method."""
        client, mock_handler = client_and_handler
        mock_stat = MagicMock()
        mock_stat.key = "row_count"
        mock_stat.value = "1000"
        mock_handler.get_collection_stats = AsyncMock(return_value=[mock_stat])

        result = await client.get_collection_stats("test_collection")

        assert result == {"row_count": 1000}

    @pytest.mark.asyncio
    async def test_has_partition(self, client_and_handler):
        """Test has_partition method."""
        client, mock_handler = client_and_handler
        mock_handler.has_partition = AsyncMock(return_value=True)

        result = await client.has_partition("test_collection", "test_partition")

        assert result is True

    @pytest.mark.asyncio
    async def test_list_partitions(self, client_and_handler):
        """Test list_partitions method."""
        client, mock_handler = client_and_handler
        mock_handler.list_partitions = AsyncMock(return_value=["_default", "partition1"])

        result = await client.list_partitions("test_collection")

        assert result == ["_default", "partition1"]

    @pytest.mark.asyncio
    async def test_list_indexes(self, client_and_handler):
        """Test list_indexes method."""
        client, mock_handler = client_and_handler
        mock_index1 = MagicMock()
        mock_index1.field_name = "vector"
        mock_index1.index_name = "index1"
        mock_index2 = MagicMock()
        mock_index2.field_name = "vector"
        mock_index2.index_name = "index2"
        mock_handler.list_indexes = AsyncMock(return_value=[mock_index1, mock_index2])

        result = await client.list_indexes("test_collection")

        assert result == ["index1", "index2"]

    @pytest.mark.asyncio
    async def test_list_users(self, client_and_handler):
        """Test list_users method."""
        client, mock_handler = client_and_handler
        mock_handler.list_users = AsyncMock(return_value=["root", "user1"])

        result = await client.list_users()

        assert result == ["root", "user1"]

    @pytest.mark.asyncio
    async def test_get_partition_stats(self, client_and_handler):
        """Test get_partition_stats method."""
        client, mock_handler = client_and_handler
        mock_stat = MagicMock()
        mock_stat.key = "row_count"
        mock_stat.value = "500"
        mock_handler.get_partition_stats = AsyncMock(return_value=[mock_stat])

        result = await client.get_partition_stats("test_collection", "test_partition")

        assert result == {"row_count": 500}

    @pytest.mark.asyncio
    async def test_close(self, client_and_handler):
        """Test close method."""
        client, _mock_handler = client_and_handler

        # Verify handler is set before close
        assert client._handler is not None

        # Mock the manager's release method
        client._manager.release = AsyncMock()

        await client.close()

        # Verify release was called and handler is cleared
        client._manager.release.assert_called_once()
        assert client._handler is None

    @pytest.mark.asyncio
    async def test_list_databases(self, client_and_handler):
        """Test list_databases method."""
        client, mock_handler = client_and_handler
        mock_handler.list_database = AsyncMock(return_value=["default", "test_db"])

        result = await client.list_databases()

        assert result == ["default", "test_db"]


# ============================================================
# AsyncMilvusClient Data Operations Tests
# ============================================================


class TestAsyncMilvusClientDataOps:
    """Tests for AsyncMilvusClient data operations."""

    @pytest.mark.asyncio
    async def test_insert_single_dict(self, client_and_handler):
        """Test insert with single dict."""
        client, mock_handler = client_and_handler
        mock_result = MagicMock()
        mock_result.insert_count = 1
        mock_result.primary_keys = [1]
        mock_result.cost = 0
        mock_handler.insert_rows = AsyncMock(return_value=mock_result)

        result = await client.insert("test_collection", {"id": 1, "vector": [0.1, 0.2]})

        assert result["insert_count"] == 1
        assert result["ids"] == [1]

    @pytest.mark.asyncio
    async def test_insert_list_of_dicts(self, client_and_handler):
        """Test insert with list of dicts."""
        client, mock_handler = client_and_handler
        mock_result = MagicMock()
        mock_result.insert_count = 2
        mock_result.primary_keys = [1, 2]
        mock_result.cost = 0
        mock_handler.insert_rows = AsyncMock(return_value=mock_result)

        data = [{"id": 1, "vector": [0.1, 0.2]}, {"id": 2, "vector": [0.3, 0.4]}]
        result = await client.insert("test_collection", data)

        assert result["insert_count"] == 2

    @pytest.mark.asyncio
    async def test_insert_empty_data(self, client_and_handler):
        """Test insert with empty data returns zero count."""
        client, _mock_handler = client_and_handler

        result = await client.insert("test_collection", [])

        assert result["insert_count"] == 0
        assert result["ids"] == []

    @pytest.mark.asyncio
    async def test_insert_invalid_type(self):
        """Test insert with invalid type raises TypeError."""
        mock_handler = MagicMock()
        mock_handler.ensure_channel_ready = AsyncMock()
        with patch(
            "pymilvus.client.async_grpc_handler.AsyncGrpcHandler", return_value=mock_handler
        ):
            client = AsyncMilvusClient()

            with pytest.raises(TypeError, match="wrong type of argument"):
                await client.insert("test_collection", "invalid")

    @pytest.mark.asyncio
    async def test_upsert_single_dict(self, client_and_handler):
        """Test upsert with single dict."""
        client, mock_handler = client_and_handler
        mock_result = MagicMock()
        mock_result.upsert_count = 1
        mock_result.primary_keys = [1]
        mock_result.cost = 0
        mock_handler.upsert_rows = AsyncMock(return_value=mock_result)

        result = await client.upsert("test_collection", {"id": 1, "vector": [0.1, 0.2]})

        assert result["upsert_count"] == 1

    @pytest.mark.asyncio
    async def test_upsert_empty_data(self, client_and_handler):
        """Test upsert with empty data returns zero count."""
        client, _mock_handler = client_and_handler

        result = await client.upsert("test_collection", [])

        assert result["upsert_count"] == 0
        assert result["ids"] == []

    @pytest.mark.asyncio
    async def test_upsert_invalid_type(self):
        """Test upsert with invalid type raises TypeError."""
        mock_handler = MagicMock()
        mock_handler.ensure_channel_ready = AsyncMock()
        with patch(
            "pymilvus.client.async_grpc_handler.AsyncGrpcHandler", return_value=mock_handler
        ):
            client = AsyncMilvusClient()

            with pytest.raises(TypeError, match="wrong type of argument"):
                await client.upsert("test_collection", "invalid")

    @pytest.mark.asyncio
    async def test_delete_with_ids(self, client_and_handler):
        """Test delete with IDs."""
        client, mock_handler = client_and_handler
        mock_result = MagicMock()
        mock_result.delete_count = 2
        mock_result.cost = 0
        mock_result.primary_keys = []
        mock_handler.delete = AsyncMock(return_value=mock_result)
        # Mock _get_schema to return schema with primary key field
        mock_schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        mock_handler._get_schema = AsyncMock(return_value=(mock_schema, 100))

        result = await client.delete("test_collection", ids=[1, 2])

        assert result["delete_count"] == 2

    @pytest.mark.asyncio
    async def test_delete_with_filter(self, client_and_handler):
        """Test delete with filter expression."""
        client, mock_handler = client_and_handler
        mock_result = MagicMock()
        mock_result.delete_count = 5
        mock_result.cost = 0
        mock_result.primary_keys = []
        mock_handler.delete = AsyncMock(return_value=mock_result)

        result = await client.delete("test_collection", filter="age > 20")

        assert result["delete_count"] == 5

    @pytest.mark.asyncio
    async def test_search(self, client_and_handler):
        """Test search method."""
        client, mock_handler = client_and_handler
        mock_handler.search = AsyncMock(return_value=[[{"id": 1, "distance": 0.1}]])

        result = await client.search("test_collection", data=[[0.1, 0.2]])

        assert result == [[{"id": 1, "distance": 0.1}]]
        mock_handler.search.assert_called_once()

    @pytest.mark.asyncio
    async def test_query(self, client_and_handler):
        """Test query method."""
        client, mock_handler = client_and_handler
        mock_handler.query = AsyncMock(return_value=[{"id": 1, "name": "test"}])

        result = await client.query("test_collection", filter="id > 0")

        assert result == [{"id": 1, "name": "test"}]
        mock_handler.query.assert_called_once()

    @pytest.mark.asyncio
    async def test_get(self, client_and_handler):
        """Test get method (query by ids)."""
        client, mock_handler = client_and_handler
        mock_handler.query = AsyncMock(return_value=[{"id": 1, "name": "test"}])
        # Mock _get_schema to return schema with primary key field
        mock_schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        mock_handler._get_schema = AsyncMock(return_value=(mock_schema, 100))

        result = await client.get("test_collection", ids=[1])

        assert result == [{"id": 1, "name": "test"}]


# ============================================================
# Snapshot tests (parametrized)
# ============================================================

_SNAPSHOT_CASES = [
    (
        "create_snapshot",
        {
            "snapshot_name": "test_snapshot",
            "collection_name": "test_collection",
            "description": "Test description",
        },
        {
            "snapshot_name": "test_snapshot",
            "collection_name": "test_collection",
            "description": "Test description",
            "db_name": "",
            "compaction_protection_seconds": 0,
            "timeout": None,
            "context": ANY,
        },
        None,
        None,
    ),
    (
        "drop_snapshot",
        {"snapshot_name": "test_snapshot", "collection_name": "test_collection"},
        {
            "snapshot_name": "test_snapshot",
            "collection_name": "test_collection",
            "db_name": "",
            "timeout": None,
            "context": ANY,
        },
        None,
        None,
    ),
    (
        "list_snapshots",
        {"collection_name": "test_collection"},
        {
            "collection_name": "test_collection",
            "db_name": "",
            "timeout": None,
            "context": ANY,
        },
        ["snapshot1", "snapshot2"],
        None,
    ),
    (
        "restore_snapshot",
        {
            "snapshot_name": "test_snapshot",
            "target_collection_name": "restored_collection",
            "source_collection_name": "test_collection",
        },
        {
            "snapshot_name": "test_snapshot",
            "target_collection_name": "restored_collection",
            "source_collection_name": "test_collection",
            "target_db_name": "",
            "source_db_name": "",
            "timeout": None,
            "context": ANY,
        },
        12345,
        None,
    ),
    (
        "get_restore_snapshot_state",
        {"job_id": 12345},
        {"job_id": 12345, "timeout": None, "context": ANY},
        None,  # will be overridden below with a real object
        None,
    ),
    (
        "list_restore_snapshot_jobs",
        {"collection_name": "test_collection"},
        {
            "collection_name": "test_collection",
            "db_name": "",
            "timeout": None,
            "context": ANY,
        },
        [],
        None,
    ),
]


class TestAsyncMilvusClientSnapshot:
    """Test snapshot-related APIs in AsyncMilvusClient."""

    @pytest.mark.asyncio
    async def test_describe_snapshot(self, client_and_handler):
        """Test describe_snapshot passes context."""
        client, mock_handler = client_and_handler
        mock_info = SnapshotInfo(
            name="test_snapshot",
            description="Test description",
            collection_name="test_collection",
            partition_names=["_default"],
            create_ts=1234567890,
            s3_location="s3://bucket/path",
        )
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler.describe_snapshot = AsyncMock(return_value=mock_info)

        info = await client.describe_snapshot(
            snapshot_name="test_snapshot", collection_name="test_collection"
        )

        assert info.name == "test_snapshot"
        mock_handler.describe_snapshot.assert_called_once_with(
            snapshot_name="test_snapshot",
            collection_name="test_collection",
            db_name="",
            timeout=None,
            context=ANY,
        )

    @pytest.mark.asyncio
    async def test_get_restore_snapshot_state(self, client_and_handler):
        """Test get_restore_snapshot_state passes context."""
        client, mock_handler = client_and_handler
        mock_state = RestoreSnapshotJobInfo(
            job_id=12345,
            snapshot_name="test_snapshot",
            db_name="default",
            collection_name="test_collection",
            state="RestoreSnapshotCompleted",
            progress=100,
            reason="",
            start_time=1234567890,
            time_cost=5000,
        )
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler.get_restore_snapshot_state = AsyncMock(return_value=mock_state)

        state = await client.get_restore_snapshot_state(job_id=12345)

        assert state.job_id == 12345
        mock_handler.get_restore_snapshot_state.assert_called_once_with(
            job_id=12345, timeout=None, context=ANY
        )

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        "method_name, call_kwargs, expected_handler_kwargs, return_value",
        [
            (
                "create_snapshot",
                {
                    "snapshot_name": "test_snapshot",
                    "collection_name": "test_collection",
                    "description": "Test description",
                },
                {
                    "snapshot_name": "test_snapshot",
                    "collection_name": "test_collection",
                    "description": "Test description",
                    "db_name": "",
                    "compaction_protection_seconds": 0,
                    "timeout": None,
                    "context": ANY,
                },
                None,
            ),
            (
                "drop_snapshot",
                {"snapshot_name": "test_snapshot", "collection_name": "test_collection"},
                {
                    "snapshot_name": "test_snapshot",
                    "collection_name": "test_collection",
                    "db_name": "",
                    "timeout": None,
                    "context": ANY,
                },
                None,
            ),
            (
                "list_snapshots",
                {"collection_name": "test_collection"},
                {
                    "collection_name": "test_collection",
                    "db_name": "",
                    "timeout": None,
                    "context": ANY,
                },
                ["snapshot1", "snapshot2"],
            ),
            (
                "restore_snapshot",
                {
                    "snapshot_name": "test_snapshot",
                    "target_collection_name": "restored_collection",
                    "source_collection_name": "test_collection",
                },
                {
                    "snapshot_name": "test_snapshot",
                    "target_collection_name": "restored_collection",
                    "source_collection_name": "test_collection",
                    "target_db_name": "",
                    "source_db_name": "",
                    "timeout": None,
                    "context": ANY,
                },
                12345,
            ),
            (
                "list_restore_snapshot_jobs",
                {"collection_name": "test_collection"},
                {
                    "collection_name": "test_collection",
                    "db_name": "",
                    "timeout": None,
                    "context": ANY,
                },
                [],
            ),
        ],
        ids=[
            "create_snapshot",
            "drop_snapshot",
            "list_snapshots",
            "restore_snapshot",
            "list_restore_snapshot_jobs",
        ],
    )
    async def test_snapshot_method(
        self,
        client_and_handler,
        method_name,
        call_kwargs,
        expected_handler_kwargs,
        return_value,
    ):
        """Parametrized test for snapshot methods that pass context."""
        client, mock_handler = client_and_handler
        mock_handler.get_server_type.return_value = "milvus"
        setattr(mock_handler, method_name, AsyncMock(return_value=return_value))

        result = await getattr(client, method_name)(**call_kwargs)

        getattr(mock_handler, method_name).assert_called_once_with(**expected_handler_kwargs)
        if return_value is not None:
            assert result == return_value

    @pytest.mark.asyncio
    async def test_pin_snapshot_data(self, client_and_handler):
        """Test async pin_snapshot_data passes context."""
        client, mock_handler = client_and_handler
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler.pin_snapshot_data = AsyncMock(return_value=42)

        pin_id = await client.pin_snapshot_data(
            snapshot_name="test_snapshot",
            collection_name="test_collection",
            ttl_seconds=60,
        )

        assert pin_id == 42
        mock_handler.pin_snapshot_data.assert_called_once_with(
            snapshot_name="test_snapshot",
            collection_name="test_collection",
            db_name="",
            ttl_seconds=60,
            timeout=None,
            context=ANY,
        )

    @pytest.mark.asyncio
    async def test_unpin_snapshot_data(self, client_and_handler):
        """Test async unpin_snapshot_data passes context."""
        client, mock_handler = client_and_handler
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler.unpin_snapshot_data = AsyncMock(return_value=None)

        await client.unpin_snapshot_data(pin_id=42)

        mock_handler.unpin_snapshot_data.assert_called_once_with(
            pin_id=42, timeout=None, context=ANY
        )


class TestAsyncFileResourceMethods:
    """Tests for async file_resource API methods with context passing."""

    @pytest.mark.asyncio
    async def test_add_file_resource(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.add_file_resource = AsyncMock(return_value=None)

        await client.add_file_resource(name="test_file", path="/data/test.csv")

        mock_handler.add_file_resource.assert_called_once()
        call_kwargs = mock_handler.add_file_resource.call_args.kwargs
        assert call_kwargs["name"] == "test_file"
        assert call_kwargs["path"] == "/data/test.csv"
        assert "context" in call_kwargs

    @pytest.mark.asyncio
    async def test_add_file_resource_with_timeout(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.add_file_resource = AsyncMock(return_value=None)

        await client.add_file_resource(name="f", path="/p", timeout=30)

        call_kwargs = mock_handler.add_file_resource.call_args.kwargs
        assert call_kwargs["timeout"] == 30

    @pytest.mark.asyncio
    async def test_remove_file_resource(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.remove_file_resource = AsyncMock(return_value=None)

        await client.remove_file_resource(name="test_file")

        mock_handler.remove_file_resource.assert_called_once()
        call_kwargs = mock_handler.remove_file_resource.call_args.kwargs
        assert call_kwargs["name"] == "test_file"
        assert "context" in call_kwargs

    @pytest.mark.asyncio
    async def test_list_file_resources(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.list_file_resources = AsyncMock(return_value=["file1", "file2"])

        result = await client.list_file_resources()

        mock_handler.list_file_resources.assert_called_once()
        assert result == ["file1", "file2"]
        assert "context" in mock_handler.list_file_resources.call_args.kwargs


class TestAsyncMilvusClientExternalCollection:
    """Test external collection refresh APIs in AsyncMilvusClient."""

    @pytest.mark.asyncio
    async def test_refresh_external_collection(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.refresh_external_collection = AsyncMock(return_value=42)

        result = await client.refresh_external_collection(collection_name="ext_coll")

        assert result == 42
        mock_handler.refresh_external_collection.assert_called_once_with(
            collection_name="ext_coll",
            timeout=None,
            context=ANY,
            external_source="",
            external_spec="",
        )

    @pytest.mark.asyncio
    async def test_refresh_with_new_source(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.refresh_external_collection = AsyncMock(return_value=43)

        result = await client.refresh_external_collection(
            collection_name="ext_coll",
            external_source="s3://new-path",
            external_spec='{"format": "iceberg"}',
        )

        assert result == 43

    @pytest.mark.asyncio
    async def test_get_refresh_progress(self, client_and_handler):
        client, mock_handler = client_and_handler
        job_info = RefreshExternalCollectionJobInfo(
            job_id=42,
            collection_name="ext_coll",
            state="RefreshCompleted",
            progress=100,
            reason="",
            external_source="s3://bucket",
            start_time=1000,
            end_time=2000,
            external_spec='{"format":"parquet"}',
        )
        mock_handler.get_refresh_external_collection_progress = AsyncMock(return_value=job_info)

        result = await client.get_refresh_external_collection_progress(job_id=42)

        assert result.job_id == 42
        assert result.state == "RefreshCompleted"
        assert result.external_spec == '{"format":"parquet"}'

    @pytest.mark.asyncio
    async def test_list_refresh_jobs(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.list_refresh_external_collection_jobs = AsyncMock(return_value=[])

        result = await client.list_refresh_external_collection_jobs(collection_name="ext_coll")

        assert result == []
        mock_handler.list_refresh_external_collection_jobs.assert_called_once_with(
            collection_name="ext_coll", timeout=None, context=ANY
        )


class TestAsyncMilvusClientGetReplicateInfo:
    """Tests for AsyncMilvusClient.get_replicate_info."""

    @pytest.mark.asyncio
    async def test_delegation(self, client_and_handler):
        client, mock_handler = client_and_handler
        expected = {
            "checkpoint": {
                "cluster_id": "primary",
                "pchannel": "ch0",
                "message_id": {"id": "msg-x", "wal_name": "Pulsar"},
                "time_tick": 200,
            },
            "salvage_checkpoint": None,
        }
        mock_handler.get_replicate_info = AsyncMock(return_value=expected)

        result = await client.get_replicate_info(
            source_cluster_id="src",
            target_pchannel="ch0",
            timeout=10,
        )

        assert result == expected
        mock_handler.get_replicate_info.assert_called_once_with(
            source_cluster_id="src",
            target_pchannel="ch0",
            timeout=10,
            context=ANY,
        )

    @pytest.mark.asyncio
    async def test_returns_none_dict_when_no_checkpoints(self, client_and_handler):
        client, mock_handler = client_and_handler
        expected = {"checkpoint": None, "salvage_checkpoint": None}
        mock_handler.get_replicate_info = AsyncMock(return_value=expected)

        result = await client.get_replicate_info(
            source_cluster_id="src",
            target_pchannel="ch0",
        )

        assert result == expected
        mock_handler.get_replicate_info.assert_called_once()


class TestAsyncAlterCollectionSchema:
    def test_signature_excludes_physical_backfill(self):
        assert not hasattr(AsyncMilvusClient, "alter_collection_schema")
        assert (
            "do_physical_backfill"
            not in inspect.signature(AsyncMilvusClient._alter_collection_schema).parameters
        )

    @pytest.mark.asyncio
    async def test_private_add_delegates(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()
        field = MagicMock()
        func = MagicMock()
        await client._alter_collection_schema("col", field_schema=field, func=func)
        mock_handler.alter_collection_schema.assert_called_once()

    @pytest.mark.asyncio
    async def test_private_drop_delegates(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()
        await client._alter_collection_schema("col", drop_field_name="old")
        mock_handler.alter_collection_schema.assert_called_once()

    @pytest.mark.asyncio
    async def test_private_rejects_both_add_and_drop(self, client_and_handler):
        client, _ = client_and_handler

        with pytest.raises(ParamError, match="Cannot perform both"):
            await client._alter_collection_schema(
                "col", field_schema=MagicMock(), drop_field_name="old"
            )

    @pytest.mark.asyncio
    async def test_private_rejects_neither_add_nor_drop(self, client_and_handler):
        client, _ = client_and_handler

        with pytest.raises(ParamError, match="Must specify"):
            await client._alter_collection_schema("col")

    @pytest.mark.asyncio
    async def test_private_add_requires_field_and_func(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()
        field = FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR)
        func = Function("bm25", FunctionType.BM25, ["text"], ["sparse"])

        with pytest.raises(ParamError, match="func is required"):
            await client._alter_collection_schema("col", field_schema=field)
        with pytest.raises(ParamError, match="field_schema is required"):
            await client._alter_collection_schema("col", func=func)
        mock_handler.alter_collection_schema.assert_not_called()

    @pytest.mark.asyncio
    async def test_drop_collection_field_delegates(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()

        await client.drop_collection_field("col", field_name="old")

        mock_handler.alter_collection_schema.assert_called_once()

    @pytest.mark.asyncio
    async def test_drop_collection_function_delegates(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()
        mock_handler.drop_collection_function = AsyncMock()

        with pytest.warns(
            PyMilvusDeprecationWarning,
            match=r"AsyncMilvusClient\.drop_collection_function.*Milvus 3\.0.*AsyncMilvusClient\.drop_function_field",
        ):
            await client.drop_collection_function("col", "fn")

        mock_handler.drop_collection_function.assert_called_once()
        mock_handler.alter_collection_schema.assert_not_called()

    @pytest.mark.asyncio
    async def test_add_collection_function_delegates(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.add_collection_function = AsyncMock()

        with pytest.warns(
            PyMilvusDeprecationWarning,
            match=r"AsyncMilvusClient\.add_collection_function.*Milvus 3\.0.*AsyncMilvusClient\.add_function_field",
        ):
            await client.add_collection_function("col", MagicMock())

        mock_handler.add_collection_function.assert_called_once()

    @pytest.mark.asyncio
    async def test_drop_function_field_delegates(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()
        mock_handler.drop_collection_function = AsyncMock()

        await client.drop_function_field("col", "fn")

        mock_handler.alter_collection_schema.assert_called_once()
        assert mock_handler.alter_collection_schema.call_args.kwargs["drop_function_name"] == "fn"
        assert mock_handler.alter_collection_schema.call_args.kwargs["drop_function_output_fields"]
        mock_handler.drop_collection_function.assert_not_called()

    @pytest.mark.asyncio
    async def test_drop_collection_field_rejects_missing_identifier(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()

        with pytest.raises(ParamError, match="exactly one valid Drop identifier"):
            await client.drop_collection_field("col")

        mock_handler.alter_collection_schema.assert_not_called()

    @pytest.mark.asyncio
    async def test_drop_collection_field_rejects_multiple_identifiers(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()

        with pytest.raises(ParamError, match="exactly one valid Drop identifier"):
            await client.drop_collection_field("col", field_name="old", field_id=42)

        mock_handler.alter_collection_schema.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("field", "func"),
        [
            (
                FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR),
                Function("bm25", FunctionType.BM25, ["text"], ["sparse"]),
            ),
            (
                FieldSchema("minhash", DataType.BINARY_VECTOR, dim=512),
                Function("minhash", FunctionType.MINHASH, ["text"], ["minhash"]),
            ),
        ],
    )
    async def test_add_function_field_delegates(self, client_and_handler, field, func):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()
        index_params = AsyncMilvusClient.prepare_index_params()
        index_params.add_index(field_name=field.name, index_type="SPARSE_INVERTED_INDEX")

        await client.add_function_field("col", field, func, index_params=index_params)

        mock_handler.alter_collection_schema.assert_called_once()
        call_kwargs = mock_handler.alter_collection_schema.call_args.kwargs
        assert call_kwargs["index_extra_params"]["index_type"] == "SPARSE_INVERTED_INDEX"

    @pytest.mark.asyncio
    async def test_add_function_field_rejects_unsupported_function_type(self, client_and_handler):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()
        field = FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR)
        func = Function("embed", FunctionType.TEXTEMBEDDING, ["text"], ["sparse"])

        index_params = AsyncMilvusClient.prepare_index_params()
        index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX")
        with pytest.raises(
            ParamError, match=r"only supports FunctionType\.BM25.*FunctionType\.MINHASH"
        ):
            await client.add_function_field("col", field, func, index_params=index_params)
        mock_handler.alter_collection_schema.assert_not_called()

    @pytest.mark.asyncio
    @pytest.mark.parametrize(
        ("field", "func", "expected"),
        [
            (
                FieldSchema("dense", DataType.FLOAT_VECTOR, dim=8),
                Function("bm25", FunctionType.BM25, ["text"], ["dense"]),
                "requires SPARSE_FLOAT_VECTOR output field",
            ),
            (
                FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR),
                Function("minhash", FunctionType.MINHASH, ["text"], ["sparse"]),
                "requires BINARY_VECTOR output field",
            ),
        ],
    )
    async def test_add_function_field_rejects_invalid_output(
        self, client_and_handler, field, func, expected
    ):
        client, mock_handler = client_and_handler
        mock_handler.alter_collection_schema = AsyncMock()
        index_params = AsyncMilvusClient.prepare_index_params()
        index_params.add_index(field_name="", index_type="SPARSE_INVERTED_INDEX")

        with pytest.raises(ParamError, match=expected):
            await client.add_function_field("col", field, func, index_params=index_params)
        mock_handler.alter_collection_schema.assert_not_called()


class _FakeAsyncStream:
    """Minimal async iterator over a list of prepared responses."""

    def __init__(self, items):
        self._it = iter(items)

    def __aiter__(self):
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None


class TestAsyncGrpcHandlerDumpMessages:
    """Tests for AsyncGrpcHandler.dump_messages stream shaping (handler layer)."""

    _START: ClassVar[dict] = {"id": "start-1", "wal_name": "Pulsar"}

    @staticmethod
    def _msg_resp(mid="m1", payload=b"p"):
        return milvus_pb2.DumpMessagesResponse(
            message=common_pb2.ImmutableMessage(
                id=common_pb2.MessageID(id=mid, WAL_name=common_pb2.WALName.Pulsar),
                payload=payload,
            )
        )

    @staticmethod
    def _bare_handler(responses):
        from pymilvus.client.async_grpc_handler import AsyncGrpcHandler  # noqa: PLC0415

        h = AsyncGrpcHandler.__new__(AsyncGrpcHandler)
        h._async_stub = MagicMock()
        h._async_stub.DumpMessages.return_value = _FakeAsyncStream(responses)
        return h

    @pytest.mark.asyncio
    async def test_yields_message_dicts_in_order(self):
        h = self._bare_handler([self._msg_resp("m1", b"p1"), self._msg_resp("m2", b"p2")])

        result = [m async for m in h.dump_messages(pchannel="ch0", start_message_id=self._START)]

        assert [m["message_id"]["id"] for m in result] == ["m1", "m2"]
        assert result[0]["payload"] == b"p1"

    @pytest.mark.asyncio
    async def test_error_status_raises_mid_stream(self):
        err = milvus_pb2.DumpMessagesResponse(
            status=common_pb2.Status(code=65535, reason="dump failed")
        )
        h = self._bare_handler([self._msg_resp("m1"), err])

        gen = h.dump_messages(pchannel="ch0", start_message_id=self._START)
        first = await gen.__anext__()
        assert first["message_id"]["id"] == "m1"
        with pytest.raises(MilvusException, match="dump failed"):
            await gen.__anext__()

    @pytest.mark.asyncio
    async def test_success_status_mid_stream_is_skipped(self):
        ok = milvus_pb2.DumpMessagesResponse(status=common_pb2.Status())
        h = self._bare_handler([self._msg_resp("m1"), ok, self._msg_resp("m2")])

        result = [m async for m in h.dump_messages(pchannel="ch0", start_message_id=self._START)]

        assert [m["message_id"]["id"] for m in result] == ["m1", "m2"]

    @pytest.mark.asyncio
    async def test_unset_oneof_raises(self):
        empty = milvus_pb2.DumpMessagesResponse()
        h = self._bare_handler([empty])

        gen = h.dump_messages(pchannel="ch0", start_message_id=self._START)
        with pytest.raises(MilvusException, match="oneof"):
            await gen.__anext__()

    @pytest.mark.asyncio
    async def test_param_error_raised_eagerly_not_lazily(self):
        h = self._bare_handler([])
        # dump_messages is a regular method returning an async generator,
        # so validation must raise at call time without any await.
        with pytest.raises(ParamError):
            h.dump_messages(pchannel="", start_message_id=self._START)
        h._async_stub.DumpMessages.assert_not_called()


class TestAsyncMilvusClientDumpMessages:
    """Tests for AsyncMilvusClient.dump_messages delegation."""

    @pytest.mark.asyncio
    async def test_streams_messages(self, client_and_handler):
        client, mock_handler = client_and_handler
        expected = [
            {"message_id": {"id": "m1", "wal_name": "Pulsar"}, "payload": b"p1", "properties": {}},
            {"message_id": {"id": "m2", "wal_name": "Pulsar"}, "payload": b"p2", "properties": {}},
        ]

        async def _gen():
            for m in expected:
                yield m

        mock_handler.dump_messages = MagicMock(return_value=_gen())

        result = [
            m
            async for m in client.dump_messages(
                pchannel="ch0",
                start_message_id={"id": "s", "wal_name": "Pulsar"},
                start_timetick=1,
                end_timetick=2,
            )
        ]

        assert result == expected
        mock_handler.dump_messages.assert_called_once_with(
            pchannel="ch0",
            start_message_id={"id": "s", "wal_name": "Pulsar"},
            start_timetick=1,
            end_timetick=2,
            timeout=None,
            context=ANY,
        )

    @pytest.mark.asyncio
    async def test_empty_stream(self, client_and_handler):
        client, mock_handler = client_and_handler

        async def _gen():
            return
            yield  # pragma: no cover — makes this an async generator

        mock_handler.dump_messages = MagicMock(return_value=_gen())

        result = [
            m
            async for m in client.dump_messages(
                pchannel="ch0",
                start_message_id={"id": "s", "wal_name": "Pulsar"},
            )
        ]
        assert result == []
