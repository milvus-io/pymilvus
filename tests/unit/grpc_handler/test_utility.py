"""Tests for GrpcHandler utility operations."""

import logging
from itertools import count
from unittest.mock import MagicMock, patch

import pytest
from pymilvus import (
    AnnSearchRequest,
    CompactionTaskState,
    CompactionType,
    RRFRanker,
    SegmentState,
)
from pymilvus.client.cache import GlobalCache
from pymilvus.client.call_context import CallContext
from pymilvus.client.types import CancelRequestsResult, ListRunningRequestsResult, RunningRequest
from pymilvus.exceptions import AmbiguousIndexName, MilvusException, ParamError
from pymilvus.grpc_gen import common_pb2
from pymilvus.grpc_gen import milvus_pb2 as milvus_types

from .conftest import make_response


class TestGrpcHandlerUtilityOps:
    """Tests for utility operations."""

    def test_flush(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_seg = MagicMock(data=[1, 2])
        mock_resp.coll_segIDs = {"coll": mock_seg}
        mock_resp.coll_flush_ts = {"coll": 123}
        mock_resp.flush_coll_segIDs = {}
        mock_resp.coll_seal_times = {}
        mock_resp.flush_ts = 123
        handler._stub.Flush.future.return_value.result.return_value = mock_resp

        mock_flush_state = MagicMock()
        mock_flush_state.status.code = 0
        mock_flush_state.status.error_code = 0
        mock_flush_state.status.reason = ""
        mock_flush_state.flushed = True
        handler._stub.GetFlushState.return_value = mock_flush_state

        handler.flush(["coll"])
        handler._stub.Flush.future.assert_called_once()

    def test_compact(self, handler):
        handler._stub.ManualCompaction.return_value = make_response(compactionID=123)
        assert handler.compact("coll") == 123

    def test_get_compaction_state(self, handler):
        handler._stub.GetCompactionState.return_value = make_response(state=2)
        result = handler.get_compaction_state(123)
        assert result is not None

    def test_get_compaction_plans(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.state = 2
        mock_resp.mergeInfos = []
        handler._stub.GetCompactionStateWithPlans.return_value = mock_resp
        result = handler.get_compaction_plans(123)
        assert result is not None

    def test_get_compaction_tasks(self, handler):
        handler._stub.GetCompactionStateWithPlans.return_value = (
            milvus_types.GetCompactionPlansResponse(
                status=common_pb2.Status(error_code=common_pb2.Success),
                state=common_pb2.Completed,
                mergeInfos=[
                    milvus_types.CompactionMergeInfo(
                        sources=[1, 2],
                        target=3,
                        plan_id=10,
                        trigger_id=20,
                        collection_id=30,
                        partition_id=40,
                        channel="ch",
                        type=common_pb2.CompactionTypeMix,
                        state=common_pb2.CompactionTaskStateCleaned,
                        failure_reason="DataNode reported compaction failure",
                        targets=[3, 4],
                    ),
                    milvus_types.CompactionMergeInfo(sources=[5, 6], target=-1),
                    milvus_types.CompactionMergeInfo(sources=[7, 8], target=9),
                ],
            )
        )
        result = handler.get_compaction_tasks("coll", context=CallContext(db_name="test_db"))
        request = handler._stub.GetCompactionStateWithPlans.call_args.args[0]
        metadata = handler._stub.GetCompactionStateWithPlans.call_args.kwargs["metadata"]
        assert request.db_name == ""
        assert ("dbname", "test_db") in metadata
        assert request.collection_name == "coll"
        assert result.collection_name == "coll"
        assert result.plans[0].task_id == 10
        assert result.plans[0].targets == [3, 4]
        assert result.plans[0].state is CompactionTaskState.Cleaned
        assert result.plans[0].compaction_type is CompactionType.MixCompaction
        assert result.plans[0].failure_reason == "DataNode reported compaction failure"
        assert result.plans[1].targets == []
        assert result.plans[1].state is CompactionTaskState.Unknown
        assert result.plans[1].compaction_type is CompactionType.UndefinedCompaction
        assert result.plans[2].targets == [9]

    @pytest.mark.parametrize("by_collection", [False, True])
    @pytest.mark.parametrize(
        "task_type,expected_type",
        [
            (0, CompactionType.UndefinedCompaction),
            (2, CompactionType.MergeCompaction),
            (3, CompactionType.MixCompaction),
            (4, CompactionType.SingleCompaction),
            (5, CompactionType.MinorCompaction),
            (6, CompactionType.MajorCompaction),
            (7, CompactionType.Level0DeleteCompaction),
            (8, CompactionType.ClusteringCompaction),
            (9, CompactionType.SortCompaction),
            (10, CompactionType.PartitionKeySortCompaction),
            (11, CompactionType.ClusteringPartitionKeySortCompaction),
            (12, CompactionType.BumpSchemaVersionCompaction),
            (99, CompactionType.UndefinedCompaction),
        ],
    )
    @pytest.mark.parametrize(
        "task_state,expected_state",
        [
            (0, CompactionTaskState.Unknown),
            (1, CompactionTaskState.Executing),
            (2, CompactionTaskState.Pipelining),
            (3, CompactionTaskState.Completed),
            (4, CompactionTaskState.Failed),
            (5, CompactionTaskState.Timeout),
            (6, CompactionTaskState.Analyzing),
            (7, CompactionTaskState.Indexing),
            (8, CompactionTaskState.Cleaned),
            (9, CompactionTaskState.MetaSaved),
            (10, CompactionTaskState.Statistic),
            (99, CompactionTaskState.Unknown),
        ],
    )
    def test_compaction_enum_wire_roundtrip(
        self, handler, by_collection, task_type, expected_type, task_state, expected_state
    ):
        response = milvus_types.GetCompactionPlansResponse(
            status=common_pb2.Status(error_code=common_pb2.Success),
            state=common_pb2.Completed,
            mergeInfos=[
                milvus_types.CompactionMergeInfo(
                    plan_id=10,
                    sources=[1, 2],
                    target=3,
                    targets=[3, 4],
                    type=task_type,
                    state=task_state,
                    failure_reason="retained failure reason",
                )
            ],
        )
        # Exercise the real enum wire types, not mocked string attributes.
        handler._stub.GetCompactionStateWithPlans.return_value = (
            milvus_types.GetCompactionPlansResponse.FromString(response.SerializeToString())
        )
        result = (
            handler.get_compaction_tasks("coll")
            if by_collection
            else handler.get_compaction_plans(123)
        )
        assert result.state.name == "Completed"
        assert result.plans[0].compaction_type is expected_type
        assert result.plans[0].state is expected_state
        assert result.plans[0].failure_reason == "retained failure reason"
        assert result.plans[0].sources == [1, 2]
        assert result.plans[0].targets == [3, 4]
        assert result.plans[0].target == 3

    def test_get_server_version(self, handler):
        handler._stub.GetVersion.return_value = make_response(version="v2.4.0")
        assert handler.get_server_version() == "v2.4.0"

    def test_get_replicate_configuration(self, handler):
        mock_config = MagicMock()
        handler._stub.GetReplicateConfiguration.return_value = make_response(
            configuration=mock_config
        )

        result = handler.get_replicate_configuration(timeout=10)

        assert result == mock_config
        handler._stub.GetReplicateConfiguration.assert_called_once()
        args, kwargs = handler._stub.GetReplicateConfiguration.call_args
        assert isinstance(args[0], milvus_types.GetReplicateConfigurationRequest)
        assert kwargs["timeout"] == 10

    def test_get_server_version_with_detail(self, handler):
        """Test get_server_version returns server info dict when detail=True"""
        mock_response = MagicMock()
        mock_status = MagicMock()
        mock_status.code = 0
        mock_status.error_code = 0
        mock_status.reason = ""
        mock_response.status = mock_status

        mock_server_info = MagicMock()
        mock_server_info.build_tags = "2.6.6"
        mock_server_info.build_time = "Fri Jan 23 03:05:45 UTC 2026"
        mock_server_info.git_commit = "cebbe1e4da"
        mock_server_info.go_version = "go version go1.24.11 linux/amd64"
        mock_server_info.deploy_mode = "STANDALONE"
        mock_response.server_info = mock_server_info

        handler._stub.Connect = MagicMock(return_value=mock_response)

        with patch("pymilvus.client.grpc_handler.check_status"):
            result = handler.get_server_version(detail=True)

        expected = {
            "version": "2.6.6",
            "build_time": "Fri Jan 23 03:05:45 UTC 2026",
            "git_commit": "cebbe1e4da",
            "go_version": "go version go1.24.11 linux/amd64",
            "deploy_mode": "STANDALONE",
        }
        assert result == expected
        handler._stub.Connect.assert_called_once()

    def test_get_server_version_with_detail_uses_cache(self, handler):
        """Test get_server_version caches server info and returns cached value"""
        mock_response = MagicMock()
        mock_status = MagicMock()
        mock_status.code = 0
        mock_status.error_code = 0
        mock_status.reason = ""
        mock_response.status = mock_status

        mock_server_info = MagicMock()
        mock_server_info.build_tags = "2.6.6"
        mock_server_info.build_time = "Fri Jan 23 03:05:45 UTC 2026"
        mock_server_info.git_commit = "cebbe1e4da"
        mock_server_info.go_version = "go version go1.24.11 linux/amd64"
        mock_server_info.deploy_mode = "STANDALONE"
        mock_response.server_info = mock_server_info

        handler._stub.Connect = MagicMock(return_value=mock_response)

        with patch("pymilvus.client.grpc_handler.check_status"):
            result1 = handler.get_server_version(detail=True)
            result2 = handler.get_server_version(detail=True)

        assert result1 == result2
        assert handler._stub.Connect.call_count == 1

    def test_get_load_state(self, handler):
        handler._stub.GetLoadState.return_value = make_response(state=3)
        result = handler.get_load_state("coll")
        assert result is not None

    def test_get_loading_progress(self, handler):
        handler._stub.GetLoadingProgress.return_value = make_response(progress=75)
        assert handler.get_loading_progress("coll") == 75

    def test_get_flush_state(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.flushed = True
        handler._stub.GetFlushState.return_value = mock_resp
        assert handler.get_flush_state([1, 2], "coll", 123) is True

    def test_alloc_timestamp(self, handler):
        handler._stub.AllocTimestamp.return_value = make_response(timestamp=123456)
        assert handler.alloc_timestamp() == 123456

    def test_get_replicas(self, handler):
        mock_replica = MagicMock()
        mock_replica.replicaID = 1
        mock_replica.shardReplicas = []
        mock_replica.node_ids = [1]
        mock_replica.resource_group_name = "__default"
        mock_replica.num_outbound_node = {}
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.replicas = [mock_replica]
        handler._stub.GetReplicas.return_value = mock_resp

        with patch.object(handler, "describe_collection", return_value={"collection_id": 1}):
            result = handler.get_replicas("coll")
            assert result is not None


class TestGrpcHandlerSegmentOps:
    """Tests for segment operations."""

    def test_get_query_segment_info(self, handler):
        mock_seg = MagicMock(segmentID=1, collectionID=100)
        handler._stub.GetQuerySegmentInfo.return_value = make_response(infos=[mock_seg])
        handler.get_query_segment_info("coll", context=CallContext(db_name="test_db"))
        handler._stub.GetQuerySegmentInfo.assert_called_once()
        request = handler._stub.GetQuerySegmentInfo.call_args.args[0]
        metadata = handler._stub.GetQuerySegmentInfo.call_args.kwargs["metadata"]
        assert request.dbName == ""
        assert ("dbname", "test_db") in metadata

    def test_get_persistent_segment_infos(self, handler):
        mock_seg = MagicMock(segmentID=1, num_rows=1000)
        handler._stub.GetPersistentSegmentInfo.return_value = make_response(infos=[mock_seg])
        handler.get_persistent_segment_infos(
            "coll",
            states=[SegmentState.Growing, SegmentState.Dropped],
            context=CallContext(db_name="test_db"),
        )
        handler._stub.GetPersistentSegmentInfo.assert_called_once()
        request = handler._stub.GetPersistentSegmentInfo.call_args.args[0]
        metadata = handler._stub.GetPersistentSegmentInfo.call_args.kwargs["metadata"]
        assert request.dbName == ""
        assert ("dbname", "test_db") in metadata
        assert list(request.states) == [
            common_pb2.SegmentState.Growing,
            common_pb2.SegmentState.Dropped,
        ]

    @pytest.mark.parametrize(
        "states", ["Flushed", iter([SegmentState.Dropped]), [], ["Dropped"], [6], [True]]
    )
    def test_get_persistent_segment_infos_rejects_invalid_states_before_rpc(self, handler, states):
        with pytest.raises(ParamError):
            handler.get_persistent_segment_infos("coll", states=states)

        handler._stub.GetPersistentSegmentInfo.assert_not_called()


class TestGrpcHandlerImportExport:
    """Tests for bulk insert operations."""

    def test_get_bulk_insert_state(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.state = 2
        mock_resp.row_count = 1000
        mock_resp.id_list = [1, 2, 3]
        mock_resp.infos = []
        mock_resp.create_ts = 789
        handler._stub.GetImportState.return_value = mock_resp
        result = handler.get_bulk_insert_state(123)
        assert result is not None

    def test_list_bulk_insert_tasks(self, handler):
        mock_task = MagicMock()
        mock_task.id = 123
        mock_task.state = 2
        mock_task.row_count = 1000
        mock_task.id_list = []
        mock_task.infos = []
        mock_task.create_ts = 789
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.tasks = [mock_task]
        handler._stub.ListImportTasks.return_value = mock_resp
        result = handler.list_bulk_insert_tasks(10, "coll")
        assert result is not None

    def test_do_bulk_insert(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.tasks = [123]
        handler._stub.Import.return_value = mock_resp

        result = handler.do_bulk_insert("coll", "_default", ["file1.json"])
        assert result == 123


class TestGrpcHandlerFlushAll:
    """Tests for flush all operation."""

    def test_flush_all_sync(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.flush_all_ts = 123
        handler._stub.FlushAll.future.return_value.result.return_value = mock_resp

        with patch.object(handler, "_wait_for_flush_all"):
            handler.flush_all()
            handler._stub.FlushAll.future.assert_called_once()

    def test_flush_all_async(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.flush_all_ts = 123
        mock_future = MagicMock()
        mock_future.result.return_value = mock_resp
        handler._stub.FlushAll.future.return_value = mock_future

        with patch.object(handler, "_wait_for_flush_all"):
            result = handler.flush_all(_async=True)
            assert result is not None


class TestGrpcHandlerFlushAdditional:
    """Additional tests for flush operations."""

    def test_flush_async(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_seg = MagicMock(data=[1, 2])
        mock_resp.coll_segIDs = {"coll": mock_seg}
        mock_resp.coll_flush_ts = {"coll": 123}
        mock_resp.flush_coll_segIDs = {}
        mock_resp.coll_seal_times = {}
        mock_resp.flush_ts = 123
        mock_future = MagicMock()
        mock_future.result.return_value = mock_resp
        handler._stub.Flush.future.return_value = mock_future

        result = handler.flush(["coll"], _async=True)
        assert result is not None

    def test_flush_with_callback(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_seg = MagicMock(data=[1, 2])
        mock_resp.coll_segIDs = {"coll": mock_seg}
        mock_resp.coll_flush_ts = {"coll": 123}
        mock_resp.flush_coll_segIDs = {}
        mock_resp.coll_seal_times = {}
        mock_resp.flush_ts = 123
        mock_future = MagicMock()
        mock_future.result.return_value = mock_resp
        handler._stub.Flush.future.return_value = mock_future

        callback = MagicMock()
        result = handler.flush(["coll"], _async=True, _callback=callback)
        assert result is not None


class TestGrpcHandlerFlushInternal:
    """Tests for internal flush operations."""

    def test_wait_for_flushed(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.flushed = True
        handler._stub.GetFlushState.return_value = mock_resp

        handler._wait_for_flushed([1, 2], "coll", 123)
        handler._stub.GetFlushState.assert_called()


class TestGrpcHandlerAnalyzer:
    """Tests for analyzer operations."""

    def test_run_analyzer_single_text(self, handler):
        mock_result = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.results = [mock_result]
        handler._stub.RunAnalyzer.return_value = mock_resp

        handler.run_analyzer("hello world")
        handler._stub.RunAnalyzer.assert_called_once()

    def test_run_analyzer_multiple_texts(self, handler):
        mock_result1 = MagicMock()
        mock_result2 = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.results = [mock_result1, mock_result2]
        handler._stub.RunAnalyzer.return_value = mock_resp

        result = handler.run_analyzer(["hello", "world"])
        assert len(result) == 2


class TestGrpcHandlerCompactionAdditional:
    """Additional tests for compaction operations."""

    def test_compact_with_clustering(self, handler):
        handler._stub.ManualCompaction.return_value = make_response(compactionID=456)
        result = handler.compact("coll", is_clustering=True)
        assert result == 456

    def test_compact_with_target_size(self, handler):
        handler._stub.ManualCompaction.return_value = make_response(compactionID=789)
        result = handler.compact("coll", target_size=1024)
        assert result == 789

    def test_compact_is_l0(self, handler):
        handler._stub.ManualCompaction.return_value = make_response(compactionID=111)
        result = handler.compact("coll", is_l0=True)
        assert result == 111

    def test_compact_fallback_on_collection_name_not_found(self, handler):
        first = make_response(error_code=common_pb2.CollectionNameNotFound)
        second = make_response(compactionID=999)
        handler._stub.ManualCompaction.side_effect = [first, second]
        handler._stub.DescribeCollection.return_value = make_response(collectionID=42)

        result = handler.compact("coll", is_l0=True, target_size=256)

        assert result == 999
        assert handler._stub.ManualCompaction.call_count == 2
        handler._stub.DescribeCollection.assert_called_once()


class TestGrpcHandlerMisc:
    """Tests for miscellaneous operations."""

    def test_load_collection_progress(self, handler):
        handler._stub.GetLoadingProgress.return_value = make_response(progress=100)
        result = handler.load_collection_progress("coll")
        assert "loading_progress" in result

    def test_load_partitions_progress(self, handler):
        handler._stub.GetLoadingProgress.return_value = make_response(progress=50)
        result = handler.load_partitions_progress("coll", ["p1"])
        assert "loading_progress" in result


class TestGrpcHandlerWaitOps:
    """Tests for wait operations."""

    def test_wait_for_loading_collection(self, handler):
        mock_progress_resp = MagicMock()
        mock_progress_resp.status.code = 0
        mock_progress_resp.status.error_code = 0
        mock_progress_resp.status.reason = ""
        mock_progress_resp.progress = 100
        handler._stub.GetLoadingProgress.return_value = mock_progress_resp

        with patch("time.sleep"):
            handler.wait_for_loading_collection("coll")
            handler._stub.GetLoadingProgress.assert_called()

    def test_wait_for_loading_partitions(self, handler):
        mock_progress_resp = MagicMock()
        mock_progress_resp.status.code = 0
        mock_progress_resp.status.error_code = 0
        mock_progress_resp.status.reason = ""
        mock_progress_resp.progress = 100
        handler._stub.GetLoadingProgress.return_value = mock_progress_resp

        with patch("time.sleep"):
            handler.wait_for_loading_partitions("coll", ["p1"])
            handler._stub.GetLoadingProgress.assert_called()

    def test_wait_for_loading_collection_timeout(self, handler):
        mock_progress_resp = MagicMock()
        mock_progress_resp.status.code = 0
        mock_progress_resp.status.error_code = 0
        mock_progress_resp.status.reason = ""
        mock_progress_resp.progress = 50  # Not 100, never completes
        handler._stub.GetLoadingProgress.return_value = mock_progress_resp

        time_values = [0, 0.5, 1.5]
        with patch("time.sleep"):
            with patch("time.time", side_effect=lambda: time_values.pop(0) if time_values else 2.0):
                with pytest.raises(MilvusException):
                    handler.wait_for_loading_collection("coll", timeout=1)

    def test_wait_for_loading_partitions_timeout(self, handler):
        mock_progress_resp = MagicMock()
        mock_progress_resp.status.code = 0
        mock_progress_resp.status.error_code = 0
        mock_progress_resp.status.reason = ""
        mock_progress_resp.progress = 50  # Not 100, never completes
        handler._stub.GetLoadingProgress.return_value = mock_progress_resp

        time_values = [0, 0.5, 1.5]
        with patch("time.sleep"):
            with patch("time.time", side_effect=lambda: time_values.pop(0) if time_values else 2.0):
                with pytest.raises(MilvusException):
                    handler.wait_for_loading_partitions("coll", ["p1"], timeout=1)

    def test_wait_for_creating_index_timeout(self, handler):
        mock_idx = MagicMock()
        mock_idx.index_name = "idx"
        mock_idx.state = 1  # InProgress
        mock_idx.index_state_fail_reason = ""
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.index_descriptions = [mock_idx]
        handler._stub.DescribeIndex.return_value = mock_resp
        handler._stub.AllocTimestamp.return_value = make_response(timestamp=123)

        time_counter = count(start=0, step=0.6)  # Increment by 0.6 each call
        with patch("time.sleep"):
            with patch("time.time", side_effect=lambda: next(time_counter)):
                with pytest.raises(MilvusException):
                    handler.wait_for_creating_index("coll", "idx", timeout=1)


class TestGrpcHandlerSchemaCache:
    """Additional tests for schema cache operations."""

    def test_invalidate_db_schemas(self, handler):
        GlobalCache._reset_for_testing()
        GlobalCache.schema.set(handler.server_address, "db1", "coll1", {"fields": []})
        GlobalCache.schema.set(handler.server_address, "db1", "coll2", {"fields": []})

        handler._invalidate_db_schemas("db1")

        assert GlobalCache.schema.get(handler.server_address, "db1", "coll1") is None
        GlobalCache._reset_for_testing()


class TestGrpcHandlerSearchException:
    """Tests for search exception handling."""

    def test_search_exception_async(self, handler):
        handler._stub.Search.future.side_effect = Exception("network error")

        with patch(
            "pymilvus.client.grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            result = handler.search(
                "coll", "vec", {"metric_type": "L2"}, 10, data=[[0.1, 0.2, 0.3, 0.4]], _async=True
            )
            # Should return a SearchFuture with exception
            assert result is not None

    def test_search_exception_sync_raises(self, handler):
        handler._stub.Search.side_effect = MilvusException(message="network error")

        with patch(
            "pymilvus.client.grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            with pytest.raises(MilvusException):
                handler.search(
                    "coll", "vec", {"metric_type": "L2"}, 10, data=[[0.1, 0.2, 0.3, 0.4]]
                )


class TestGrpcHandlerHybridSearchException:
    """Tests for hybrid search exception handling."""

    def test_hybrid_search_exception_async(self, handler):
        handler._stub.HybridSearch.future.side_effect = Exception("network error")

        req = AnnSearchRequest(
            data=[[0.1, 0.2, 0.3, 0.4]], anns_field="vec", param={"metric_type": "L2"}, limit=10
        )
        with patch(
            "pymilvus.client.grpc_handler.ts_utils.construct_guarantee_ts", return_value=True
        ):
            result = handler.hybrid_search("coll", [req], RRFRanker(), 10, _async=True)
            # Should return a SearchFuture with exception
            assert result is not None


class TestGrpcHandlerIndexBuildProgressEdge:
    """Edge cases for get index build progress."""

    def test_get_index_build_progress_ambiguous(self, handler):
        mock_idx1 = MagicMock()
        mock_idx2 = MagicMock()
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.index_descriptions = [mock_idx1, mock_idx2]  # Multiple indexes
        handler._stub.DescribeIndex.return_value = mock_resp

        with pytest.raises(AmbiguousIndexName):
            handler.get_index_build_progress("coll", "idx")


class TestGrpcHandlerDescribeIndexEmpty:
    """Tests for describe index edge cases."""

    def test_describe_index_not_found(self, handler):
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.index_descriptions = []  # No indexes found
        handler._stub.DescribeIndex.return_value = mock_resp

        # With empty index_descriptions, it raises AmbiguousIndexName
        with pytest.raises(AmbiguousIndexName):
            handler.describe_index("coll", "nonexistent")


class TestGrpcHandlerFileResource:
    """Tests for file resource operations."""

    def test_add_file_resource(self, handler):
        mock_resp = MagicMock()
        mock_resp.code = 0
        mock_resp.error_code = 0
        mock_resp.reason = ""
        handler._stub.AddFileResource.return_value = mock_resp

        handler.add_file_resource("test_resource", "/path/to/file")
        handler._stub.AddFileResource.assert_called_once()

    def test_remove_file_resource(self, handler):
        mock_resp = MagicMock()
        mock_resp.code = 0
        mock_resp.error_code = 0
        mock_resp.reason = ""
        handler._stub.RemoveFileResource.return_value = mock_resp

        handler.remove_file_resource("test_resource")
        handler._stub.RemoveFileResource.assert_called_once()

    def test_list_file_resources(self, handler):
        mock_info = MagicMock()
        mock_info.name = "res1"
        mock_info.path = "/path/to/res1"
        mock_resp = MagicMock()
        mock_resp.status.code = 0
        mock_resp.status.error_code = 0
        mock_resp.status.reason = ""
        mock_resp.resources = [mock_info]
        handler._stub.ListFileResources.return_value = mock_resp

        result = handler.list_file_resources()
        assert len(result) == 1
        handler._stub.ListFileResources.assert_called_once()


def _running_request_info(request_id: str, **overrides) -> milvus_types.RunningRequestInfo:
    values = {
        "request_id": request_id,
        "proxy_id": 5,
        "type": "Search",
        "db_name": "default",
        "collection_name": "c1",
        "user": "alice",
        "client_addr": "10.0.0.1:5000",
        "nq": 10,
        "topk": 100,
        "expr": "id > 0",
        "start_time_ms": 1700000000000,
        "queued_ms": 3,
        "elapsed_ms": 2500,
        "state": "Running",
        "task_ids": [11, 12],
        "trace_id": "abc",
        "cancellable": True,
    }
    values.update(overrides)
    return milvus_types.RunningRequestInfo(**values)


def _node_result(node_id: int, ok: bool = True, unimplemented: bool = False, reason: str = ""):
    status = common_pb2.Status(code=0 if ok else 1, reason=reason)
    return milvus_types.RunningRequestNodeResult(
        node_id=node_id, status=status, unimplemented=unimplemented
    )


class TestGrpcHandlerRunningRequests:
    """Tests for list_running_requests / cancel_requests."""

    def test_list_running_requests_passes_filters(self, handler):
        handler._stub.ListRunningRequests.return_value = milvus_types.ListRunningRequestsResponse(
            status=common_pb2.Status(code=0)
        )
        result = handler.list_running_requests(
            db_name="db1", collection_name="c1", user="alice", min_elapsed_ms=200
        )
        assert isinstance(result, ListRunningRequestsResult)
        assert result.requests == []
        assert result.node_results == []
        # No per-proxy results: completeness cannot be confirmed.
        assert not result.complete
        req = handler._stub.ListRunningRequests.call_args.args[0]
        assert req.db_name == "db1"
        assert req.collection_name == "c1"
        assert req.user == "alice"
        assert req.min_elapsed_ms == 200

    def test_list_running_requests_converts_rows(self, handler):
        handler._stub.ListRunningRequests.return_value = milvus_types.ListRunningRequestsResponse(
            status=common_pb2.Status(code=0),
            requests=[
                _running_request_info("25-to03zu-1"),
                _running_request_info("25-to03zu-2", state="Canceling"),
            ],
            node_results=[_node_result(5)],
        )
        result = handler.list_running_requests()
        assert [r.request_id for r in result.requests] == ["25-to03zu-1", "25-to03zu-2"]
        assert [n.node_id for n in result.node_results] == [5]
        assert result.complete
        first = result.requests[0]
        assert isinstance(first, RunningRequest)
        assert first.proxy_id == 5
        assert first.type == "Search"
        assert first.collection_name == "c1"
        assert first.user == "alice"
        assert first.client_addr == "10.0.0.1:5000"
        assert (first.nq, first.topk) == (10, 100)
        assert first.expr == "id > 0"
        assert (first.start_time_ms, first.queued_ms, first.elapsed_ms) == (1700000000000, 3, 2500)
        assert first.task_ids == [11, 12]
        assert first.trace_id == "abc"
        assert first.cancellable is True
        assert result.requests[1].state == "Canceling"
        assert first.to_dict()["request_id"] == "25-to03zu-1"

    def test_list_running_requests_reports_unanswered_proxy(self, handler, caplog, monkeypatch):
        handler._stub.ListRunningRequests.return_value = milvus_types.ListRunningRequestsResponse(
            status=common_pb2.Status(code=0),
            requests=[_running_request_info("25-to03zu-1")],
            node_results=[
                _node_result(5),
                _node_result(6, ok=False, reason="deadline exceeded"),
                _node_result(7, ok=False, unimplemented=True, reason="unimplemented"),
            ],
        )
        # pymilvus loggers do not propagate to the root logger, so attach caplog directly.
        monkeypatch.setattr(
            logging.getLogger("pymilvus.client.types"), "handlers", [caplog.handler]
        )
        with caplog.at_level(logging.WARNING, logger="pymilvus.client.types"):
            result = handler.list_running_requests()
        assert [r.request_id for r in result.requests] == ["25-to03zu-1"]
        assert not result.complete
        by_node = {n.node_id: n for n in result.node_results}
        assert by_node[5].answered and by_node[5].error is None
        assert not by_node[6].answered and "deadline exceeded" in by_node[6].error
        assert not by_node[6].unimplemented
        assert not by_node[7].answered and by_node[7].unimplemented
        assert "unanswered=[6, 7]" in repr(result)
        messages = [rec.getMessage() for rec in caplog.records]
        assert any("proxy 6 did not answer" in m and "deadline exceeded" in m for m in messages)
        assert any("proxy 7 did not answer" in m and "not implemented" in m for m in messages)
        assert not any("proxy 5" in m for m in messages)

    def test_list_running_requests_raises_on_error_status(self, handler):
        handler._stub.ListRunningRequests.return_value = milvus_types.ListRunningRequestsResponse(
            status=common_pb2.Status(code=65535, reason="permission denied")
        )
        with pytest.raises(MilvusException) as exc_info:
            handler.list_running_requests()
        assert exc_info.value.code == 65535
        assert "permission denied" in exc_info.value.message
        handler._stub.ListRunningRequests.assert_called_once()

    def test_cancel_requests_sorts_ids(self, handler):
        handler._stub.CancelRequests.return_value = milvus_types.CancelRequestsResponse(
            status=common_pb2.Status(code=0),
            canceled=[_running_request_info("25-to03zu-1", state="Running")],
            not_found=["25-to03zu-2"],
            undetermined=["25-to03zu-3"],
            node_results=[_node_result(5), _node_result(6, ok=False, reason="unreachable")],
        )
        result = handler.cancel_requests(
            ["25-to03zu-1", "25-to03zu-2", "25-to03zu-3"], reason="too slow", user="alice"
        )
        req = handler._stub.CancelRequests.call_args.args[0]
        assert list(req.request_ids) == ["25-to03zu-1", "25-to03zu-2", "25-to03zu-3"]
        assert req.reason == "too slow"
        assert req.user == "alice"
        assert isinstance(result, CancelRequestsResult)
        assert [r.request_id for r in result.canceled] == ["25-to03zu-1"]
        assert result.canceled[0].state == "Running"
        assert result.not_found == ["25-to03zu-2"]
        assert result.undetermined == ["25-to03zu-3"]
        assert [(n.node_id, n.answered) for n in result.node_results] == [(5, True), (6, False)]
        assert result.node_results[1].error == "unreachable"

    def test_cancel_requests_rejects_empty_ids_before_rpc(self, handler):
        with pytest.raises(ParamError):
            handler.cancel_requests([])
        handler._stub.CancelRequests.assert_not_called()

    def test_cancel_requests_raises_on_error_status(self, handler):
        handler._stub.CancelRequests.return_value = milvus_types.CancelRequestsResponse(
            status=common_pb2.Status(code=65535, reason="permission denied")
        )
        with pytest.raises(MilvusException) as exc_info:
            handler.cancel_requests(["25-to03zu-1"])
        assert exc_info.value.code == 65535
        assert "permission denied" in exc_info.value.message
        handler._stub.CancelRequests.assert_called_once()
