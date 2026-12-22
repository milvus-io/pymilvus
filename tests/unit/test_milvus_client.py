import inspect
import logging
from typing import ClassVar
from unittest.mock import ANY, MagicMock, patch

import pytest
from helpers import UnavailableRpcError
from pymilvus import (
    DataType,
    FieldSchema,
    Function,
    FunctionChain,
    FunctionChainStage,
    FunctionType,
    PyMilvusDeprecationWarning,
    SearchAggregation,
    SearchRequest,
    SegmentState,
    StructFieldSchema,
    TopHits,
)
from pymilvus.client.connection_manager import ConnectionManager
from pymilvus.client.types import (
    LoadState,
    RefreshExternalCollectionJobInfo,
    RestoreSnapshotJobInfo,
    SnapshotInfo,
    Status,
)
from pymilvus.exceptions import (
    DataTypeNotMatchException,
    MilvusException,
    ParamError,
    PrimaryKeyException,
    ServerVersionIncompatibleException,
)
from pymilvus.grpc_gen import common_pb2, milvus_pb2
from pymilvus.milvus_client.index import IndexParams
from pymilvus.milvus_client.milvus_client import MilvusClient, MilvusClientSession
from pymilvus.milvus_client.optimize_task import OptimizeResult, OptimizeTask

log = logging.getLogger(__name__)


@pytest.fixture(autouse=True)
def reset_connection_manager():
    """Reset ConnectionManager singleton before and after each test."""
    ConnectionManager._reset_instance()
    yield
    ConnectionManager._reset_instance()


class TestMilvusClient:
    def test_milvus_client_connect_rpc_failure_reports_connect_failed(self):
        with patch(
            "pymilvus.client.grpc_handler.GrpcHandler._internal_register",
            side_effect=UnavailableRpcError(),
        ):
            with pytest.raises(MilvusException) as exc_info:
                MilvusClient(uri="http://localhost:19530", timeout=0)

        assert exc_info.value.code == Status.CONNECT_FAILED
        assert "illegal connection params or server unavailable" in exc_info.value.message

    def test_schema_extension_signatures_exclude_physical_backfill(self):
        assert not hasattr(MilvusClient, "alter_collection_schema")
        assert (
            "do_physical_backfill"
            not in inspect.signature(MilvusClient._alter_collection_schema).parameters
        )
        assert (
            "do_physical_backfill"
            not in inspect.signature(MilvusClient.add_function_field).parameters
        )

    @pytest.mark.parametrize("index_params", [None, {}, "str", MilvusClient.prepare_index_params()])
    def test_create_index_invalid_params(self, index_params):
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            if isinstance(index_params, IndexParams):
                with pytest.raises(
                    ParamError, match="IndexParams is empty, no index can be created"
                ):
                    client.create_index("test_collection", index_params)
            elif index_params is None:
                with pytest.raises(ParamError, match=r"missing required argument:.*"):
                    client.create_index("test_collection", index_params)
            else:
                with pytest.raises(ParamError, match=r"wrong type of argument .*"):
                    client.create_index("test_collection", index_params)

    def test_index_params(self):
        index_params = MilvusClient.prepare_index_params()
        assert len(index_params) == 0

        index_params.add_index("vector", index_type="FLAT", metric_type="L2")
        assert len(index_params) == 1

        index_params.add_index("vector2", index_type="HNSW", efConstruction=100, metric_type="L2")

        log.info(index_params)
        assert len(index_params) == 2

        for index in index_params:
            log.info(index)

    def test_add_index_params_none_is_normalized(self):
        """Regression for #2789: passing params=None should not crash."""
        index_params = MilvusClient.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            metric_type="IP",
            index_type="HNSW",
            params=None,
        )
        assert len(index_params) == 1
        configs = index_params[0].get_index_configs()
        assert configs["index_type"] == "HNSW"
        assert configs["metric_type"] == "IP"

    def test_add_index_params_empty_dict(self):
        """params={} keeps working (no inner params to flatten)."""
        index_params = MilvusClient.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            metric_type="L2",
            index_type="FLAT",
            params={},
        )
        assert len(index_params) == 1
        configs = index_params[0].get_index_configs()
        assert configs["index_type"] == "FLAT"
        assert configs["metric_type"] == "L2"

    def test_add_index_params_dict_is_flattened(self):
        """params={"nlist": 128} is flattened into the index configs."""
        index_params = MilvusClient.prepare_index_params()
        index_params.add_index(
            field_name="vector",
            metric_type="L2",
            index_type="IVF_FLAT",
            params={"nlist": 128},
        )
        assert len(index_params) == 1
        configs = index_params[0].get_index_configs()
        assert configs["nlist"] == 128
        assert configs["index_type"] == "IVF_FLAT"
        assert configs["metric_type"] == "L2"

    @pytest.mark.parametrize("bad_params", ["nlist=128", 123, [("nlist", 128)], 0.5])
    def test_add_index_params_invalid_type_raises(self, bad_params):
        """Non-dict, non-None params should raise ParamError with a clear message."""
        index_params = MilvusClient.prepare_index_params()
        with pytest.raises(ParamError, match=r"params must be a dict or None"):
            index_params.add_index(
                field_name="vector",
                metric_type="L2",
                index_type="HNSW",
                params=bad_params,
            )

    def test_connection_reuse(self):
        """Test that connections with same config share handler, different configs get different handlers."""
        mock_handler1 = MagicMock()
        mock_handler1.get_server_type.return_value = "milvus"
        mock_handler1._wait_for_channel_ready = MagicMock()

        mock_handler2 = MagicMock()
        mock_handler2.get_server_type.return_value = "milvus"
        mock_handler2._wait_for_channel_ready = MagicMock()

        mock_handler3 = MagicMock()
        mock_handler3.get_server_type.return_value = "milvus"
        mock_handler3._wait_for_channel_ready = MagicMock()

        with patch(
            "pymilvus.client.grpc_handler.GrpcHandler",
            side_effect=[mock_handler1, mock_handler2, mock_handler3],
        ):
            # Same URI and no token - should share same handler
            client1 = MilvusClient()
            client1_handler = client1._handler

            client2 = MilvusClient()
            assert client2._handler is client1_handler, "Same config should share handler"

            # Different token - should get different handler
            client3 = MilvusClient(user="test", password="foobar")
            assert (
                client3._handler is not client1_handler
            ), "Different token should get different handler"

            # Different token again - should get yet another handler
            client4 = MilvusClient(token="foobar")
            assert (
                client4._handler is not client1_handler
            ), "Different token should get different handler"
            assert (
                client4._handler is not client3._handler
            ), "Different token should get different handler"

            client1.close()
            client2.close()
            client3.close()
            client4.close()

    @pytest.mark.parametrize(
        "data_type",
        [
            "FLOAT_VECTOR",
            "BINARY_VECTOR",
            "FLOAT16_VECTOR",
            "BFLOAT16_VECTOR",
            "SPARSE_FLOAT_VECTOR",
            "INT8_VECTOR",
        ],
    )
    def test_add_collection_field_vector_requires_nullable(self, data_type):
        """Test that adding vector field to collection requires nullable=True"""

        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            dtype = getattr(DataType, data_type)

            # Should raise ParamError when nullable is not set or False
            with pytest.raises(
                ParamError,
                match="Adding vector field to existing collection requires nullable=True",
            ):
                client.add_collection_field(
                    collection_name="test_collection",
                    field_name="vector_field",
                    data_type=dtype,
                    dim=128,
                )

            # Should raise ParamError when nullable is explicitly False
            with pytest.raises(
                ParamError,
                match="Adding vector field to existing collection requires nullable=True",
            ):
                client.add_collection_field(
                    collection_name="test_collection",
                    field_name="vector_field",
                    data_type=dtype,
                    dim=128,
                    nullable=False,
                )

    def test_add_collection_field_vector_with_nullable_true(self):
        """Test that adding vector field with nullable=True passes validation"""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_conn = MagicMock()

        with patch(
            "pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler
        ), patch.object(MilvusClient, "_get_connection", return_value=mock_conn):
            client = MilvusClient()

            # Should not raise when nullable=True
            client.add_collection_field(
                collection_name="test_collection",
                field_name="vector_field",
                data_type=DataType.FLOAT_VECTOR,
                dim=128,
                nullable=True,
            )
            mock_conn.add_collection_field.assert_called_once()

    def test_add_collection_field_non_vector_no_nullable_required(self):
        """Test that non-vector fields don't require nullable=True"""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_conn = MagicMock()

        with patch(
            "pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler
        ), patch.object(MilvusClient, "_get_connection", return_value=mock_conn):
            client = MilvusClient()

            # Non-vector types should not require nullable
            client.add_collection_field(
                collection_name="test_collection",
                field_name="int_field",
                data_type=DataType.INT64,
            )
            mock_conn.add_collection_field.assert_called_once()

    def test_add_collection_field_forwards_external_field(self):
        """External field kwargs should reach the handler FieldSchema."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_conn = MagicMock()

        with patch(
            "pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler
        ), patch.object(MilvusClient, "_get_connection", return_value=mock_conn):
            client = MilvusClient()

            client.add_collection_field(
                collection_name="ext_coll",
                field_name="score",
                data_type=DataType.DOUBLE,
                nullable=True,
                external_field="score",
            )

            mock_conn.add_collection_field.assert_called_once()
            assert mock_conn.add_collection_field.call_args.args[0] == "ext_coll"
            added_schema = mock_conn.add_collection_field.call_args.args[1]
            assert added_schema.name == "score"
            assert added_schema.dtype == DataType.DOUBLE
            assert added_schema.nullable is True
            assert added_schema.external_field == "score"

    def test_add_collection_struct_field_requires_nullable(self):
        """Test that adding struct field requires nullable=True."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            struct_schema = StructFieldSchema()
            struct_schema.add_field("score", DataType.FLOAT)

            with pytest.raises(
                ParamError,
                match="Adding struct field to existing collection requires nullable=True",
            ):
                client.add_collection_struct_field(
                    "test_collection",
                    "metadata",
                    struct_schema,
                    max_capacity=16,
                    nullable=False,
                )

    def test_add_collection_struct_field_requires_struct_schema(self):
        """Test that adding struct field requires StructFieldSchema."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            with pytest.raises(ParamError, match="struct_schema must be StructFieldSchema"):
                client.add_collection_struct_field(
                    "test_collection",
                    "metadata",
                    object(),
                    max_capacity=16,
                )

    @pytest.mark.parametrize(
        "mapping_kwargs, expected_mapping",
        [
            ({}, "template_source"),
            ({"external_field": "source_metadata"}, "source_metadata"),
            ({"external_field": ""}, ""),
        ],
    )
    def test_add_collection_struct_field(self, mapping_kwargs, expected_mapping):
        """Test adding nullable struct field calls connection handler."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_conn = MagicMock()

        with patch(
            "pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler
        ), patch.object(MilvusClient, "_get_connection", return_value=mock_conn):
            client = MilvusClient()
            struct_schema = client.create_struct_field_schema(
                description="schema desc", external_field="template_source"
            )
            struct_schema.add_field("score", DataType.FLOAT)
            client.add_collection_struct_field(
                "test_collection",
                "metadata",
                struct_schema,
                max_capacity=16,
                desc="field desc",
                mmap_enabled=True,
                warmup={"policy": "async"},
                **mapping_kwargs,
            )

            mock_conn.add_collection_struct_field.assert_called_once()
            added_schema = mock_conn.add_collection_struct_field.call_args.args[1]
            assert added_schema.name == "metadata"
            assert added_schema.max_capacity == 16
            assert added_schema.nullable is True
            assert added_schema.description == "field desc"
            assert added_schema.params["mmap_enabled"] is True
            assert added_schema.params["warmup"] == {"policy": "async"}

            assert added_schema.external_field == expected_mapping
            assert struct_schema.external_field == "template_source"


class TestMilvusClientSnapshot:
    """Test snapshot-related APIs in MilvusClient."""

    def test_create_snapshot(self):
        """Test create_snapshot method."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.create_snapshot.return_value = None

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            client.create_snapshot(
                snapshot_name="test_snapshot",
                collection_name="test_collection",
                description="Test description",
            )

            mock_handler.create_snapshot.assert_called_once_with(
                snapshot_name="test_snapshot",
                collection_name="test_collection",
                description="Test description",
                db_name="",
                compaction_protection_seconds=0,
                timeout=None,
                context=ANY,
            )

    def test_create_snapshot_minimal(self):
        """Test create_snapshot with minimal parameters."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.create_snapshot.return_value = None

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            client.create_snapshot(snapshot_name="test_snapshot", collection_name="test_collection")

            mock_handler.create_snapshot.assert_called_once()
            call_kwargs = mock_handler.create_snapshot.call_args[1]
            assert call_kwargs["snapshot_name"] == "test_snapshot"
            assert call_kwargs["collection_name"] == "test_collection"
            assert call_kwargs["description"] == ""

    def test_drop_snapshot(self):
        """Test drop_snapshot method."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.drop_snapshot.return_value = None

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            client.drop_snapshot(snapshot_name="test_snapshot", collection_name="test_collection")

            mock_handler.drop_snapshot.assert_called_once_with(
                snapshot_name="test_snapshot",
                collection_name="test_collection",
                db_name="",
                timeout=None,
                context=ANY,
            )

    def test_list_snapshots(self):
        """Test list_snapshots method."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.list_snapshots.return_value = ["snapshot1", "snapshot2"]

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            snapshots = client.list_snapshots(collection_name="test_collection")

            assert snapshots == ["snapshot1", "snapshot2"]
            mock_handler.list_snapshots.assert_called_once_with(
                collection_name="test_collection", db_name="", timeout=None, context=ANY
            )

    def test_list_snapshots_all(self):
        """Test list_snapshots for all collections."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.list_snapshots.return_value = ["snapshot1", "snapshot2", "snapshot3"]

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            snapshots = client.list_snapshots()

            assert len(snapshots) == 3
            mock_handler.list_snapshots.assert_called_once()
            call_kwargs = mock_handler.list_snapshots.call_args[1]
            assert call_kwargs["collection_name"] == ""

    def test_describe_snapshot(self):
        """Test describe_snapshot method."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.describe_snapshot.return_value = SnapshotInfo(
            name="test_snapshot",
            description="Test description",
            collection_name="test_collection",
            partition_names=["_default"],
            create_ts=1234567890,
            s3_location="s3://bucket/path",
        )

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            info = client.describe_snapshot(
                snapshot_name="test_snapshot", collection_name="test_collection"
            )

            assert info.name == "test_snapshot"
            assert info.description == "Test description"
            assert info.collection_name == "test_collection"
            assert info.partition_names == ["_default"]
            assert info.create_ts == 1234567890
            assert info.s3_location == "s3://bucket/path"

            mock_handler.describe_snapshot.assert_called_once_with(
                snapshot_name="test_snapshot",
                collection_name="test_collection",
                db_name="",
                timeout=None,
                context=ANY,
            )

    def test_restore_snapshot(self):
        """Test restore_snapshot method."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.restore_snapshot.return_value = 12345

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            job_id = client.restore_snapshot(
                snapshot_name="test_snapshot",
                target_collection_name="restored_collection",
                source_collection_name="test_collection",
            )

            assert job_id == 12345
            mock_handler.restore_snapshot.assert_called_once_with(
                snapshot_name="test_snapshot",
                target_collection_name="restored_collection",
                source_collection_name="test_collection",
                target_db_name="",
                source_db_name="",
                timeout=None,
                context=ANY,
            )

    def test_get_restore_snapshot_state(self):
        """Test get_restore_snapshot_state method."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.get_restore_snapshot_state.return_value = RestoreSnapshotJobInfo(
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

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            state = client.get_restore_snapshot_state(job_id=12345)

            assert state.job_id == 12345
            assert state.snapshot_name == "test_snapshot"
            assert state.collection_name == "test_collection"
            assert state.state == "RestoreSnapshotCompleted"
            assert state.progress == 100
            assert state.time_cost == 5000

            mock_handler.get_restore_snapshot_state.assert_called_once_with(
                job_id=12345, timeout=None, context=ANY
            )

    def test_list_restore_snapshot_jobs(self):
        """Test list_restore_snapshot_jobs method."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.list_restore_snapshot_jobs.return_value = [
            RestoreSnapshotJobInfo(
                job_id=12345,
                snapshot_name="snapshot1",
                db_name="default",
                collection_name="collection1",
                state="RestoreSnapshotCompleted",
                progress=100,
                reason="",
                start_time=1234567890,
                time_cost=5000,
            ),
            RestoreSnapshotJobInfo(
                job_id=12346,
                snapshot_name="snapshot2",
                db_name="default",
                collection_name="collection2",
                state="RestoreSnapshotExecuting",
                progress=50,
                reason="",
                start_time=1234567890,
                time_cost=2500,
            ),
        ]

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            jobs = client.list_restore_snapshot_jobs(collection_name="test_collection")

            assert len(jobs) == 2
            assert jobs[0].job_id == 12345
            assert jobs[0].progress == 100
            assert jobs[1].job_id == 12346
            assert jobs[1].progress == 50

            mock_handler.list_restore_snapshot_jobs.assert_called_once_with(
                collection_name="test_collection", db_name="", timeout=None, context=ANY
            )

    def test_list_restore_snapshot_jobs_all(self):
        """Test list_restore_snapshot_jobs for all collections."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.list_restore_snapshot_jobs.return_value = []

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            jobs = client.list_restore_snapshot_jobs()

            assert len(jobs) == 0
            mock_handler.list_restore_snapshot_jobs.assert_called_once()
            call_kwargs = mock_handler.list_restore_snapshot_jobs.call_args[1]
            assert call_kwargs["collection_name"] == ""

    def test_pin_snapshot_data(self):
        """Test pin_snapshot_data method."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.pin_snapshot_data.return_value = 42

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            pin_id = client.pin_snapshot_data(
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

    def test_unpin_snapshot_data(self):
        """Test unpin_snapshot_data method."""
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.unpin_snapshot_data.return_value = None

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()

            client.unpin_snapshot_data(pin_id=42)

            mock_handler.unpin_snapshot_data.assert_called_once_with(
                pin_id=42, timeout=None, context=ANY
            )

    def test_client_db_isolation(self):
        """
        Test that two clients sharing the same connection but using different databases
        remain isolated when one switches database.
        """
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client_a = MilvusClient(uri="http://localhost:19530", db_name="default")
            client_b = MilvusClient(uri="http://localhost:19530", db_name="testdb")

            assert client_a._config.db_name == "default"
            assert client_b._config.db_name == "testdb"

            # Mock describe_database to simulate that 'db1' exists
            # use_database now validates database existence by calling describe_database
            with patch.object(client_a, "describe_database", return_value={}):
                client_a.use_database("db1")

            assert client_a._config.db_name == "db1"
            assert client_b._config.db_name == "testdb"

            client_b.list_collections()

            assert mock_handler.list_collections.called
            _, kwargs = mock_handler.list_collections.call_args
            context = kwargs.get("context")

            assert context is not None
            assert context.get_db_name() == "testdb"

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
    def test_milvus_client_extract_db_name_from_uri(
        self, uri: str, db_name: str, expected_db_name: str
    ):
        """
        Test that MilvusClient extracts db_name from URI path when db_name is not explicitly provided.
        This fixes issue #3236: v2.6.7 db name do not work
        """
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient(uri=uri, db_name=db_name)
            assert client._config.db_name == expected_db_name, (
                f"Expected db_name to be '{expected_db_name}', "
                f"but got '{client._config.db_name}' for uri='{uri}' and db_name='{db_name}'"
            )

            # Verify that the extracted db_name is used in requests (only if db_name was extracted)
            if expected_db_name:
                client.list_collections()
                assert mock_handler.list_collections.called
                _, kwargs = mock_handler.list_collections.call_args
                context = kwargs.get("context")
                assert context is not None
                assert context.get_db_name() == expected_db_name


# (First-wave test classes removed — unique tests migrated to second-wave classes below)


def _make_handler(**overrides):
    handler = MagicMock()
    handler.get_server_type.return_value = "milvus"
    handler._wait_for_channel_ready = MagicMock()
    for k, v in overrides.items():
        setattr(handler, k, v)
    return handler


@pytest.fixture
def mc():
    """Yield (client, handler) with a mocked GrpcHandler."""
    handler = _make_handler()
    with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
        yield MilvusClient(), handler


class TestMilvusClientCreateCollection:
    def test_create_collection_no_schema_routes_to_fast(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with patch.object(client, "_fast_create_collection") as mock_fast:
                client.create_collection("col", dimension=128)
                mock_fast.assert_called_once()

    def test_create_collection_with_schema_routes_to_schema_method(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            schema = MilvusClient.create_schema()
            schema.add_field("id", DataType.INT64, is_primary=True)
            schema.add_field("vec", DataType.FLOAT_VECTOR, dim=4)
            with patch.object(client, "_create_collection_with_schema") as mock_schema:
                client.create_collection("col", schema=schema)
                mock_schema.assert_called_once()

    @pytest.mark.parametrize(
        "id_type",
        ["int", "string", "str", DataType.VARCHAR, DataType.INT64],
    )
    def test_fast_create_collection_valid_id_types(self, id_type):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with patch.object(client, "create_index"), patch.object(client, "load_collection"):
                client._fast_create_collection("col", dimension=128, id_type=id_type)
            handler.create_collection.assert_called_once()

    def test_fast_create_collection_invalid_id_type(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(PrimaryKeyException):
                client._fast_create_collection("col", dimension=128, id_type="invalid")

    def test_fast_create_collection_varchar_with_max_length(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with patch.object(client, "create_index"), patch.object(client, "load_collection"):
                client._fast_create_collection(
                    "col", dimension=128, id_type="string", max_length=256
                )
            handler.create_collection.assert_called_once()

    def test_create_collection_with_schema_no_index_params(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            schema = MilvusClient.create_schema()
            schema.add_field("id", DataType.INT64, is_primary=True)
            schema.add_field("vec", DataType.FLOAT_VECTOR, dim=4)
            client._create_collection_with_schema("col", schema, index_params=None)
            handler.create_collection.assert_called_once()

    def test_create_collection_with_schema_with_index_params(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            schema = MilvusClient.create_schema()
            schema.add_field("id", DataType.INT64, is_primary=True)
            schema.add_field("vec", DataType.FLOAT_VECTOR, dim=4)
            index_params = MilvusClient.prepare_index_params(
                "vec", index_type="FLAT", metric_type="L2"
            )
            with patch.object(client, "create_index"), patch.object(client, "load_collection"):
                client._create_collection_with_schema("col", schema, index_params=index_params)
            handler.create_collection.assert_called_once()

    def test_create_index_iterates_params(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            index_params = MilvusClient.prepare_index_params()
            index_params.add_index("vec1", index_type="FLAT", metric_type="L2")
            index_params.add_index("vec2", index_type="FLAT", metric_type="L2")
            client.create_index("col", index_params)
            assert handler.create_index.call_count == 2


class TestMilvusClientCRUD:
    def test_search_passes_search_aggregation(self, mc):
        client, handler = mc
        handler.search.return_value = [[{"id": 1, "distance": 0.1}]]
        agg = SearchAggregation(fields=["brand"], size=3, top_hits=TopHits(size=1))

        client.search("test_collection", data=[[0.1, 0.2]], search_aggregation=agg)

        assert handler.search.call_args.kwargs["search_aggregation"] is agg

    def test_search_passes_function_chains(self, mc):
        client, handler = mc
        handler.search.return_value = [[{"id": 1, "distance": 0.1}]]
        chain = FunctionChain(FunctionChainStage.L2_RERANK, name="score_rerank")

        client.search("test_collection", data=[[0.1, 0.2]], function_chains=chain)

        assert handler.search.call_args.kwargs["function_chains"] is chain

    def test_insert_dict_converts_to_list(self):
        result = MagicMock()
        result.insert_count = 1
        result.primary_keys = [1]
        result.cost = 0
        handler = _make_handler(insert_rows=MagicMock(return_value=result))
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            ret = client.insert("col", data={"id": 1, "vec": [0.1, 0.2]})
            assert ret["insert_count"] == 1

    def test_insert_empty_list_returns_early(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            ret = client.insert("col", data=[])
            assert ret == {"insert_count": 0, "ids": []}
            handler.insert_rows.assert_not_called()

    def test_insert_invalid_type_raises(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(TypeError):
                client.insert("col", data="invalid")

    def test_insert_exception_propagates(self):
        handler = _make_handler()
        handler.insert_rows.side_effect = RuntimeError("insert failed")
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(RuntimeError, match="insert failed"):
                client.insert("col", data=[{"id": 1}])

    def test_upsert_dict_converts_to_list(self):
        result = MagicMock()
        result.upsert_count = 1
        result.primary_keys = [1]
        result.cost = 0
        handler = _make_handler(upsert_rows=MagicMock(return_value=result))
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            ret = client.upsert("col", data={"id": 1, "vec": [0.1, 0.2]})
            assert ret["upsert_count"] == 1

    def test_upsert_empty_list_returns_early(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            ret = client.upsert("col", data=[])
            assert ret == {"upsert_count": 0, "ids": []}

    def test_upsert_invalid_type_raises(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(TypeError):
                client.upsert("col", data=42)

    def test_upsert_exception_propagates(self):
        handler = _make_handler()
        handler.upsert_rows.side_effect = RuntimeError("upsert failed")
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(RuntimeError, match="upsert failed"):
                client.upsert("col", data=[{"id": 1}])

    def test_query_filter_and_ids_raises(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(ParamError):
                client.query("col", filter="id > 0", ids=[1, 2])

    def test_query_non_string_filter_raises(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(DataTypeNotMatchException):
                client.query("col", filter=123)

    def test_query_ids_as_int_converts_to_list(self):
        schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        handler = _make_handler()
        handler.query.return_value = [{"id": 42}]
        handler._get_schema.return_value = (schema, 100)
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            result = client.query("col", ids=42)
            assert result == [{"id": 42}]

    def test_query_ids_as_str_converts_to_list(self):
        schema = {"fields": [{"name": "pk", "is_primary": True, "type": DataType.VARCHAR}]}
        handler = _make_handler()
        handler.query.return_value = [{"pk": "abc"}]
        handler._get_schema.return_value = (schema, 100)
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            result = client.query("col", ids="abc")
            assert result == [{"pk": "abc"}]

    def test_delete_ids_as_int(self):
        result = MagicMock()
        result.primary_keys = []
        schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        handler = _make_handler()
        handler.delete.return_value = result
        handler._get_schema.return_value = (schema, 100)
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.delete("col", ids=42)
            handler.delete.assert_called_once()

    def test_delete_ids_as_list(self):
        result = MagicMock()
        result.primary_keys = []
        schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        handler = _make_handler()
        handler.delete.return_value = result
        handler._get_schema.return_value = (schema, 100)
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.delete("col", ids=[1, 2, 3])
            handler.delete.assert_called_once()

    def test_delete_invalid_ids_type_raises(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(TypeError):
                client.delete("col", ids=3.14)

    def test_delete_invalid_id_in_list_raises(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(TypeError):
                client.delete("col", ids=[1, 3.14])

    def test_delete_filter_and_pks_raises(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(ParamError):
                client.delete("col", ids=[1], filter="id > 0")

    def test_delete_with_filter_string(self):
        result = MagicMock()
        result.primary_keys = []
        handler = _make_handler()
        handler.delete.return_value = result
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.delete("col", filter="id > 0")
            handler.delete.assert_called_once()


class TestMilvusClientCollectionDetails:
    def test_describe_collection_struct_array_fields_converted(self):
        handler = _make_handler()
        handler.describe_collection.return_value = {
            "fields": [{"name": "id"}],
            "struct_array_fields": [{"name": "struct", "type": "STRUCT", "fields": []}],
        }
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            result = client.describe_collection("col")
            assert "struct_array_fields" not in result

    def test_describe_collection_no_struct_array_fields(self):
        handler = _make_handler()
        handler.describe_collection.return_value = {"fields": [{"name": "id"}]}
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            result = client.describe_collection("col")
            assert result == {"fields": [{"name": "id"}]}

    def test_truncate_collection(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.truncate_collection("col")
            handler.truncate_collection.assert_called_once()

    def test_rename_collection(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.rename_collection("old", "new")
            handler.rename_collections.assert_called_once()

    def test_get_load_state_loading_returns_progress(self):
        handler = _make_handler()
        handler.get_load_state.return_value = LoadState.Loading
        handler.get_loading_progress.return_value = 75
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            result = client.get_load_state("col")
            assert result["state"] == LoadState.Loading
            assert result["progress"] == 75

    def test_get_load_state_loaded_no_progress(self):
        handler = _make_handler()
        handler.get_load_state.return_value = LoadState.Loaded
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            result = client.get_load_state("col")
            assert result["state"] == LoadState.Loaded
            assert "progress" not in result

    def test_get_load_state_with_partition_name(self):
        handler = _make_handler()
        handler.get_load_state.return_value = LoadState.Loaded
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.get_load_state("col", partition_name="part1")
            args, _ = handler.get_load_state.call_args
            # partition_names is the 2nd positional argument
            assert args[1] == ["part1"]

    def test_refresh_load(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.refresh_load("col")
            _, kwargs = handler.load_collection.call_args
            assert kwargs.get("_refresh") is True

    def test_load_partitions_string_converts_to_list(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.load_partitions("col", "part1")
            args, _ = handler.load_partitions.call_args
            # partition_names is the 2nd positional arg
            assert args[1] == ["part1"]

    def test_load_partitions_list_stays_list(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.load_partitions("col", ["part1", "part2"])
            handler.load_partitions.assert_called_once()

    def test_release_partitions_string_converts_to_list(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.release_partitions("col", "part1")
            handler.release_partitions.assert_called_once()


class TestMilvusClientOptimize:
    def test_optimize_wait_true_returns_result(self):
        expected = OptimizeResult(
            status="success",
            collection_name="col",
            compaction_id=1,
            target_size="1GB",
            progress=[],
        )
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with patch.object(client, "_execute_optimize", return_value=expected):
                result = client.optimize("col", target_size="1GB", wait=True, timeout=5.0)
                assert result == expected

    def test_optimize_wait_false_returns_task(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with patch.object(client, "_execute_optimize", side_effect=lambda **kw: None):
                task = client.optimize("col", wait=False)
                assert isinstance(task, OptimizeTask)
                task.join(timeout=1.0)


class TestMilvusClientSearchOps:
    def test_hybrid_search_delegates(self):
        handler = _make_handler()
        handler.hybrid_search.return_value = []
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.hybrid_search("col", reqs=[], ranker=MagicMock())
            handler.hybrid_search.assert_called_once()

    def test_hybrid_search_passes_function_chains(self):
        handler = _make_handler()
        handler.hybrid_search.return_value = []
        chain = FunctionChain(FunctionChainStage.L2_RERANK).merge("rrf")
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.hybrid_search("col", reqs=[], function_chains=chain)

        assert handler.hybrid_search.call_args.kwargs["function_chains"] is chain

    def test_search_basic_delegates(self):
        handler = _make_handler()
        handler.search.return_value = []
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.search("col", data=[[0.1, 0.2]])
            handler.search.assert_called_once()

    @pytest.mark.parametrize("use_session", [True, False])
    def test_typed_search_forwards_call_options(self, mc, use_session):
        client, handler = mc
        caller = client.session("pinned") if use_session else client
        req = SearchRequest("col", ids=1, db_name="archive")
        result = caller.search(
            req,
            timeout=2.5,
            cluster_id="call",
            retry_times=2,
            retry_on_rate_limit=False,
            client_request_id="cid",
            rls_principal="alice",
            skip_rls=False,
            future_option="new",
        )
        assert result is handler.search_with_request.return_value
        handler.search_with_request.assert_called_once_with(
            req,
            timeout=2.5,
            context=ANY,
            cluster_id="pinned" if use_session else "call",
            retry_times=2,
            retry_on_rate_limit=False,
            client_request_id="cid",
            rls_principal="alice",
            skip_rls=False,
            future_option="new",
        )
        md = dict(handler.search_with_request.call_args.kwargs["context"].to_grpc_metadata())
        assert md["client-request-id"] == "cid"
        handler.search.assert_not_called()

    def test_legacy_search_all_positional_and_keyword_calls(self, mc):
        client, handler = mc
        client.search("col", [[1.0]], "id>0", 3, ["a"], {}, 1.25, ["p"], "vec")
        opts = handler.search.call_args.kwargs
        assert opts["expression"] == "id>0" and opts["timeout"] == 1.25
        assert opts["limit"] == 3 and opts["partition_names"] == ["p"]
        client.search(collection_name="col", data=[[1.0]], filter_params={"id": 2})
        assert handler.search.call_args.kwargs["expr_params"] == {"id": 2}
        handler.search_with_request.assert_not_called()

    def test_execute_dql_delegates(self, mc):
        client, handler = mc
        handler.execute_dql.return_value = []
        req = SearchRequest("col", ids=1)
        result = client.execute_dql([req], max_concurrency=2, timeout=1.5, client_request_id="cid")
        assert result == []
        handler.execute_dql.assert_called_once_with(
            [req],
            max_concurrency=2,
            timeout=1.5,
            context=ANY,
            client_request_id="cid",
        )
        md = dict(handler.execute_dql.call_args.kwargs["context"].to_grpc_metadata())
        assert md["client-request-id"] == "cid"

    def test_cluster_id_not_forwarded_to_handler_on_create(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler) as mock_cls:
            MilvusClient(cluster_id="in07-xxx")
            assert "cluster_id" not in mock_cls.call_args.kwargs

    def test_session_search_adds_cluster_id(self):
        handler = _make_handler()
        handler.search.return_value = []
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            search_cluster = client.session("in07-xxx")
            search_cluster.search("col", data=[[0.1, 0.2]])
            _, kwargs = handler.search.call_args
            assert kwargs["cluster_id"] == "in07-xxx"

    def test_session_query_adds_cluster_id(self):
        handler = _make_handler()
        handler.query.return_value = []
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            search_cluster = client.session("in07-xxx")
            search_cluster.query("col", filter="id > 0")
            _, kwargs = handler.query.call_args
            assert kwargs["cluster_id"] == "in07-xxx"

    def test_session_close_does_not_close_parent(self):
        handler = _make_handler()
        handler.search.return_value = []
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            search_cluster = client.session("in07-xxx")
            search_cluster.close()

            with pytest.raises(MilvusException, match="session is closed"):
                search_cluster.search("col", data=[[0.1, 0.2]])

            client.search("col", data=[[0.1, 0.2]])
            handler.search.assert_called_once()

    def test_get_empty_list_ids_returns_early(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            result = client.get("col", ids=[])
            assert result == []
            handler.query.assert_not_called()

    def test_get_scalar_id_converts_to_list(self):
        schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        handler = _make_handler()
        handler.query.return_value = [{"id": 1}]
        handler._get_schema.return_value = (schema, 100)
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.get("col", ids=1)
            handler.query.assert_called_once()

    def test_query_iterator_delegates(self):
        schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        handler = _make_handler()
        handler._get_schema.return_value = (schema, 100)
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with patch("pymilvus.milvus_client.milvus_client.QueryIterator") as mock_qi:
                mock_qi.return_value = MagicMock()
                client.query_iterator("col", filter="id > 0")
                mock_qi.assert_called_once()

    def test_query_iterator_invalid_filter_raises(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(DataTypeNotMatchException):
                client.query_iterator("col", filter=123)

    def test_search_iterator_delegates_v2(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with patch("pymilvus.milvus_client.milvus_client.SearchIteratorV2") as mock_v2:
                mock_v2.return_value = MagicMock()
                client.search_iterator("col", data=[[0.1, 0.2]])
                mock_v2.assert_called_once()

    def test_search_iterator_v1_autodetects_single_vector_field(self):
        schema = {
            "fields": [
                {"name": "id", "type": DataType.INT64},
                {"name": "vector", "type": DataType.FLOAT_VECTOR},
            ]
        }
        handler = _make_handler()
        handler._get_schema.return_value = (schema, 100)
        search_iterator = MagicMock()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with patch(
                "pymilvus.milvus_client.milvus_client.SearchIteratorV2",
                side_effect=ServerVersionIncompatibleException(message="fallback"),
            ), patch(
                "pymilvus.milvus_client.milvus_client.SearchIterator",
                return_value=search_iterator,
            ) as mock_v1:
                result = client.search_iterator(
                    "col",
                    data=[[0.1, 0.2]],
                    search_params={"metric_type": "L2"},
                )

        assert result is search_iterator
        mock_v1.assert_called_once()
        assert mock_v1.call_args.kwargs["ann_field"] == "vector"

    @pytest.mark.parametrize(
        "method,iterator,schema,call_kwargs",
        [
            pytest.param(
                "query_iterator",
                "QueryIterator",
                {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]},
                {},
                id="query_iterator",
            ),
            pytest.param(
                "search_iterator",
                "SearchIteratorV2",
                None,
                {"data": [[0.1, 0.2]]},
                id="search_iterator_v2",
            ),
        ],
    )
    def test_iterator_maps_filter_params_to_expr_params(
        self, mc, method, iterator, schema, call_kwargs
    ):
        client, handler = mc
        if schema is not None:
            handler._get_schema.return_value = (schema, 100)
        with patch(f"pymilvus.milvus_client.milvus_client.{iterator}") as mock_iter:
            getattr(client, method)(
                "col", filter="id < {n}", filter_params={"n": 10}, **call_kwargs
            )

        rpc_options = mock_iter.call_args.kwargs["rpc_options"]
        assert rpc_options["expr_params"] == {"n": 10}
        assert "filter_params" not in rpc_options

    def test_search_iterator_v1_maps_filter_params_to_expr_params(self, mc):
        client, handler = mc
        handler._get_schema.return_value = (
            {
                "fields": [
                    {"name": "id", "type": DataType.INT64},
                    {"name": "vector", "type": DataType.FLOAT_VECTOR},
                ]
            },
            100,
        )
        with patch(
            "pymilvus.milvus_client.milvus_client.SearchIteratorV2",
            side_effect=ServerVersionIncompatibleException(message="fallback"),
        ), patch("pymilvus.milvus_client.milvus_client.SearchIterator") as mock_v1:
            client.search_iterator(
                "col",
                data=[[0.1, 0.2]],
                filter="id < {n}",
                filter_params={"n": 10},
                search_params={"metric_type": "L2"},
            )

        rpc_options = mock_v1.call_args.kwargs["rpc_options"]
        assert rpc_options["expr_params"] == {"n": 10}
        assert "filter_params" not in rpc_options

    @pytest.mark.parametrize(
        "method,iterator,call_kwargs",
        [
            pytest.param("query_iterator", "QueryIterator", {}, id="query_iterator"),
            pytest.param(
                "search_iterator", "SearchIteratorV2", {"data": [[0.1, 0.2]]}, id="search_iterator"
            ),
        ],
    )
    def test_iterator_rejects_both_filter_params_and_expr_params(
        self, mc, method, iterator, call_kwargs
    ):
        client, handler = mc
        with patch(f"pymilvus.milvus_client.milvus_client.{iterator}") as mock_iter, pytest.raises(
            TypeError, match="filter_params and expr_params"
        ):
            getattr(client, method)(
                "col",
                filter="id < {n}",
                filter_params={"n": 10},
                expr_params={"n": 20},
                **call_kwargs,
            )

        mock_iter.assert_not_called()
        handler._get_schema.assert_not_called()


class TestMilvusClientSession:
    @pytest.mark.parametrize(
        "method_name,args,kwargs",
        [
            ("search", ("col",), {"data": [[0.1, 0.2]]}),
            ("execute_dql", ([],), {"max_concurrency": 2, "timeout": 1.5}),
            ("hybrid_search", ("col", [], MagicMock()), {"limit": 10}),
            ("query", ("col",), {"filter": "id > 0"}),
            ("query_iterator", ("col",), {"filter": "id > 0", "batch_size": 10}),
            ("search_iterator", ("col", [[0.1, 0.2]]), {"batch_size": 10}),
            ("get", ("col", [1, 2]), {"output_fields": ["id"]}),
        ],
    )
    def test_dql_methods_delegate_to_parent_with_cluster_id(self, method_name, args, kwargs):
        parent = MagicMock()
        expected = MagicMock()
        parent_method = getattr(parent, method_name)
        parent_method.return_value = expected
        session = MilvusClientSession(parent, "in07-xxx")

        result = getattr(session, method_name)(*args, cluster_id="ignored", **kwargs)

        assert result is expected
        parent_method.assert_called_once()
        call_args, call_kwargs = parent_method.call_args
        assert call_args == args
        assert call_kwargs["cluster_id"] == "in07-xxx"
        for key, value in kwargs.items():
            assert call_kwargs[key] == value

    def test_closed_session_rejects_dql_methods(self):
        session = MilvusClientSession(MagicMock(), "in07-xxx")
        session.close()

        with pytest.raises(MilvusException, match="session is closed"):
            session.query("col", filter="id > 0")


class TestMilvusClientDeleteBranches:
    def test_delete_with_pks_kwarg_int(self):
        schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        result = MagicMock()
        result.primary_keys = []
        result.delete_count = 1
        result.cost = 0
        handler = _make_handler()
        handler.delete.return_value = result
        handler._get_schema.return_value = (schema, 100)
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.delete("col", pks=1)
            handler.delete.assert_called_once()

    def test_delete_pks_kwarg_invalid_type_raises(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(TypeError):
                client.delete("col", pks=3.14)

    def test_delete_returns_primary_keys_when_present(self):
        schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        result = MagicMock()
        result.primary_keys = [1, 2, 3]
        handler = _make_handler()
        handler.delete.return_value = result
        handler._get_schema.return_value = (schema, 100)
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            ret = client.delete("col", ids=[1, 2, 3])
            assert ret == [1, 2, 3]

    def test_delete_filter_non_str_raises(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(DataTypeNotMatchException):
                client.delete("col", filter=123)


# ============================================================
# Parametrized simple delegation tests
# ============================================================

# Each tuple: (client_method, args, kwargs, handler_method)
_SIMPLE_DELEGATION_CASES = [
    # Collection ops (migrated from first-wave)
    ("drop_collection", ("col",), {}, "drop_collection"),
    ("has_collection", ("col",), {}, "has_collection"),
    ("truncate_collection", ("col",), {}, "truncate_collection"),
    ("rename_collection", ("old", "new"), {}, "rename_collections"),
    # Partition ops (migrated from first-wave)
    ("create_partition", ("col", "part"), {}, "create_partition"),
    ("drop_partition", ("col", "part"), {}, "drop_partition"),
    ("has_partition", ("col", "part"), {}, "has_partition"),
    # Index ops (migrated from first-wave)
    ("drop_index", ("col", "idx"), {}, "drop_index"),
    # Alias ops
    ("create_alias", ("col", "alias1"), {}, "create_alias"),
    ("drop_alias", ("alias1",), {}, "drop_alias"),
    ("alter_alias", ("col", "alias1"), {}, "alter_alias"),
    # User/role ops (migrated from first-wave)
    ("create_user", ("user", "pass"), {}, "create_user"),
    ("drop_user", ("user",), {}, "delete_user"),
    ("create_role", ("role",), {}, "create_role"),
    ("drop_role", ("role",), {}, "drop_role"),
    ("grant_role", ("user", "role"), {}, "add_user_to_role"),
    ("revoke_role", ("user", "role"), {}, "remove_user_from_role"),
    # Privilege ops
    ("grant_privilege", ("admin", "Collection", "Insert", "col"), {}, "grant_privilege"),
    ("revoke_privilege", ("admin", "Collection", "Insert", "col"), {}, "revoke_privilege"),
    ("grant_privilege_v2", ("admin", "Insert", "col"), {}, "grant_privilege_v2"),
    ("revoke_privilege_v2", ("admin", "Insert", "col"), {}, "revoke_privilege_v2"),
    # Privilege groups
    ("create_privilege_group", ("grp",), {}, "create_privilege_group"),
    ("drop_privilege_group", ("grp",), {}, "drop_privilege_group"),
    ("add_privileges_to_group", ("grp", ["Insert"]), {}, "add_privileges_to_group"),
    ("remove_privileges_from_group", ("grp", ["Insert"]), {}, "remove_privileges_from_group"),
    # Resource groups
    ("create_resource_group", ("rg1",), {}, "create_resource_group"),
    ("drop_resource_group", ("rg1",), {}, "drop_resource_group"),
    ("update_resource_groups", ({},), {}, "update_resource_groups"),
    ("transfer_replica", ("rg1", "rg2", "col", 1), {}, "transfer_replica"),
    # Database ops
    ("create_database", ("mydb",), {}, "create_database"),
    ("drop_database", ("mydb",), {}, "drop_database"),
    ("drop_database_properties", ("mydb", ["key"]), {}, "drop_database_properties"),
    # Index management
    (
        "alter_index_properties",
        ("col", "idx", {"mmap.enabled": True}),
        {},
        "alter_index_properties",
    ),
    ("drop_index_properties", ("col", "idx", ["mmap.enabled"]), {}, "drop_index_properties"),
    # Collection properties
    ("alter_collection_properties", ("col", {"key": "val"}), {}, "alter_collection_properties"),
    ("drop_collection_properties", ("col", ["key"]), {}, "drop_collection_properties"),
    # Misc ops
    ("flush", ("col",), {}, "flush"),
    ("flush_all", (), {}, "flush_all"),
    ("load_collection", ("col",), {}, "load_collection"),
    ("release_collection", ("col",), {}, "release_collection"),
    # File resources
    ("add_file_resource", ("res1", "/path"), {}, "add_file_resource"),
    ("remove_file_resource", ("res1",), {}, "remove_file_resource"),
    ("list_file_resources", (), {}, "list_file_resources"),
    # Misc delegation (migrated from MiscOps)
    ("get_compaction_plans", (42,), {}, "get_compaction_plans"),
    ("run_analyzer", ("hello world",), {}, "run_analyzer"),
    ("update_replicate_configuration", (), {"clusters": []}, "update_replicate_configuration"),
    ("get_replicate_configuration", (), {}, "get_replicate_configuration"),
    ("get_replicate_info", ("src", "ch0"), {}, "get_replicate_info"),
    ("dump_messages", ("ch0", {"id": "m", "wal_name": "Pulsar"}), {}, "dump_messages"),
    ("alter_database_properties", ("mydb", {"key": "val"}), {}, "alter_database"),
    ("describe_alias", ("alias1",), {}, "describe_alias"),
    ("describe_resource_group", ("rg1",), {}, "describe_resource_group"),
    ("describe_replica", ("col",), {}, "describe_replica"),
]


class TestMilvusClientSimpleDelegation:
    @pytest.mark.parametrize(
        "method,args,kwargs,handler_method",
        _SIMPLE_DELEGATION_CASES,
        ids=[c[0] for c in _SIMPLE_DELEGATION_CASES],
    )
    def test_delegation(self, method, args, kwargs, handler_method):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            getattr(client, method)(*args, **kwargs)
            getattr(handler, handler_method).assert_called_once()


# ============================================================
# Non-trivial tests that need custom setup/assertions
# ============================================================


class TestMilvusClientRoleDescription:
    def test_create_role_forwards_description(self, mc):
        client, handler = mc
        client.create_role("role", description="reader role")
        handler.create_role.assert_called_once_with(
            "role", description="reader role", timeout=None, context=ANY
        )

    def test_alter_role_forwards_description(self, mc):
        client, handler = mc
        client.alter_role("role", "updated reader role")
        handler.alter_role.assert_called_once_with(
            "role", "updated reader role", timeout=None, context=ANY
        )

    def test_describe_role_includes_description_when_available(self, mc):
        client, handler = mc
        role_group = MagicMock()
        role_group.description = "reader role"
        role_info = MagicMock()
        role_info.groups = [role_group]
        grant_info = MagicMock()
        grant_info.groups = []
        handler.select_one_role.return_value = role_info
        handler.select_grant_for_one_role.return_value = grant_info

        result = client.describe_role("admin")

        assert result["role"] == "admin"
        assert result["description"] == "reader role"
        assert result["privileges"] == []


class TestMilvusClientCollectionMgmt:
    def test_alter_collection_field(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.alter_collection_field("col", "field", {"mmap.enabled": True})
            handler.alter_collection_field_properties.assert_called_once()

    def test_get_load_state_exception_reraises(self):
        handler = _make_handler()
        handler.get_load_state.side_effect = MilvusException(message="load error")
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(MilvusException):
                client.get_load_state("col")

    def test_list_indexes_with_field_filter(self):
        idx = MagicMock()
        idx.field_name = "vec"
        idx.index_name = "vec_idx"
        handler = _make_handler()
        handler.list_indexes.return_value = [idx]
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            result = client.list_indexes("col", field_name="vec")
            assert "vec_idx" in result

    def test_list_indexes_skips_none_index(self):
        handler = _make_handler()
        handler.list_indexes.return_value = [None]
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            result = client.list_indexes("col")
            assert result == []

    def test_list_collections_returns_list(self):
        handler = _make_handler()
        handler.list_collections.return_value = ["coll1", "coll2"]
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            assert client.list_collections() == ["coll1", "coll2"]

    def test_list_partitions_returns_list(self):
        handler = _make_handler()
        handler.list_partitions.return_value = ["_default", "part1"]
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            assert client.list_partitions("col") == ["_default", "part1"]

    def test_list_users_returns_list(self):
        handler = _make_handler()
        handler.list_usernames.return_value = ["root", "user1"]
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            assert client.list_users() == ["root", "user1"]

    def test_get_collection_stats(self):
        stat = MagicMock()
        stat.key = "row_count"
        stat.value = "1000"
        handler = _make_handler()
        handler.get_collection_stats.return_value = [stat]
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            assert client.get_collection_stats("col") == {"row_count": 1000}

    def test_list_vector_indexes(self):
        schema = {
            "fields": [
                {"name": "id", "type": DataType.INT64},
                {"name": "vector", "type": DataType.FLOAT_VECTOR},
            ]
        }
        handler = _make_handler()
        handler._get_schema.return_value = (schema, 12345)
        idx = MagicMock()
        idx.field_name = "vector"
        idx.index_name = "vec_index"
        handler.list_indexes.return_value = [idx]
        handler.describe_index.return_value = {"field_name": "vector", "index_name": "vec_index"}
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            assert client._list_vector_indexes("col") == ["vec_index"]

    def test_list_vector_indexes_no_vector_fields(self):
        schema = {
            "fields": [
                {"name": "id", "type": DataType.INT64},
                {"name": "text", "type": DataType.VARCHAR},
            ]
        }
        handler = _make_handler()
        handler._get_schema.return_value = (schema, 12345)
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            assert client._list_vector_indexes("col") == []

    def test_close_releases_connection(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            manager = client._manager
            with patch.object(manager, "release") as mock_release:
                client.close()
                mock_release.assert_called_once_with(handler, client=client)

    def test_add_collection_function_delegates(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.warns(
                PyMilvusDeprecationWarning,
                match=r"MilvusClient\.add_collection_function.*Milvus 3\.0.*MilvusClient\.add_function_field",
            ):
                client.add_collection_function("col", MagicMock())
            handler.add_collection_function.assert_called_once()

    def test_alter_collection_function_delegates(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.alter_collection_function("col", "fn", MagicMock())
            handler.alter_collection_function.assert_called_once()

    def test_drop_collection_function_delegates(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.warns(
                PyMilvusDeprecationWarning,
                match=r"MilvusClient\.drop_collection_function.*Milvus 3\.0.*MilvusClient\.drop_function_field",
            ):
                client.drop_collection_function("col", "fn")
            handler.drop_collection_function.assert_called_once()
            handler.alter_collection_schema.assert_not_called()

    def test_drop_function_field_delegates(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.drop_function_field("col", "fn")
            handler.alter_collection_schema.assert_called_once()
            assert handler.alter_collection_schema.call_args.kwargs["drop_function_name"] == "fn"
            assert handler.alter_collection_schema.call_args.kwargs["drop_function_output_fields"]
            handler.drop_collection_function.assert_not_called()

    def test_drop_collection_field_delegates(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.drop_collection_field("col", field_name="f")
            handler.alter_collection_schema.assert_called_once()

    def test_drop_collection_field_rejects_missing_identifier(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(ParamError, match="exactly one valid Drop identifier"):
                client.drop_collection_field("col")
            handler.alter_collection_schema.assert_not_called()

    def test_drop_collection_field_rejects_multiple_identifiers(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(ParamError, match="exactly one valid Drop identifier"):
                client.drop_collection_field("col", field_name="f", field_id=42)
            handler.alter_collection_schema.assert_not_called()

    def test_private_alter_collection_schema_add_delegates(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            field = MagicMock()
            func = MagicMock()
            client._alter_collection_schema("col", field_schema=field, func=func)
            handler.alter_collection_schema.assert_called_once()

    def test_private_alter_collection_schema_drop_delegates(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client._alter_collection_schema("col", drop_field_name="old")
            handler.alter_collection_schema.assert_called_once()

    def test_private_alter_collection_schema_rejects_both_add_and_drop(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(ParamError, match="Cannot perform both"):
                client._alter_collection_schema(
                    "col", field_schema=MagicMock(), drop_field_name="old"
                )

    def test_private_alter_collection_schema_rejects_neither_add_nor_drop(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(ParamError, match="Must specify"):
                client._alter_collection_schema("col")

    def test_private_alter_collection_schema_add_requires_field_and_func(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(ParamError, match="func is required"):
                client._alter_collection_schema("col", field_schema=MagicMock())
            with pytest.raises(ParamError, match="field_schema is required"):
                client._alter_collection_schema("col", func=MagicMock())

    @pytest.mark.parametrize(
        ("field", "func"),
        [
            (
                FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR),
                Function(
                    name="bm25",
                    function_type=FunctionType.BM25,
                    input_field_names=["text"],
                    output_field_names=["sparse"],
                ),
            ),
            (
                FieldSchema("minhash", DataType.BINARY_VECTOR, dim=512),
                Function(
                    name="minhash",
                    function_type=FunctionType.MINHASH,
                    input_field_names=["text"],
                    output_field_names=["minhash"],
                ),
            ),
        ],
    )
    def test_add_function_field_delegates(self, field, func):
        handler = _make_handler()
        index_params = MilvusClient.prepare_index_params()
        index_params.add_index(field_name=field.name, index_type="SPARSE_INVERTED_INDEX")
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            client.add_function_field("col", field, func, index_params=index_params)
            handler.alter_collection_schema.assert_called_once()
            call_kwargs = handler.alter_collection_schema.call_args.kwargs
            assert call_kwargs["index_extra_params"]["index_type"] == "SPARSE_INVERTED_INDEX"

    def test_add_function_field_rejects_unsupported_function_type(self):
        handler = _make_handler()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            field = FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR)
            func = Function(
                name="embed",
                function_type=FunctionType.TEXTEMBEDDING,
                input_field_names=["text"],
                output_field_names=["sparse"],
            )
            index_params = MilvusClient.prepare_index_params()
            index_params.add_index(field_name="sparse", index_type="SPARSE_INVERTED_INDEX")
            with pytest.raises(
                ParamError, match=r"only supports FunctionType\.BM25.*FunctionType\.MINHASH"
            ):
                client.add_function_field("col", field, func, index_params=index_params)
            handler.alter_collection_schema.assert_not_called()

    @pytest.mark.parametrize(
        ("field", "func", "expected"),
        [
            (
                FieldSchema("dense", DataType.FLOAT_VECTOR, dim=8),
                Function(
                    name="bm25",
                    function_type=FunctionType.BM25,
                    input_field_names=["text"],
                    output_field_names=["dense"],
                ),
                "requires SPARSE_FLOAT_VECTOR output field",
            ),
            (
                FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR),
                Function(
                    name="minhash",
                    function_type=FunctionType.MINHASH,
                    input_field_names=["text"],
                    output_field_names=["sparse"],
                ),
                "requires BINARY_VECTOR output field",
            ),
        ],
    )
    def test_add_function_field_rejects_invalid_output(self, field, func, expected):
        handler = _make_handler()
        index_params = MilvusClient.prepare_index_params()
        index_params.add_index(field_name="", index_type="SPARSE_INVERTED_INDEX")
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with pytest.raises(ParamError, match=expected):
                client.add_function_field("col", field, func, index_params=index_params)
            handler.alter_collection_schema.assert_not_called()


class TestMilvusClientMiscOps:
    def test_compact_returns_id(self, mc):
        client, handler = mc
        handler.compact.return_value = 42
        assert client.compact("col") == 42

    def test_compact_target_size_mb_default(self, mc):
        client, handler = mc
        handler.compact.return_value = 42
        client.compact("col", target_size=512)
        handler.compact.assert_called_once()
        assert handler.compact.call_args[1]["target_size"] == 512

    def test_compact_target_size_gb(self, mc):
        client, handler = mc
        handler.compact.return_value = 42
        client.compact("col", target_size=2, target_size_unit="gb")
        assert handler.compact.call_args[1]["target_size"] == 2048

    def test_compact_target_size_kb(self, mc):
        client, handler = mc
        handler.compact.return_value = 42
        # 2048 KB = 2 MB
        client.compact("col", target_size=2048, target_size_unit="kb")
        assert handler.compact.call_args[1]["target_size"] == 2

    def test_compact_target_size_max_signed_int64_mb(self, mc):
        client, handler = mc
        handler.compact.return_value = 42
        client.compact("col", target_size=(1 << 63) - 1)
        assert handler.compact.call_args[1]["target_size"] == (1 << 63) - 1

    def test_compact_target_size_none_passes_none(self, mc):
        client, handler = mc
        handler.compact.return_value = 42
        client.compact("col")
        assert handler.compact.call_args[1]["target_size"] is None

    def test_compact_target_size_zero_rejected(self, mc):
        client, _ = mc
        with pytest.raises(ParamError):
            client.compact("col", target_size=0)

    def test_compact_target_size_negative_rejected(self, mc):
        client, _ = mc
        with pytest.raises(ParamError):
            client.compact("col", target_size=-1)

    def test_compact_target_size_invalid_type(self, mc):
        client, _ = mc
        with pytest.raises(ParamError):
            client.compact("col", target_size="512mb")

    def test_compact_target_size_invalid_unit(self, mc):
        client, _ = mc
        with pytest.raises(ParamError):
            client.compact("col", target_size=512, target_size_unit="zb")

    def test_compact_target_size_over_signed_int64_mb_rejected_before_rpc(self, mc):
        client, handler = mc
        with pytest.raises(ParamError):
            client.compact("col", target_size=1 << 63)
        handler.compact.assert_not_called()

    def test_get_compaction_state(self, mc):
        client, handler = mc
        state = MagicMock()
        state.state_name = "Completed"
        handler.get_compaction_state.return_value = state
        assert client.get_compaction_state(42) == "Completed"

    def test_get_server_version(self, mc):
        client, handler = mc
        handler.get_server_version.return_value = "2.6.0"
        assert client.get_server_version() == "2.6.0"

    def test_get_flush_all_state(self, mc):
        client, handler = mc
        handler.get_flush_all_state.return_value = True
        assert client.get_flush_all_state() is True

    def test_list_loaded_segments(self, mc):
        client, handler = mc
        handler.get_query_segment_info.return_value = [
            MagicMock(
                segmentID=1,
                collectionID=2,
                partitionID=4,
                num_rows=3,
                is_sorted=True,
                state=common_pb2.SegmentState.Flushed,
                level=common_pb2.SegmentLevel.L1,
                storage_version=3,
                index_name="idx",
                indexID=5,
                nodeIds=[6],
                mem_size=7,
            )
        ]
        result = client.list_loaded_segments("col")
        assert result[0].state is SegmentState.Flushed

    def test_list_persistent_segments(self, mc):
        client, handler = mc
        segment = MagicMock(
            segmentID=1,
            collectionID=2,
            partitionID=4,
            num_rows=3,
            is_sorted=True,
            state=common_pb2.SegmentState.Flushed,
            level=common_pb2.SegmentLevel.L1,
            storage_version=3,
            insert_channel="ch",
            compaction_from=[10, 11],
        )
        handler.get_persistent_segment_infos.return_value = [segment]
        result = client.list_persistent_segments(
            "col", states=[SegmentState.Flushed, SegmentState.Dropped]
        )
        assert len(result) == 1
        assert result[0].segment_id == 1
        assert result[0].collection_id == 2
        assert result[0].collection_name == "col"
        assert result[0].num_rows == 3
        assert result[0].is_sorted is True
        assert result[0].state is SegmentState.Flushed
        assert result[0].level == common_pb2.SegmentLevel.L1
        assert result[0].storage_version == 3
        assert result[0].partition_id == 4
        assert result[0].insert_channel == "ch"
        assert result[0].compaction_from == [10, 11]
        result[0].compaction_from.append(12)
        assert segment.compaction_from == [10, 11]
        handler.get_persistent_segment_infos.assert_called_once_with(
            "col",
            states=[SegmentState.Flushed, SegmentState.Dropped],
            timeout=None,
            context=ANY,
        )

    def test_list_segments_defaults_to_all_lifecycle_states(self, mc):
        client, handler = mc
        handler.get_persistent_segment_infos.return_value = []
        assert client.list_segments("col") == []
        assert handler.get_persistent_segment_infos.call_args.kwargs["states"] == (
            SegmentState.Growing,
            SegmentState.Sealed,
            SegmentState.Flushing,
            SegmentState.Flushed,
            SegmentState.Importing,
            SegmentState.Dropped,
        )

    def test_list_compaction_tasks(self, mc):
        client, handler = mc
        expected = MagicMock()
        handler.get_compaction_tasks.return_value = expected
        assert client.list_compaction_tasks("col") is expected
        handler.get_compaction_tasks.assert_called_once_with("col", timeout=None, context=ANY)

    def test_using_database(self, mc):
        client, handler = mc
        handler.describe_database.return_value = {"db_name": "mydb"}
        client.using_database("mydb")
        assert client._config.db_name == "mydb"

    def test_list_databases(self, mc):
        client, handler = mc
        handler.list_database.return_value = ["default", "mydb"]
        assert "mydb" in client.list_databases()

    def test_list_aliases(self, mc):
        client, handler = mc
        handler.list_aliases.return_value = ["alias1"]
        assert client.list_aliases("col") == ["alias1"]

    def test_list_resource_groups(self, mc):
        client, handler = mc
        handler.list_resource_groups.return_value = ["rg1"]
        assert "rg1" in client.list_resource_groups()


class TestMilvusClientRBACOps:
    def test_create_user_forwards_description(self, mc):
        client, handler = mc
        client.create_user("user", "pass", description="reader account", timeout=5)
        handler.create_user.assert_called_once()
        args, kwargs = handler.create_user.call_args
        assert args == ("user", "pass")
        assert kwargs["description"] == "reader account"
        assert kwargs["timeout"] == 5

    def test_create_user_forwards_description_none(self, mc):
        client, handler = mc
        client.create_user("user", "pass", timeout=5)
        handler.create_user.assert_called_once()
        args, kwargs = handler.create_user.call_args
        assert args == ("user", "pass")
        assert kwargs["description"] is None
        assert kwargs["timeout"] == 5

    def test_describe_user_with_groups(self, mc):
        client, handler = mc
        group = MagicMock()
        group.roles = ["admin"]
        group.description = "owner account"
        res = MagicMock()
        res.groups = [group]
        handler.select_one_user.return_value = res
        result = client.describe_user("alice")
        assert result["user_name"] == "alice"
        assert result["roles"] == ["admin"]
        assert result["description"] == "owner account"

    def test_describe_user_no_groups(self, mc):
        client, handler = mc
        res = MagicMock()
        res.groups = []
        handler.select_one_user.return_value = res
        assert client.describe_user("alice") == {}

    def test_describe_user_exception_reraises(self, mc):
        client, handler = mc
        handler.select_one_user.side_effect = MilvusException(message="not found")
        with pytest.raises(MilvusException):
            client.describe_user("alice")

    def test_describe_role_returns_privileges(self, mc):
        client, handler = mc
        res = MagicMock()
        res.groups = []
        handler.select_grant_for_one_role.return_value = res
        result = client.describe_role("admin")
        assert result["role"] == "admin"
        assert result["privileges"] == []

    def test_describe_role_exception_reraises(self, mc):
        client, handler = mc
        handler.select_grant_for_one_role.side_effect = MilvusException(message="err")
        with pytest.raises(MilvusException):
            client.describe_role("admin")

    def test_list_roles(self, mc):
        client, handler = mc
        g1 = MagicMock()
        g1.role_name = "admin"
        res = MagicMock()
        res.groups = [g1]
        handler.select_all_role.return_value = res
        assert "admin" in client.list_roles()

    def test_list_roles_exception_reraises(self, mc):
        client, handler = mc
        handler.select_all_role.side_effect = MilvusException(message="err")
        with pytest.raises(MilvusException):
            client.list_roles()

    def test_update_password_with_reset_connection(self, mc):
        client, handler = mc
        client.update_password("user", "old", "new", reset_connection=True)
        handler.update_password.assert_called_once()
        handler._setup_authorization_interceptor.assert_called_once()
        handler._setup_grpc_channel.assert_called_once()

    def test_update_password_forwards_description(self, mc):
        client, handler = mc
        client.update_password("user", "old", "new", description="updated account", timeout=5)
        handler.update_password.assert_called_once()
        args, kwargs = handler.update_password.call_args
        assert args == ("user", "old", "new")
        assert kwargs["description"] == "updated account"
        assert kwargs["timeout"] == 5

    def test_update_password_forwards_description_none(self, mc):
        client, handler = mc
        client.update_password("user", "old", "new", timeout=5)
        handler.update_password.assert_called_once()
        args, kwargs = handler.update_password.call_args
        assert args == ("user", "old", "new")
        assert kwargs["description"] is None
        assert kwargs["timeout"] == 5

    def test_update_user_forwards_description(self, mc):
        client, handler = mc
        client.update_user("user", description="updated account", timeout=5)
        handler.update_user.assert_called_once()
        args, kwargs = handler.update_user.call_args
        assert args == ("user",)
        assert kwargs["description"] == "updated account"
        assert kwargs["timeout"] == 5

    def test_update_user_forwards_empty_description(self, mc):
        client, handler = mc
        client.update_user("user", description="", timeout=5)
        handler.update_user.assert_called_once()
        args, kwargs = handler.update_user.call_args
        assert args == ("user",)
        assert kwargs["description"] == ""
        assert kwargs["timeout"] == 5

    def test_update_user_requires_description(self, mc):
        client, handler = mc
        parameter = inspect.signature(MilvusClient.update_user).parameters["description"]
        assert parameter.default is inspect.Parameter.empty

        with pytest.raises(TypeError):
            client.update_user("user")
        handler.update_user.assert_not_called()

    def test_list_privilege_groups(self, mc):
        client, handler = mc
        grp = MagicMock()
        grp.privilege_group = "grp1"
        grp.privileges = ["Insert"]
        res = MagicMock()
        res.groups = [grp]
        handler.list_privilege_groups.return_value = res
        result = client.list_privilege_groups()
        assert len(result) == 1
        assert result[0]["privilege_group"] == "grp1"


class TestMilvusClientGetPartitionStats:
    def test_get_partition_stats(self, mc):
        client, handler = mc
        stat = MagicMock()
        stat.key = "row_count"
        stat.value = "100"
        handler.get_partition_stats.return_value = [stat]
        assert client.get_partition_stats("col", "part") == {"row_count": 100}

    def test_get_partition_stats_invalid_type_raises(self, mc):
        client, _handler = mc
        with pytest.raises(TypeError):
            client.get_partition_stats("col", 123)


class TestMilvusClientInternalOps:
    def test_wait_for_indexes_empty_returns_early(self, mc):
        client, handler = mc
        task = MagicMock()
        client._wait_for_indexes(task, "col", [])
        handler.wait_for_creating_index.assert_not_called()

    def test_wait_for_indexes_calls_wait(self, mc):
        client, handler = mc
        task = MagicMock()
        task.check_cancelled = MagicMock()
        client._wait_for_indexes(task, "col", ["vec_idx"])
        handler.wait_for_creating_index.assert_called_once()

    def test_wait_for_compaction_completes(self, mc):
        client, handler = mc
        state = MagicMock()
        state.state = 2
        handler.get_compaction_state.return_value = state
        task = MagicMock()
        task.check_cancelled = MagicMock()
        client._wait_for_compaction_with_cancel(task, 42)
        handler.get_compaction_state.assert_called_once()

    def test_wait_for_compaction_failed_raises(self, mc):
        client, handler = mc
        state = MagicMock()
        state.state = 3
        handler.get_compaction_state.return_value = state
        task = MagicMock()
        task.check_cancelled = MagicMock()
        with pytest.raises(MilvusException, match="Compaction 42 failed"):
            client._wait_for_compaction_with_cancel(task, 42)

    def test_is_collection_loaded_true(self, mc):
        client, handler = mc
        handler.get_load_state.return_value = LoadState.Loaded
        assert client._is_collection_loaded("col") is True

    def test_execute_optimize_success(self):
        handler = _make_handler()
        handler.compact.return_value = 99
        state = MagicMock()
        state.state = 2
        handler.get_compaction_state.return_value = state
        handler.get_load_state.return_value = LoadState.NotLoad
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
            client = MilvusClient()
            with patch.object(client, "_list_vector_indexes", return_value=[]), patch.object(
                client, "_wait_for_indexes"
            ):
                task = MagicMock()
                task.check_cancelled = MagicMock()
                task.set_progress = MagicMock()
                task.progress_history = MagicMock(return_value=[])
                task._target_size = None
                result = client._execute_optimize(task, "col", None, None)
                assert result.collection_name == "col"


class TestFileResourceMethods(TestMilvusClient):
    """Tests for file_resource API methods with context passing."""

    def test_add_file_resource(self):
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.add_file_resource.return_value = None

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            client.add_file_resource(name="test_file", path="/data/test.csv")
            mock_handler.add_file_resource.assert_called_once()
            call_kwargs = mock_handler.add_file_resource.call_args
            assert call_kwargs.kwargs["name"] == "test_file"
            assert call_kwargs.kwargs["path"] == "/data/test.csv"
            assert "context" in call_kwargs.kwargs

    def test_add_file_resource_with_timeout(self):
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.add_file_resource.return_value = None

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            client.add_file_resource(name="f", path="/p", timeout=30)
            call_kwargs = mock_handler.add_file_resource.call_args
            assert call_kwargs.kwargs["timeout"] == 30

    def test_remove_file_resource(self):
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.remove_file_resource.return_value = None

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            client.remove_file_resource(name="test_file")
            mock_handler.remove_file_resource.assert_called_once()
            call_kwargs = mock_handler.remove_file_resource.call_args
            assert call_kwargs.kwargs["name"] == "test_file"
            assert "context" in call_kwargs.kwargs

    def test_list_file_resources(self):
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.list_file_resources.return_value = ["file1", "file2"]

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            result = client.list_file_resources()
            mock_handler.list_file_resources.assert_called_once()
            assert result == ["file1", "file2"]
            assert "context" in mock_handler.list_file_resources.call_args.kwargs


class TestMilvusClientExternalCollection:
    """Test external collection refresh APIs in MilvusClient."""

    def test_refresh_external_collection(self):
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.refresh_external_collection.return_value = 42

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            result = client.refresh_external_collection(collection_name="ext_coll")

            assert result == 42
            mock_handler.refresh_external_collection.assert_called_once_with(
                collection_name="ext_coll",
                timeout=None,
                context=ANY,
                external_source="",
                external_spec="",
            )

    def test_refresh_with_new_source(self):
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.refresh_external_collection.return_value = 43

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            result = client.refresh_external_collection(
                collection_name="ext_coll",
                external_source="s3://new-path",
                external_spec='{"format": "iceberg"}',
            )

            assert result == 43
            call_kwargs = mock_handler.refresh_external_collection.call_args[1]
            assert call_kwargs["external_source"] == "s3://new-path"
            assert call_kwargs["external_spec"] == '{"format": "iceberg"}'

    def test_get_refresh_progress(self):
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.get_refresh_external_collection_progress.return_value = (
            RefreshExternalCollectionJobInfo(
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
        )

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            result = client.get_refresh_external_collection_progress(job_id=42)

            assert result.job_id == 42
            assert result.state == "RefreshCompleted"
            assert result.progress == 100
            assert result.external_spec == '{"format":"parquet"}'
            mock_handler.get_refresh_external_collection_progress.assert_called_once_with(
                job_id=42, timeout=None, context=ANY
            )

    def test_list_refresh_jobs(self):
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.list_refresh_external_collection_jobs.return_value = [
            RefreshExternalCollectionJobInfo(
                job_id=1,
                collection_name="ext_coll",
                state="RefreshCompleted",
                progress=100,
                reason="",
                external_source="s3://a",
                start_time=1000,
                end_time=2000,
                external_spec='{"format":"parquet"}',
            ),
        ]

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            result = client.list_refresh_external_collection_jobs(collection_name="ext_coll")

            assert len(result) == 1
            assert result[0].job_id == 1
            assert result[0].external_spec == '{"format":"parquet"}'
            mock_handler.list_refresh_external_collection_jobs.assert_called_once_with(
                collection_name="ext_coll", timeout=None, context=ANY
            )

    def test_list_refresh_jobs_all(self):
        mock_handler = MagicMock()
        mock_handler.get_server_type.return_value = "milvus"
        mock_handler._wait_for_channel_ready = MagicMock()
        mock_handler.list_refresh_external_collection_jobs.return_value = []

        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=mock_handler):
            client = MilvusClient()
            result = client.list_refresh_external_collection_jobs()

            assert result == []
            call_kwargs = mock_handler.list_refresh_external_collection_jobs.call_args[1]
            assert call_kwargs["collection_name"] == ""


class TestGrpcHandlerGetReplicateInfo:
    """Tests for GrpcHandler.get_replicate_info response shaping (handler layer)."""

    @staticmethod
    def _checkpoint(cluster_id="primary", pchannel="ch0", tt=100):
        return common_pb2.ReplicateCheckpoint(
            cluster_id=cluster_id,
            pchannel=pchannel,
            message_id=common_pb2.MessageID(id="msg-x", WAL_name=common_pb2.WALName.Pulsar),
            time_tick=tt,
        )

    @staticmethod
    def _bare_handler(stub_response):
        """Construct a GrpcHandler without running __init__; attach a mocked stub."""
        from pymilvus.client.grpc_handler import GrpcHandler  # noqa: PLC0415

        h = GrpcHandler.__new__(GrpcHandler)
        h._stub = MagicMock()
        h._stub.GetReplicateInfo.return_value = stub_response
        return h

    def test_both_checkpoints_populated(self):
        resp = milvus_pb2.GetReplicateInfoResponse(
            checkpoint=self._checkpoint(tt=200),
            salvage_checkpoint=self._checkpoint(tt=150),
        )
        h = self._bare_handler(resp)

        result = h.get_replicate_info(source_cluster_id="src", target_pchannel="ch0")

        assert result == {
            "checkpoint": {
                "cluster_id": "primary",
                "pchannel": "ch0",
                "message_id": {"id": "msg-x", "wal_name": "Pulsar"},
                "time_tick": 200,
            },
            "salvage_checkpoint": {
                "cluster_id": "primary",
                "pchannel": "ch0",
                "message_id": {"id": "msg-x", "wal_name": "Pulsar"},
                "time_tick": 150,
            },
        }
        h._stub.GetReplicateInfo.assert_called_once()

    def test_both_checkpoints_unset(self):
        resp = milvus_pb2.GetReplicateInfoResponse()
        h = self._bare_handler(resp)

        result = h.get_replicate_info(source_cluster_id="src", target_pchannel="ch0")

        assert result == {"checkpoint": None, "salvage_checkpoint": None}

    def test_only_checkpoint_set(self):
        resp = milvus_pb2.GetReplicateInfoResponse(
            checkpoint=self._checkpoint(tt=300),
        )
        h = self._bare_handler(resp)

        result = h.get_replicate_info(source_cluster_id="src", target_pchannel="ch0")

        assert result["checkpoint"]["time_tick"] == 300
        assert result["salvage_checkpoint"] is None


class TestGrpcHandlerDumpMessages:
    """Tests for GrpcHandler.dump_messages stream shaping (handler layer)."""

    _START: ClassVar[dict] = {"id": "start-1", "wal_name": "Pulsar"}

    @staticmethod
    def _msg_resp(mid="m1", payload=b"p", props=None):
        return milvus_pb2.DumpMessagesResponse(
            message=common_pb2.ImmutableMessage(
                id=common_pb2.MessageID(id=mid, WAL_name=common_pb2.WALName.Pulsar),
                payload=payload,
                properties=props or {},
            )
        )

    @staticmethod
    def _bare_handler(responses):
        """Construct a GrpcHandler without running __init__; attach a mocked stub."""
        from pymilvus.client.grpc_handler import GrpcHandler  # noqa: PLC0415

        h = GrpcHandler.__new__(GrpcHandler)
        h._stub = MagicMock()
        h._stub.DumpMessages.return_value = iter(responses)
        return h

    def test_yields_message_dicts_in_order(self):
        h = self._bare_handler(
            [self._msg_resp("m1", b"p1", {"_t": "Insert"}), self._msg_resp("m2", b"p2")]
        )

        result = list(h.dump_messages(pchannel="ch0", start_message_id=self._START))

        assert result == [
            {
                "message_id": {"id": "m1", "wal_name": "Pulsar"},
                "payload": b"p1",
                "properties": {"_t": "Insert"},
            },
            {
                "message_id": {"id": "m2", "wal_name": "Pulsar"},
                "payload": b"p2",
                "properties": {},
            },
        ]
        h._stub.DumpMessages.assert_called_once()

    def test_error_status_raises_mid_stream(self):
        err = milvus_pb2.DumpMessagesResponse(
            status=common_pb2.Status(code=65535, reason="dump failed")
        )
        h = self._bare_handler([self._msg_resp("m1"), err])

        gen = h.dump_messages(pchannel="ch0", start_message_id=self._START)
        assert next(gen)["message_id"]["id"] == "m1"
        with pytest.raises(MilvusException, match="dump failed"):
            next(gen)

    def test_empty_stream_yields_nothing(self):
        h = self._bare_handler([])
        assert list(h.dump_messages(pchannel="ch0", start_message_id=self._START)) == []

    def test_param_error_raised_eagerly_not_lazily(self):
        h = self._bare_handler([])
        # Must raise at call time, before any iteration happens.
        with pytest.raises(ParamError):
            h.dump_messages(pchannel="", start_message_id=self._START)
        h._stub.DumpMessages.assert_not_called()

    def test_request_fields_forwarded(self):
        h = self._bare_handler([])
        list(
            h.dump_messages(
                pchannel="ch0",
                start_message_id=self._START,
                start_timetick=100,
                end_timetick=200,
            )
        )
        request = h._stub.DumpMessages.call_args[0][0]
        assert request.pchannel == "ch0"
        assert request.start_message_id.id == "start-1"
        assert request.start_timetick == 100
        assert request.end_timetick == 200
        assert h._stub.DumpMessages.call_args.kwargs["timeout"] is None
        assert "metadata" in h._stub.DumpMessages.call_args.kwargs

    def test_success_status_mid_stream_is_skipped(self):
        ok = milvus_pb2.DumpMessagesResponse(status=common_pb2.Status())
        h = self._bare_handler([self._msg_resp("m1"), ok, self._msg_resp("m2")])

        result = list(h.dump_messages(pchannel="ch0", start_message_id=self._START))

        assert [m["message_id"]["id"] for m in result] == ["m1", "m2"]

    def test_unset_oneof_raises(self):
        empty = milvus_pb2.DumpMessagesResponse()
        h = self._bare_handler([empty])

        gen = h.dump_messages(pchannel="ch0", start_message_id=self._START)
        with pytest.raises(MilvusException, match="oneof"):
            next(gen)


@pytest.mark.parametrize("condition", [None, {"field": "version", "op": "gt"}])
def test_milvus_client_conditional_result_indexes(condition):
    result = MagicMock(upsert_count=2, primary_keys=[42, 44], succ_index=[0, 2], cost=0)
    handler = _make_handler(upsert_rows=MagicMock(return_value=result))
    with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=handler):
        client = MilvusClient()
        response = client.upsert(
            "col", data=[{"id": 42}, {"id": 43}, {"id": 44}], write_condition=condition
        )
        assert response["ids"] == [42, 44]
        if condition is not None:
            assert response["succ_index"] == [0, 2]
        else:
            assert "succ_index" not in response
