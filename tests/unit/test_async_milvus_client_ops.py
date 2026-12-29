import asyncio
import inspect
from unittest.mock import ANY, AsyncMock, MagicMock, patch

import pytest
from pymilvus import DataType, SearchRequest
from pymilvus.client.types import LoadState
from pymilvus.exceptions import DataTypeNotMatchException, MilvusException, ParamError
from pymilvus.milvus_client.async_milvus_client import AsyncMilvusClient
from pymilvus.milvus_client.async_optimize_task import AsyncOptimizeTask
from pymilvus.milvus_client.optimize_task import OptimizeResult


def _make_client():
    client = AsyncMilvusClient()
    handler = AsyncMock()
    handler.get_server_type.return_value = "milvus"
    client._handler = handler
    return client, handler


class TestAsyncClientCreateCollection:
    @pytest.mark.asyncio
    async def test_fast_create_collection_int_id(self):
        client, handler = _make_client()
        with patch.object(client, "create_index"), patch.object(client, "load_collection"):
            await client._fast_create_collection("col", 128, id_type="int")
        handler.create_collection.assert_called_once()

    @pytest.mark.asyncio
    async def test_fast_create_collection_string_id(self):
        client, handler = _make_client()
        with patch.object(client, "create_index"), patch.object(client, "load_collection"):
            await client._fast_create_collection("col", 128, id_type="string")
        handler.create_collection.assert_called_once()

    @pytest.mark.asyncio
    async def test_fast_create_collection_varchar_max_length(self):
        client, handler = _make_client()
        with patch.object(client, "create_index"), patch.object(client, "load_collection"):
            await client._fast_create_collection("col", 128, id_type="string", max_length=256)
        handler.create_collection.assert_called_once()

    @pytest.mark.asyncio
    async def test_fast_create_collection_missing_dimension_raises(self):
        client, _ = _make_client()
        with pytest.raises(TypeError, match="dimension"):
            await client._fast_create_collection("col", None)

    @pytest.mark.asyncio
    async def test_create_collection_with_schema_no_index_params(self):
        client, handler = _make_client()
        schema = AsyncMilvusClient.create_schema()
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("vec", DataType.FLOAT_VECTOR, dim=4)
        await client._create_collection_with_schema("col", schema, index_params=None)
        handler.create_collection.assert_called_once()

    @pytest.mark.asyncio
    async def test_create_collection_with_schema_with_index_params(self):
        client, handler = _make_client()
        schema = AsyncMilvusClient.create_schema()
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("vec", DataType.FLOAT_VECTOR, dim=4)
        ip = AsyncMilvusClient.prepare_index_params("vec", index_type="FLAT", metric_type="L2")
        with patch.object(client, "create_index"), patch.object(client, "load_collection"):
            await client._create_collection_with_schema("col", schema, index_params=ip)
        handler.create_collection.assert_called_once()

    @pytest.mark.asyncio
    async def test_truncate_collection(self):
        client, handler = _make_client()
        await client.truncate_collection("col")
        handler.truncate_collection.assert_called_once()


class TestAsyncClientIndexOps:
    @pytest.mark.asyncio
    async def test_create_index_empty_raises(self):
        client, _ = _make_client()
        ip = AsyncMilvusClient.prepare_index_params()
        with pytest.raises(ParamError, match="empty"):
            await client.create_index("col", ip)

    @pytest.mark.asyncio
    async def test_create_index_iterates(self):
        client, handler = _make_client()
        ip = AsyncMilvusClient.prepare_index_params("vec", index_type="FLAT", metric_type="L2")
        await client.create_index("col", ip)
        handler.create_index.assert_called_once()

    @pytest.mark.asyncio
    async def test_alter_index_properties(self):
        client, handler = _make_client()
        await client.alter_index_properties("col", "idx", {"mmap.enabled": True})
        handler.alter_index_properties.assert_called_once()

    @pytest.mark.asyncio
    async def test_drop_index_properties(self):
        client, handler = _make_client()
        await client.drop_index_properties("col", "idx", ["mmap.enabled"])
        handler.drop_index_properties.assert_called_once()


class TestAsyncClientPartitionOps:
    @pytest.mark.asyncio
    async def test_load_partitions_str_converts(self):
        client, handler = _make_client()
        await client.load_partitions("col", "part1")
        args, _ = handler.load_partitions.call_args
        assert args[1] == ["part1"]

    @pytest.mark.asyncio
    async def test_release_partitions_str_converts(self):
        client, handler = _make_client()
        await client.release_partitions("col", "part1")
        handler.release_partitions.assert_called_once()


# Each tuple: (client_method, args, kwargs, handler_method)
_SIMPLE_ASYNC_DELEGATION_CASES = [
    # Collection management
    ("alter_collection_properties", ("col", {"key": "val"}), {}, "alter_collection_properties"),
    ("drop_collection_properties", ("col", ["key"]), {}, "drop_collection_properties"),
    (
        "alter_collection_field",
        ("col", "vec", {"mmap.enabled": True}),
        {},
        "alter_collection_field",
    ),
    ("drop_collection_function", ("col", "fn"), {}, "drop_collection_function"),
    ("drop_function_field", ("col", "fn"), {}, "alter_collection_schema"),
    ("add_collection_function", ("col", MagicMock()), {}, "add_collection_function"),
    ("alter_collection_function", ("col", "fn", MagicMock()), {}, "alter_collection_function"),
    # Server ops
    ("refresh_load", ("col",), {}, "refresh_load"),
    ("run_analyzer", ("hello world",), {}, "run_analyzer"),
    ("update_replicate_configuration", (), {"clusters": []}, "update_replicate_configuration"),
    ("get_replicate_configuration", (), {}, "get_replicate_configuration"),
    ("get_server_version", (), {}, "get_server_version"),
    ("describe_replica", ("col",), {}, "describe_replica"),
    ("describe_resource_group", ("rg1",), {}, "describe_resource_group"),
    # User/role ops
    ("update_password", ("user", "old", "new"), {}, "update_password"),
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
    ("alter_database_properties", ("mydb", {"key": "val"}), {}, "alter_database"),
    ("drop_database_properties", ("mydb", ["key"]), {}, "drop_database_properties"),
]


class TestAsyncClientSimpleDelegation:
    @pytest.mark.parametrize(
        "method,args,kwargs,handler_method",
        _SIMPLE_ASYNC_DELEGATION_CASES,
        ids=[c[0] for c in _SIMPLE_ASYNC_DELEGATION_CASES],
    )
    @pytest.mark.asyncio
    async def test_delegation(self, method, args, kwargs, handler_method):
        client, handler = _make_client()
        await getattr(client, method)(*args, **kwargs)
        getattr(handler, handler_method).assert_called_once()

    @pytest.mark.asyncio
    async def test_compact_target_size_over_signed_int64_mb_rejected_before_rpc(self):
        client, handler = _make_client()
        with pytest.raises(ParamError):
            await client.compact("col", target_size=1 << 63)
        handler.compact.assert_not_called()


class TestAsyncClientAliasAndServerOps:
    @pytest.mark.asyncio
    async def test_describe_alias(self):
        client, handler = _make_client()
        handler.describe_alias.return_value = {"alias": "a1"}
        await client.describe_alias("a1")
        handler.describe_alias.assert_called_once()

    @pytest.mark.asyncio
    async def test_list_aliases(self):
        client, handler = _make_client()
        handler.list_aliases.return_value = ["a1"]
        result = await client.list_aliases("col")
        assert "a1" in result

    @pytest.mark.asyncio
    async def test_using_database(self):
        client, handler = _make_client()
        handler.describe_database.return_value = {"db_name": "mydb"}
        await client.using_database("mydb")
        assert client._config.db_name == "mydb"

    @pytest.mark.asyncio
    async def test_list_resource_groups(self):
        client, handler = _make_client()
        handler.list_resource_groups.return_value = ["rg1"]
        assert "rg1" in await client.list_resource_groups()

    @pytest.mark.asyncio
    async def test_get_compaction_state(self):
        client, handler = _make_client()
        state = MagicMock()
        state.state_name = "Completed"
        handler.get_compaction_state.return_value = state
        assert await client.get_compaction_state(42) == "Completed"

    @pytest.mark.asyncio
    async def test_get_compaction_plans(self):
        client, handler = _make_client()
        handler.get_compaction_plans.return_value = MagicMock()
        await client.get_compaction_plans(42)
        handler.get_compaction_plans.assert_called_once()


class TestAsyncClientRBACOps:
    @pytest.mark.asyncio
    async def test_create_user_forwards_description_none(self):
        client, handler = _make_client()
        await client.create_user("alice", "pass", timeout=5)
        handler.create_user.assert_called_once()
        args, kwargs = handler.create_user.call_args
        assert args == ("alice", "pass")
        assert kwargs["description"] is None
        assert kwargs["timeout"] == 5

    @pytest.mark.asyncio
    async def test_describe_user_with_groups(self):
        client, handler = _make_client()
        role = MagicMock()
        role.role_name = "admin"
        item = MagicMock()
        item.roles = ["admin"]
        item.description = "owner account"
        group_info = MagicMock()
        group_info.groups = [item]
        res = MagicMock()
        res.results = [MagicMock()]
        handler.describe_user.return_value = res
        with patch("pymilvus.milvus_client.async_milvus_client.UserInfo") as mock_ui:
            mock_ui.return_value = group_info
            result = await client.describe_user("alice")
            assert result["user_name"] == "alice"
            assert result["description"] == "owner account"

    @pytest.mark.asyncio
    async def test_update_user_forwards_description(self):
        client, handler = _make_client()
        await client.update_user("alice", description="updated account", timeout=5)
        handler.update_user.assert_called_once()
        args, kwargs = handler.update_user.call_args
        assert args == ("alice",)
        assert kwargs["description"] == "updated account"
        assert kwargs["timeout"] == 5

    @pytest.mark.asyncio
    async def test_update_user_forwards_empty_description(self):
        client, handler = _make_client()
        await client.update_user("alice", description="", timeout=5)
        handler.update_user.assert_called_once()
        args, kwargs = handler.update_user.call_args
        assert args == ("alice",)
        assert kwargs["description"] == ""
        assert kwargs["timeout"] == 5

    @pytest.mark.asyncio
    async def test_update_user_requires_description(self):
        client, handler = _make_client()
        parameter = inspect.signature(AsyncMilvusClient.update_user).parameters["description"]
        assert parameter.default is inspect.Parameter.empty

        with pytest.raises(TypeError):
            client.update_user("alice")
        handler.update_user.assert_not_called()

    @pytest.mark.asyncio
    async def test_update_password_forwards_description(self):
        client, handler = _make_client()
        await client.update_password(
            "alice", "old", "new", description="updated account", timeout=5
        )
        handler.update_password.assert_called_once()
        args, kwargs = handler.update_password.call_args
        assert args == ("alice", "old", "new")
        assert kwargs["description"] == "updated account"
        assert kwargs["timeout"] == 5

    @pytest.mark.asyncio
    async def test_update_password_forwards_description_none(self):
        client, handler = _make_client()
        await client.update_password("alice", "old", "new", timeout=5)
        handler.update_password.assert_called_once()
        args, kwargs = handler.update_password.call_args
        assert args == ("alice", "old", "new")
        assert kwargs["description"] is None
        assert kwargs["timeout"] == 5

    @pytest.mark.asyncio
    async def test_describe_user_empty_results(self):
        client, handler = _make_client()
        res = MagicMock()
        res.results = []
        handler.describe_user.return_value = res
        assert await client.describe_user("alice") == {}

    @pytest.mark.asyncio
    async def test_describe_role(self):
        client, handler = _make_client()
        res = MagicMock()
        res.groups = []
        handler.select_grant_for_one_role.return_value = res
        result = await client.describe_role("admin")
        assert result["role"] == "admin"
        assert result["privileges"] == []

    @pytest.mark.asyncio
    async def test_create_role_forwards_description(self):
        client, handler = _make_client()
        await client.create_role("role", description="reader role")
        handler.create_role.assert_awaited_once_with(
            "role", description="reader role", timeout=None, context=ANY
        )

    @pytest.mark.asyncio
    async def test_alter_role_forwards_description(self):
        client, handler = _make_client()
        await client.alter_role("role", "updated reader role")
        handler.alter_role.assert_awaited_once_with(
            "role", "updated reader role", timeout=None, context=ANY
        )

    @pytest.mark.asyncio
    async def test_describe_role_includes_description_when_available(self):
        client, handler = _make_client()
        role_group = MagicMock()
        role_group.description = "reader role"
        role_info = MagicMock()
        role_info.groups = [role_group]
        grant_info = MagicMock()
        grant_info.groups = []
        handler.describe_role.return_value = MagicMock()
        handler.select_grant_for_one_role.return_value = grant_info

        with patch("pymilvus.milvus_client.async_milvus_client.RoleInfo") as mock_ri:
            mock_ri.return_value = role_info
            result = await client.describe_role("admin")

        assert result["role"] == "admin"
        assert result["description"] == "reader role"
        assert result["privileges"] == []

    @pytest.mark.asyncio
    async def test_list_roles(self):
        client, handler = _make_client()
        with patch("pymilvus.milvus_client.async_milvus_client.RoleInfo") as mock_ri:
            g = MagicMock()
            g.role_name = "admin"
            mock_ri.return_value = MagicMock(groups=[g])
            handler.list_roles.return_value = MagicMock()
            assert "admin" in await client.list_roles()

    @pytest.mark.asyncio
    async def test_list_privilege_groups(self):
        client, handler = _make_client()
        grp = MagicMock()
        grp.group_name = "grp1"
        priv = MagicMock()
        priv.name = "Insert"
        grp.privileges = [priv]
        handler.list_privilege_groups.return_value = [grp]
        result = await client.list_privilege_groups()
        assert len(result) == 1
        assert result[0]["privilege_group"] == "grp1"
        assert result[0]["privileges"] == ["Insert"]


class TestAsyncClientQueryBranches:
    @pytest.mark.asyncio
    async def test_query_filter_and_ids_raises(self):
        client, _ = _make_client()
        with pytest.raises(ParamError):
            await client.query("col", filter="id > 0", ids=[1, 2])

    @pytest.mark.asyncio
    async def test_query_non_string_filter_raises(self):
        client, _ = _make_client()
        with pytest.raises(DataTypeNotMatchException):
            await client.query("col", filter=123)

    @pytest.mark.asyncio
    async def test_query_ids_scalar_converts(self):
        client, handler = _make_client()
        schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        handler._get_schema.return_value = (schema, 100)
        handler.query.return_value = [{"id": 42}]
        assert await client.query("col", ids=42) == [{"id": 42}]

    @pytest.mark.asyncio
    async def test_get_empty_ids_returns_early(self):
        client, handler = _make_client()
        assert await client.get("col", ids=[]) == []
        handler.query.assert_not_called()

    @pytest.mark.asyncio
    async def test_get_scalar_id(self):
        client, handler = _make_client()
        schema = {"fields": [{"name": "id", "is_primary": True, "type": DataType.INT64}]}
        handler._get_schema.return_value = (schema, 100)
        handler.query.return_value = [{"id": 1}]
        await client.get("col", ids=1)
        handler.query.assert_called_once()

    @pytest.mark.asyncio
    async def test_delete_filter_non_str_raises(self):
        client, _ = _make_client()
        with pytest.raises(DataTypeNotMatchException):
            await client.delete("col", filter=123)

    @pytest.mark.asyncio
    async def test_delete_pks_kwarg_invalid_raises(self):
        client, _ = _make_client()
        with pytest.raises(TypeError):
            await client.delete("col", pks=3.14)

    @pytest.mark.asyncio
    async def test_upsert_exception_propagates(self):
        client, handler = _make_client()
        handler.upsert_rows.side_effect = RuntimeError("upsert failed")
        with pytest.raises(RuntimeError, match="upsert failed"):
            await client.upsert("col", [{"id": 1}])


class TestAsyncClientOptimize:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("timeout", [0, 0.001])
    async def test_wait_true_timeout_cleans_up_owned_task(self, timeout):
        client, _ = _make_client()
        tasks = []
        start = AsyncOptimizeTask.start

        def record_start(task):
            tasks.append(task)
            start(task)

        async def execute(**kwargs):
            await asyncio.Event().wait()

        with patch.object(AsyncOptimizeTask, "start", record_start), patch.object(
            client, "_execute_optimize", execute
        ):
            try:
                with pytest.raises(MilvusException, match="Timeout waiting"):
                    await client.optimize("col", wait=True, timeout=timeout)
                assert len(tasks) == 1
                assert tasks[0].done()
                assert tasks[0].cancelled()
            finally:
                for task in tasks:
                    task.cancel()
                    await asyncio.gather(task._task, return_exceptions=True)

    @pytest.mark.asyncio
    @pytest.mark.parametrize("timeout", [None, 10])
    async def test_wait_true_caller_cancellation_cleans_up_owned_task(self, timeout):
        client, _ = _make_client()
        started = asyncio.Event()
        tasks = []

        async def execute(task, **kwargs):
            tasks.append(task)
            started.set()
            await asyncio.Event().wait()

        with patch.object(client, "_execute_optimize", execute):
            waiter = asyncio.create_task(client.optimize("col", wait=True, timeout=timeout))
            await started.wait()
            try:
                waiter.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiter
                assert tasks[0].done()
                assert tasks[0].cancelled()
            finally:
                tasks[0].cancel()
                await asyncio.gather(waiter, tasks[0]._task, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_wait_timeout_preserves_optimization_and_other_waiter(self):
        client, handler = _make_client()
        compacting = asyncio.Event()
        finish_compaction = asyncio.Event()

        async def compaction_state(*args, **kwargs):
            compacting.set()
            await finish_compaction.wait()
            return MagicMock(state=2)

        handler.compact.return_value = 99
        handler.get_compaction_state.side_effect = compaction_state
        handler.get_load_state.return_value = LoadState.Loaded
        handler._get_schema.return_value = ({"fields": []}, 0)
        handler.list_indexes.return_value = []

        with patch.object(client, "refresh_load", new_callable=AsyncMock) as refresh_load:
            task = await client.optimize("col", wait=False)
            await compacting.wait()
            other_waiter = asyncio.create_task(task.result())
            await asyncio.sleep(0)
            try:
                with pytest.raises(MilvusException, match="Timeout waiting"):
                    await task.result(timeout=0)
                assert not task.done()
                assert not other_waiter.done()
                finish_compaction.set()
                result = await other_waiter
                assert result.status == "success"
                assert result.compaction_id == 99
                assert await task.result() is result
                handler.compact.assert_awaited_once()
                refresh_load.assert_awaited_once_with("col", timeout=None)
            finally:
                finish_compaction.set()
                await asyncio.gather(task._task, other_waiter, return_exceptions=True)

    @pytest.mark.asyncio
    async def test_is_collection_loaded_true(self):
        client, handler = _make_client()
        handler.get_load_state.return_value = LoadState.Loaded
        assert await client._is_collection_loaded("col") is True

    @pytest.mark.asyncio
    async def test_is_collection_loaded_false(self):
        client, handler = _make_client()
        handler.get_load_state.return_value = LoadState.NotLoad
        assert await client._is_collection_loaded("col") is False

    @pytest.mark.asyncio
    async def test_wait_for_indexes_empty_returns(self):
        client, handler = _make_client()
        task = MagicMock()
        await client._wait_for_indexes(task, "col", [])
        handler.wait_for_creating_index.assert_not_called()

    @pytest.mark.asyncio
    async def test_wait_for_indexes_calls_wait(self):
        client, handler = _make_client()
        task = MagicMock()
        task.check_cancelled = MagicMock()
        await client._wait_for_indexes(task, "col", ["vec_idx"])
        handler.wait_for_creating_index.assert_called_once()

    @pytest.mark.asyncio
    async def test_wait_for_compaction_completed(self):
        client, handler = _make_client()
        state = MagicMock()
        state.state = 2
        handler.get_compaction_state.return_value = state
        task = MagicMock()
        task.check_cancelled = MagicMock()
        await client._wait_for_compaction_with_cancel(task, 42)
        handler.get_compaction_state.assert_called_once()

    @pytest.mark.asyncio
    async def test_wait_for_compaction_failed_raises(self):
        client, handler = _make_client()
        state = MagicMock()
        state.state = 3
        handler.get_compaction_state.return_value = state
        task = MagicMock()
        task.check_cancelled = MagicMock()
        with pytest.raises(MilvusException, match="Compaction 42 failed"):
            await client._wait_for_compaction_with_cancel(task, 42)

    @pytest.mark.asyncio
    async def test_execute_optimize_success(self):
        client, handler = _make_client()
        handler.compact.return_value = 99
        state = MagicMock()
        state.state = 2
        handler.get_compaction_state.return_value = state
        handler.get_load_state.return_value = LoadState.NotLoad
        schema = {"fields": [{"name": "id", "type": DataType.INT64}]}
        handler._get_schema.return_value = (schema, 0)
        handler.list_indexes.return_value = []
        task = MagicMock()
        task.check_cancelled = MagicMock()
        task.set_progress = MagicMock()
        task.progress_history = MagicMock(return_value=[])
        task._target_size = None
        result = await client._execute_optimize(task, "col", None, None)
        assert result.collection_name == "col"

    @pytest.mark.asyncio
    async def test_optimize_wait_true(self):
        client, handler = _make_client()
        handler.compact.return_value = 99
        state = MagicMock()
        state.state = 2
        handler.get_compaction_state.return_value = state
        handler.get_load_state.return_value = LoadState.NotLoad
        schema = {"fields": [{"name": "id", "type": DataType.INT64}]}
        handler._get_schema.return_value = (schema, 0)
        handler.list_indexes.return_value = []
        result = await client.optimize("col", wait=True)
        assert isinstance(result, OptimizeResult)

    @pytest.mark.asyncio
    async def test_optimize_wait_false_returns_task(self):
        client, _handler = _make_client()
        with patch.object(client, "_execute_optimize", new_callable=AsyncMock) as mock_fn:
            mock_fn.return_value = MagicMock()
            task = await client.optimize("col", wait=False)
            assert isinstance(task, AsyncOptimizeTask)


class TestAsyncDQL:
    @pytest.mark.asyncio
    @pytest.mark.parametrize("use_session", [True, False])
    async def test_typed_search_forwards_call_options(self, use_session):
        client, handler = _make_client()
        caller = client.session("pinned") if use_session else client
        req = SearchRequest("col", data=["text"], db_name="archive")
        result = await caller.search(
            request=req,
            timeout=2.5,
            cluster_id="call",
            retry_times=2,
            client_request_id="cid",
            skip_rls=True,
            future_option="new",
        )
        assert result is handler.search_with_request.return_value
        handler.search_with_request.assert_awaited_once_with(
            req,
            timeout=2.5,
            context=ANY,
            cluster_id="pinned" if use_session else "call",
            retry_times=2,
            client_request_id="cid",
            skip_rls=True,
            future_option="new",
        )
        md = dict(handler.search_with_request.call_args.kwargs["context"].to_grpc_metadata())
        assert md["client-request-id"] == "cid"
        handler.search.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_invalid_requests_do_not_trigger_lazy_connection(self):
        client = AsyncMilvusClient()
        client._connect = AsyncMock()
        with pytest.raises(ParamError, match="ids"):
            await client.search(SearchRequest("col"))
        with pytest.raises(ParamError, match="ids"):
            await client.execute_dql([SearchRequest("col", ids=1, data=["text"])])
        with pytest.raises(ParamError, match="db_name"):
            await client.execute_dql([SearchRequest("col", ids=1)], db_name="other")
        client._connect.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_execute_dql_delegates(self):
        client, handler = _make_client()
        handler.execute_dql.return_value = []
        req = SearchRequest("col", ids=1)
        result = await client.execute_dql(
            [req], max_concurrency=3, timeout=2.0, client_request_id="cid"
        )
        assert result == []
        handler.execute_dql.assert_awaited_once_with(
            [req],
            max_concurrency=3,
            timeout=2.0,
            context=ANY,
            client_request_id="cid",
        )
        md = dict(handler.execute_dql.call_args.kwargs["context"].to_grpc_metadata())
        assert md["client-request-id"] == "cid"
