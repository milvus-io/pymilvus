import copy
import logging
import time
from functools import wraps
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, TypeVar, Union, overload

from pymilvus.client import type_info
from pymilvus.client.abstract import AnnSearchRequest, BaseRanker
from pymilvus.client.connection_manager import ConnectionConfig, ConnectionManager
from pymilvus.client.constants import (
    CLUSTER_ID,
    DEFAULT_CONSISTENCY_LEVEL,
    EXPLAIN,
    EXPLAIN_FORMAT,
    INDEX_HINT_STRICT,
    INDEX_HINTS,
)
from pymilvus.client.dql import DQLRequest, DQLResult
from pymilvus.client.iterator import QueryIterator, SearchIterator, SearchIteratorV2
from pymilvus.client.search_aggregation import SearchAggregation
from pymilvus.client.search_request import SearchRequest, extract_search_request
from pymilvus.client.search_result import Hit, Hits, SearchResult
from pymilvus.client.types import (
    _DEFAULT_RETAINED_SEGMENT_STATES,
    CancelRequestsResult,
    CompactionPlans,
    ExceptionsMessage,
    ExplainFormat,
    ExplainLevel,
    FunctionType,
    ListRunningRequestsResult,
    LoadedSegmentInfo,
    LoadState,
    OmitZeroDict,
    RefreshExternalCollectionJobInfo,
    ReplicaInfo,
    ResourceGroupConfig,
    RestoreSnapshotJobInfo,
    SegmentInfo,
    SegmentState,
    SnapshotInfo,
)
from pymilvus.client.utils import (
    convert_struct_fields_to_user_format,
    get_params,
)
from pymilvus.decorators import deprecated
from pymilvus.exceptions import (
    DataTypeNotMatchException,
    ErrorCode,
    MilvusException,
    ParamError,
    PrimaryKeyException,
    ServerVersionIncompatibleException,
)
from pymilvus.function_chain import FunctionChain
from pymilvus.orm.collection import CollectionSchema, Function, FunctionScore, Highlighter
from pymilvus.orm.constants import FIELDS, METRIC_TYPE, TYPE, UNLIMITED
from pymilvus.orm.schema import FieldSchema, StructFieldSchema
from pymilvus.orm.types import DataType

from .base import BaseMilvusClient
from .check import validate_param
from .index import IndexParam, IndexParams, extract_bound_index_param
from .optimize_task import OptimizeResult, OptimizeTask, ProgressStage, parse_target_size

T = TypeVar("T")
logger = logging.getLogger(__name__)


class MilvusClient(BaseMilvusClient):
    """The Milvus Client"""

    # pylint: disable=logging-too-many-args, too-many-instance-attributes

    def __init__(
        self,
        uri: str = "http://localhost:19530",
        user: str = "",
        password: str = "",
        db_name: str = "",
        token: str = "",
        timeout: Optional[float] = None,
        *,
        grpc_compression: Optional[str] = None,
        **kwargs,
    ) -> None:
        """A client for the common Milvus use case.

        This client attempts to hide away the complexity of using Pymilvus. In a lot ofcases what
        the user wants is a simple wrapper that supports adding data, deleting data, and searching.

        Args:
            uri (str, optional): The connection address to use to connect to the
                instance. Defaults to "http://localhost:19530". Another example:
                "https://username:password@in01-12a.aws-us-west-2.vectordb.zillizcloud.com:19538
                A local file path ending in ".db", such as "./milvus_demo.db",
                starts an embedded Milvus Lite instance and stores the database
                persistently in that file. The file is created if it does not
                exist; its parent directory must already exist. Install the
                optional dependency with `pip install 'pymilvus[milvus_lite]'`.
                Milvus Lite is not supported on Windows.
            grpc_compression (str, optional): Set to "gzip" to compress outgoing gRPC messages.
                Defaults to None.
            timeout (float, optional): What timeout to use for function calls. Defaults
                to None.
                Unit: second
        """
        # Build token from user/password if not provided
        final_token = token
        if not token and user and password:
            final_token = f"{user}:{password}"

        # Create config and get handler via ConnectionManager
        dedicated = kwargs.pop("dedicated", False)
        kwargs.pop("cluster_id", None)
        self._config = ConnectionConfig.from_uri(
            uri,
            token=final_token,
            db_name=db_name,
            grpc_compression=grpc_compression,
            **kwargs,
        )
        self._manager = ConnectionManager.get_instance()
        self._handler = self._manager.get_or_create(
            self._config,
            dedicated=dedicated,
            client=self,
            timeout=timeout,
        )

        # Legacy compatibility - store alias for _using attribute
        self._using = f"cm-{id(self._handler)}"

        self.is_self_hosted = bool(self.get_server_type() == "milvus")

    def session(self, cluster_id: str) -> "MilvusClientSession":
        """Create a lightweight client session pinned to a target cluster.

        Zilliz Cloud only.
        """
        validate_param("cluster_id", cluster_id, str)
        return MilvusClientSession(self, cluster_id)

    def create_collection(
        self,
        collection_name: str,
        dimension: Optional[int] = None,
        primary_field_name: str = "id",  # default is "id"
        id_type: str = "int",  # or "string",
        vector_field_name: str = "vector",  # default is  "vector"
        metric_type: str = "COSINE",
        auto_id: bool = False,
        timeout: Optional[float] = None,
        schema: Optional[CollectionSchema] = None,
        index_params: Optional[IndexParams] = None,
        **kwargs,
    ):
        if schema is None:
            return self._fast_create_collection(
                collection_name,
                dimension,
                primary_field_name=primary_field_name,
                id_type=id_type,
                vector_field_name=vector_field_name,
                metric_type=metric_type,
                auto_id=auto_id,
                timeout=timeout,
                **kwargs,
            )

        return self._create_collection_with_schema(
            collection_name, schema, index_params, timeout=timeout, **kwargs
        )

    def _fast_create_collection(
        self,
        collection_name: str,
        dimension: int,
        primary_field_name: str = "id",  # default is "id"
        id_type: Union[DataType, str] = DataType.INT64,  # or "string",
        vector_field_name: str = "vector",  # default is  "vector"
        metric_type: str = "COSINE",
        auto_id: bool = False,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        validate_param("dimension", dimension, int)

        if "enable_dynamic_field" not in kwargs:
            kwargs["enable_dynamic_field"] = True

        schema = self.create_schema(auto_id=auto_id, **kwargs)

        if id_type in ("int", DataType.INT64):
            pk_data_type = DataType.INT64
        elif id_type in ("string", "str", DataType.VARCHAR):
            pk_data_type = DataType.VARCHAR
        else:
            raise PrimaryKeyException(message=ExceptionsMessage.PrimaryFieldType)

        pk_args = {}
        if "max_length" in kwargs and pk_data_type == DataType.VARCHAR:
            pk_args["max_length"] = kwargs["max_length"]

        schema.add_field(primary_field_name, pk_data_type, is_primary=True, **pk_args)
        schema.add_field(vector_field_name, DataType.FLOAT_VECTOR, dim=dimension)
        schema.verify()

        conn = self._get_connection()
        if "consistency_level" not in kwargs:
            kwargs["consistency_level"] = DEFAULT_CONSISTENCY_LEVEL
        conn.create_collection(
            collection_name,
            schema,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

        index_params = IndexParams()
        index_params.add_index(vector_field_name, index_type="AUTOINDEX", metric_type=metric_type)
        self.create_index(collection_name, index_params, timeout=timeout)
        self.load_collection(collection_name, timeout=timeout)

    def create_index(
        self,
        collection_name: str,
        index_params: IndexParams,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        validate_param("collection_name", collection_name, str)
        validate_param("index_params", index_params, IndexParams)
        if len(index_params) == 0:
            raise ParamError(message="IndexParams is empty, no index can be created")

        for index_param in index_params:
            self._create_index(collection_name, index_param, timeout=timeout, **kwargs)

    def _create_index(
        self,
        collection_name: str,
        index_param: IndexParam,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.create_index(
            collection_name,
            index_param.field_name,
            index_param.get_index_configs(),
            timeout=timeout,
            index_name=index_param.index_name,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def insert(
        self,
        collection_name: str,
        data: Union[Dict, List[Dict]],
        timeout: Optional[float] = None,
        partition_name: Optional[str] = "",
        **kwargs,
    ) -> Dict:
        """Insert data into the collection.

        If the Milvus Client was initiated without an existing Collection, the first dict passed
        in will be used to initiate the collection.

        Args:
            data (List[Dict[str, any]]): A list of dicts to pass in. If list not provided, will
                cast to list.
            timeout (float, optional): The timeout to use, will override init timeout. Defaults
                to None.

        Raises:
            DataNotMatchException: If the data has missing fields an exception will be thrown.
            MilvusException: General Milvus error on insert.

        Returns:
            Dict: Number of rows that were inserted and the inserted primary key list.
        """
        # If no data provided, we cannot input anything
        if isinstance(data, dict):
            data = [data]

        msg = "wrong type of argument 'data',"
        msg += f"expected 'Dict' or list of 'Dict', got '{type(data).__name__}'"

        if not isinstance(data, list):
            raise TypeError(msg)

        if len(data) == 0:
            return {"insert_count": 0, "ids": []}

        conn = self._get_connection()
        # Insert into the collection.
        res = conn.insert_rows(
            collection_name,
            data,
            partition_name=partition_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )
        return OmitZeroDict(
            {
                "insert_count": res.insert_count,
                "ids": res.primary_keys,
                "cost": res.cost,
            }
        )

    def upsert(
        self,
        collection_name: str,
        data: Union[Dict, List[Dict]],
        timeout: Optional[float] = None,
        partition_name: Optional[str] = "",
        **kwargs,
    ) -> Dict:
        """Upsert data into the collection.

        Args:
            collection_name (str): Name of the collection to upsert into.
            data (List[Dict[str, any]]): A list of dicts to pass in. If list not provided, will
                cast to list.
            timeout (float, optional): The timeout to use, will override init timeout. Defaults
                to None.
            partition_name (str, optional): Name of the partition to upsert into.
            **kwargs (dict): Extra keyword arguments.

                * *partial_update* (bool, optional): Whether this is a partial update operation.
                    If True, only the specified fields will be updated while others remain unchanged
                    Default is False.
                * *write_condition* (dict, optional): Integer version comparison with
                    ``field``, explicit ``op`` (gt/gte), and ``on_missing`` (insert/skip/error).
                    Implies partial update. Only written rows appear in ids/succ_index.
                    Missing rows default to insert, which can recreate deleted or expired rows;
                    use on_missing="skip" or logical deletion to avoid this. GTE requires
                    REPLACE operations. Batches can partially commit. AutoID inserts are not
                    deduplicated across separate RPCs.
                * *field_ops* (Dict[str, Any], optional): Per-field partial-update operators that
                    describe how to merge the provided values against the existing rows. Each
                    value may be a :class:`~pymilvus.FieldOp` factory result (e.g.
                    ``FieldOp.array_append()``), a string alias (``"array_append"``,
                    ``"array_remove"``, ``"replace"``), or a
                    :class:`schema_pb2.FieldPartialUpdateOp` message. Any non-REPLACE op implies
                    partial_update=True. ``FieldOp.path_replace("[1][tags]")`` replaces
                    one struct child. Pass one struct element containing only ``tags``
                    in each operand row. ``FieldOp.path_replace("[1]")`` replaces the
                    whole element, requiring every non-nullable child. Omitted nullable
                    children become null. Other elements and children stay unchanged.

        Raises:
            DataNotMatchException: If the data has missing fields an exception will be thrown.
            MilvusException: General Milvus error on upsert.

        Returns:
            Dict: Number of rows that were upserted.
        """
        # If no data provided, we cannot input anything
        if isinstance(data, dict):
            data = [data]

        msg = "wrong type of argument 'data',"
        msg += f"expected 'Dict' or list of 'Dict', got '{type(data).__name__}'"

        if not isinstance(data, list):
            raise TypeError(msg)

        if len(data) == 0:
            return {
                "upsert_count": 0,
                "ids": [],
                **({"succ_index": []} if kwargs.get("write_condition") is not None else {}),
            }

        conn = self._get_connection()
        # Upsert into the collection.
        res = conn.upsert_rows(
            collection_name,
            data,
            partition_name=partition_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

        return OmitZeroDict(
            {
                "upsert_count": res.upsert_count,
                "cost": res.cost,
                # milvus server supports upsert on autoid=ture from v2.4.15
                # upsert on autoid=ture will return new ids for user
                "ids": res.primary_keys,
                **(
                    {"succ_index": res.succ_index}
                    if kwargs.get("write_condition") is not None
                    else {}
                ),
            }
        )

    def execute_dql(
        self,
        reqs: Sequence[DQLRequest[T]],
        *,
        max_concurrency: int = 0,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> List[DQLResult[T]]:
        """Execute an ordered batch of independent read-only DQL requests in a single RPC.

        Args:
            reqs (Sequence[DQLRequest[T]]): Non-empty ordered list of DQL requests constructed
                via ``SearchRequest(...)``. Each item may target a different database (via item
                ``db_name``) and collection.
            max_concurrency (int, optional): Maximum concurrent sub-requests executed on the
                server. ``0`` uses the server default. Defaults to ``0``.
            timeout (float, optional): Server-side shared execution budget in seconds
                (converted to non-negative whole milliseconds for ``ExecuteDQLRequest.timeout_ms``).
                ``None`` omits the budget. This budget is NOT applied as a gRPC transport deadline
                so completed items and per-item timeout statuses can still be delivered when the
                budget expires.
            **kwargs: Optional RPC control parameters (e.g., ``client_request_id``,
                ``retry_times``, ``retry_on_rate_limit``) and batch context parameters
                (e.g., ``cluster_id``, RLS parameters). Batch-level ``db_name`` is not accepted.

        Returns:
            List[DQLResult[T]]: Ordered list with the same length as ``reqs``.
                Each item exposes ``ok``, ``result``, ``error``, and ``unwrap()``.

        Raises:
            ParamError: If ``reqs`` is empty/invalid, batch-level ``db_name`` is passed,
                or batch/item parameters are invalid.
            MilvusException: If preparation fails or the outer ExecuteDQL call fails.

        Note:
            Only raw ``bytes`` vectors with ``anns_field`` specified and no explicit
            ``schema`` trigger ``DescribeCollection`` before ``ExecuteDQL``. For large
            multi-collection batches, prefer passing ``np.ndarray`` vectors or an
            explicit ``schema`` per request.
        """
        conn = self._get_connection()
        kwargs = self._with_cluster_id(kwargs)
        return conn.execute_dql(
            reqs,
            max_concurrency=max_concurrency,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def hybrid_search(
        self,
        collection_name: str,
        reqs: List[AnnSearchRequest],
        ranker: Optional[Union[BaseRanker, Function]] = None,
        limit: int = 10,
        output_fields: Optional[List[str]] = None,
        timeout: Optional[float] = None,
        partition_names: Optional[List[str]] = None,
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None,
        *,
        index_hints: Optional[Sequence[str]] = None,
        index_hint_strict: Optional[bool] = None,
        explain: Optional[Union[bool, str, ExplainLevel]] = None,
        explain_format: Optional[Union[str, ExplainFormat]] = None,
        **kwargs,
    ) -> List[List[dict]]:
        """Conducts multi vector similarity search with a rerank for rearrangement.

        Args:
            collection_name(``string``): The name of collection.
            reqs (``List[AnnSearchRequest]``): The vector search requests. Each request
                can provide its own ``function_chains``. Supported stages are
                determined by the server.
            ranker (``Union[BaseRanker, Function]``): The ranker. A Function ranker
                cannot be combined with per-request function chains.
            function_chains (``FunctionChain`` or ``List[FunctionChain]``, optional):
                Top-level fusion/reranking chain, separate from per-request chains.
                Mutually exclusive with ranker. Use an L2 chain starting with merge.
            limit (``int``): The max number of returned record, also known as `topk`.

            partition_names (``List[str]``, optional): The names of partitions to search on.
            output_fields (``List[str]``, optional):
                The name of fields to return in the search result.  Can only get scalar fields.
            round_decimal (``int``, optional):
                The specified number of decimal places of returned distance.
                Defaults to -1 means no round to returned distance.
            timeout (``float``, optional): A duration of time in seconds to allow for the RPC.
                If timeout is set to None, the client keeps waiting until the server
                responds or an error occurs.
            index_hints (Sequence[str], optional): Default scalar index names to prefer
                for sub-requests unless overridden on an individual ``AnnSearchRequest``
                (passing ``[]`` on a sub-request opts out). Ignored by servers without
                query-hint support.
            index_hint_strict (bool, optional): Whether missing or unusable hinted scalar
                indexes fail the request instead of falling back. Setting ``True`` without
                hints is rejected by servers with query-hint support; older servers
                silently ignore this parameter.
            explain (bool | str | ExplainLevel, optional): Request execution explain
                output attached to ``result.explain``. ``"detail"`` /
                ``ExplainLevel.DETAIL`` requires server support for detailed explain;
                servers without explain support return ``result.explain is None``.
            explain_format (str | ExplainFormat, optional): Output encoding for
                ``result.explain.text`` (``"text"`` or ``"json"``).
            **kwargs (``dict``): Optional search params

                * *offset* (``int``, optinal)
                    offset for pagination.

                * *consistency_level* (``str/int``, optional)
                    Which consistency level to use when searching in the collection.

                    Options of consistency level: Strong, Bounded, Eventually, Session, Customized.

                    Note: this parameter overwrites the same one specified when creating collection,
                    if no consistency level was specified, search will use the
                    consistency level when you create the collection.

        Returns:
            List[List[dict]]: A nested list of dicts containing the result data.

        Raises:
            MilvusException: If anything goes wrong
        """
        validate_param("collection_name", collection_name, str)
        conn = self._get_connection()
        kwargs = self._with_cluster_id(kwargs)
        if index_hints is not None:
            kwargs[INDEX_HINTS] = index_hints
        if index_hint_strict is not None:
            kwargs[INDEX_HINT_STRICT] = index_hint_strict
        if explain is not None:
            kwargs[EXPLAIN] = explain
        if explain_format is not None:
            kwargs[EXPLAIN_FORMAT] = explain_format
        return conn.hybrid_search(
            collection_name,
            reqs,
            ranker,
            limit=limit,
            partition_names=partition_names,
            output_fields=output_fields,
            timeout=timeout,
            function_chains=function_chains,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    # Keep query parameters in sync with SearchRequest (enforced by test_execute_dql.py).
    def _search_flat(
        self,
        collection_name: str,
        data: Optional[Union[List[list], list]] = None,
        filter: str = "",
        limit: int = 10,
        output_fields: Optional[List[str]] = None,
        search_params: Optional[dict] = None,
        timeout: Optional[float] = None,
        partition_names: Optional[List[str]] = None,
        anns_field: Optional[str] = None,
        ranker: Optional[Union[Function, FunctionScore]] = None,
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None,
        highlighter: Optional[Highlighter] = None,
        ids: Optional[Union[List[int], List[str], str, int]] = None,
        search_aggregation: Optional[SearchAggregation] = None,
        *,
        index_hints: Optional[Sequence[str]] = None,
        index_hint_strict: Optional[bool] = None,
        explain: Optional[Union[bool, str, ExplainLevel]] = None,
        explain_format: Optional[Union[str, ExplainFormat]] = None,
        **kwargs,
    ) -> List[List[dict]]:
        """Search a collection or execute a reusable SearchRequest.

        Pass ``search(request, timeout=...)`` to reuse the same request with
        ``execute_dql``. Set all query options on the request. The timeout here
        applies to the single search RPC. The flat form accepts the options below.

        Args:
            data (Optional[Union[List[list], list]]): The vector/vectors/embedding
                list to search.
            limit (int, optional): How many results to return per search. Defaults to 10.
            filter(str, optional): A filter to use for the search. Defaults to None.
            output_fields (List[str], optional): List of which field values to return. If None
                specified, only primary fields including distances will be returned.
            search_params (dict, optional): The search params to use for the search.
            ranker (Function, optional): The ranker to use for the search.
            function_chains (FunctionChain or List[FunctionChain], optional): Function chain or
                function chains to apply to ordinary search. Mutually exclusive with ranker.
            timeout (float, optional): Timeout to use, overides the client level assigned at init.
                Defaults to None.
            ids (Optional[Union[List[int], List[str], str, int]]): The ids to use for the search.
                Defaults to None.
            search_aggregation (SearchAggregation, optional): Hierarchical bucket aggregation spec.
                Mutually exclusive with group_by_field. When set, `limit` is ignored and the root
                SearchAggregation.size controls top-level bucket count.
            index_hints (Sequence[str], optional): Scalar index names to prefer during filter
                execution. Ignored by servers without query-hint support.
            index_hint_strict (bool, optional): Whether missing or unusable hinted scalar indexes
                fail the search instead of falling back. Setting ``True`` without hints is rejected
                by servers with query-hint support; older servers silently ignore this parameter.
            explain (bool | str | ExplainLevel, optional): Request execution explain output
                attached to ``result.explain``. ``"detail"`` / ``ExplainLevel.DETAIL`` requires
                server support for detailed explain; servers without explain support return
                ``result.explain is None``.
            explain_format (str | ExplainFormat, optional): Output encoding for
                ``result.explain.text`` (``"text"`` or ``"json"``).
        Raises:
            ValueError: The collection being searched doesnt exist. Need to insert data first.

        Returns:
            List[List[dict]]: A nested list of dicts containing the result data. Embeddings are
                not included in the result data.
        """
        validate_param("collection_name", collection_name, str)
        conn = self._get_connection()
        kwargs = self._with_cluster_id(kwargs)
        if index_hints is not None:
            kwargs[INDEX_HINTS] = index_hints
        if index_hint_strict is not None:
            kwargs[INDEX_HINT_STRICT] = index_hint_strict
        if explain is not None:
            kwargs[EXPLAIN] = explain
        if explain_format is not None:
            kwargs[EXPLAIN_FORMAT] = explain_format
        return conn.search(
            collection_name=collection_name,
            data=data,
            ids=ids,
            anns_field=anns_field or "",
            param=search_params or {},
            expression=filter,
            limit=limit,
            output_fields=output_fields,
            partition_names=partition_names,
            expr_params=kwargs.pop("filter_params", {}),
            timeout=timeout,
            ranker=ranker,
            function_chains=function_chains,
            highlighter=highlighter,
            search_aggregation=search_aggregation,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    @overload
    def search(
        self, request: SearchRequest, *, timeout: Optional[float] = None, **kwargs
    ) -> SearchResult: ...

    @overload
    def search(
        self,
        collection_name: str,
        data: Optional[Union[List[list], list]] = None,
        filter: str = "",
        limit: int = 10,
        output_fields: Optional[List[str]] = None,
        search_params: Optional[dict] = None,
        timeout: Optional[float] = None,
        partition_names: Optional[List[str]] = None,
        anns_field: Optional[str] = None,
        ranker: Optional[Union[Function, FunctionScore]] = None,
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None,
        highlighter: Optional[Highlighter] = None,
        ids: Optional[Union[List[int], List[str], str, int]] = None,
        search_aggregation: Optional[SearchAggregation] = None,
        *,
        index_hints: Optional[Sequence[str]] = None,
        index_hint_strict: Optional[bool] = None,
        explain: Optional[Union[bool, str, ExplainLevel]] = None,
        explain_format: Optional[Union[str, ExplainFormat]] = None,
        **kwargs,
    ) -> List[List[dict]]: ...

    @wraps(_search_flat, assigned=("__doc__", "__annotations__"))
    def search(self, *args, **kwargs):
        request = extract_search_request(args, kwargs)
        if request is None:
            return self._search_flat(*args, **kwargs)
        conn = self._get_connection()
        kwargs = self._with_cluster_id(kwargs)
        return conn.search_with_request(
            request,
            timeout=kwargs.pop("timeout", None),
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def grep(
        self,
        collection_name: str,
        text_field: str,
        args: str,
        filter: str = "",
        output_fields: Optional[List[str]] = None,
        limit: int = 100,
        offset: int = 0,
        timeout: Optional[float] = None,
        partition_names: Optional[List[str]] = None,
        *,
        match_field: str = "matches",
        **kwargs,
    ) -> List[dict]:
        """Match a text field using a QueryScan grep chain.

        Args:
            collection_name: Collection to query.
            text_field: VarChar/Text field to match.
            args: Raw rg-style arguments, for example ``-i -e 'timeout'``.
                Forwarded unchanged; the server validates flags and patterns.
            filter: Query expression selecting candidate documents.
            output_fields: Ordinary fields to return. Defaults to query's default projection.
            limit: Maximum number of matching documents to return, not matching lines.
            offset: Number of matching documents to skip.
            timeout: Timeout in seconds, forwarded to query.
            partition_names: Partitions to query.
            match_field: Result column for matching-line details. Must not collide
                with a collection or system field; use another name if necessary.
            **kwargs: Additional query options, including filter_params and
                consistency_level. function_chains is not accepted.

        Returns:
            Query rows with an additional match_field containing a list of objects
            with content, line_number, line_start_offset, starts and ends.
            ``line_number`` is one-based. ``line_start_offset`` is the zero-based
            UTF-8 byte offset of the line within the input field; spans are
            half-open UTF-8 byte offsets within that line. Add the line start
            offset to a span endpoint to obtain its field-relative offset. The
            query result is returned unchanged.

        Notes:
            Requires a server supporting QueryScan; older servers may ignore the
            chain. Supported rg flags are server-dependent. The initial server
            implementation excludes context flags such as -C, count, aggregation,
            GROUP BY, ORDER BY and query iterators.
        """
        chain = self._prepare_grep_chain(text_field, args, match_field, **kwargs)
        return self.query(
            collection_name=collection_name,
            filter=filter,
            output_fields=output_fields,
            limit=limit,
            offset=offset,
            timeout=timeout,
            partition_names=partition_names,
            function_chains=chain,
            **kwargs,
        )

    def query(
        self,
        collection_name: str,
        filter: str = "",
        output_fields: Optional[List[str]] = None,
        timeout: Optional[float] = None,
        ids: Optional[Union[List, str, int]] = None,
        partition_names: Optional[List[str]] = None,
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None,
        *,
        index_hints: Optional[Sequence[str]] = None,
        index_hint_strict: Optional[bool] = None,
        explain: Optional[Union[bool, str, ExplainLevel]] = None,
        explain_format: Optional[Union[str, ExplainFormat]] = None,
        **kwargs,
    ) -> List[dict]:
        """Query for entries in the Collection.

        Args:
            filter (str): The filter to use for the query.
            output_fields (List[str], optional): List of which field values to return. If None
                specified, all fields excluding vector field will be returned.
            partitions (List[str], optional): Which partitions to perform query. Defaults to None.
            timeout (float, optional): Timeout to use, overides the client level assigned at init.
                Defaults to None.

            function_chains (FunctionChain or List[FunctionChain], optional): At most one
                QUERY_SCAN chain. Requires server support; older servers may ignore it.
                Exported output_columns are returned alongside ordinary output_fields.
            index_hints (Sequence[str], optional): Scalar index names to prefer during query
                execution. Ignored by servers without query-hint support.
            index_hint_strict (bool, optional): Whether missing or unusable hinted scalar indexes
                fail the query instead of falling back. Setting ``True`` without hints is rejected
                by servers with query-hint support; older servers silently ignore this parameter.
            explain (bool | str | ExplainLevel, optional): Request execution explain output
                attached to ``result.explain``. ``"detail"`` / ``ExplainLevel.DETAIL`` requires
                server support for detailed explain; servers without explain support return
                ``result.explain is None``.
            explain_format (str | ExplainFormat, optional): Output encoding for
                ``result.explain.text`` (``"text"`` or ``"json"``).

        Raises:
            ValueError: Missing collection.

        Returns:
            List[dict]: A list of result dicts, vectors are not included.
        """
        if filter and not isinstance(filter, str):
            raise DataTypeNotMatchException(message=ExceptionsMessage.ExprType % type(filter))

        if filter and ids is not None:
            raise ParamError(message=ExceptionsMessage.AmbiguousQueryFilterParam)

        if isinstance(ids, (int, str)):
            ids = [ids]

        conn = self._get_connection()

        if ids:
            schema_dict, _ = conn._get_schema(
                collection_name,
                timeout=timeout,
                context=self._generate_call_context(**kwargs),
                **kwargs,
            )
            filter = self._pack_pks_expr(schema_dict, ids)

        if not output_fields:
            output_fields = ["*"]

        kwargs = self._with_cluster_id(kwargs)
        if index_hints is not None:
            kwargs[INDEX_HINTS] = index_hints
        if index_hint_strict is not None:
            kwargs[INDEX_HINT_STRICT] = index_hint_strict
        if explain is not None:
            kwargs[EXPLAIN] = explain
        if explain_format is not None:
            kwargs[EXPLAIN_FORMAT] = explain_format
        return conn.query(
            collection_name,
            expr=filter,
            output_fields=output_fields,
            partition_names=partition_names,
            timeout=timeout,
            function_chains=function_chains,
            expr_params=kwargs.pop("filter_params", {}),
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def query_iterator(
        self,
        collection_name: str,
        batch_size: Optional[int] = 1000,
        limit: Optional[int] = UNLIMITED,
        filter: Optional[str] = "",
        output_fields: Optional[List[str]] = None,
        partition_names: Optional[List[str]] = None,
        timeout: Optional[float] = None,
        *,
        index_hints: Optional[Sequence[str]] = None,
        index_hint_strict: Optional[bool] = None,
        **kwargs,
    ):
        """Return an iterator over batches of rows matching the filter.

        Keyword Args:
            index_hints (Sequence[str], optional): Scalar index names to prefer across
                iterator pages. Ignored by servers without query-hint support.
            index_hint_strict (bool, optional): Whether missing or unusable hinted scalar
                indexes fail the iterator instead of falling back. Setting ``True`` without
                hints is rejected by servers with query-hint support; older servers
                silently ignore this parameter.
        """
        if filter is not None and not isinstance(filter, str):
            raise DataTypeNotMatchException(message=ExceptionsMessage.ExprType % type(filter))

        conn = self._get_connection()
        context = self._generate_call_context(**kwargs)
        # set up schema for iterator from cache
        schema_dict, _ = conn._get_schema(
            collection_name,
            timeout=timeout,
            context=context,
            **kwargs,
        )

        kwargs = self._with_cluster_id(kwargs)
        if index_hints is not None:
            kwargs[INDEX_HINTS] = index_hints
        if index_hint_strict is not None:
            kwargs[INDEX_HINT_STRICT] = index_hint_strict
        return QueryIterator(
            handler=conn,
            context=context,
            collection_name=collection_name,
            batch_size=batch_size,
            limit=limit,
            expr=filter,
            output_fields=output_fields,
            partition_names=partition_names,
            schema=schema_dict,
            timeout=timeout,
            rpc_options=kwargs,
        )

    def search_iterator(
        self,
        collection_name: str,
        data: Union[List[list], list],
        batch_size: Optional[int] = 1000,
        filter: Optional[str] = None,
        limit: Optional[int] = UNLIMITED,
        output_fields: Optional[List[str]] = None,
        search_params: Optional[dict] = None,
        timeout: Optional[float] = None,
        partition_names: Optional[List[str]] = None,
        anns_field: Optional[str] = None,
        round_decimal: int = -1,
        *,
        external_filter_func: Optional[Callable[[Hits], Union[Hits, List[Hit]]]] = None,
        index_hints: Optional[Sequence[str]] = None,
        index_hint_strict: Optional[bool] = None,
        **kwargs,
    ) -> Union[SearchIteratorV2, SearchIterator]:
        """Creates an iterator for searching vectors in batches.

        This method returns an iterator that performs vector similarity search in batches,
        which is useful when dealing with large result sets. It automatically attempts to use
        Search Iterator V2 if supported by the server, otherwise falls back to V1.

        Args:
            collection_name (str): Name of the collection to search in.
            data (Union[List[list], list]): Vector data to search with. For V2, only single vector
                search is supported.
            batch_size (int, optional): Number of results to fetch per batch. Defaults to 1000.
                Must be between 1 and MAX_BATCH_SIZE.
            filter (str, optional): Filtering expression to filter the results. Defaults to None.
            limit (int, optional): Total number of results to return. Defaults to UNLIMITED.
                (Deprecated) This parameter is deprecated and will be removed in a future release.
            output_fields (List[str], optional): Fields to return in the results.
            search_params (dict, optional): Parameters for the search operation.
            timeout (float, optional): Timeout in seconds for each RPC call.
            partition_names (List[str], optional): Names of partitions to search in.
            anns_field (str, optional): Name of the vector field to search. Can be empty when
                there is only one vector field in the collection.
            round_decimal (int, optional): Number of decimal places for distance values.
                Defaults to -1 (no rounding).
            external_filter_func (Callable, optional): A client-side callback that filters each
                page of search hits. The callback receives Hits and returns Hits or a list of Hit
                objects. This argument is keyword-only and is supported by Search Iterator V2.
            index_hints (Sequence[str], optional): Scalar index names to prefer across
                iterator pages. Ignored by servers without query-hint support.
            index_hint_strict (bool, optional): Whether missing or unusable hinted scalar
                indexes fail the iterator instead of falling back. Setting ``True`` without
                hints is rejected by servers with query-hint support; older servers
                silently ignore this parameter.
            **kwargs: Additional arguments to pass to the search operation.

        Returns:
            SearchIterator: An iterator object that yields search results in batches.

        Raises:
            MilvusException: If the search operation fails.
            ParamError: If the input parameters are invalid (e.g., invalid batch_size or multiple
                vectors in data when using V2).

        Examples:
            >>> # Search with iterator
            >>> iterator = client.search_iterator(
            ...     collection_name="my_collection",
            ...     data=[[0.1, 0.2]],
            ...     batch_size=100
            ... )
        """

        conn = self._get_connection()
        kwargs = self._with_cluster_id(kwargs)
        if index_hints is not None:
            kwargs[INDEX_HINTS] = index_hints
        if index_hint_strict is not None:
            kwargs[INDEX_HINT_STRICT] = index_hint_strict
        context = self._generate_call_context(**kwargs)

        # compatibility logic, change this when support get version from server
        try:
            return SearchIteratorV2(
                handler=conn,
                context=context,
                collection_name=collection_name,
                data=data,
                batch_size=batch_size,
                limit=limit,
                filter=filter,
                output_fields=output_fields,
                search_params=search_params or {},
                timeout=timeout,
                partition_names=partition_names,
                anns_field=anns_field or "",
                round_decimal=round_decimal,
                external_filter_func=external_filter_func,
                rpc_options=kwargs,
            )
        except ServerVersionIncompatibleException:
            # for compatibility, return search_iterator V1
            logger.warning(ExceptionsMessage.SearchIteratorV2FallbackWarning)

        # following is the old code for search_iterator V1
        if filter is not None and not isinstance(filter, str):
            raise DataTypeNotMatchException(message=ExceptionsMessage.ExprType % type(filter))

        # set up schema for iterator from cache
        schema_dict, _ = conn._get_schema(
            collection_name,
            timeout=timeout,
            context=context,
            **kwargs,
        )
        # if anns_field is not provided
        # if only one vector field, use to search
        # if multiple vector fields, raise exception and abort
        if anns_field is None or anns_field == "":
            vec_field = None
            fields = schema_dict[FIELDS]
            vec_field_count = 0
            for field in fields:
                if type_info.is_vector_type(field[TYPE]):
                    vec_field_count += 1
                    vec_field = field
            if vec_field is None:
                raise MilvusException(
                    code=ErrorCode.UNEXPECTED_ERROR,
                    message="there should be at least one vector field in milvus collection",
                )
            if vec_field_count > 1:
                raise MilvusException(
                    code=ErrorCode.UNEXPECTED_ERROR,
                    message="must specify anns_field when there are more than one vector field",
                )
            anns_field = vec_field["name"]
            if anns_field is None or anns_field == "":
                raise MilvusException(
                    code=ErrorCode.UNEXPECTED_ERROR,
                    message=f"cannot get anns_field name for search iterator, got:{anns_field}",
                )
        # set up metrics type for search_iterator which is mandatory
        if search_params is None:
            search_params = {}
        if METRIC_TYPE not in search_params:
            indexes = conn.list_indexes(collection_name, context=context)
            for index in indexes:
                if anns_field == index.index_name:
                    params = index.params
                    for param in params:
                        if param.key == METRIC_TYPE:
                            search_params[METRIC_TYPE] = param.value
        if METRIC_TYPE not in search_params:
            raise MilvusException(
                ParamError, f"Cannot set up metrics type for anns_field:{anns_field}"
            )

        search_params["params"] = get_params(search_params)

        return SearchIterator(
            handler=conn,
            context=context,
            collection_name=collection_name,
            data=data,
            ann_field=anns_field,
            param=search_params,
            batch_size=batch_size,
            limit=limit,
            expr=filter,
            partition_names=partition_names,
            output_fields=output_fields,
            timeout=timeout,
            round_decimal=round_decimal,
            schema=schema_dict,
            rpc_options=kwargs,
        )

    def get(
        self,
        collection_name: str,
        ids: Union[list, str, int],
        output_fields: Optional[List[str]] = None,
        timeout: Optional[float] = None,
        partition_names: Optional[List[str]] = None,
        *,
        index_hints: Optional[Sequence[str]] = None,
        index_hint_strict: Optional[bool] = None,
        explain: Optional[Union[bool, str, ExplainLevel]] = None,
        explain_format: Optional[Union[str, ExplainFormat]] = None,
        **kwargs,
    ) -> List[dict]:
        """Grab the inserted vectors using the primary key from the Collection.

        Due to current implementations, grabbing a large amount of vectors is slow.

        Args:
            ids (str): The pk's to get vectors for. Depending on pk_field type it can be int or str
            or a list of either.
            timeout (float, optional): Timeout to use, overides the client level assigned at
                init. Defaults to None.
            index_hints (Sequence[str], optional): Scalar index names to prefer during query
                execution. Ignored by servers without query-hint support.
            index_hint_strict (bool, optional): Whether missing or unusable hinted scalar indexes
                fail the query instead of falling back. Setting ``True`` without hints is rejected
                by servers with query-hint support; older servers silently ignore this parameter.
            explain (bool | str | ExplainLevel, optional): Request execution explain output
                attached to ``result.explain``. ``"detail"`` / ``ExplainLevel.DETAIL`` requires
                server support for detailed explain; servers without explain support return
                ``result.explain is None``.
            explain_format (str | ExplainFormat, optional): Output encoding for
                ``result.explain.text`` (``"text"`` or ``"json"``).

        Raises:
            ValueError: Missing collection.

        Returns:
            List[dict]: A list of result dicts with keys {pk_field, vector_field}
        """
        if not isinstance(ids, list):
            ids = [ids]

        if len(ids) == 0:
            return []

        conn = self._get_connection()
        schema_dict, _ = conn._get_schema(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

        if not output_fields:
            output_fields = ["*"]

        expr = self._pack_pks_expr(schema_dict, ids)
        kwargs = self._with_cluster_id(kwargs)
        if index_hints is not None:
            kwargs[INDEX_HINTS] = index_hints
        if index_hint_strict is not None:
            kwargs[INDEX_HINT_STRICT] = index_hint_strict
        if explain is not None:
            kwargs[EXPLAIN] = explain
        if explain_format is not None:
            kwargs[EXPLAIN_FORMAT] = explain_format
        return conn.query(
            collection_name,
            expr=expr,
            output_fields=output_fields,
            partition_names=partition_names,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def delete(
        self,
        collection_name: str,
        ids: Optional[Union[list, str, int]] = None,
        timeout: Optional[float] = None,
        filter: Optional[str] = None,
        partition_name: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, int]:
        """Delete entries in the collection by their pk or by filter.

        Starting from version 2.3.2, Milvus no longer includes the primary keys in the result
        when processing the delete operation on expressions.
        This change is due to the large amount of data involved.
        The delete interface no longer returns any results.
        If no exceptions are thrown, it indicates a successful deletion.
        However, for backward compatibility, If the primary_keys returned from old
        Milvus(previous 2.3.2) is not empty, the list of primary keys is still returned.

        Args:
            ids (list, str, int, optional): The pk's to delete.
                Depending on pk_field type it can be int or str or a list of either.
                Default to None.
            filter(str, optional): A filter to use for the deletion. Defaults to none.
            timeout (int, optional): Timeout to use, overides the client level assigned at init.
                Defaults to None.

            Note: You need to passin either ids or filter, and they cannot be used at the same time.

        Returns:
            Dict: with key 'deleted_count' and value number of rows that were deleted.
        """
        pks = kwargs.get("pks", [])
        if isinstance(pks, (int, str)):
            pks = [pks]

        for pk in pks:
            if not isinstance(pk, (int, str)):
                msg = f"wrong type of argument pks, expect list, int or str, got '{type(pk).__name__}'"
                raise TypeError(msg)

        if ids is not None:
            if isinstance(ids, (int, str)):
                pks.append(ids)
            elif isinstance(ids, list):
                for id in ids:
                    if not isinstance(id, (int, str)):
                        msg = f"wrong type of argument ids, expect list, int or str, got '{type(id).__name__}'"
                        raise TypeError(msg)
                pks.extend(ids)
            else:
                msg = f"wrong type of argument ids, expect list, int or str, got '{type(ids).__name__}'"
                raise TypeError(msg)

        # validate ambiguous delete filter param before describe collection rpc
        if filter and len(pks) > 0:
            raise ParamError(message=ExceptionsMessage.AmbiguousDeleteFilterParam)

        expr = ""
        conn = self._get_connection()
        if len(pks) > 0:
            schema_dict, _ = conn._get_schema(
                collection_name,
                timeout=timeout,
                context=self._generate_call_context(**kwargs),
                **kwargs,
            )
            expr = self._pack_pks_expr(schema_dict, pks)
        else:
            if not isinstance(filter, str):
                raise DataTypeNotMatchException(message=ExceptionsMessage.ExprType % type(filter))
            expr = filter

        ret_pks = []
        res = conn.delete(
            collection_name=collection_name,
            expression=expr,
            partition_name=partition_name,
            expr_params=kwargs.pop("filter_params", {}),
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )
        if res.primary_keys:
            ret_pks.extend(res.primary_keys)

        # compatible with deletions that returns primary keys
        if ret_pks:
            return ret_pks

        return OmitZeroDict({"delete_count": res.delete_count, "cost": res.cost})

    def get_collection_stats(
        self, collection_name: str, timeout: Optional[float] = None, **kwargs
    ) -> Dict:
        conn = self._get_connection()
        stats = conn.get_collection_stats(
            collection_name, timeout=timeout, context=self._generate_call_context(**kwargs)
        )
        result = {stat.key: stat.value for stat in stats}
        if "row_count" in result:
            result["row_count"] = int(result["row_count"])
        return result

    def describe_collection(self, collection_name: str, timeout: Optional[float] = None, **kwargs):
        conn = self._get_connection()
        result = conn.describe_collection(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )
        # Convert internal struct_array_fields to user-friendly format
        if isinstance(result, dict) and "struct_array_fields" in result:
            converted_fields = convert_struct_fields_to_user_format(result["struct_array_fields"])
            result["fields"].extend(converted_fields)
            # Remove internal struct_array_fields from user-facing response
            result.pop("struct_array_fields")

        return result

    def has_collection(self, collection_name: str, timeout: Optional[float] = None, **kwargs):
        conn = self._get_connection()
        return conn.has_collection(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def list_collections(self, **kwargs):
        conn = self._get_connection()
        return conn.list_collections(context=self._generate_call_context(**kwargs), **kwargs)

    def drop_collection(self, collection_name: str, timeout: Optional[float] = None, **kwargs):
        """Delete the collection stored in this object"""
        conn = self._get_connection()
        conn.drop_collection(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def truncate_collection(self, collection_name: str, timeout: Optional[float] = None, **kwargs):
        conn = self._get_connection()
        conn.truncate_collection(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def rename_collection(
        self,
        old_name: str,
        new_name: str,
        target_db: Optional[str] = "",
        timeout: Optional[float] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.rename_collections(
            old_name,
            new_name,
            target_db,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def _create_collection_with_schema(
        self,
        collection_name: str,
        schema: CollectionSchema,
        index_params: IndexParams,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        schema.verify()

        conn = self._get_connection()
        if "consistency_level" not in kwargs:
            kwargs["consistency_level"] = DEFAULT_CONSISTENCY_LEVEL
        conn.create_collection(
            collection_name,
            schema,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

        if index_params:
            self.create_index(collection_name, index_params, timeout=timeout)
            self.load_collection(collection_name, timeout=timeout)

    def _get_connection(self):
        """Return the handler for this client."""
        if self._handler is None:
            raise MilvusException(message="should create connection first")
        return self._handler

    def close(self):
        """Close the client and release the connection."""
        if self._handler is None:
            return
        self._manager.release(self._handler, client=self)
        self._handler = None

    def load_collection(self, collection_name: str, timeout: Optional[float] = None, **kwargs):
        """Loads the collection."""
        conn = self._get_connection()
        conn.load_collection(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def release_collection(self, collection_name: str, timeout: Optional[float] = None, **kwargs):
        conn = self._get_connection()
        conn.release_collection(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def get_load_state(
        self,
        collection_name: str,
        partition_name: Optional[str] = "",
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Dict:
        conn = self._get_connection()
        partition_names = None
        if partition_name:
            partition_names = [partition_name]
        state = conn.get_load_state(
            collection_name,
            partition_names,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

        ret = {"state": state}
        if state == LoadState.Loading:
            progress = conn.get_loading_progress(
                collection_name,
                partition_names,
                timeout=timeout,
                context=self._generate_call_context(**kwargs),
            )
            ret["progress"] = progress

        return ret

    def refresh_load(self, collection_name: str, timeout: Optional[float] = None, **kwargs):
        kwargs.pop("_refresh", None)
        conn = self._get_connection()
        conn.load_collection(
            collection_name,
            timeout=timeout,
            _refresh=True,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def list_indexes(self, collection_name: str, field_name: Optional[str] = "", **kwargs):
        """List indexes in a collection.

        Args:
            collection_name (str): The name of the collection.
            field_name (str, optional): The name of the field. If omitted, indexes for all
                fields are returned. Defaults to "".

        Returns:
            List[str]: The names of the indexes.
        """
        conn = self._get_connection()
        indexes = conn.list_indexes(
            collection_name, context=self._generate_call_context(**kwargs), **kwargs
        )
        index_name_list = []
        for index in indexes:
            if not index:
                continue
            if not field_name or index.field_name == field_name:
                index_name_list.append(index.index_name)
        return index_name_list

    def drop_index(
        self, collection_name: str, index_name: str, timeout: Optional[float] = None, **kwargs
    ):
        conn = self._get_connection()
        conn.drop_index(
            collection_name,
            "",
            index_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def describe_index(
        self, collection_name: str, index_name: str, timeout: Optional[float] = None, **kwargs
    ) -> Dict:
        conn = self._get_connection()
        return conn.describe_index(
            collection_name,
            index_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def alter_index_properties(
        self,
        collection_name: str,
        index_name: str,
        properties: dict,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.alter_index_properties(
            collection_name,
            index_name,
            properties=properties,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def drop_index_properties(
        self,
        collection_name: str,
        index_name: str,
        property_keys: List[str],
        timeout: Optional[float] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.drop_index_properties(
            collection_name,
            index_name,
            property_keys=property_keys,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def alter_collection_properties(
        self, collection_name: str, properties: dict, timeout: Optional[float] = None, **kwargs
    ):
        conn = self._get_connection()
        conn.alter_collection_properties(
            collection_name,
            properties=properties,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def drop_collection_properties(
        self,
        collection_name: str,
        property_keys: List[str],
        timeout: Optional[float] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.drop_collection_properties(
            collection_name,
            property_keys=property_keys,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def alter_collection_field(
        self,
        collection_name: str,
        field_name: str,
        field_params: dict,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.alter_collection_field_properties(
            collection_name,
            field_name=field_name,
            field_params=field_params,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def add_collection_field(
        self,
        collection_name: str,
        field_name: str,
        data_type: DataType,
        desc: str = "",
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Add a new field to the collection.

        Use ``field_name="clips[lang]"`` to add a sub-field to an existing struct.
        Its type describes one struct element and requires ``nullable=True``.
        For an Array sub-field, ``max_capacity`` is the inner array capacity and
        ``element_nullable`` controls null scalar leaves. The outer capacity and
        row nullability follow the parent struct.

        Args:
            collection_name(``string``): The name of collection.
            name (str): The name of the field.
            dtype (DataType): The data type of the field.
            desc (str): The description of the field.
            timeout (``float``, optional): A duration of time in seconds to allow for the RPC.
                If timeout is set to None, the client keeps waiting until the server
                responds or an error occurs.
            **kwargs (``dict``): Optional field params
                nullable: bool, indicates field is nullable or not, shall be ``True`` for now
                default_value: default val for added field

        Raises:
            MilvusException: If anything goes wrong
        """
        if type_info.is_vector_type(data_type) and not kwargs.get("nullable", False):
            raise ParamError(
                message="Adding vector field to existing collection requires nullable=True"
            )
        field_schema = self.create_field_schema(field_name, data_type, desc, **kwargs)
        conn = self._get_connection()
        conn.add_collection_field(
            collection_name,
            field_schema,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def add_collection_struct_field(
        self,
        collection_name: str,
        field_name: str,
        struct_schema: StructFieldSchema,
        max_capacity: int,
        desc: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Add a new nullable struct field to the collection.

        ``external_field`` in kwargs overrides the template's source Struct
        column mapping. Child fields are matched by name within that column.
        """
        if not isinstance(struct_schema, StructFieldSchema):
            raise ParamError(message="struct_schema must be StructFieldSchema")
        if not kwargs.get("nullable", True):
            raise ParamError(
                message="Adding struct field to existing collection requires nullable=True"
            )

        struct_field_schema = copy.deepcopy(struct_schema)
        struct_field_schema.name = field_name
        struct_field_schema.max_capacity = max_capacity
        if "external_field" in kwargs:
            struct_field_schema.external_field = kwargs["external_field"]
        if desc is not None:
            struct_field_schema._description = desc
        struct_field_schema._nullable = True

        if "mmap_enabled" in kwargs:
            struct_field_schema._type_params["mmap_enabled"] = kwargs["mmap_enabled"]
        if "warmup" in kwargs:
            struct_field_schema._type_params["warmup"] = kwargs["warmup"]

        conn = self._get_connection()
        conn.add_collection_struct_field(
            collection_name,
            struct_field_schema,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    @deprecated(
        "MilvusClient.add_collection_function",
        replacement="MilvusClient.add_function_field",
        reason="is unsupported by Milvus 3.0 and later",
    )
    def add_collection_function(
        self, collection_name: str, function: Function, timeout: Optional[float] = None, **kwargs
    ):
        """Deprecated: Use add_function_field instead.

        Milvus 3.0 and later do not support adding a function separately. The replacement
        adds the function together with its output field and index.

        Args:
            collection_name(``string``): The name of collection.
            function(``Function``):  The function schema.
            timeout (``float``, optional): A duration of time in seconds to allow for the RPC.
                If timeout is set to None, the client keeps waiting until the server
                responds or an error occurs.
            **kwargs (``dict``): Optional field params

        Raises:
            MilvusException: If anything goes wrong
        """
        conn = self._get_connection()
        conn.add_collection_function(
            collection_name,
            function,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def alter_collection_function(
        self,
        collection_name: str,
        function_name: str,
        function: Function,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Alter a function in the collection.

        Args:
            collection_name(``string``): The name of collection.
            function_name(``string``): The function name that needs to be modified
            function(``Function``):  The function schema.
            timeout (``float``, optional): A duration of time in seconds to allow for the RPC.
                If timeout is set to None, the client keeps waiting until the server
                responds or an error occurs.
            **kwargs (``dict``): Optional field params

        Raises:
            MilvusException: If anything goes wrong
        """
        conn = self._get_connection()
        conn.alter_collection_function(
            collection_name,
            function_name,
            function,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    @deprecated(
        "MilvusClient.drop_collection_function",
        replacement="MilvusClient.drop_function_field",
        reason="is unsupported by Milvus 3.0 and later",
    )
    def drop_collection_function(
        self, collection_name: str, function_name: str, timeout: Optional[float] = None, **kwargs
    ):
        """Deprecated: Use drop_function_field instead.

        Milvus 3.0 and later do not support dropping a function separately. The replacement
        also removes the function's output field and its index.

        Args:
            collection_name(``string``): The name of collection.
            function_name(``string``): The function name that needs to be dropped
            timeout (``float``, optional): A duration of time in seconds to allow for the RPC.
                If timeout is set to None, the client keeps waiting until the server
                responds or an error occurs.
            **kwargs (``dict``): Optional field params

        Raises:
            MilvusException: If anything goes wrong
        """
        conn = self._get_connection()
        conn.drop_collection_function(
            collection_name,
            function_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def drop_function_field(
        self, collection_name: str, function_name: str, timeout: Optional[float] = None, **kwargs
    ):
        """Drop a function and its output field from the collection."""
        self._alter_collection_schema(
            collection_name=collection_name,
            drop_function_name=function_name,
            drop_function_output_fields=True,
            timeout=timeout,
            **kwargs,
        )

    def drop_collection_field(
        self,
        collection_name: str,
        field_name: str = "",
        field_id: int = 0,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Drop a field from the collection."""
        self._alter_collection_schema(
            collection_name=collection_name,
            drop_field_name=field_name,
            drop_field_id=field_id,
            timeout=timeout,
            **kwargs,
        )

    def _alter_collection_schema(
        self,
        collection_name: str,
        field_schema: Optional[FieldSchema] = None,
        func: Optional[Function] = None,
        timeout: Optional[float] = None,
        drop_field_name: Optional[str] = None,
        drop_field_id: Optional[int] = None,
        drop_function_name: Optional[str] = None,
        drop_function_output_fields: bool = False,
        index_name: str = "",
        index_extra_params: Optional[Dict] = None,
        **kwargs,
    ):
        """Alter collection schema supporting both Add and Drop operations.

        For Add operation: provide field_schema and func
        For Drop operation: provide either drop_field_name, drop_field_id, or drop_function_name

        Args:
            collection_name(``str``): The name of the collection.
            field_schema(``FieldSchema``, optional): Field schema to add.
            func(``Function``, optional): Function to add.
            timeout(``float``, optional): Timeout for the operation.
            drop_field_name(``str``, optional): Field name to drop.
            drop_field_id(``int``, optional): Field ID to drop.
            drop_function_name(``str``, optional): Function name to drop.
            **kwargs(``dict``): Additional keyword arguments.

        Raises:
            ParamError: If operation parameters are invalid.
            MilvusException: If the operation fails.
        """
        validate_param("collection_name", collection_name, str)
        conn = self._get_connection()

        is_drop = any(
            identifier is not None
            for identifier in (drop_field_name, drop_field_id, drop_function_name)
        )
        is_add = field_schema is not None or func is not None

        if is_drop and is_add:
            raise ParamError(
                message="Cannot perform both Add and Drop operations in a single request"
            )
        if not is_drop and not is_add:
            raise ParamError(
                message="Must specify either Add operation (field_schema/func) or Drop operation (drop_field_name/drop_field_id/drop_function_name)"
            )

        if is_add:
            if field_schema is None:
                raise ParamError(message="field_schema is required for Add operation")
            if func is None:
                raise ParamError(message="func is required for Add operation")

            conn.alter_collection_schema(
                collection_name=collection_name,
                field_schema=field_schema,
                func=func,
                timeout=timeout,
                index_name=index_name,
                index_extra_params=index_extra_params,
                context=self._generate_call_context(**kwargs),
                **kwargs,
            )
        else:
            valid_drop_identifiers = [
                drop_field_name is not None and drop_field_name != "",
                drop_field_id is not None and drop_field_id > 0,
                drop_function_name is not None and drop_function_name != "",
            ]
            if sum(valid_drop_identifiers) != 1:
                raise ParamError(
                    message="Must specify exactly one valid Drop identifier (drop_field_name/drop_field_id/drop_function_name)"
                )

            conn.alter_collection_schema(
                collection_name=collection_name,
                drop_field_name=drop_field_name,
                drop_field_id=drop_field_id,
                drop_function_name=drop_function_name,
                drop_function_output_fields=drop_function_output_fields,
                timeout=timeout,
                context=self._generate_call_context(**kwargs),
                **kwargs,
            )

    def add_function_field(
        self,
        collection_name: str,
        field_schema: FieldSchema,
        func: Function,
        index_params: IndexParams,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Add a function-backed field (e.g. BM25 sparse vector) to an existing collection.

        This is a high-level convenience wrapper that commits the schema change
        (new output field + function definition) together with the index meta bound
        to the new output field. The server creates the index meta atomically with
        the schema change, so backfill compaction is never blocked on a missing
        vector index. ``index_params`` must contain exactly one entry with an
        explicit ``index_type`` for the output field; the server rejects vector
        output fields without bound index params.

        Args:
            collection_name(``str``): Name of the collection to modify.
            field_schema(``FieldSchema``): Schema of the new output field produced by
                the function (e.g. a ``SPARSE_FLOAT_VECTOR`` field for BM25 or
                a ``BINARY_VECTOR`` field for MinHash).
            func(``Function``): Function definition that generates the output field
                (e.g. a ``FunctionType.BM25`` or ``FunctionType.MINHASH`` function).
            index_params(``IndexParams``): Index definition bound to the new output
                field, exactly one entry with an explicit ``index_type``
                (e.g. ``SPARSE_INVERTED_INDEX``/``BM25`` or ``MINHASH_LSH``/``MHJACCARD``).
            timeout(``float``, optional): Timeout in seconds for the schema-change RPC.
            **kwargs: Additional keyword arguments forwarded to the underlying calls.

        Raises:
            ParamError: If any required parameter is missing or invalid.
            MilvusException: If the schema change fails.
        """
        validate_param("collection_name", collection_name, str)
        validate_param("field_schema", field_schema, FieldSchema)
        validate_param("func", func, Function)

        supported_function_outputs = {
            FunctionType.BM25: DataType.SPARSE_FLOAT_VECTOR,
            FunctionType.MINHASH: DataType.BINARY_VECTOR,
        }
        expected_dtype = supported_function_outputs.get(func.type)
        if expected_dtype is None:
            raise ParamError(
                message=(
                    "add_function_field only supports FunctionType.BM25 with SPARSE_FLOAT_VECTOR "
                    f"or FunctionType.MINHASH with BINARY_VECTOR for now, got {func.type}"
                )
            )
        if field_schema.dtype != expected_dtype:
            raise ParamError(
                message=(
                    f"add_function_field requires {expected_dtype.name} output field for {func.type}, "
                    f"got {field_schema.dtype}"
                )
            )

        bound_index_name, bound_index_extra_params = extract_bound_index_param(
            field_schema.name, index_params
        )

        self._alter_collection_schema(
            collection_name=collection_name,
            field_schema=field_schema,
            func=func,
            timeout=timeout,
            index_name=bound_index_name,
            index_extra_params=bound_index_extra_params,
            **kwargs,
        )

    def create_partition(
        self, collection_name: str, partition_name: str, timeout: Optional[float] = None, **kwargs
    ):
        conn = self._get_connection()
        conn.create_partition(
            collection_name,
            partition_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def drop_partition(
        self, collection_name: str, partition_name: str, timeout: Optional[float] = None, **kwargs
    ):
        conn = self._get_connection()
        conn.drop_partition(
            collection_name,
            partition_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def has_partition(
        self, collection_name: str, partition_name: str, timeout: Optional[float] = None, **kwargs
    ) -> bool:
        conn = self._get_connection()
        return conn.has_partition(
            collection_name,
            partition_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def list_partitions(
        self, collection_name: str, timeout: Optional[float] = None, **kwargs
    ) -> List[str]:
        conn = self._get_connection()
        return conn.list_partitions(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def load_partitions(
        self,
        collection_name: str,
        partition_names: Union[str, List[str]],
        timeout: Optional[float] = None,
        **kwargs,
    ):
        if isinstance(partition_names, str):
            partition_names = [partition_names]

        conn = self._get_connection()
        conn.load_partitions(
            collection_name,
            partition_names,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def release_partitions(
        self,
        collection_name: str,
        partition_names: Union[str, List[str]],
        timeout: Optional[float] = None,
        **kwargs,
    ):
        if isinstance(partition_names, str):
            partition_names = [partition_names]
        conn = self._get_connection()
        conn.release_partitions(
            collection_name,
            partition_names,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def get_partition_stats(
        self, collection_name: str, partition_name: str, timeout: Optional[float] = None, **kwargs
    ) -> Dict:
        conn = self._get_connection()
        if not isinstance(partition_name, str):
            msg = f"wrong type of argument 'partition_name', str expected, got '{type(partition_name).__name__}'"
            raise TypeError(msg)
        ret = conn.get_partition_stats(
            collection_name,
            partition_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )
        result = {stat.key: stat.value for stat in ret}
        if "row_count" in result:
            result["row_count"] = int(result["row_count"])
        return result

    def create_user(
        self,
        user_name: str,
        password: str,
        timeout: Optional[float] = None,
        description: Optional[str] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        return conn.create_user(
            user_name,
            password,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            description=description,
            **kwargs,
        )

    def drop_user(self, user_name: str, timeout: Optional[float] = None, **kwargs):
        conn = self._get_connection()
        return conn.delete_user(
            user_name, timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def update_password(
        self,
        user_name: str,
        old_password: str,
        new_password: str,
        reset_connection: Optional[bool] = False,
        timeout: Optional[float] = None,
        description: Optional[str] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.update_password(
            user_name,
            old_password,
            new_password,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            description=description,
            **kwargs,
        )
        if reset_connection:
            conn._setup_authorization_interceptor(user_name, new_password, None)
            conn._setup_grpc_channel()

    def update_user(
        self,
        user_name: str,
        description: str,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.update_user(
            user_name,
            description=description,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def list_users(self, timeout: Optional[float] = None, **kwargs):
        conn = self._get_connection()
        return conn.list_usernames(
            timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def create_row_policy(
        self,
        collection_name: str,
        policy_name: str,
        policy_type: Union[str, int],
        actions: Union[str, int, List[Union[str, int]]],
        using_expr: str = "",
        check_expr: str = "",
        description: str = "",
        db_name: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Create a collection policy; an existing name is an error.

        Actions: query, query_iterator, search, search_iterator, hybrid_search,
        delete, insert, upsert. get uses the query action. policy_type accepts
        permissive or restrictive. Expressions are validated by Milvus.
        db_name defaults to this client's database.
        """
        conn = self._get_connection()
        conn.create_row_policy(
            self._config.db_name if db_name is None else db_name,
            collection_name,
            policy_name,
            policy_type,
            actions,
            using_expr=using_expr,
            check_expr=check_expr,
            description=description,
            timeout=timeout,
            context=self._generate_rls_call_context(db_name=db_name, **kwargs),
            **kwargs,
        )

    def update_row_policy(
        self,
        collection_name: str,
        policy_name: str,
        policy_type: Union[str, int],
        actions: Union[str, int, List[Union[str, int]]],
        using_expr: str = "",
        check_expr: str = "",
        description: str = "",
        db_name: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Replace the named policy definition, preserving its server-side identity.

        The policy must exist. All definition fields replace their old values;
        omitted expressions and description become empty strings.
        """
        conn = self._get_connection()
        conn.update_row_policy(
            self._config.db_name if db_name is None else db_name,
            collection_name,
            policy_name,
            policy_type,
            actions,
            using_expr=using_expr,
            check_expr=check_expr,
            description=description,
            timeout=timeout,
            context=self._generate_rls_call_context(db_name=db_name, **kwargs),
            **kwargs,
        )

    def drop_row_policy(
        self,
        collection_name: str,
        policy_name: str,
        db_name: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Drop a policy by name. Dropping a missing policy succeeds."""
        conn = self._get_connection()
        conn.drop_row_policy(
            self._config.db_name if db_name is None else db_name,
            collection_name,
            policy_name,
            timeout=timeout,
            context=self._generate_rls_call_context(db_name=db_name, **kwargs),
            **kwargs,
        )

    def list_row_policies(
        self,
        collection_name: str,
        db_name: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> List[Dict]:
        """Return policy definitions with protobuf enum names for type and actions."""
        conn = self._get_connection()
        return conn.list_row_policies(
            self._config.db_name if db_name is None else db_name,
            collection_name,
            timeout=timeout,
            context=self._generate_rls_call_context(db_name=db_name, **kwargs),
            **kwargs,
        )

    def set_rls_principal_tags(
        self,
        collection_name: str,
        principal_name: str,
        tags: Mapping[str, Any],
        db_name: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Incrementally upsert a non-empty mapping of principal tags.

        Values may be strings, finite numbers, or one-dimensional arrays of
        strings or numbers. Milvus checks homogeneity and numeric precision.
        Keys omitted from this call retain their values.
        """
        conn = self._get_connection()
        conn.set_rls_principal_tags(
            self._config.db_name if db_name is None else db_name,
            collection_name,
            principal_name,
            tags,
            timeout=timeout,
            context=self._generate_rls_call_context(db_name=db_name, **kwargs),
            **kwargs,
        )

    def get_rls_principal_tags(
        self,
        collection_name: str,
        principal_name: str,
        db_name: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        """Return decoded JSON tags, preserving integer, float and array values."""
        conn = self._get_connection()
        return conn.get_rls_principal_tags(
            self._config.db_name if db_name is None else db_name,
            collection_name,
            principal_name,
            timeout=timeout,
            context=self._generate_rls_call_context(db_name=db_name, **kwargs),
            **kwargs,
        )

    def list_rls_principals(
        self,
        collection_name: str,
        db_name: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> List[str]:
        """List application principal names with stored tags in the collection."""
        conn = self._get_connection()
        return conn.list_rls_principals(
            self._config.db_name if db_name is None else db_name,
            collection_name,
            timeout=timeout,
            context=self._generate_rls_call_context(db_name=db_name, **kwargs),
            **kwargs,
        )

    def delete_rls_principal_tags(
        self,
        collection_name: str,
        principal_name: str,
        tag_keys: Optional[List[str]] = None,
        db_name: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Delete selected tag keys, or all tags when tag_keys is None or empty."""
        conn = self._get_connection()
        conn.delete_rls_principal_tags(
            self._config.db_name if db_name is None else db_name,
            collection_name,
            principal_name,
            tag_keys=tag_keys,
            timeout=timeout,
            context=self._generate_rls_call_context(db_name=db_name, **kwargs),
            **kwargs,
        )

    def describe_user(self, user_name: str, timeout: Optional[float] = None, **kwargs):
        conn = self._get_connection()
        res = conn.select_one_user(
            user_name,
            True,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )
        if res.groups:
            item = res.groups[0]
            return {"user_name": user_name, "roles": item.roles, "description": item.description}
        return {}

    def grant_role(self, user_name: str, role_name: str, timeout: Optional[float] = None, **kwargs):
        conn = self._get_connection()
        conn.add_user_to_role(
            user_name,
            role_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def revoke_role(
        self, user_name: str, role_name: str, timeout: Optional[float] = None, **kwargs
    ):
        conn = self._get_connection()
        conn.remove_user_from_role(
            user_name,
            role_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def create_role(
        self, role_name: str, timeout: Optional[float] = None, description: str = "", **kwargs
    ):
        conn = self._get_connection()
        conn.create_role(
            role_name,
            timeout=timeout,
            description=description,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def alter_role(
        self, role_name: str, description: str, timeout: Optional[float] = None, **kwargs
    ):
        conn = self._get_connection()
        conn.alter_role(
            role_name,
            description,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def drop_role(
        self, role_name: str, force_drop: bool = False, timeout: Optional[float] = None, **kwargs
    ):
        conn = self._get_connection()
        conn.drop_role(
            role_name,
            force_drop=force_drop,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def describe_role(self, role_name: str, timeout: Optional[float] = None, **kwargs) -> Dict:
        conn = self._get_connection()
        db_name = kwargs.pop("db_name", "")
        context = self._generate_call_context(**kwargs)
        role_info = conn.select_one_role(
            role_name,
            False,
            timeout=timeout,
            context=context,
            **kwargs,
        )
        res = conn.select_grant_for_one_role(
            role_name,
            db_name,
            timeout=timeout,
            context=context,
            **kwargs,
        )
        ret = {}
        ret["role"] = role_name
        ret["description"] = role_info.groups[0].description if role_info.groups else ""
        ret["privileges"] = [dict(i) for i in res.groups]
        return ret

    def list_roles(self, timeout: Optional[float] = None, **kwargs):
        conn = self._get_connection()
        res = conn.select_all_role(
            False, timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

        groups = res.groups
        return [g.role_name for g in groups]

    def grant_privilege(
        self,
        role_name: str,
        object_type: str,
        privilege: str,
        object_name: str,
        db_name: Optional[str] = "",
        timeout: Optional[float] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.grant_privilege(
            role_name,
            object_type,
            object_name,
            privilege,
            db_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def revoke_privilege(
        self,
        role_name: str,
        object_type: str,
        privilege: str,
        object_name: str,
        db_name: Optional[str] = "",
        timeout: Optional[float] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.revoke_privilege(
            role_name,
            object_type,
            object_name,
            privilege,
            db_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def grant_privilege_v2(
        self,
        role_name: str,
        privilege: str,
        collection_name: str,
        db_name: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Grant a privilege or a privilege group to a role.

        Args:
            role_name (``str``): The name of the role.
            privilege (``str``): The privilege or privilege group to grant.
            collection_name (``str``): The name of the collection.
            db_name (``str``, optional): The name of the database. It will use default database
                if not specified.
            timeout (``float``, optional): An optional duration of time in seconds to allow
                for the RPC. When timeout is set to None, client waits until server response
                or error occur.

        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        conn.grant_privilege_v2(
            role_name,
            privilege,
            collection_name,
            db_name=db_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def revoke_privilege_v2(
        self,
        role_name: str,
        privilege: str,
        collection_name: str,
        db_name: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Revoke a privilege or a privilege group from a role.

        Args:
            role_name (``str``): The name of the role.
            privilege (``str``): The privilege or privilege group to revoke.
            collection_name (``str``): The name of the collection.
            db_name (``str``, optional): The name of the database. It will use default database
                if not specified.
            timeout (``float``, optional): An optional duration of time in seconds to allow
                for the RPC. When timeout is set to None, client waits until server response
                or error occur.

        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        conn.revoke_privilege_v2(
            role_name,
            privilege,
            collection_name,
            db_name=db_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def create_alias(
        self, collection_name: str, alias: str, timeout: Optional[float] = None, **kwargs
    ):
        conn = self._get_connection()
        conn.create_alias(
            collection_name,
            alias,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def drop_alias(self, alias: str, timeout: Optional[float] = None, **kwargs):
        conn = self._get_connection()
        conn.drop_alias(
            alias, timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def alter_alias(
        self, collection_name: str, alias: str, timeout: Optional[float] = None, **kwargs
    ):
        conn = self._get_connection()
        conn.alter_alias(
            collection_name,
            alias,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def describe_alias(self, alias: str, timeout: Optional[float] = None, **kwargs) -> Dict:
        conn = self._get_connection()
        return conn.describe_alias(
            alias, timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def list_aliases(
        self, collection_name: str = "", timeout: Optional[float] = None, **kwargs
    ) -> List[str]:
        conn = self._get_connection()
        return conn.list_aliases(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    @deprecated(
        "MilvusClient.using_database",
        replacement="MilvusClient.use_database",
        reason="is deprecated",
    )
    def using_database(self, db_name: str, **kwargs):
        self.use_database(db_name, **kwargs)

    def use_database(self, db_name: str, **kwargs):
        """Switch to a different database. Future operations will use this database.

        Args:
            db_name (str): The name of the database to switch to.
            **kwargs: Additional keyword arguments (e.g., timeout).

        Raises:
            MilvusException: If the database does not exist (error code 800).
        """

        self.describe_database(db_name, **kwargs)
        self._config.db_name = db_name

    def create_database(
        self,
        db_name: str,
        properties: Optional[dict] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        conn = self._get_connection()
        conn.create_database(
            db_name=db_name,
            properties=properties,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def drop_database(self, db_name: str, **kwargs):
        conn = self._get_connection()
        conn.drop_database(db_name, context=self._generate_call_context(**kwargs), **kwargs)

    def list_databases(self, timeout: Optional[float] = None, **kwargs) -> List[str]:
        conn = self._get_connection()
        return conn.list_database(
            timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def describe_database(self, db_name: str, **kwargs) -> dict:
        conn = self._get_connection()
        return conn.describe_database(
            db_name, context=self._generate_call_context(**kwargs), **kwargs
        )

    def alter_database_properties(self, db_name: str, properties: dict, **kwargs):
        conn = self._get_connection()
        conn.alter_database(
            db_name, properties, context=self._generate_call_context(**kwargs), **kwargs
        )

    def drop_database_properties(self, db_name: str, property_keys: List[str], **kwargs):
        conn = self._get_connection()
        conn.drop_database_properties(
            db_name, property_keys, context=self._generate_call_context(**kwargs), **kwargs
        )

    def flush(
        self,
        collection_name: str,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Seal all segments in the collection. Inserts after flushing will be written into
            new segments.

        Args:
            collection_name(``string``): The name of collection.
            timeout (float): an optional duration of time in seconds to allow for the RPC.
                If timeout is not set, the client keeps waiting until the server
                responds or an error occurs.

        Raises:
            MilvusException: If anything goes wrong.
        """
        validate_param("collection_name", collection_name, str)
        conn = self._get_connection()
        conn.flush(
            [collection_name],
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def compact(
        self,
        collection_name: str,
        is_clustering: Optional[bool] = False,
        is_l0: Optional[bool] = False,
        target_size: Optional[int] = None,
        target_size_unit: str = "mb",
        timeout: Optional[float] = None,
        **kwargs,
    ) -> int:
        """Compact merge the small segments in a collection

        Args:
            collection_name (str): The name of the collection to compact.
            is_clustering (``bool``, optional): Option to trigger clustering compaction.
            is_l0 (``bool``, optional): Option to trigger L0 compaction.
            target_size (``int``, optional): Target segment size after compaction. Must be a
                positive integer. The unit is specified by ``target_size_unit`` (default MB).
                If not provided, the server uses its default target size.
            target_size_unit (``str``, optional): Unit for ``target_size``. Supported values:
                ``"b"``, ``"kb"``, ``"mb"`` (default), ``"gb"``, ``"tb"``, ``"pb"``.
                The value is converted to MB before being sent to the server.
            timeout (``float``, optional): An optional duration of time in seconds to allow
                for the RPC. When timeout is set to None, client waits until server response
                or error occur.

        Raises:
            ParamError: If ``target_size`` is not an int or ``target_size_unit`` is invalid.
            MilvusException: If anything goes wrong.

        Returns:
            int: An integer represents the server's compaction job. You can use this job ID
            for subsequent state inquiries.
        """
        if target_size is not None:
            if not isinstance(target_size, int) or isinstance(target_size, bool):
                raise ParamError(
                    message=f"target_size must be an int, got {type(target_size).__name__}"
                )
            if target_size <= 0:
                raise ParamError(
                    message=f"target_size must be a positive integer, got {target_size}"
                )
            target_size = parse_target_size(f"{target_size}{target_size_unit}")

        conn = self._get_connection()
        return conn.compact(
            collection_name,
            is_clustering=is_clustering,
            is_l0=is_l0,
            target_size=target_size,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def get_compaction_state(
        self,
        job_id: int,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> str:
        """Get the state of compaction job

        Args:
            timeout (``float``, optional): An optional duration of time in seconds to allow
                for the RPC. When timeout is set to None, client waits until server response
                or error occur.

        Raises:
            MilvusException: If anything goes wrong.

        Returns:
            str: the state of this compaction job. Possible values are "UndefiedState", "Executing"
            and "Completed".
        """
        conn = self._get_connection()
        result = conn.get_compaction_state(
            job_id, timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )
        return result.state_name

    def get_server_version(
        self,
        timeout: Optional[float] = None,
        detail: bool = False,
        **kwargs,
    ) -> Union[str, Dict]:
        """Get the running server's version

        Args:
            timeout (``float``, optional): A duration of time in seconds to allow for the RPC.
                If timeout is set to None, the client keeps waiting until the server
                responds or an error occurs.
            detail (``bool``, optional): If True, return detailed server info including
                git commit, build time, etc. Defaults to False.

        Returns:
            str: A string represent the server's version when detail=False.
            dict: Detailed server info when detail=True, containing:
                - version: Version string (e.g., "2.6.6")
                - build_time: Build timestamp
                - git_commit: Git commit hash
                - go_version: Go version used to build
                - deploy_mode: Deployment mode (STANDALONE/CLUSTER)

        Raises:
            MilvusException: If anything goes wrong

        Example:
            >>> client.get_server_version()
            '2.6.6'
            >>> client.get_server_version(detail=True)
            {
                'version': '2.6.6',
                'build_time': 'Fri Jan 23 03:05:45 UTC 2026',
                'git_commit': 'cebbe1e4da',
                'go_version': 'go version go1.24.11 linux/amd64',
                'deploy_mode': 'STANDALONE'
            }
        """
        conn = self._get_connection()
        return conn.get_server_version(
            timeout=timeout, detail=detail, context=self._generate_call_context(**kwargs), **kwargs
        )

    def create_privilege_group(
        self,
        group_name: str,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Create a new privilege group.

        Args:
            group_name (``str``): The name of the privilege group.
            timeout (``float``, optional): An optional duration of time in seconds to allow
                for the RPC. When timeout is set to None, client waits until server response
                or error occur.

        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        conn.create_privilege_group(
            group_name, timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def drop_privilege_group(
        self,
        group_name: str,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Drop a privilege group.

        Args:
            group_name (``str``): The name of the privilege group.
            timeout (``float``, optional): An optional duration of time in seconds to allow
                for the RPC. When timeout is set to None, client waits until server response
                or error occur.

        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        conn.drop_privilege_group(
            group_name, timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def list_privilege_groups(
        self,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> List[Dict[str, str]]:
        """List all privilege groups.

        Args:
            timeout (``float``, optional): An optional duration of time in seconds to allow
                for the RPC. When timeout is set to None, client waits until server response
                or error occur.

        Returns:
            List[Dict[str, str]]: A list of privilege groups.

        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        res = conn.list_privilege_groups(
            timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )
        ret = []
        for g in res.groups:
            ret.append({"privilege_group": g.privilege_group, "privileges": g.privileges})
        return ret

    def add_privileges_to_group(
        self,
        group_name: str,
        privileges: List[str],
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Add privileges to a privilege group.

        Args:
            group_name (``str``): The name of the privilege group.
            privileges (``List[str]``): A list of privileges to be added to the group.
                Privileges should be the same type in a group otherwise it will raise an exception.
            timeout (``float``, optional): An optional duration of time in seconds to allow
                for the RPC. When timeout is set to None, client waits until server response
                or error occur.

        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        conn.add_privileges_to_group(
            group_name,
            privileges,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def remove_privileges_from_group(
        self,
        group_name: str,
        privileges: List[str],
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """Remove privileges from a privilege group.

        Args:
            group_name (``str``): The name of the privilege group.
            privileges (``List[str]``): A list of privileges to be removed from the group.
            timeout (``float``, optional): An optional duration of time in seconds to allow
                for the RPC. When timeout is set to None, client waits until server response
                or error occur.

        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        conn.remove_privileges_from_group(
            group_name,
            privileges,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def create_resource_group(self, name: str, timeout: Optional[float] = None, **kwargs):
        """Create a resource group
            It will success whether or not the resource group exists.

        Args:
            name: The name of the resource group.
        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        return conn.create_resource_group(
            name, timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def update_resource_groups(
        self,
        configs: Dict[str, ResourceGroupConfig],
        timeout: Optional[float] = None,
    ):
        """Update resource groups.
            This function updates the resource groups based on the provided configurations.

        Args:
            configs: A mapping of resource group names to their configurations.
            timeout: The timeout value in seconds. Defaults to None.
        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        return conn.update_resource_groups(configs, timeout, context=self._generate_call_context())

    def drop_resource_group(
        self,
        name: str,
        timeout: Optional[float] = None,
    ):
        """Drop a resource group
            It will success if the resource group is existed and empty, otherwise fail.

        Args:
            name: The name of the resource group.
            timeout: The timeout value in seconds. Defaults to None.
        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        return conn.drop_resource_group(name, timeout, context=self._generate_call_context())

    def describe_resource_group(self, name: str, timeout: Optional[float] = None):
        """Drop a resource group
            It will success if the resource group is existed and empty, otherwise fail.

        Args:
            name: The name of the resource group.
            timeout: The timeout value in seconds. Defaults to None.
        Returns:
            ResourceGroupInfo: The detail info of the resource group.
        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        return conn.describe_resource_group(name, timeout, context=self._generate_call_context())

    def list_running_requests(
        self,
        db_name: Optional[str] = None,
        collection_name: Optional[str] = None,
        user: Optional[str] = None,
        min_elapsed_ms: int = 0,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> ListRunningRequestsResult:
        """List the search, hybrid search and query requests the cluster is executing.

        The filters are combined with AND; a filter left as None (or 0) is no
        constraint, so ``db_name=None`` lists every database, not the client's
        current one. A caller without the ListRunningRequests privilege sees
        only their own requests.

        The call succeeds as long as one proxy answered. A proxy that did not
        answer, or that predates this feature during a rolling upgrade, is
        reported in ``node_results`` (and logged as a warning), and its
        requests are missing from ``requests``; ``complete`` is False then.

        Args:
            db_name (``str``, optional): Only requests on this database.
            collection_name (``str``, optional): Only requests on this collection.
            user (``str``, optional): Only requests issued by this user.
            min_elapsed_ms (``int``, optional): Only requests running at least this long.
            timeout (``float``, optional): A duration of time in seconds to allow for the RPC.
                If timeout is set to None, the client keeps waiting until the server
                responds or an error occurs.

        Returns:
            ListRunningRequestsResult: ``requests`` has one entry per request, whose
                ``request_id`` is the handle for ``cancel_requests``; ``node_results``
                has one entry per proxy.

        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        return conn.list_running_requests(
            db_name=db_name,
            collection_name=collection_name,
            user=user,
            min_elapsed_ms=min_elapsed_ms,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def cancel_requests(
        self,
        request_ids: Sequence[str],
        reason: str = "",
        user: Optional[str] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> CancelRequestsResult:
        """Cancel running requests by the ids ``list_running_requests`` reported.

        Cancellation is asynchronous: a canceled request stops at its next
        cancellation check, usually within milliseconds, and its client gets
        an error carrying ``reason``. Canceling an id twice is harmless.
        A caller without the CancelRequests privilege can cancel only their
        own requests.

        Args:
            request_ids (``List[str]``): Ids to cancel, as ``list_running_requests``
                returned them. Must not be empty.
            reason (``str``, optional): Free text recorded in the audit log and
                returned to the client whose request was canceled.
            user (``str``, optional): Only cancel requests issued by this user;
                ids of other users' requests are reported as not found.
            timeout (``float``, optional): A duration of time in seconds to allow for the RPC.
                If timeout is set to None, the client keeps waiting until the server
                responds or an error occurs.

        Returns:
            CancelRequestsResult: Every requested id is in exactly one of
                ``canceled``, ``not_found`` and ``undetermined``; the last holds ids a
                proxy that did not answer may still be running.

        Raises:
            ParamError: If ``request_ids`` is empty or not a list of str.
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        return conn.cancel_requests(
            request_ids,
            reason=reason,
            user=user,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def list_resource_groups(self, timeout: Optional[float] = None):
        """list all resource group names

        Args:
            timeout: The timeout value in seconds. Defaults to None.
        Returns:
            list[str]: all resource group names
        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        return conn.list_resource_groups(timeout, context=self._generate_call_context())

    def transfer_replica(
        self,
        source_group: str,
        target_group: str,
        collection_name: str,
        num_replicas: int,
        timeout: Optional[float] = None,
    ):
        """transfer num_replica from source resource group to target resource group

        Args:
            source_group: source resource group name
            target_group: target resource group name
            collection_name: collection name which replica belong to
            num_replicas: transfer replica num
            timeout: The timeout value in seconds. Defaults to None.

        Raises:
            MilvusException: If anything goes wrong.
        """
        conn = self._get_connection()
        return conn.transfer_replica(
            source_group,
            target_group,
            collection_name,
            num_replicas,
            timeout,
            context=self._generate_call_context(),
        )

    def describe_replica(
        self, collection_name: str, timeout: Optional[float] = None, **kwargs
    ) -> List[ReplicaInfo]:
        """Get the current loaded replica information

        Args:
            collection_name (``str``): The name of the given collection.
            timeout (``float``, optional): An optional duration of time in seconds to allow
                for the RPC. When timeout is set to None, client waits until server response
                or error occur.
        Returns:
            List[ReplicaInfo]: All the replica information.
        """
        conn = self._get_connection()
        return conn.describe_replica(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def run_analyzer(
        self,
        texts: Union[str, List[str]],
        analyzer_params: Optional[Union[str, Dict]] = None,
        with_hash: bool = False,
        with_detail: bool = False,
        collection_name: Optional[str] = None,
        field_name: Optional[str] = None,
        analyzer_names: Optional[Union[str, List[str]]] = None,
        timeout: Optional[float] = None,
    ):
        """Run analyzer. Return result tokens of analysis.
        Args:
            text(``str``,``List[str]``): The input text (string or string list).
            analyzer_params(``str``,``Dict``,``None``): The parameters of analyzer.
            timeout(``float``, optional): The timeout value in seconds. Defaults to None.
        Returns:
                (``List[str]``,``List[List[str]]``): The result tokens of analysis.
        """

        return self._get_connection().run_analyzer(
            texts,
            analyzer_params=analyzer_params,
            with_hash=with_hash,
            with_detail=with_detail,
            collection_name=collection_name,
            field_name=field_name,
            analyzer_names=analyzer_names,
            timeout=timeout,
            context=self._generate_call_context(),
        )

    def update_replicate_configuration(
        self,
        clusters: List[Dict],
        cross_cluster_topology: Optional[List[Dict]] = None,
        force_promote: bool = False,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """
        Update replication configuration across Milvus clusters.

        Args:
            clusters (List[Dict]): List of cluster configurations.
            Each dict should contain:
                - cluster_id (str): Unique identifier for the cluster
                - connection_param (Dict): Connection parameters with 'uri' and 'token'
                - pchannels (List[str], optional): Physical channels for the cluster

            cross_cluster_topology (List[Dict], optional): List of replication relationships.
            Each dict should contain:
                - source_cluster_id (str): ID of the source cluster
                - target_cluster_id (str): ID of the target cluster

            force_promote (bool, optional): If true, force promote the current secondary cluster
                to standalone primary. Used for disaster recovery when the primary is unavailable.

            timeout (float, optional): An optional duration of time in seconds to allow for the RPC
            **kwargs: Additional arguments

        Returns:
            Status: The status of the operation

        Raises:
            ParamError: If clusters is not provided
            MilvusException: If the operation fails

        Examples:
            client.update_replicate_configuration(
                clusters=[
                    {
                        "cluster_id": "source_cluster",
                        "connection_param": {
                            "uri": "http://source:19530",
                            "token": "source_token"
                        },
                        "pchannels": ["source_pchannel1", "source_pchannel2"]
                    },
                    {
                        "cluster_id": "target_cluster",
                        "connection_param": {
                            "uri": "http://target:19530",
                            "token": "target_token"
                        },
                        "pchannels": ["target_pchannel1", "target_pchannel2"]
                    }
                ],
                cross_cluster_topology=[
                    {
                        "source_cluster_id": "source_cluster",
                        "target_cluster_id": "target_cluster"
                    }
                ]
            )
        """

        return self._get_connection().update_replicate_configuration(
            clusters=clusters,
            cross_cluster_topology=cross_cluster_topology,
            force_promote=force_promote,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def get_replicate_configuration(
        self,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """
        Get replication configuration from Milvus.

        Args:
            timeout (float, optional): An optional duration of time in seconds to allow for the RPC
            **kwargs: Additional arguments

        Returns:
            ReplicateConfiguration: The current replication configuration

        Raises:
            MilvusException: If the operation fails
        """
        return self._get_connection().get_replicate_configuration(
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def get_replicate_info(
        self,
        source_cluster_id: str,
        target_pchannel: str,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """
        Get replication checkpoint state for a source cluster + source pchannel.

        Args:
            source_cluster_id (str): ID of the source cluster.
            target_pchannel (str): The SOURCE cluster's pchannel name. The proto
                field naming is historical and misleading; the value expected here
                is the pchannel belonging to source_cluster_id.
            timeout (float, optional): RPC timeout in seconds.

        Returns:
            dict: {
                "checkpoint": dict or None — current replication position,
                "salvage_checkpoint": dict or None — last-known position from a
                    prior force_promote (None when no force_promote occurred),
            }
            Each non-None checkpoint dict has keys: cluster_id (str), pchannel (str),
            message_id ({"id": str, "wal_name": str} or None), time_tick (int).

        Raises:
            ParamError: If source_cluster_id or target_pchannel is empty.
            MilvusException: If the RPC fails.

        Examples:
            client.get_replicate_info(
                source_cluster_id="primary",
                target_pchannel="by-dev-rootcoord-dml_0",
            )
        """
        return self._get_connection().get_replicate_info(
            source_cluster_id=source_cluster_id,
            target_pchannel=target_pchannel,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def dump_messages(
        self,
        pchannel: str,
        start_message_id: Dict,
        start_timetick: int = 0,
        end_timetick: int = 0,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        """
        Dump messages from a WAL range for data salvage (server-streaming RPC).

        Typically used after a force failover: call get_replicate_info() on the
        old primary to obtain the salvage_checkpoint, then dump the messages that
        were not yet synchronized to the new primary.

        Args:
            pchannel (str): Physical channel name to dump from.
            start_message_id (Dict): Start position in WAL, {"id": str, "wal_name": str}.
                Accepts get_replicate_info()["salvage_checkpoint"]["message_id"] directly.
            start_timetick (int, optional): Only dump messages with timetick >=
                start_timetick. 0 means no lower bound.
            end_timetick (int, optional): Only dump messages with timetick <=
                end_timetick. 0 means no limit — the server keeps streaming until
                the RPC is cancelled; combined with no timeout, iteration blocks
                indefinitely.
            timeout (float, optional): Timeout in seconds applied to the entire stream.

        Returns:
            Generator yielding one dict per message:
            {"message_id": {"id": str, "wal_name": str} or None,
             "payload": bytes, "properties": dict}.

        Raises:
            ParamError: If pchannel or start_message_id is missing/invalid (at call time).
            MilvusException: If the server reports an error (during iteration).

        Examples:
            info = client.get_replicate_info(
                source_cluster_id="primary",
                target_pchannel="by-dev-rootcoord-dml_0",
            )
            ckpt = info["salvage_checkpoint"]
            for msg in client.dump_messages(
                pchannel="by-dev-rootcoord-dml_0",
                start_message_id=ckpt["message_id"],
                start_timetick=ckpt["time_tick"],
                end_timetick=end_tt,
            ):
                print(msg["message_id"], len(msg["payload"]))
        """
        return self._get_connection().dump_messages(
            pchannel=pchannel,
            start_message_id=start_message_id,
            start_timetick=start_timetick,
            end_timetick=end_timetick,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def flush_all(self, timeout: Optional[float] = None, **kwargs) -> None:
        """Flush all collections.

        Args:
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.
        """
        self._get_connection().flush_all(
            timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def get_flush_all_state(self, timeout: Optional[float] = None, **kwargs) -> bool:
        """Get the flush all state.

        Args:
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Returns:
            bool: True if flush all operation is completed, False otherwise.
        """
        return self._get_connection().get_flush_all_state(
            timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def list_loaded_segments(
        self,
        collection_name: str,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> List[LoadedSegmentInfo]:
        """List loaded segments for a collection.

        Args:
            collection_name (str): The name of the collection.
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Returns:
            List[LoadedSegmentInfo]: A list of loaded segment information.
        """
        infos = self._get_connection().get_query_segment_info(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )
        return [
            LoadedSegmentInfo(
                segment_id=info.segmentID,
                collection_id=info.collectionID,
                collection_name=collection_name,
                num_rows=info.num_rows,
                is_sorted=info.is_sorted,
                state=info.state,
                level=info.level,
                storage_version=info.storage_version,
                partition_id=info.partitionID,
                index_name=info.index_name,
                index_id=info.indexID,
                node_ids=list(info.nodeIds),
                mem_size=info.mem_size,
            )
            for info in infos
        ]

    def list_persistent_segments(
        self,
        collection_name: str,
        timeout: Optional[float] = None,
        states: Optional[Sequence[SegmentState]] = None,
        **kwargs,
    ) -> List[SegmentInfo]:
        """List persistent segments for a collection.

        Args:
            collection_name (str): The name of the collection.
            states (Optional[Sequence[SegmentState]]): Segment states to include; when omitted,
                the server preserves the legacy persistent-state filter.
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Returns:
            List[SegmentInfo]: A list of persistent segment information.
        """
        infos = self._get_connection().get_persistent_segment_infos(
            collection_name,
            states=states,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )
        return [
            SegmentInfo(
                segment_id=info.segmentID,
                collection_id=info.collectionID,
                collection_name=collection_name,
                num_rows=info.num_rows,
                is_sorted=info.is_sorted,
                state=info.state,
                level=info.level,
                storage_version=info.storage_version,
                partition_id=info.partitionID,
                insert_channel=info.insert_channel,
                compaction_from=list(info.compaction_from),
            )
            for info in infos
        ]

    def list_segments(
        self,
        collection_name: str,
        states: Optional[Sequence[SegmentState]] = None,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> List[SegmentInfo]:
        """List collection segments still retained in the requested lifecycle states.

        Dropped segment metadata is subject to server-side garbage collection, so callers that
        need lineage history must poll and cache it during the retention window.
        """
        if states is None:
            states = _DEFAULT_RETAINED_SEGMENT_STATES
        return self.list_persistent_segments(
            collection_name,
            states=states,
            timeout=timeout,
            **kwargs,
        )

    def get_compaction_plans(
        self,
        job_id: int,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> CompactionPlans:
        """Get compaction plans for a specific job.

        Args:
            job_id (int): The ID of the compaction job.
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Returns:
            CompactionPlans: The compaction plans for the specified job.
        """
        return self._get_connection().get_compaction_plans(
            job_id, timeout=timeout, context=self._generate_call_context(**kwargs), **kwargs
        )

    def list_compaction_tasks(
        self,
        collection_name: str,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> CompactionPlans:
        """List all compaction tasks still retained for a collection.

        Terminal tasks are subject to server-side garbage collection and are not an audit log.
        """
        validate_param("collection_name", collection_name, str)
        return self._get_connection().get_compaction_tasks(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def _is_collection_loaded(self, collection_name: str, timeout: Optional[float] = None) -> bool:
        state_dict = self.get_load_state(collection_name, timeout=timeout)
        return state_dict.get("state") == LoadState.Loaded

    def _list_vector_indexes(
        self, collection_name: str, timeout: Optional[float] = None, **kwargs
    ) -> List[str]:
        schema_dict, _ = self._get_connection()._get_schema(
            collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )
        vector_fields = {
            field["name"]
            for field in schema_dict.get("fields", [])
            if type_info.is_vector_type(field.get("type"))
        }

        if not vector_fields:
            return []

        all_indexes = self.list_indexes(collection_name, **kwargs)
        vector_indexes = []
        for index_name in all_indexes:
            index_info = self.describe_index(collection_name, index_name, timeout=timeout, **kwargs)
            if index_info and index_info.get("field_name") in vector_fields:
                vector_indexes.append(index_name)

        return vector_indexes

    def _wait_for_indexes(
        self,
        task: OptimizeTask,
        collection_name: str,
        index_names: List[str],
        timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        if not index_names:
            return

        start = time.time()
        for index_name in index_names:
            task.check_cancelled()

            if timeout is not None:
                elapsed = time.time() - start
                if elapsed >= timeout:
                    raise MilvusException(
                        message=f"Timeout waiting for indexes to complete on collection {collection_name}"
                    )

            remaining_timeout = None if timeout is None else timeout - elapsed
            conn = self._get_connection()
            conn.wait_for_creating_index(
                collection_name,
                index_name,
                timeout=remaining_timeout,
                context=self._generate_call_context(**kwargs),
                **kwargs,
            )

    def _wait_for_compaction_with_cancel(
        self, task: OptimizeTask, compaction_id: int, timeout: Optional[float] = None, **kwargs
    ) -> None:
        start = time.time()
        conn = self._get_connection()
        while True:
            task.check_cancelled()

            if timeout is not None:
                elapsed = time.time() - start
                if elapsed >= timeout:
                    raise MilvusException(
                        message=f"Timeout waiting for compaction {compaction_id} to complete"
                    )
                remaining_timeout = timeout - elapsed
            else:
                remaining_timeout = None

            state = conn.get_compaction_state(
                compaction_id,
                timeout=remaining_timeout,
                context=self._generate_call_context(**kwargs),
                **kwargs,
            )
            if state.state == 2:
                break
            if state.state == 3:
                raise MilvusException(message=f"Compaction {compaction_id} failed")

            time.sleep(0.5)

    def optimize(
        self,
        collection_name: str,
        target_size: Optional[str] = None,
        wait: bool = True,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> Union[OptimizeResult, OptimizeTask]:
        """Optimize collection to adjust segment sizes for better query performance.

        WARNING: This is a Preview version feature for non-production use only (Benchmark, POC).

        This method performs the following operations:
        1. Waits for all indexes to complete building
        2. Triggers force merge compaction with optional target size
        3. Waits for compaction to complete
        4. Waits for index rebuild to complete
        5. Refreshes collection load if collection is loaded

        Args:
            collection_name (str): The name of the collection to optimize.
            target_size (Optional[str]): Target segment size. Format: '1000MB', '1GB', '1.2gb'.
                If not provided, uses system default.
            wait (bool): Whether to wait for optimization to complete. Defaults to True.
                If False, returns an OptimizeTask for async tracking.
            timeout (Optional[float]): Maximum time in seconds to wait for optimization.
                Only applies when wait=True.
            **kwargs: Additional arguments.

        Returns:
            Union[OptimizeResult, OptimizeTask]: If wait=True, returns OptimizeResult with:
                - status: "success"
                - collection_name: str
                - compaction_id: int
                - target_size: str or None
                - progress: list of progress stages completed
            If wait=False, returns OptimizeTask for progress tracking.

        Raises:
            ParamError: If collection_name is invalid or target_size format is incorrect.
            MilvusException: If index build fails, compaction fails, or timeout occurs.

        Examples:
            Synchronous usage:
            >>> client.optimize("my_collection", target_size="512MB")

            Asynchronous usage:
            >>> task = client.optimize("my_collection", target_size="512MB", wait=False)
            >>> while not task.done():
            ...     print(f"Progress: {task.progress()}")
            ...     time.sleep(1)
            >>> result = task.result()

            Cancelling a task:
            >>> task = client.optimize("my_collection", target_size="512MB", wait=False)
            >>> # ... do some work ...
            >>> if task.cancel():
            ...     print("Task cancelled successfully")
        """
        validate_param("collection_name", collection_name, str)

        task = OptimizeTask(
            collection_name=collection_name,
            target_size=target_size,
            task_timeout=timeout,
            execute_fn=self._execute_optimize,
            **kwargs,
        )
        task.start()

        if wait:
            return task.result(timeout=timeout)

        return task

    def _execute_optimize(
        self,
        task: OptimizeTask,
        collection_name: str,
        size_mb: Optional[int],
        timeout: Optional[float],
        **kwargs,
    ) -> OptimizeResult:
        start = time.time()

        def remaining_timeout() -> Optional[float]:
            if timeout is None:
                return None
            elapsed = time.time() - start
            return max(0, timeout - elapsed)

        task.check_cancelled()
        vector_indexes = self._list_vector_indexes(
            collection_name, timeout=remaining_timeout(), **kwargs
        )

        task.check_cancelled()
        task.set_progress(ProgressStage.WAITING_FOR_INDEXES)
        self._wait_for_indexes(
            task, collection_name, vector_indexes, timeout=remaining_timeout(), **kwargs
        )

        task.check_cancelled()
        task.set_progress(ProgressStage.COMPACTING)
        conn = self._get_connection()
        compaction_id = conn.compact(
            collection_name=collection_name,
            target_size=size_mb,
            timeout=remaining_timeout(),
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

        task.check_cancelled()
        task.set_progress(ProgressStage.WAITING_FOR_COMPACTION)
        self._wait_for_compaction_with_cancel(
            task, compaction_id, timeout=remaining_timeout(), **kwargs
        )

        task.check_cancelled()
        task.set_progress(ProgressStage.WAITING_FOR_INDEX_REBUILD)
        self._wait_for_indexes(
            task, collection_name, vector_indexes, timeout=remaining_timeout(), **kwargs
        )

        task.check_cancelled()
        if self._is_collection_loaded(collection_name, timeout=remaining_timeout()):
            task.set_progress(ProgressStage.REFRESHING_LOAD)
            self.refresh_load(collection_name, timeout=remaining_timeout(), **kwargs)

        return OptimizeResult(
            status="success",
            collection_name=collection_name,
            compaction_id=compaction_id,
            target_size=task._target_size,
            progress=task.progress_history(),
        )

    def create_snapshot(
        self,
        snapshot_name: str,
        collection_name: str,
        db_name: str = "",
        description: str = "",
        compaction_protection_seconds: int = 0,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        """Create a snapshot for a collection.

        Args:
            snapshot_name (str): The name of the snapshot. Must be unique.
            collection_name (str): The name of the collection to snapshot.
            description (str): Optional description for the snapshot.
            db_name (str): Optional database name (defaults to active db).
            compaction_protection_seconds (int): Duration in seconds during which the
                segments referenced by this snapshot are protected from compaction.
                0 = no protection (default).
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Raises:
            MilvusException: If the operation fails.

        Example:
            >>> from pymilvus import MilvusClient
            >>> client = MilvusClient(uri="http://localhost:19530")
            >>> # Recommended: flush before creating snapshot
            >>> client.flush(collection_name="my_collection")
            >>> client.create_snapshot(
            ...     snapshot_name="backup_20240101",
            ...     collection_name="my_collection",
            ...     description="Daily backup",
            ...     compaction_protection_seconds=3600,
            ... )
        """
        conn = self._get_connection()
        conn.create_snapshot(
            snapshot_name=snapshot_name,
            collection_name=collection_name,
            description=description,
            db_name=db_name,
            compaction_protection_seconds=compaction_protection_seconds,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def drop_snapshot(
        self,
        snapshot_name: str,
        collection_name: str,
        db_name: str = "",
        timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        """Delete a snapshot permanently.

        Args:
            snapshot_name (str): The name of the snapshot to drop.
            collection_name (str): The collection the snapshot belongs to
                (required for collection-level authorization).
            db_name (str): Optional database name (defaults to active db).
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Raises:
            MilvusException: If the operation fails.

        Example:
            >>> client.drop_snapshot(
            ...     snapshot_name="backup_20240101",
            ...     collection_name="my_collection",
            ... )
        """
        conn = self._get_connection()
        conn.drop_snapshot(
            snapshot_name=snapshot_name,
            collection_name=collection_name,
            db_name=db_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def list_snapshots(
        self,
        collection_name: str = "",
        db_name: str = "",
        timeout: Optional[float] = None,
        **kwargs,
    ) -> List[str]:
        """List existing snapshots.

        Args:
            collection_name (str): Optional collection name to filter snapshots.
                If empty, lists all snapshots.
            db_name (str): Optional database name (defaults to active db).
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Returns:
            List[str]: A list of snapshot names.

        Raises:
            MilvusException: If the operation fails.

        Example:
            >>> # List all snapshots for a collection
            >>> snapshots = client.list_snapshots(collection_name="my_collection")
            >>> print(snapshots)
            ['backup_20240101', 'backup_20240102']
        """
        conn = self._get_connection()
        return conn.list_snapshots(
            collection_name=collection_name,
            db_name=db_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def describe_snapshot(
        self,
        snapshot_name: str,
        collection_name: str,
        db_name: str = "",
        timeout: Optional[float] = None,
        **kwargs,
    ) -> SnapshotInfo:
        """Get detailed information about a specific snapshot.

        Args:
            snapshot_name (str): The name of the snapshot to describe.
            collection_name (str): The collection the snapshot belongs to
                (required for collection-level authorization).
            db_name (str): Optional database name (defaults to active db).
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Returns:
            SnapshotInfo: A dataclass containing snapshot information with the following fields:
                - name (str): The snapshot name
                - description (str): The snapshot description
                - collection_name (str): The collection name
                - partition_names (List[str]): List of partition names
                - create_ts (int): Creation timestamp
                - s3_location (str): S3 storage location

        Raises:
            MilvusException: If the operation fails.

        Example:
            >>> info = client.describe_snapshot(
            ...     snapshot_name="backup_20240101",
            ...     collection_name="my_collection",
            ... )
            >>> print(f"Snapshot: {info.name}")
            >>> print(f"Collection: {info.collection_name}")
            >>> print(f"Created: {info.create_ts}")
        """
        conn = self._get_connection()
        return conn.describe_snapshot(
            snapshot_name=snapshot_name,
            collection_name=collection_name,
            db_name=db_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def restore_snapshot(
        self,
        snapshot_name: str,
        source_collection_name: str,
        target_collection_name: str,
        source_db_name: str = "",
        target_db_name: str = "",
        timeout: Optional[float] = None,
        **kwargs,
    ) -> int:
        """Restore a snapshot to a new (possibly cross-db / cross-collection) collection.

        This operation is asynchronous and returns a job ID for tracking progress.
        Use get_restore_snapshot_state() to monitor the restore progress.

        Args:
            snapshot_name (str): The name of the snapshot to restore.
            target_collection_name (str): The collection the snapshot will be restored into.
                Validated server-side; an existing collection causes the restore job to fail.
            source_collection_name (str): The collection the snapshot belongs to.
                Required to uniquely identify the snapshot, since snapshot names are only
                unique within a collection and multiple collections may share the same name.
            target_db_name (str): Target database name (defaults to active db).
            source_db_name (str): Source database name (defaults to active db).
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Returns:
            int: The restore job ID for tracking progress.

        Raises:
            MilvusException: If the operation fails.

        Example:
            >>> job_id = client.restore_snapshot(
            ...     snapshot_name="backup_20240101",
            ...     target_collection_name="restored_collection",
            ...     source_collection_name="my_collection",
            ... )
            >>> print(f"Restore job ID: {job_id}")
        """
        conn = self._get_connection()
        return conn.restore_snapshot(
            snapshot_name=snapshot_name,
            target_collection_name=target_collection_name,
            source_collection_name=source_collection_name,
            target_db_name=target_db_name,
            source_db_name=source_db_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def get_restore_snapshot_state(
        self,
        job_id: int,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> RestoreSnapshotJobInfo:
        """Query the status and progress of a restore snapshot job.

        Args:
            job_id (int): The restore job ID returned from restore_snapshot().
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Returns:
            RestoreSnapshotJobInfo: A dataclass containing restore job information
                with the following fields:
                - job_id (int): The restore job ID
                - snapshot_name (str): The snapshot name being restored
                - db_name (str): The target database name
                - collection_name (str): The target collection name
                - state (str): Current state. Possible values:
                    - 'RestoreSnapshotNone'
                    - 'RestoreSnapshotPending'
                    - 'RestoreSnapshotExecuting'
                    - 'RestoreSnapshotCompleted'
                    - 'RestoreSnapshotFailed'
                - progress (int): Progress percentage (0-100)
                - reason (str): Error reason if failed
                - start_time (int): Start timestamp in milliseconds
                - time_cost (int): Time cost in milliseconds

        Example:
            >>> state = client.get_restore_snapshot_state(job_id=12345)
            >>> print(f"Job ID: {state.job_id}")
            >>> print(f"State: {state.state}")
            >>> print(f"Progress: {state.progress}%")
            >>> if state.state == 'RestoreSnapshotFailed':
            ...     print(f"Failure Reason: {state.reason}")
        """
        conn = self._get_connection()
        return conn.get_restore_snapshot_state(
            job_id=job_id,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def list_restore_snapshot_jobs(
        self,
        collection_name: str = "",
        db_name: str = "",
        timeout: Optional[float] = None,
        **kwargs,
    ) -> List[RestoreSnapshotJobInfo]:
        """List all restore snapshot jobs.

        Args:
            collection_name (str): Optional target collection name to filter jobs.
                Pass the name of the collection that was restored into (the target collection).
                If empty, lists all restore jobs.
            db_name (str): Optional database name (defaults to active db).
            timeout (Optional[float]): An optional duration of time in seconds to allow for the RPC.
            **kwargs: Additional arguments.

        Returns:
            List[RestoreSnapshotJobInfo]: A list of RestoreSnapshotJobInfo dataclasses.
                Each contains the same fields as get_restore_snapshot_state().

        Example:
            >>> # List all restore jobs
            >>> jobs = client.list_restore_snapshot_jobs()
            >>> for job in jobs:
            ...     print(f"Job {job.job_id}: {job.snapshot_name} - {job.progress}%")
            >>>
            >>> # List restore jobs for a specific target collection
            >>> jobs = client.list_restore_snapshot_jobs(collection_name="my_collection")
        """
        conn = self._get_connection()
        return conn.list_restore_snapshot_jobs(
            collection_name=collection_name,
            db_name=db_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def pin_snapshot_data(
        self,
        snapshot_name: str,
        collection_name: str,
        db_name: str = "",
        ttl_seconds: int = 0,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> int:
        """Pin snapshot data to prevent GC while copying out (e.g. during backup).

        Args:
            snapshot_name (str): The name of the snapshot to pin.
            collection_name (str): The collection the snapshot belongs to.
            db_name (str): Optional database name.
            ttl_seconds (int): Pin TTL in seconds. 0 uses the server default.
            timeout (Optional[float]): Optional RPC timeout in seconds.
            **kwargs: Additional arguments.

        Returns:
            int: The pin_id. Pass this to ``unpin_snapshot_data`` to release the pin.

        Example:
            >>> pin_id = client.pin_snapshot_data(
            ...     snapshot_name="backup_20240101",
            ...     collection_name="my_collection",
            ...     ttl_seconds=3600,
            ... )
            >>> # ... copy snapshot data out ...
            >>> client.unpin_snapshot_data(pin_id=pin_id)
        """
        conn = self._get_connection()
        return conn.pin_snapshot_data(
            snapshot_name=snapshot_name,
            collection_name=collection_name,
            db_name=db_name,
            ttl_seconds=ttl_seconds,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def unpin_snapshot_data(
        self,
        pin_id: int,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> None:
        """Release a pin created by ``pin_snapshot_data``.

        Args:
            pin_id (int): The pin_id returned by ``pin_snapshot_data``.
            timeout (Optional[float]): Optional RPC timeout in seconds.
            **kwargs: Additional arguments.
        """
        conn = self._get_connection()
        conn.unpin_snapshot_data(
            pin_id=pin_id,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def add_file_resource(
        self,
        name: str,
        path: str,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        return self._get_connection().add_file_resource(
            name=name,
            path=path,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def remove_file_resource(
        self,
        name: str,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        return self._get_connection().remove_file_resource(
            name=name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def list_file_resources(
        self,
        timeout: Optional[float] = None,
        **kwargs,
    ):
        return self._get_connection().list_file_resources(
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def refresh_external_collection(
        self,
        collection_name: str,
        external_source: str = "",
        external_spec: str = "",
        timeout: Optional[float] = None,
        **kwargs,
    ) -> int:
        """Trigger a data refresh for an external collection.

        Args:
            collection_name: The external collection to refresh.
            external_source: Optional new external data source path.
            external_spec: Optional new external spec configuration.
            timeout: RPC timeout in seconds.

        Returns:
            int: A job_id for tracking the refresh progress.
        """
        conn = self._get_connection()
        return conn.refresh_external_collection(
            collection_name=collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            external_source=external_source,
            external_spec=external_spec,
            **kwargs,
        )

    def get_refresh_external_collection_progress(
        self,
        job_id: int,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> RefreshExternalCollectionJobInfo:
        """Get the progress of an external collection refresh job.

        Args:
            job_id: The job ID returned by refresh_external_collection().
            timeout: RPC timeout in seconds.

        Returns:
            RefreshExternalCollectionJobInfo with job_id, collection_name,
            state, progress, reason, external_source, start_time, end_time.
        """
        conn = self._get_connection()
        return conn.get_refresh_external_collection_progress(
            job_id=job_id,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )

    def list_refresh_external_collection_jobs(
        self,
        collection_name: str = "",
        timeout: Optional[float] = None,
        **kwargs,
    ) -> List:
        """List external collection refresh jobs.

        Args:
            collection_name: Optional filter by collection name. Empty lists all.
            timeout: RPC timeout in seconds.

        Returns:
            List of RefreshExternalCollectionJobInfo.
        """
        conn = self._get_connection()
        return conn.list_refresh_external_collection_jobs(
            collection_name=collection_name,
            timeout=timeout,
            context=self._generate_call_context(**kwargs),
            **kwargs,
        )


class MilvusClientSession:
    """DQL session bound to a cluster id and backed by a parent MilvusClient.

    Zilliz Cloud only.
    """

    def __init__(self, parent: MilvusClient, cluster_id: str) -> None:
        self._parent = parent
        self._cluster_id = cluster_id
        self._closed = False

    def _ensure_open(self) -> None:
        if self._closed:
            raise MilvusException(message="MilvusClient session is closed")

    def _with_cluster_id(self, kwargs: Dict) -> Dict:
        kwargs[CLUSTER_ID] = self._cluster_id
        return kwargs

    def close(self) -> None:
        self._closed = True

    @overload
    def search(
        self, request: SearchRequest, *, timeout: Optional[float] = None, **kwargs
    ) -> SearchResult: ...

    @overload
    def search(
        self,
        collection_name: str,
        data: Optional[Union[List[list], list]] = None,
        filter: str = "",
        limit: int = 10,
        output_fields: Optional[List[str]] = None,
        search_params: Optional[dict] = None,
        timeout: Optional[float] = None,
        partition_names: Optional[List[str]] = None,
        anns_field: Optional[str] = None,
        ranker: Optional[Union[Function, FunctionScore]] = None,
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None,
        highlighter: Optional[Highlighter] = None,
        ids: Optional[Union[List[int], List[str], str, int]] = None,
        search_aggregation: Optional[SearchAggregation] = None,
        *,
        index_hints: Optional[Sequence[str]] = None,
        index_hint_strict: Optional[bool] = None,
        explain: Optional[Union[bool, str, ExplainLevel]] = None,
        explain_format: Optional[Union[str, ExplainFormat]] = None,
        **kwargs,
    ) -> List[List[dict]]: ...

    def search(self, *args, **kwargs):
        self._ensure_open()
        return self._parent.search(*args, **self._with_cluster_id(kwargs))

    def execute_dql(
        self,
        reqs: Sequence[DQLRequest[T]],
        *,
        max_concurrency: int = 0,
        timeout: Optional[float] = None,
        **kwargs,
    ) -> List[DQLResult[T]]:
        self._ensure_open()
        return self._parent.execute_dql(
            reqs,
            max_concurrency=max_concurrency,
            timeout=timeout,
            **self._with_cluster_id(kwargs),
        )

    def hybrid_search(self, *args, **kwargs):
        self._ensure_open()
        return self._parent.hybrid_search(*args, **self._with_cluster_id(kwargs))

    def query(self, *args, **kwargs):
        self._ensure_open()
        return self._parent.query(*args, **self._with_cluster_id(kwargs))

    def query_iterator(self, *args, **kwargs):
        self._ensure_open()
        return self._parent.query_iterator(*args, **self._with_cluster_id(kwargs))

    def search_iterator(self, *args, **kwargs):
        self._ensure_open()
        return self._parent.search_iterator(*args, **self._with_cluster_id(kwargs))

    def get(self, *args, **kwargs):
        self._ensure_open()
        return self._parent.get(*args, **self._with_cluster_id(kwargs))
