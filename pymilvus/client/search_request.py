"""Typed SearchRequest and shared single/flat search preparation helpers."""

import logging
from dataclasses import dataclass, fields
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from pymilvus.exceptions import MilvusException, ParamError
from pymilvus.function_chain import FunctionChain
from pymilvus.grpc_gen import milvus_pb2 as milvus_types
from pymilvus.orm.schema import (
    Function,
    FunctionScore,
    Highlighter,
    LexicalHighlighter,
    SemanticHighlighter,
)

from . import utils
from .call_context import CallContext
from .check import check_id_and_data, check_pass_param, validate_noneable_param, validate_param
from .constants import CLUSTER_ID, IS_EMBEDDING_LIST
from .dql import DQLRequest, DQLResult
from .embedding_list import EmbeddingList
from .prepare import Prepare
from .search_aggregation import SearchAggregation
from .search_result import SearchResult
from .types import ExplainFormat, ExplainLevel, extract_explain_result

logger = logging.getLogger(__name__)

SearchData = Union[Sequence[Any], np.ndarray, utils.SparseMatrixInputType, EmbeddingList]


def needs_search_schema(data: Any, anns_field: Optional[str], schema: Optional[dict]) -> bool:
    """Return True when raw-bytes vector encoding requires DescribeCollection."""
    if schema is not None or not anns_field:
        return False
    return isinstance(data, bytes) or (
        isinstance(data, Sequence)
        and not isinstance(data, str)
        and len(data) > 0
        and isinstance(data[0], bytes)
    )


def flatten_embedding_list(data: Any, options: Dict[str, Any]) -> Any:
    """Flatten a list of EmbeddingList inputs and mark options for Prepare."""
    if isinstance(data, list) and data and isinstance(data[0], EmbeddingList):
        options[IS_EMBEDDING_LIST] = True
        return [emb.to_flat_array() for emb in data]
    return data


def warn_search_aggregation_limit(search_aggregation: Any, limit: int) -> None:
    """Warn when search_aggregation supersedes search limit."""
    if search_aggregation is not None:
        logger.warning(
            "search_aggregation is set; search limit=%s is ignored and bucket count comes from SearchAggregation.size",
            limit,
        )


@dataclass(frozen=True, init=False)
class SearchRequest(DQLRequest[SearchResult]):
    """Search by vectors or primary keys with client.search(req) or client.execute_dql([req]).

    Only collection_name may be positional. Supply data or ids for each execution.
    db_name overrides the client's database for this request. Pass timeouts, retries
    and session options to the client method. The request retains the supplied
    containers, so avoid changing them while a search is in progress.
    """

    data: Optional[SearchData] = None
    ids: Optional[Union[List[int], List[str], str, int]] = None
    filter: str = ""
    filter_params: Optional[Dict[str, Any]] = None
    limit: int = 10
    offset: Optional[int] = None
    anns_field: Optional[str] = None
    search_params: Optional[Dict[str, Any]] = None
    round_decimal: int = -1
    ranker: Optional[Union[Function, FunctionScore]] = None
    highlighter: Optional[Highlighter] = None
    search_aggregation: Optional[SearchAggregation] = None
    group_by_field: Optional[str] = None
    group_by_fields: Optional[List[str]] = None
    group_size: Optional[int] = None
    strict_group_size: Optional[bool] = None
    order_by_fields: Optional[Any] = None
    ignore_growing: Optional[bool] = None
    page_retain_order: Optional[bool] = None
    json_path: Optional[str] = None
    json_type: Optional[Any] = None
    strict_cast: Optional[bool] = None
    timezone: Optional[str] = None
    time_fields: Optional[Any] = None
    index_hints: Optional[Sequence[str]] = None
    index_hint_strict: Optional[bool] = None
    explain: Optional[Union[bool, str, ExplainLevel]] = None
    explain_format: Optional[Union[str, ExplainFormat]] = None
    schema: Optional[dict] = None

    def __init__(  # noqa: PLR0913 - closed, keyword-only search options on Python 3.9
        self,
        collection_name: str,
        *,
        db_name: Optional[str] = None,
        data: Optional[SearchData] = None,
        ids: Optional[Union[List[int], List[str], str, int]] = None,
        filter: str = "",
        filter_params: Optional[Dict[str, Any]] = None,
        limit: int = 10,
        offset: Optional[int] = None,
        output_fields: Optional[List[str]] = None,
        search_params: Optional[Dict[str, Any]] = None,
        partition_names: Optional[List[str]] = None,
        anns_field: Optional[str] = None,
        round_decimal: int = -1,
        ranker: Optional[Union[Function, FunctionScore]] = None,
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None,
        highlighter: Optional[Highlighter] = None,
        search_aggregation: Optional[SearchAggregation] = None,
        group_by_field: Optional[str] = None,
        group_by_fields: Optional[List[str]] = None,
        group_size: Optional[int] = None,
        strict_group_size: Optional[bool] = None,
        order_by_fields: Optional[Any] = None,
        ignore_growing: Optional[bool] = None,
        page_retain_order: Optional[bool] = None,
        json_path: Optional[str] = None,
        json_type: Optional[Any] = None,
        strict_cast: Optional[bool] = None,
        timezone: Optional[str] = None,
        time_fields: Optional[Any] = None,
        index_hints: Optional[Sequence[str]] = None,
        index_hint_strict: Optional[bool] = None,
        explain: Optional[Union[bool, str, ExplainLevel]] = None,
        explain_format: Optional[Union[str, ExplainFormat]] = None,
        consistency_level: Optional[Union[int, str]] = None,
        schema: Optional[dict] = None,
    ) -> None:
        # Python 3.9 dataclasses lack kw_only. Bind the explicit parameters verbatim.
        values = locals()
        for field in fields(SearchRequest):
            object.__setattr__(self, field.name, values[field.name])
        self._validate_common()
        self._validate_search()

    def _validate_search(self) -> None:
        validate_param("filter", self.filter, str)
        check_pass_param(
            limit=self.limit, round_decimal=self.round_decimal, anns_field=self.anns_field
        )
        for name in ("limit", "round_decimal", "offset", "group_size"):
            value = getattr(self, name)
            if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
                raise ParamError(message=f"{name} must be an integer")
        if self.offset is not None and self.offset < 0:
            raise ParamError(message="offset must be non-negative")
        if self.group_size is not None and self.group_size <= 0:
            raise ParamError(message="group_size must be positive")
        for name in ("search_params", "filter_params", "schema"):
            validate_noneable_param(name, getattr(self, name), dict)
        if self.search_params is not None and "params" in self.search_params:
            validate_param("search_params.params", self.search_params["params"], dict)
        for name in ("group_by_field", "json_path", "timezone"):
            validate_noneable_param(name, getattr(self, name), str)
        for name in ("strict_group_size", "ignore_growing", "page_retain_order", "strict_cast"):
            validate_noneable_param(name, getattr(self, name), bool)
        validate_noneable_param("group_by_fields", self.group_by_fields, list)
        for field in self.group_by_fields or []:
            validate_param("group_by_fields", field, str)
        validate_noneable_param("ranker", self.ranker, (Function, FunctionScore))
        validate_noneable_param(
            "highlighter", self.highlighter, (LexicalHighlighter, SemanticHighlighter)
        )
        validate_noneable_param("search_aggregation", self.search_aggregation, SearchAggregation)
        if self.index_hints is not None:
            Prepare._encode_index_hints(self.index_hints)
        if self.index_hint_strict is not None:
            Prepare._encode_index_hint_strict(self.index_hint_strict)
        if self.explain is not None:
            Prepare._encode_explain(self.explain)
        if self.explain_format is not None:
            Prepare._encode_explain_format(self.explain_format)
        ids, data = self._inputs()
        if ids is not None:
            validate_param("ids", ids, list)
            check_pass_param(ids=ids)
        if data is not None:
            if isinstance(data, np.ndarray) and (data.ndim == 0 or data.size == 0):
                raise ParamError(message="data must contain at least one vector")
            if isinstance(data, list):
                if not data:
                    raise ParamError(message="data must not be empty")
                if isinstance(data[0], EmbeddingList) and not all(
                    isinstance(row, EmbeddingList) for row in data
                ):
                    raise ParamError(message="data must contain only EmbeddingList values")
            check_pass_param(search_data=data)

    def _inputs(self) -> Tuple[Any, Any]:
        """Adapt scalar inputs to the row-oriented Prepare API without editing the request."""
        ids = [self.ids] if isinstance(self.ids, (int, str)) else self.ids
        data = self.data
        if isinstance(data, (str, bytes, EmbeddingList)):
            data = [data]
        elif isinstance(data, Sequence) and not isinstance(data, list):
            data = list(data)
        return ids, data

    def _needs_schema(self) -> bool:
        return needs_search_schema(self.data, self.anns_field, self.schema)

    def _validate_protocol(self) -> None:
        check_id_and_data(*self._inputs())
        Prepare._validate_search_options(
            self.search_params or {}, self._search_options(), self.ranker, self.function_chains
        )

    def _search_options(self) -> Dict[str, Any]:
        options = {
            "offset": self.offset,
            "group_by_field": self.group_by_field,
            "group_by_fields": self.group_by_fields,
            "group_size": self.group_size,
            "strict_group_size": self.strict_group_size,
            "order_by_fields": self.order_by_fields,
            "ignore_growing": self.ignore_growing,
            "page_retain_order": self.page_retain_order,
            "json_path": self.json_path,
            "json_type": self.json_type,
            "strict_cast": self.strict_cast,
            "timezone": self.timezone,
            "time_fields": self.time_fields,
            "search_aggregation": self.search_aggregation,
            "index_hints": self.index_hints,
            "index_hint_strict": self.index_hint_strict,
            "explain": self.explain,
            "explain_format": self.explain_format,
        }
        return {name: value for name, value in options.items() if value is not None}

    def _to_proto(
        self,
        *,
        schema: Optional[dict] = None,
        server_address: str = "",
        context: Optional[CallContext] = None,
        call_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> milvus_types.SearchRequest:
        ids, data = self._inputs()
        check_id_and_data(ids, data)
        warn_search_aggregation_limit(self.search_aggregation, self.limit)
        options = self._search_options()
        if call_kwargs:
            options.update(Prepare._rls_context(call_kwargs))
            if CLUSTER_ID in call_kwargs:
                options[CLUSTER_ID] = call_kwargs[CLUSTER_ID]
        data = flatten_embedding_list(data, options)
        effective_db = self._effective_db(context)
        use_default = self._resolve_consistency(options, server_address, effective_db)
        request = Prepare.search_requests_with_expr(
            collection_name=self.collection_name,
            anns_field=self.anns_field or "",
            param=self.search_params or {},
            limit=self.limit,
            data=data,
            ids=ids,
            expr=self.filter,
            expr_params=self.filter_params,
            partition_names=self.partition_names,
            output_fields=self.output_fields,
            round_decimal=self.round_decimal,
            ranker=self.ranker,
            function_chains=self.function_chains,
            highlighter=self.highlighter,
            use_default_consistency=use_default,
            schema=self.schema if self.schema is not None else schema,
            **options,
        )
        if self.db_name:
            request.db_name = self.db_name
        return request

    def _to_dql_proto(
        self,
        *,
        schema: Optional[dict] = None,
        server_address: str = "",
        context: Optional[CallContext] = None,
        call_kwargs: Optional[Mapping[str, Any]] = None,
    ) -> milvus_types.DQLRequest:
        return milvus_types.DQLRequest(
            search=self._to_proto(
                schema=schema,
                server_address=server_address,
                context=context,
                call_kwargs=call_kwargs,
            )
        )

    def _unpack_dql_result(self, dql_result: milvus_types.DQLResult) -> DQLResult[SearchResult]:
        if not utils.is_successful(dql_result.status):
            return DQLResult(error=MilvusException.from_status(dql_result.status))
        if dql_result.WhichOneof("result") != "search":
            return DQLResult(
                error=MilvusException(
                    message="ExecuteDQL item succeeded without a search result payload"
                )
            )
        search = dql_result.search
        return DQLResult(
            result=SearchResult(
                search.results,
                round_decimal=self.round_decimal,
                status=search.status if search.status.extra_info else dql_result.status,
                session_ts=search.session_ts,
                explain=extract_explain_result(search),
            )
        )


# Query kwargs rejected on client.search(req, ...) so callers don't silently override
# or drop SearchRequest fields (includes legacy `expr_params` alias for `filter_params`).
_SEARCH_QUERY_KEYS = frozenset(field.name for field in fields(SearchRequest)) | {"expr_params"}


def extract_search_request(args: tuple, kwargs: Dict[str, Any]) -> Optional[SearchRequest]:
    """Dispatch before Python binds flat defaults, so even explicit default values conflict."""
    request = args[0] if args else kwargs.get("request")
    if not isinstance(request, SearchRequest):
        return None
    if len(args) > 1:
        raise ParamError(message="search(request) accepts no additional positional arguments")
    if not args:
        kwargs.pop("request")
    conflicts = _SEARCH_QUERY_KEYS.intersection(kwargs)
    if conflicts:
        raise ParamError(message=f"Set {', '.join(sorted(conflicts))} on SearchRequest instead")
    return request


def prepare_search_request(
    request: SearchRequest,
    *,
    timeout: Optional[float],
    context: Optional[CallContext],
    call_kwargs: Mapping[str, Any],
) -> Tuple[Optional[CallContext], bool]:
    """Validate single-search call inputs before any DescribeCollection RPC."""
    check_pass_param(timeout=timeout)
    _, item_context = request._resolve_db_context(context)
    needs_schema = request._needs_schema()
    if needs_schema:
        request._validate_protocol()
        Prepare._rls_context(call_kwargs)
    return item_context, needs_schema


__all__ = ["SearchRequest"]
