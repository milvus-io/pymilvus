"""Generic DQL request/result abstractions and ExecuteDQL batch orchestration.

Extension conventions for new DQL operations (e.g., QueryRequest, HybridSearchRequest):
- Place each concrete request in its own module (e.g., ``query_request.py``) importing
  from ``dql.py``; keep ``dql.py`` free of reverse imports on concrete request modules.
- Make each request a frozen dataclass with a closed keyword-only ``__init__`` (no
  ``**kwargs`` and no call/session options such as ``timeout``, ``retry_*``,
  ``cluster_id``, ``client_request_id``, or RLS keys).
- Expose single-item handler entries as public ``<op>_with_request(...)`` methods and
  rely on ``@retry_on_rpc_failure()`` rather than operation-specific retry filters.
"""

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import (
    Any,
    Dict,
    Generic,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypeVar,
    Union,
    cast,
)

from pymilvus.exceptions import InvalidConsistencyLevel, MilvusException, ParamError
from pymilvus.function_chain import FunctionChain
from pymilvus.grpc_gen import milvus_pb2 as milvus_types

from . import ts_utils, utils
from .call_context import CallContext
from .check import check_pass_param, validate_noneable_param, validate_param
from .prepare import Prepare
from .types import get_consistency_level

T_co = TypeVar("T_co", covariant=True)
T = TypeVar("T")


@dataclass(frozen=True)
class DQLResult(Generic[T_co]):
    """The result or error at the corresponding position in an ExecuteDQL batch."""

    result: Optional[T_co] = None
    error: Optional[MilvusException] = None

    @property
    def ok(self) -> bool:
        """Whether the server completed this item successfully, including empty hits."""
        return self.error is None

    def unwrap(self) -> T_co:
        """Return this item's result or raise its original exception."""
        if self.error is not None:
            raise self.error
        return cast("T_co", self.result)


@dataclass(frozen=True)
class DQLRequest(ABC, Generic[T_co]):
    """Common target and read options for a typed, read-only DQL request."""

    collection_name: str
    db_name: Optional[str] = None
    partition_names: Optional[List[str]] = None
    output_fields: Optional[List[str]] = None
    consistency_level: Optional[Union[int, str]] = None
    function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None

    def _validate_common(self) -> None:
        validate_param("collection_name", self.collection_name, str)
        check_pass_param(
            collection_name=self.collection_name,
            partition_name_array=self.partition_names,
            output_fields=self.output_fields,
        )
        validate_noneable_param("db_name", self.db_name, str)
        if self.consistency_level is not None:
            if isinstance(self.consistency_level, bool):
                raise ParamError(message="consistency_level must be an int or str")
            try:
                get_consistency_level(self.consistency_level)
            except InvalidConsistencyLevel as exc:
                raise ParamError(
                    message=f"Invalid consistency_level: {self.consistency_level}"
                ) from exc
        if isinstance(self.function_chains, list):
            for chain in self.function_chains:
                validate_param("function_chains", chain, FunctionChain)
        else:
            validate_noneable_param("function_chains", self.function_chains, FunctionChain)

    def _effective_db(self, context: Optional[CallContext]) -> str:
        # The server and the SDK caches treat an unset database as "default".
        return self.db_name or (context.get_db_name() if context else "") or "default"

    def _resolve_db_context(
        self, context: Optional[CallContext]
    ) -> Tuple[str, Optional[CallContext]]:
        if not self.db_name:
            return self._effective_db(context), context
        if context is None:
            return self.db_name, CallContext(db_name=self.db_name)
        return self.db_name, context.with_db_name(self.db_name)

    def _resolve_consistency(
        self, kwargs: Dict[str, Any], server_address: str, effective_db: str
    ) -> bool:
        if self.consistency_level is not None:
            kwargs["consistency_level"] = self.consistency_level
        return ts_utils.construct_guarantee_ts(
            self.collection_name, kwargs, server_address, effective_db
        )

    def _needs_schema(self) -> bool:
        return False

    @abstractmethod
    def _validate_protocol(self) -> None:
        """Check cross-field constraints before fetching any schemas."""

    @abstractmethod
    def _to_dql_proto(
        self,
        *,
        schema: Optional[dict],
        server_address: str,
        context: Optional[CallContext],
        call_kwargs: Mapping[str, Any],
    ) -> milvus_types.DQLRequest:
        """Encode this request in the ExecuteDQL oneof."""

    @abstractmethod
    def _unpack_dql_result(self, dql_result: milvus_types.DQLResult) -> DQLResult[T_co]:
        """Decode the item at this request's position in the batch."""


def _parse_max_concurrency(max_concurrency: int) -> int:
    uint32_max = 2**32 - 1
    if isinstance(max_concurrency, bool) or not isinstance(max_concurrency, int):
        raise ParamError(
            message=(
                f"max_concurrency must be a non-negative int, "
                f"got {type(max_concurrency).__name__}"
            )
        )
    if max_concurrency < 0 or max_concurrency > uint32_max:
        raise ParamError(
            message=f"max_concurrency must be in [0, {uint32_max}], got {max_concurrency}"
        )
    return max_concurrency


def _parse_timeout_ms(timeout: Optional[float]) -> Optional[int]:
    # Maximum non-negative execution budget in milliseconds supported by Go time.Duration
    # (math.MaxInt64 / time.Millisecond).
    max_timeout_ms = 9_223_372_036_854
    if timeout is None:
        return None
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)):
        raise ParamError(
            message=f"timeout must be a non-negative number or None, got {type(timeout).__name__}"
        )
    if isinstance(timeout, float) and not math.isfinite(timeout):
        raise ParamError(message=f"timeout must be a finite number, got {timeout}")
    if timeout < 0:
        raise ParamError(message=f"timeout must be non-negative, got {timeout}")
    if timeout == 0:
        return 0
    if timeout > max_timeout_ms / 1000:
        raise ParamError(
            message=(
                f"timeout exceeds maximum supported execution budget "
                f"({max_timeout_ms} ms): {timeout}"
            )
        )
    return max(1, round(timeout * 1000))


def validate_execute_dql_params(
    reqs: Any,
    max_concurrency: int = 0,
    timeout: Optional[float] = None,
    batch_kwargs: Optional[Mapping[str, Any]] = None,
) -> Tuple[int, Optional[int]]:
    """Validate batch-level ``execute_dql`` inputs locally before issuing any RPCs."""
    if batch_kwargs and "db_name" in batch_kwargs:
        raise ParamError(
            message=(
                "Batch-level 'db_name' is not supported in execute_dql(); "
                "specify 'db_name' on individual DQL requests instead."
            )
        )
    if not isinstance(reqs, Sequence) or isinstance(reqs, (str, bytes, bytearray)):
        raise ParamError(
            message=f"reqs must be a non-empty sequence of DQLRequest, got {type(reqs).__name__}"
        )
    if len(reqs) == 0:
        raise ParamError(message="reqs must not be empty")
    for idx, req in enumerate(reqs):
        if not isinstance(req, DQLRequest):
            raise ParamError(
                message=f"reqs[{idx}] must be a DQLRequest instance, got {type(req).__name__}"
            )
        req._validate_protocol()
    return _parse_max_concurrency(max_concurrency), _parse_timeout_ms(timeout)


@dataclass(frozen=True)
class _PreparedBatch(Generic[T]):
    """The ordered requests and their resolved contexts, before any schema I/O."""

    reqs: Sequence[DQLRequest[T]]
    contexts: List[Optional[CallContext]]
    schema_targets: Dict[Tuple[str, str], Optional[CallContext]]
    max_concurrency: int
    timeout_ms: Optional[int]

    def to_proto(
        self,
        schemas: Mapping[Tuple[str, str], dict],
        server_address: str,
        call_kwargs: Mapping[str, Any],
    ) -> milvus_types.ExecuteDQLRequest:
        requests = []
        for req, context in zip(self.reqs, self.contexts):
            schema = None
            if req._needs_schema():
                db = req._effective_db(context)
                schema = schemas[db, req.collection_name]
            requests.append(
                req._to_dql_proto(
                    schema=schema,
                    server_address=server_address,
                    context=context,
                    call_kwargs=call_kwargs,
                )
            )
        return Prepare.execute_dql_request(requests, self.max_concurrency, self.timeout_ms)


def prepare_execute_dql_batch(
    reqs: Sequence[DQLRequest[T]],
    *,
    max_concurrency: int,
    timeout: Optional[float],
    context: Optional[CallContext],
    batch_kwargs: Mapping[str, Any],
) -> _PreparedBatch[T]:
    """Validate every item before the first DescribeCollection RPC."""
    max_concurrency, timeout_ms = validate_execute_dql_params(
        reqs, max_concurrency=max_concurrency, timeout=timeout, batch_kwargs=batch_kwargs
    )
    Prepare._rls_context(batch_kwargs)
    items = tuple(reqs)
    contexts = []
    targets: Dict[Tuple[str, str], Optional[CallContext]] = {}
    for req in items:
        db, item_context = req._resolve_db_context(context)
        contexts.append(item_context)
        if req._needs_schema():
            targets.setdefault((db, req.collection_name), item_context)
    return _PreparedBatch(items, contexts, targets, max_concurrency, timeout_ms)


def unpack_execute_dql_response(
    response: Optional[milvus_types.ExecuteDQLResponse],
    reqs: Sequence[DQLRequest[T]],
) -> List[DQLResult[T]]:
    if response is None:
        raise MilvusException(message="Received None response from server during execute_dql")
    if not utils.is_successful(response.status):
        raise MilvusException.from_status(response.status)
    if len(response.results) != len(reqs):
        raise MilvusException(
            message=(
                f"ExecuteDQL response result count mismatch: expected {len(reqs)}, got {len(response.results)}"
            )
        )
    return [req._unpack_dql_result(item) for req, item in zip(reqs, response.results)]


__all__ = ["DQLRequest", "DQLResult"]
