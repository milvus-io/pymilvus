# ExecuteDQL & Typed DQL Request API Design for PyMilvus

- **Created:** 2026-12-16
- **Updated:** 2026-12-16
- **Author(s):** @XuanYang-cn

## Overview

This document defines the PyMilvus client architecture and public API for Milvus `ExecuteDQL` (MultiSearch) and introduces a first-class, strongly-typed `DQLRequest` / `SearchRequest` model shared across single-request `search()` and batch `execute_dql()`.

Previously, every new Milvus search feature (`ranker`, `function_chains`, `highlighter`, `ids`, `search_aggregation`, etc.) had to be threaded through flat parameter lists across `MilvusClient.search`, `AsyncMilvusClient.search`, `GrpcHandler.search`, `AsyncGrpcHandler.search`, and `Prepare.search_requests_with_expr`. Adding `execute_dql` with a mirrored factory (`DQL.search`) would double this parameter-plumbing surface while keeping single `search()` and batch `execute_dql()` as two disconnected user models with `Any`-typed results.

Instead, this design makes `SearchRequest` a first-class immutable value object—subclassed from a covariant generic `DQLRequest[T_co]` base—consumed identically by `client.search(req, ...)` and `client.execute_dql([req, ...], ...)`.

**Key Principles:**

- **One request model for single and batch execution:** The exact same `SearchRequest` instance can be passed to `client.search(req, timeout=...)` and `client.execute_dql([req, ...], timeout=...)` with identical DB resolution and query semantics.
- **Closed request data vs. open API execution:** `SearchRequest` has a closed, explicit keyword-only signature (no `**kwargs`, no hand-maintained blacklists); execution APIs (`search(req, **kwargs)` and `execute_dql(reqs, **kwargs)`) remain open via `**kwargs` so future RPC/call-level options pass through without SDK allowlist changes.
- **Strict separation of query data and call behavior:** Execution controls (`timeout`, `retry_times`, `retry_on_rate_limit`, `client_request_id`, `cluster_id`, `rls_principal`, `skip_rls`) belong exclusively to client/session call methods, never to `SearchRequest`.
- **Clean Python 3.10+ static typing with zero runtime dependencies:** Covariant `DQLRequest[T_co]` and `DQLResult[T_co]` plus `typing.overload` on `search()` give accurate IDE autocomplete and mypy/pyright inference using only the Python 3.10 standard library (no `typing_extensions`).
- **Two-tier validation for evolvability:** Single-field static type checks fail fast in `__init__`; cross-field protocol/feature constraints (such as `data`/`ids` presence, `search_aggregation` vs. `group_by`, `ranker` vs. `function_chains`) stay isolated in `_to_proto()` / `Prepare` so future server capabilities (e.g., vectorless collections) require changing only one seam.
- **Zero protobuf leakage & zero duplicate `Prepare`:** Protobuf serialization (`_to_proto` / `_to_dql_proto`) stays strictly internal and delegates to existing `Prepare.search_requests_with_expr`, preserving 100% compatibility with legacy flat `search()`, ORM callers, `hybrid_search`, `SearchIteratorV2`, and existing unit tests.
- **Honest v1 scope:** Export only `SearchRequest` (matching Milvus server `ExecuteDQL`'s v1 `SearchRequest`-only support), while laying the shared `DQLRequest[T_co]` foundation for future `QueryRequest`, `HybridSearchRequest`, and enhanced `output_fields` projections.

**Tech Stack:** Python 3.10+, `typing` (`Generic`, `TypeVar`, `overload`), `dataclasses`, `grpc`, `asyncio`.

---

## Scope & Non-Goals

### Operating Envelope & Server Alignment

- Targets Milvus servers implementing `MilvusService.ExecuteDQL` (`milvus-proto#701` on `master`, `milvus-proto#714` on `3.0`; server `milvus#55472` on `master`, `milvus#56811` on `3.0`).
- `pymilvus` `master` already includes `milvus-proto#701` stubs; backporting to `pymilvus` `3.0` requires updating the `milvus-proto` submodule to `milvus-proto#714` (`c89a6d7`) and regenerating stubs via `make gen_proto`.
- Note on server version differences: `ListRunningRequests` / `CancelRequests` returning `3002 RequestCanceled` for `ExecuteDQL` is implemented on Milvus `master` only (not `3.0`); all other `ExecuteDQL` wire/error/timeout behaviors are identical across `master` and `3.0`.

### In Scope (v1)

- Top-level exports in `pymilvus/__init__.py`: `DQLRequest`, `SearchRequest`, `DQLResult` (3 symbols total; no `DQL` namespace).
- `DQLRequest[T_co]` abstract base class holding shared DQL fields, common static validation, DB/CallContext resolution, consistency/session-timestamp preparation, `_needs_schema()` hook, and internal polymorphic `_to_dql_proto` / `_unpack_dql_result` hooks.
- `SearchRequest(DQLRequest[SearchResult])` closed immutable value object covering all supported user-facing search options.
- `DQLResult[T_co]` frozen per-item result container (`result`, `error`, `ok`, `unwrap()`).
- Dual `@overload` on `search()` across `MilvusClient`, `AsyncMilvusClient`, `MilvusClientSession`, and `AsyncMilvusClientSession`:
  - `search(request: SearchRequest, *, timeout: Optional[float] = None, **kwargs) -> SearchResult`
  - Legacy flat `search(collection_name: str, ...) -> List[List[dict]]` preserved 100% unchanged.
- Isomorphic `execute_dql(reqs, *, max_concurrency=0, timeout=None, **kwargs) -> List[DQLResult[T]]` across `MilvusClient`, `AsyncMilvusClient`, `MilvusClientSession`, and `AsyncMilvusClientSession`.
- Runnable example (`examples/execute_dql.py`) updated to demonstrate `SearchRequest`, single/batch reuse, partial-failure handling, and async usage.

### Future Extensions (Designed For, Not Implemented in v1)

- `QueryRequest(DQLRequest[ExtraList])` and `HybridSearchRequest(DQLRequest[SearchResult])` as peer subclasses of `DQLRequest[T_co]`, paired with `client.query(req)` and `client.hybrid_search(req)` overloads and server-side `ExecuteDQL` protocol expansion.
- Generalized multi-branch / cross-collection fusion ("HybridSearch-like" composition): `SearchRequest` is deliberately decoupled from legacy `AnnSearchRequest`, leaving full freedom to either accept `AnnSearchRequest` inside `HybridSearchRequest` or compose `SearchRequest` objects directly.
- Enhanced `output_fields` (e.g., structured field projections/expressions): shared via the `output_fields` field on `DQLRequest[T_co]` so all DQL request types adopt it uniformly.
- Vectorless-collection search (search without `data` or `ids`): isolated in the protocol-constraint seam in `_to_proto()` / `Prepare`, requiring no breaking change to `SearchRequest`.

### Out of Scope & Engineering-Reliability Non-Goals

- **No `QueryRequest` or `HybridSearchRequest` in v1:** Server `ExecuteDQL` currently supports only `SearchRequest`; exposing unexecutable `DQLRequest` subclasses would create false static-typing promises.
- **No `SearchRequest.replace()` helper:** Standard Python dict unpacking (`SearchRequest("col", data=[v], **common)`) already handles template reuse without expanding the public API surface.
- **No public `to_proto()` method:** Generated `milvus_pb2` classes are internal wire details, not a public PyMilvus contract.
- **No defensive deep/type-morphing copies of user containers:** `SearchRequest` is a lightweight frozen value object (preventing attribute reassignment; SDK code never mutates caller-supplied containers in place), matching standard Python frozen dataclasses and `AnnSearchRequest`.
- **No client-side selective re-dispatch of failed batch items:** Once an outer-success `ExecuteDQLResponse` is received, PyMilvus preserves all completed items and per-item errors verbatim and never resends the batch (selective retry belongs to callers or a future opt-in layer).
- **No client-side batch splitting or response-size budgeting:** Batch item limits (`proxy.maxTaskNum`) and response size limits (`maxOutputSize` / `serverMaxSendSize`) are enforced server-side and surfaced as non-retriable `MilvusException(code=1102)`.
- **No ORM (`Collection.search`) changes:** Legacy ORM paths remain untouched and continue calling `GrpcHandler.search` directly until ORM removal in PyMilvus 3.1.

---

## Architecture

### End-State DQL Class Hierarchy

```text
  DQLRequest[T_co]  (abstract base — shared table-level DQL fields & prep hooks)
  ├── SearchRequest(DQLRequest[SearchResult])          [v1]
  ├── HybridSearchRequest(DQLRequest[SearchResult])    [future]
  └── QueryRequest(DQLRequest[ExtraList])              [future]

  Separate query building blocks (not DQLRequest subclasses):
  ├── AnnSearchRequest   (legacy hybrid_search single-branch recall spec)
  ├── SearchAggregation  (bucket aggregation spec)
  ├── Highlighter        (highlight spec)
  └── Function / FunctionScore / FunctionChain
```

- `AnnSearchRequest` is **not** a prerequisite intermediate concept for `DQLRequest` / `SearchRequest`. It remains intact for backward compatibility with existing `hybrid_search(...)`.
- `collection_name: str` stays **required** on `DQLRequest` / `SearchRequest` so every top-level request has an unambiguous target collection in static typing.

### Closed Request vs. Open API Boundary

```text
  ┌─────────────────────────────────────────────────────────────────────┐
  │ SearchRequest(collection_name, *, <explicit query fields only>)     │
  │   - Closed signature (NO **kwargs)                                  │
  │   - Unknown / call-level kwargs (timeout, retry_times, cluster_id,  │
  │     rls_principal, expr_params, typos) -> TypeError automatically   │
  │   - Open server kv bag remains `search_params: dict`                │
  └──────────────────────────────┬──────────────────────────────────────┘
                                 │ reused as-is
            ┌────────────────────┴────────────────────┐
            ▼                                         ▼
  ┌──────────────────────────────┐   ┌──────────────────────────────────┐
  │ client.search(req, *,        │   │ client.execute_dql(reqs, *,      │
  │   timeout=None, **kwargs)    │   │   max_concurrency=0,             │
  │   - Rejects SearchRequest    │   │   timeout=None, **kwargs)        │
  │     query field conflicts    │   │   - Rejects batch `db_name`      │
  │     (auto-derived set)       │   │   - Passes call/session **kwargs │
  │   - Open **kwargs for future │   │     straight to RPC/context      │
  │     call/RPC options         │   │     layer                        │
  └──────────────────────────────┘   └──────────────────────────────────┘
```

This asymmetry is deliberate:
- Request fields are fixed per SDK version anyway (`Prepare.search_requests_with_expr` never forwards arbitrary unknown `**kwargs` to Milvus). Making `SearchRequest` closed eliminates all manual blacklists and turns typos and misplaced call options into immediate `TypeError`s.
- API call methods accept `**kwargs` so future RPC/transport/session options work without modifying an allowlist. Conflict detection on `client.search(req, **kwargs)` automatically derives the forbidden query-key set from `SearchRequest`'s own dataclass fields (`+ {"expr_params"}`), requiring zero manual list maintenance.

### Execution & Data Flow

```text
MilvusClient / AsyncMilvusClient / Session
  │
  ├── search("col", ...) [legacy flat overload]
  │     └──▶ conn.search(...) ──▶ Prepare.search_requests_with_expr() ──▶ Search RPC
  │          (also serves ORM Collection.search & SearchIteratorV2 unchanged)
  │
  ├── search(req: SearchRequest, *, timeout=None, **rpc_kwargs)
  │     └──▶ reject query-field conflicts in rpc_kwargs
  │     └──▶ conn.search_with_request(req, timeout=timeout, context=..., **rpc_kwargs)
  │           ├── resolve (effective_db, item_context) via req._resolve_db_context()
  │           ├── fetch schema if req._needs_schema() (raw bytes + anns_field + no req.schema)
  │           ├── req._to_proto(schema=..., server_address=..., context=..., call_kwargs=...)
  │           │     └── delegates to Prepare.search_requests_with_expr()
  │           └── _execute_search(proto_req, timeout=timeout, ...) ──▶ Search RPC
  │
  └── execute_dql(reqs: Sequence[DQLRequest[T]], *, max_concurrency=0, timeout=None, **rpc_kwargs)
        └──▶ conn.execute_dql(reqs, ...)
              ├── Pass 1 (pure local, zero RPCs):
              │     validate reqs / max_concurrency / timeout_ms / no batch db_name
              │     resolve per-item (effective_db, item_context) & protocol validation
              ├── Pass 2 (schema dedup):
              │     for each unique (effective_db, collection_name) where req._needs_schema():
              │       _get_schema(collection_name, timeout=None, context=item_context, **rpc_kwargs)
              ├── Pass 3 (polymorphic pack + RPC + unpack):
              │     [req._to_dql_proto(...) for req in reqs]
              │       ──▶ Prepare.execute_dql_request(..., max_concurrency, timeout_ms)
              │       ──▶ stub.ExecuteDQL(request, metadata=_api_level_md(context))  [NO gRPC deadline]
              │       ──▶ [req._unpack_dql_result(res) for req, res in zip(reqs, response.results)]
```

### Module Layout & Single-Direction Dependencies

```text
pymilvus/
  __init__.py                        # exports DQLRequest, SearchRequest, DQLResult
  client/
    dql.py                           # DQLRequest, DQLResult, ExecuteDQL batch orchestration
    search_request.py                # SearchRequest and shared single/flat search helpers
    prepare.py                       # Prepare.search_requests_with_expr (signature unchanged),
                                     # Prepare.execute_dql_request (no PreparedSearch / prepare_search)
    call_context.py                  # CallContext.with_db_name()
    grpc_handler.py                  # search_with_request(), _send_execute_dql_rpc(), execute_dql()
    async_grpc_handler.py            # async search_with_request(), _send_execute_dql_rpc(), execute_dql()
  milvus_client/
    milvus_client.py                 # MilvusClient & MilvusClientSession: search() overloads + execute_dql()
    async_milvus_client.py           # AsyncMilvusClient & AsyncMilvusClientSession: search() overloads + execute_dql()
```

- `prepare.py` stays lean and free of any reverse dependency on `dql.py`; the redundant `prepare_search()` / `PreparedSearch` helpers from earlier drafts are removed.
- Adding a new Search feature in the future touches only **2 places**: `SearchRequest` (field + forwarding in `_to_proto`) and `Prepare.search_requests_with_expr`—and immediately works across sync `search(req)`, async `search(req)`, sync `execute_dql`, and async `execute_dql`.

---

## User Experience

### Single & Batch Reuse (Sync)

```python
from pymilvus import MilvusClient, SearchRequest

client = MilvusClient(uri="http://localhost:19530", token="root:Milvus")

common = dict(anns_field="embedding", output_fields=["title"], limit=10)
papers_req = SearchRequest("papers", data=[query_vec], **common)
guides_req = SearchRequest(
    "guides",
    data=[query_vec],
    filter="year >= {min_year}",
    filter_params={"min_year": 2020},
    db_name="archive",
    **common,
)

# 1. Single search with SearchRequest (return type: SearchResult)
hits = client.search(papers_req, timeout=5.0)

# 2. Legacy flat search remains 100% unchanged
legacy_hits = client.search("papers", data=[query_vec], limit=10, timeout=5.0)

# 3. Batch ExecuteDQL reusing the exact same requests (return type: List[DQLResult[SearchResult]])
results = client.execute_dql(
    [papers_req, guides_req],
    max_concurrency=4,
    timeout=5.0,
)

# Fault-tolerant inspection
for idx, item in enumerate(results):
    if not item.ok:
        print(idx, item.error.code, item.error.message)
        continue
    for group in item.unwrap():  # typed as SearchResult
        ...

# Or strict unpacking (raises the item's MilvusException on any failure)
papers_hits, guides_hits = [r.unwrap() for r in results]
```

### Async & Session

```python
# AsyncMilvusClient
results = await async_client.execute_dql([papers_req, guides_req], max_concurrency=4, timeout=5.0)
single_hits = await async_client.search(papers_req, timeout=5.0)

# MilvusClientSession (automatically injects cluster_id at call level)
session_results = session.execute_dql([papers_req, guides_req], timeout=5.0)
session_hits = session.search(papers_req, timeout=5.0)
```

---

## API Reference

### Top-Level Exports (`pymilvus/__init__.py`)

```python
from pymilvus import DQLRequest, DQLResult, SearchRequest
```

### `DQLRequest[T_co]` (`pymilvus/client/dql.py`)

Abstract frozen generic base class (`T_co = TypeVar("T_co", covariant=True)`). Cannot be instantiated directly for execution.

**Shared public attributes (inherited by all table-level DQL requests):**

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `collection_name` | `str` | *(required)* | Target collection name |
| `db_name` | `Optional[str]` | `None` | Per-request DB override (`req.db_name > client db > server "default"`) |
| `partition_names` | `Optional[List[str]]` | `None` | Optional target partitions |
| `output_fields` | `Optional[List[str]]` | `None` | Fields (and future projections) to return |
| `consistency_level` | `Optional[Union[int, str]]` | `None` | Per-request consistency override; `None` uses collection default |
| `function_chains` | `Optional[Union[FunctionChain, List[FunctionChain]]]` | `None` | Stage-aware function chains |

**Shared internal hooks (private, not part of public API):**

- `_validate_common()` — validates shared field types (`collection_name`, `db_name`, `partition_names`, `output_fields`, `consistency_level`).
- `_resolve_db_context(context: Optional[CallContext]) -> Tuple[str, Optional[CallContext]]` — computes effective DB and per-item `CallContext` without mutating the parent context.
- `_resolve_consistency(kwargs: Dict[str, Any], server_address: str, effective_db: str) -> bool` — delegates to `ts_utils.construct_guarantee_ts` for `use_default_consistency` and `guarantee_timestamp`.
- `_needs_schema() -> bool` — declares whether `DescribeCollection` is required before encoding.
- `_to_dql_proto(...) -> milvus_pb2.DQLRequest` — packs the concrete subclass into the `DQLRequest` oneof.
- `_unpack_dql_result(dql_result: milvus_pb2.DQLResult) -> DQLResult[T_co]` — validates authoritative `dql_result.status` and unpacks the typed payload.

### `SearchRequest(DQLRequest[SearchResult])` (`pymilvus/client/search_request.py`)

Frozen dataclass with explicit `__init__(self, collection_name: str, *, ...)` so `collection_name` accepts positional or keyword passing and every other field is keyword-only on Python 3.10+. No `**kwargs`, no `replace()`, no public `to_proto()`.

**Search-specific attributes (in addition to `DQLRequest` fields):**

| Field | Type | Default | Notes |
| --- | --- | --- | --- |
| `data` | `Optional[SearchData]` | `None` | Type alias covering `Sequence[Any]`, `np.ndarray`, `utils.SparseMatrixInputType`, `EmbeddingList` |
| `ids` | `Optional[Union[List[int], List[str], str, int]]` | `None` | Primary keys for search-by-PK |
| `filter` | `str` | `""` | Boolean filter expression |
| `filter_params` | `Optional[Dict[str, Any]]` | `None` | Expression template parameters (legacy `expr_params` is not accepted) |
| `limit` | `int` | `10` | Top-K per query vector |
| `offset` | `Optional[int]` | `None` | Pagination offset |
| `anns_field` | `Optional[str]` | `None` | Vector field name |
| `search_params` | `Optional[Dict[str, Any]]` | `None` | Index/search parameter dict (open server kv extension bag) |
| `round_decimal` | `int` | `-1` | Distance rounding precision (`-1` to `6`) |
| `ranker` | `Optional[Union[Function, FunctionScore]]` | `None` | Search reranker |
| `highlighter` | `Optional[Highlighter]` | `None` | Highlighting config |
| `search_aggregation` | `Optional[SearchAggregation]` | `None` | Bucket aggregation spec |
| `group_by_field` | `Optional[str]` | `None` | Single group-by field |
| `group_by_fields` | `Optional[List[str]]` | `None` | Multi group-by fields |
| `group_size` | `Optional[int]` | `None` | Hits per group |
| `strict_group_size` | `Optional[bool]` | `None` | Enforce exact `group_size` |
| `order_by_fields` | `Optional[Any]` | `None` | Explicit ordering specification |
| `ignore_growing` | `Optional[bool]` | `None` | Skip growing segments |
| `page_retain_order` | `Optional[bool]` | `None` | Retain order across pages |
| `json_path` | `Optional[str]` | `None` | JSON path for typed cast |
| `json_type` | `Optional[Any]` | `None` | JSON cast target `DataType` |
| `strict_cast` | `Optional[bool]` | `None` | Strict JSON cast flag |
| `timezone` | `Optional[str]` | `None` | Timezone for temporal fields |
| `time_fields` | `Optional[Any]` | `None` | Temporal field list |
| `schema` | `Optional[dict]` | `None` | Optional pre-fetched collection schema (avoids `DescribeCollection` for raw `bytes` vectors) |

> Internal iterator keys (`is_iterator`, `search_iter_*`, `collection_id`, `guarantee_timestamp`), deprecated `namespace`, and call/session options (`timeout`, `retry_times`, `retry_on_rate_limit`, `client_request_id`, `cluster_id`, `rls_principal`, `skip_rls`) are intentionally absent from `SearchRequest`.

### `DQLResult[T_co]` (`pymilvus/client/dql.py`)

```python
@dataclass(frozen=True)
class DQLResult(Generic[T_co]):
    result: Optional[T_co] = None
    error: Optional[MilvusException] = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def unwrap(self) -> T_co:
        if self.error is not None:
            raise self.error
        return self.result  # type: ignore[return-value]
```

### `MilvusClient.search` / `AsyncMilvusClient.search` / `Session.search`

```python
@overload
def search(
    self,
    request: SearchRequest,
    *,
    timeout: Optional[float] = None,
    **kwargs,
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
    **kwargs,
) -> List[List[dict]]: ...
```

- When the first argument is a `SearchRequest`:
  - Any positional argument after `request`, or any keyword argument whose name matches a `SearchRequest` field (derived automatically via `dataclasses.fields(SearchRequest)`) or `"expr_params"`, raises `ParamError`.
  - All other `**kwargs` (including `timeout`, `retry_times`, `retry_on_rate_limit`, `client_request_id`, `cluster_id`, `rls_principal`, `skip_rls`, and any future call-level options) pass straight through to the RPC/execution layer.
  - `request.db_name` overrides the client's configured DB (including schema cache and `session_ts` lookup), matching `execute_dql`.
  - `timeout` follows standard single-search RPC timeout semantics.
- When the first argument is a `str`, behavior and return type annotation (`List[List[dict]]`) remain 100% unchanged.

### `MilvusClient.execute_dql` / `AsyncMilvusClient.execute_dql` / `Session.execute_dql`

```python
def execute_dql(
    self,
    reqs: Sequence[DQLRequest[T]],
    *,
    max_concurrency: int = 0,
    timeout: Optional[float] = None,
    **kwargs,
) -> List[DQLResult[T]]: ...
```

- `reqs` must be a non-empty `Sequence` of concrete `DQLRequest` instances (not `str`/`bytes`, not a bare single `DQLRequest`).
- Homogeneous batches (`[SearchRequest(...), SearchRequest(...)]`) infer `List[DQLResult[SearchResult]]`; future heterogeneous batches infer `List[DQLResult[Union[...]]]` automatically via covariance—no overloads needed.
- Batch-level `db_name` in `kwargs` is rejected with `ParamError`.
- `max_concurrency` must be an `int` (not `bool`) in `[0, 2**32 - 1]`; `0` uses the server default.
- `timeout` (seconds) maps to `ExecuteDQLRequest.timeout_ms`:
  - `None` → unset (omits server execution budget)
  - `0` / `0.0` → `0` (exhausts budget immediately on receipt)
  - positive finite number → `max(1, round(timeout * 1000))`, capped at `9_223_372_036_854` ms (`math.MaxInt64 // 1_000_000`)
  - `bool`, negative, `NaN`, `Inf`, or > cap → `ParamError`.

---

## Error Handling

### Validation Split (Static vs. Protocol)

| Layer | What is checked | Exception | When |
| --- | --- | --- | --- |
| Python signature (`SearchRequest.__init__`) | Unknown / call-level kwargs (`timeout`, `retry_times`, `cluster_id`, `rls_principal`, `expr_params`, typos) | `TypeError` | Construction |
| `SearchRequest.__init__` (eager static checks) | Single-field types & ranges (`collection_name`, `db_name`, `filter`, `limit`, `offset`, `round_decimal`, `output_fields`, `partition_names`, `anns_field`, `search_params`, `filter_params`, `consistency_level`, `ranker`, `search_aggregation`, `group_by_*`, `data`/`ids` individual type checks) | `ParamError` | Construction |
| `_to_proto()` / `Prepare` (isolated protocol rules) | Cross-field server constraints: `data` vs. `ids` presence & mutual exclusion (`check_id_and_data`), `search_aggregation` vs. `group_by_field(s)`, `ranker` vs. `function_chains`, `offset` / `page_retain_order` duplication inside `search_params` | `ParamError` | Before any RPC (`search(req)` or `execute_dql` Pass 1) |
| Call entrypoints (`search(req, ...)` / `execute_dql(...)`) | Query-field conflict on `search(req, ...)`, batch `db_name` on `execute_dql`, empty/non-sequence `reqs`, bad `max_concurrency` / `timeout` | `ParamError` | Before any RPC |

### Timeout Budget, Outer Errors & Retry Boundaries

- **Execution budget isolation:** `execute_dql(..., timeout=T)` populates `ExecuteDQLRequest.timeout_ms` only. It is **not** passed as a gRPC deadline, **not** wrapped in `asyncio.wait_for`, and **not** passed into `@retry_on_rpc_failure()` as `retry_timeout`, ensuring completed results and per-item `10001` timeout statuses are still delivered after the server budget expires.
- **Schema fetch isolation:** Pass 2 `_get_schema(...)` calls are deduplicated per `(effective_db, collection_name)`, triggered only for raw `bytes` vectors with `anns_field` set and `req.schema is None`, and invoked with `timeout=None`.
- **Outer status handling:**
  - Non-success outer `ExecuteDQLResponse.status` raises `MilvusException.from_status(response.status)`.
  - Non-retriable `1102` (`ErrParameterTooLarge`) and `3002` (`RequestCanceled`) do not retry.
  - Old Proxy `grpc.StatusCode.UNIMPLEMENTED` is in `IGNORE_RETRY_CODES` and propagates immediately without retry.
  - Outer `RateLimit` (`code == 8`) obeys `retry_on_rate_limit`; transient transport `UNAVAILABLE` obeys `@retry_on_rpc_failure()`.
  - `response is None` or `len(response.results) != len(reqs)` raises `MilvusException`.
- **Per-item status handling:**
  - `DQLResult.status` is authoritative. Non-OK status produces `DQLResult(error=MilvusException.from_status(dql_result.status))`.
  - OK status without a `search` payload produces `DQLResult(error=MilvusException(...))`.
  - OK status with a `search` payload produces `DQLResult(result=SearchResult(..., round_decimal=..., status=..., session_ts=...))`.
  - Once an outer-success response arrives (even with partial or all item failures), PyMilvus **never** retries or resends the batch.

---

## Testing

### Unit Tests (`tests/unit/test_execute_dql.py`, `test_milvus_client.py`, `test_async_milvus_client_ops.py`)

1. **Exports & closed model invariants:**
   - Top-level exports include `DQLRequest`, `SearchRequest`, `DQLResult` (no `DQL`, no `replace()`, no public `to_proto()`).
   - Python 3.10 stdlib-only imports (no `typing_extensions` import at runtime).
   - Closed signature rejects `timeout`, `retry_times`, `client_request_id`, `cluster_id`, `rls_principal`, `skip_rls`, `expr_params`, and unknown kwargs with `TypeError`.
   - Frozen immutability (`AttributeError` / `FrozenInstanceError` on mutation) and zero in-place mutation of caller-owned `search_params` / `filter_params` / `output_fields`.
2. **Validation layering:**
   - Eager single-field type checks fail in `SearchRequest(...)` construction.
   - Protocol constraints (`data`/`ids` both missing or both provided, `search_aggregation` + `group_by_field`, `ranker` + `function_chains`) raise `ParamError` in Pass 1 / `_to_proto()` before any schema or `ExecuteDQL` RPC is issued.
3. **`search(req)` overload & backward compatibility:**
   - Sync/async `MilvusClient.search(req, timeout=...)` and `Session.search(req, timeout=...)` execute through `search_with_request`, honor `req.db_name` (including schema cache and `session_ts` isolation), and forward arbitrary call-level `**kwargs`.
   - Passing any `SearchRequest` field or `expr_params` alongside `req` raises `ParamError`.
   - Legacy flat `search("col", ...)` tests and `Prepare.search_requests_with_expr` tests pass with zero regression.
4. **`execute_dql` sync, async, and Session:**
   - Positional order preservation with mixed success, empty hits, and per-item failure; `ok` / `result` / `error` / `unwrap()`.
   - Cross-DB `(effective_db, collection_name)` schema deduplication and `session_ts` isolation.
   - `timeout` → `timeout_ms` conversion (`None`, `0`, sub-ms rounding, boundary cap, invalid values) with verified absence of gRPC deadline and `asyncio.wait_for`.
   - Non-retriable `1102`, `3002`, `UNIMPLEMENTED`; outer `RateLimit` / `UNAVAILABLE` retry behavior; zero resend on outer-success partial/all failures.
   - Batch/Session `cluster_id` and RLS forwarding; rejection of batch `db_name`, empty `reqs`, and bare `DQLRequest`.
5. **Static type-checking verification:**
   - Verify type inference on `client.search(req)` (`SearchResult`), `client.execute_dql([req1, req2])` (`List[DQLResult[SearchResult]]`), `item.unwrap()` (`SearchResult`), and `SearchRequest` with `np.ndarray` / sparse / `str` / `bytes` inputs.

### Online E2E Verification (Milvus `3.0` & `master`)

Run against deployed Milvus `3.0` (e.g., `3.0-20261216-889868e`, containing `milvus#56811`) and Milvus `master` (e.g., `master-20261216-4dfedee`, containing `milvus#55472`):

| Scenario | Target | Acceptance Criteria |
| --- | --- | --- |
| Single `search(req)` & batch `execute_dql([req, ...])` | 3.0 + master | Identical results across `MilvusClient`, `AsyncMilvusClient`, and `Session`; `examples/execute_dql.py` runs clean |
| Cross-DB same-name collections & DB precedence | 3.0 | `req.db_name` overrides client DB in both `search(req)` and `execute_dql`; raw `bytes` schema cache & `session_ts` isolated |
| Partial success / failure / empty hits | 3.0 + master | Positional alignment preserved; `.unwrap()` returns `SearchResult` or raises exact per-item `MilvusException` |
| Search feature parity | 3.0 | Multi-`nq`, search-by-PK (`ids`), `filter_params`, `output_fields`, `consistency_level`, `offset`, `group_by_field` match legacy `search()` |
| Execution budget `timeout` | 3.0 + master | `timeout=None` completes; `timeout=0` returns outer OK + all `10001`; short budget returns completed items + remaining `10001` without client deadline cut-off |
| Per-item RBAC authorization | 3.0 | Authorized DB succeeds and unauthorized DB fails per item within the same batch |
| Outer `1102` limits | 3.0 | Exceeding `proxy.maxTaskNum` or `maxOutputSize` raises non-retriable `MilvusException(code=1102)` on single RPC |
| Operator cancel `3002` | master only | `cancel_requests` on active `ExecuteDQL` raises non-retriable `MilvusException(code=3002)` |
