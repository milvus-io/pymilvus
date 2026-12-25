from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Protocol

from pymilvus.client.constants import COLLECTION_ID, UNLIMITED

from .query_iterator import _QueryIteratorBase, reject_iterator_explain

if TYPE_CHECKING:
    from pymilvus.client.call_context import CallContext


class AsyncQueryIteratorHandler(Protocol):
    async def describe_collection(
        self, collection_name: str, **kwargs: Any
    ) -> Mapping[str, Any]: ...

    async def query(self, collection_name: str, **kwargs: Any) -> Any: ...


class AsyncQueryIterator(_QueryIteratorBase):
    """Iterate over batches from a single query snapshot.

    Use `await AsyncMilvusClient.query_iterator(...)` or `await AsyncQueryIterator.create(...)`.
    Consume batches with `async for` or `await iterator.next()`, then `await iterator.close()`.

    With `iterator_cp_file`, all checkpoint I/O runs synchronously on the event-loop
    thread. This includes opening and reading the file during setup, writing and
    flushing the cursor for each batch, and closing and removing the file on close.
    Use a local disk or omit checkpointing on latency-sensitive event loops.
    """

    @classmethod
    async def create(
        cls,
        handler: AsyncQueryIteratorHandler,
        context: CallContext | None,
        collection_name: str,
        batch_size: int = 1000,
        limit: int = UNLIMITED,
        expr: str | None = None,
        output_fields: list[str] | None = None,
        partition_names: list[str] | None = None,
        schema: Mapping[str, Any] | None = None,
        timeout: float | None = None,
        rpc_options: Mapping[str, Any] | None = None,
    ) -> AsyncQueryIterator:
        cls._validate_batch_size(batch_size)
        reject_iterator_explain(rpc_options or {}, iterator_name="async_query_iterator")
        # A schema obtained through _get_schema can already include the collection ID.
        collection = schema
        if collection is None or COLLECTION_ID not in collection:
            collection = await handler.describe_collection(
                collection_name, timeout=timeout, context=context, **(rpc_options or {})
            )
        iterator = cls(
            collection_id=collection[COLLECTION_ID],
            context=context,
            collection_name=collection_name,
            batch_size=batch_size,
            limit=limit,
            expr=expr,
            output_fields=output_fields,
            partition_names=partition_names,
            schema=schema if schema is not None else collection,
            timeout=timeout,
            rpc_options=rpc_options,
        )
        iterator._handler = handler
        if not iterator._restore_checkpoint():
            iterator._consume_timestamp(await handler.query(**iterator._timestamp_query_kwargs()))
            while seek_params := iterator._seek_query_kwargs():
                iterator._consume_seek(await handler.query(**seek_params))
        return iterator

    async def next(self) -> list[dict]:
        """Return the next batch, or an empty list when the iterator is exhausted."""
        batch = self._cached_batch()
        if batch is None:
            batch = self._consume_page(await self._handler.query(**self._page_query_kwargs()))
        return self._finalize_batch(batch)

    async def close(self) -> None:
        """Release cached rows and remove the checkpoint file, if configured."""
        self._close()

    def __aiter__(self) -> AsyncQueryIterator:
        return self

    async def __anext__(self) -> list[dict]:
        batch = await self.next()
        if not batch:
            raise StopAsyncIteration
        return batch
