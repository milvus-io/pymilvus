"""Reuse SearchRequest across single searches and ordered ExecuteDQL batches.

Run against a Milvus server that supports ExecuteDQL. The example creates a
temporary collection and database and removes both when it finishes.
"""

import asyncio
import logging
from contextlib import ExitStack
from typing import Any, Dict
from uuid import uuid4

from pymilvus import AsyncMilvusClient, DataType, MilvusClient, SearchRequest

URI = "http://localhost:19530"
logger = logging.getLogger(__name__)


def run_sync_example(client: MilvusClient, papers: SearchRequest, guides: SearchRequest) -> None:
    # Single search uses a normal RPC timeout.
    hits = client.search(papers, timeout=5.0)
    logger.info("Single search returned %s", hits[0].ids)

    # Here timeout is a shared execution budget on the server. Results stay in input order.
    results = client.execute_dql([papers, guides], max_concurrency=2, timeout=5.0)
    for request, item in zip([papers, guides], results):
        hits = item.unwrap()  # Raises the item's MilvusException if it failed.
        logger.info("%s returned %s", request.collection_name, hits[0].ids)

    # Keep the successful result when another collection is missing.
    missing = SearchRequest("missing_collection", data=papers.data, db_name=guides.db_name)
    for index, item in enumerate(client.execute_dql([papers, missing], timeout=5.0)):
        if item.ok:
            logger.info("Item %d returned %s", index, item.unwrap()[0].ids)
        else:
            logger.warning("Item %d failed with %s", index, item.error)


async def run_async_example(papers: SearchRequest, guides: SearchRequest) -> None:
    async with AsyncMilvusClient(URI) as client:
        hits = await client.search(guides, timeout=5.0)
        logger.info("Async archive search returned %s", hits[0].ids)
        results = await client.execute_dql([papers, guides], max_concurrency=2, timeout=5.0)
        for item in results:
            logger.info("Async batch returned %s", item.unwrap()[0].ids)


def _populate(client: MilvusClient, name: str, cleanup: ExitStack) -> None:
    schema = client.create_schema(auto_id=False, enable_dynamic_field=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=2)
    schema.add_field("title", DataType.VARCHAR, max_length=128)
    schema.add_field("year", DataType.INT64)
    indexes = client.prepare_index_params()
    indexes.add_index(field_name="embedding", index_type="FLAT", metric_type="IP")
    client.create_collection(
        collection_name=name, schema=schema, index_params=indexes, consistency_level="Strong"
    )
    cleanup.callback(client.drop_collection, name)
    client.insert(
        name,
        [
            {"id": 1, "embedding": [0.9, 0.1], "title": "Indexing", "year": 2022},
            {"id": 2, "embedding": [0.7, 0.3], "title": "Filtering", "year": 2025},
        ],
    )
    client.load_collection(name)


def main() -> None:
    suffix = uuid4().hex[:10]
    papers_name = f"execute_dql_papers_{suffix}"
    archive_db = f"execute_dql_archive_{suffix}"
    with ExitStack() as cleanup:
        client = MilvusClient(URI)
        cleanup.callback(client.close)
        _populate(client, papers_name, cleanup)
        client.create_database(archive_db)
        cleanup.callback(client.drop_database, archive_db)
        archive = MilvusClient(URI, db_name=archive_db)
        cleanup.callback(archive.close)
        _populate(archive, "guides", cleanup)

        common: Dict[str, Any] = {
            "data": [[0.8, 0.2]],
            "anns_field": "embedding",
            "output_fields": ["title", "year"],
            "limit": 2,
        }
        papers = SearchRequest(
            papers_name, filter="year >= {min_year}", filter_params={"min_year": 2024}, **common
        )
        guides = SearchRequest("guides", db_name=archive_db, **common)
        run_sync_example(client, papers, guides)
        asyncio.run(run_async_example(papers, guides))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    main()
