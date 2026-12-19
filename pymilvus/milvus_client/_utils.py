import asyncio
import hashlib
import logging
from contextlib import contextmanager

from pymilvus.exceptions import ConnectionConfigException, MilvusException
from pymilvus.orm.connections import connections

logger = logging.getLogger(__name__)


@contextmanager
def report_incomplete_collection(collection_name: str):
    """Tell the caller that the collection exists when its index or load step fails.

    The collection is not dropped: create_collection also succeeds for an existing collection
    with the same schema, so a rollback could delete data that was there before the call.
    """
    try:
        yield
    except MilvusException as e:
        e._message = (
            f"{e.message} (collection '{collection_name}' exists on the server, but creating its "
            "index or loading it failed; fix the cause, then call create_index() and "
            "load_collection(), or call drop_collection() if you do not need it)"
        )
        raise


def create_connection(
    uri: str,
    token: str = "",
    db_name: str = "",
    use_async: bool = False,
    *,
    user: str = "",
    password: str = "",
    **kwargs,
) -> str:
    """Get or create the connection to the Milvus server.

    Returns:
        str: The alias of the connection
    """
    using = kwargs.pop("alias", None)
    if not using:
        use_async_fmt = "async" if use_async else ""

        auth_fmt = ""
        if user:
            auth_fmt = f"{user}"
        elif token:
            md5 = hashlib.new("md5", usedforsecurity=False)
            md5.update(token.encode())
            auth_fmt = f"{md5.hexdigest()}"

        # For async connections, include event loop ID in alias to prevent
        # reusing connections from closed event loops
        loop_id_fmt = ""
        if use_async:
            try:
                loop = asyncio.get_running_loop()
                loop_id_fmt = f"loop{id(loop)}"
            except RuntimeError as e:
                error_msg = "Cannot create async connection: no running event loop. Please ensure you are running in an async context."
                raise ConnectionConfigException(message=error_msg) from e

        # different uri, auth, and event loop (for async) cannot share the same connection
        not_empty = [v for v in [use_async_fmt, uri, auth_fmt, loop_id_fmt] if v]
        using = "-".join(not_empty)

    if connections.has_connection(using):
        return using

    connections.connect(
        using,
        user,
        password,
        db_name,
        token,
        uri=uri,
        _async=use_async,
        _unbind_with_db=True,
        **kwargs,
    )
    logger.debug("Created new connection using: %s", using)
    return using
