from typing import Optional

from grpc._cython import cygrpc

from pymilvus.client.utils import current_time_ms
from pymilvus.exceptions import ParamError


def _api_level_md(
    context: Optional["CallContext"], grpc_compression: Optional[str] = None
) -> Optional[list]:
    metadata = context.to_grpc_metadata() if context is not None else None
    if grpc_compression is None:
        return metadata
    if grpc_compression not in ("gzip", "identity"):
        raise ParamError(message="grpc_compression must be 'gzip', 'identity', or None")
    # grpcio treats NoCompression (0) as an omitted call option. Its request
    # metadata key lets identity override a channel configured to use gzip.
    return [*(metadata or []), (cygrpc.GRPC_COMPRESSION_REQUEST_ALGORITHM_MD_KEY, grpc_compression)]


class CallContext:
    def __init__(self, db_name: str = "", client_request_id: str = ""):
        self._db_name = db_name
        self._client_request_id = client_request_id

    def to_grpc_metadata(self):
        return [
            ("dbname", self._db_name),
            ("client-request-id", self._client_request_id),
            ("client-request-unixmsec", current_time_ms()),
        ]

    def get_db_name(self):
        return self._db_name

    def with_db_name(self, db_name: str) -> "CallContext":
        return CallContext(db_name=db_name, client_request_id=self._client_request_id)
