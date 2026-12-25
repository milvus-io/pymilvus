import datetime
import importlib.util
import json
import logging
import struct
import time
from datetime import timedelta
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Tuple, Union

from dateutil.parser import isoparse

from pymilvus.exceptions import MilvusException, ParamError, SchemaMismatchRetryableException
from pymilvus.grpc_gen import common_pb2

from .constants import LOGICAL_BITS, LOGICAL_BITS_MASK
from .types import DataType

logger = logging.getLogger(__name__)

MILVUS = "milvus"
ZILLIZ = "zilliz"

valid_index_types = frozenset(
    {
        "GPU_IVF_FLAT",
        "GPU_IVF_PQ",
        "FLAT",
        "IVF_FLAT",
        "IVF_SQ8",
        "IVF_PQ",
        "HNSW",
        "BIN_FLAT",
        "BIN_IVF_FLAT",
        "DISKANN",
        "AUTOINDEX",
        "GPU_CAGRA",
        "GPU_BRUTE_FORCE",
    }
)

valid_index_params_keys = frozenset(
    {
        "nlist",
        "m",
        "nbits",
        "M",
        "efConstruction",
        "PQM",
        "n_trees",
        "intermediate_graph_degree",
        "graph_degree",
        "build_algo",
        "cache_dataset_on_device",
    }
)

valid_binary_index_types = frozenset(
    {
        "BIN_FLAT",
        "BIN_IVF_FLAT",
    }
)

valid_binary_metric_types = frozenset(
    {
        "JACCARD",
        "HAMMING",
        "TANIMOTO",
        "SUBSTRUCTURE",
        "SUPERSTRUCTURE",
    }
)


def check_status(status: common_pb2.Status):
    if status.code != 0 or status.error_code != 0:
        if status.error_code == common_pb2.SchemaMismatch:
            raise SchemaMismatchRetryableException.from_status(status)
        raise MilvusException.from_status(status)


def is_external_collection_schema_alter_unsupported(status: common_pb2.Status) -> bool:
    is_parameter_invalid = status.code == 1100 or status.error_code == common_pb2.IllegalArgument
    return is_parameter_invalid and (
        "alter collection schema operation is not supported for external collection"
        in status.reason
    )


def is_successful(status: common_pb2.Status):
    return status.code == 0 and status.error_code == 0


def current_time_ms() -> str:
    """Get current time in milliseconds as string."""
    return str(time.time_ns() // 1_000_000)


def hybridts_to_unixtime(ts: int):
    physical = ts >> LOGICAL_BITS
    return physical / 1000.0


def mkts_from_hybridts(
    hybridts: int,
    milliseconds: float = 0.0,
    delta: Optional[timedelta] = None,
) -> int:
    if not isinstance(milliseconds, (int, float)):
        raise MilvusException(message="parameter milliseconds should be type of int or float")

    if isinstance(delta, datetime.timedelta):
        milliseconds += delta.microseconds / 1000.0
    elif delta is not None:
        raise MilvusException(message="parameter delta should be type of datetime.timedelta")

    if not isinstance(hybridts, int):
        raise MilvusException(message="parameter hybridts should be type of int")

    logical = hybridts & LOGICAL_BITS_MASK
    physical = hybridts >> LOGICAL_BITS

    return int((int(physical + milliseconds) << LOGICAL_BITS) + logical)


def mkts_from_unixtime(
    epoch: float,
    milliseconds: float = 0.0,
    delta: Optional[timedelta] = None,
) -> int:
    if not isinstance(epoch, (int, float)):
        raise MilvusException(message="parameter epoch should be type of int or float")

    if not isinstance(milliseconds, (int, float)):
        raise MilvusException(message="parameter milliseconds should be type of int or float")

    if isinstance(delta, datetime.timedelta):
        milliseconds += delta.microseconds / 1000.0
    elif delta is not None:
        raise MilvusException(message="parameter delta should be type of datetime.timedelta")

    epoch += milliseconds / 1000.0
    int_msecs = int(epoch * 1000 // 1)
    return int(int_msecs << LOGICAL_BITS)


def mkts_from_datetime(
    d_time: datetime.datetime,
    milliseconds: float = 0.0,
    delta: Optional[timedelta] = None,
) -> int:
    if not isinstance(d_time, datetime.datetime):
        raise MilvusException(message="parameter d_time should be type of datetime.datetime")

    return mkts_from_unixtime(d_time.timestamp(), milliseconds=milliseconds, delta=delta)


def check_invalid_binary_vector(entities: List) -> bool:
    for entity in entities:
        if entity["type"] == DataType.BINARY_VECTOR:
            if not isinstance(entity["values"], list) or len(entity["values"]) == 0:
                return False

            dim = len(entity["values"][0]) * 8
            if dim == 0:
                return False

            for values in entity["values"]:
                if len(values) * 8 != dim:
                    return False
                if not isinstance(values, bytes):
                    return False
    return True


def len_of(field_data: Any) -> int:
    from .field_data_extractors import row_validity

    field_kind = field_data.WhichOneof("field")
    validity = row_validity(field_data)
    if validity:
        return len(validity)
    if field_kind == "scalars":
        scalar_kind = field_data.scalars.WhichOneof("data")
        if scalar_kind is None:
            raise MilvusException(message="Unsupported scalar type")
        scalar_field = getattr(field_data.scalars, scalar_kind)
        return len(scalar_field.data)

    if field_kind == "vectors":
        dim = field_data.vectors.dim
        vector_kind = field_data.vectors.WhichOneof("data")
        if vector_kind == "float_vector":
            total_len = len(field_data.vectors.float_vector.data)
            if total_len % dim != 0:
                raise MilvusException(
                    message=f"Invalid vector length: total_len={total_len}, dim={dim}"
                )
            return total_len // dim
        if vector_kind in ("bfloat16_vector", "float16_vector"):
            total_len = len(getattr(field_data.vectors, vector_kind))
            data_wide_in_bytes = 2
            if total_len % (dim * data_wide_in_bytes) != 0:
                raise MilvusException(
                    message=f"Invalid bfloat16 or float16 vector length: total_len={total_len}, dim={dim}"
                )
            return total_len // (dim * data_wide_in_bytes)
        if vector_kind == "sparse_float_vector":
            return len(field_data.vectors.sparse_float_vector.contents)
        if vector_kind == "int8_vector":
            total_len = len(field_data.vectors.int8_vector)
            return total_len // dim
        if vector_kind == "vector_array":
            return len(field_data.vectors.vector_array.data)

        total_len = len(field_data.vectors.binary_vector)
        return int(total_len / (dim / 8))

    if field_kind == "struct_arrays":
        return len_of(field_data.struct_arrays.fields[0])

    raise MilvusException(message="Unknown data type")


def traverse_rows_info(fields_info: Any, entities: List):
    location, primary_key_loc, auto_id_loc = {}, None, None

    for i, field in enumerate(fields_info):
        is_auto_id = False
        is_dynamic = False

        if field.get("auto_id", False):
            auto_id_loc = i
            is_auto_id = True

        if field.get("is_primary", False):
            primary_key_loc = i

        field_name = field["name"]
        location[field_name] = i

        if field.get("is_dynamic", False):
            is_dynamic = True

        for j, entity in enumerate(entities):
            if is_auto_id:
                if field_name in entity:
                    raise ParamError(
                        message=f"auto id enabled, {field_name} shouldn't in entities[{j}]"
                    )
                continue

            if is_dynamic and field_name in entity:
                raise ParamError(
                    message=f"dynamic field enabled, {field_name} shouldn't in entities[{j}]"
                )

    # though impossible from sdk
    if primary_key_loc is None:
        raise ParamError(message="primary key not found")

    return location, primary_key_loc, auto_id_loc


def traverse_info(fields_info: Any):
    location, primary_key_loc, auto_id_loc = {}, None, None
    for i, field in enumerate(fields_info):
        if field.get("is_primary", False):
            primary_key_loc = i

        if field.get("auto_id", False):
            auto_id_loc = i
            continue
        location[field["name"]] = i

    return location, primary_key_loc, auto_id_loc


def traverse_upsert_info(fields_info: Any):
    location, primary_key_loc = {}, None
    for i, field in enumerate(fields_info):
        if field.get("is_primary", False):
            primary_key_loc = i

        location[field["name"]] = i

    return location, primary_key_loc


def get_params(search_params: Dict):
    # after 2.5.2, all parameters of search_params can be written into one layer
    # no more parameters will be written searchParams.params
    # to ensure compatibility and milvus can still get a json format parameter
    # try to write all the parameters under searchParams into searchParams.Params
    params = dict(search_params.get("params", {}))
    for key, value in search_params.items():
        if key in params:
            if params[key] != value:
                raise ParamError(
                    message=f"ambiguous parameter: {key}, in search_param: {value}, in search_param.params: {params[key]}"
                )
        elif key != "params":
            params[key] = value

    return params


def get_server_type(host: str):
    return ZILLIZ if (isinstance(host, str) and "zilliz" in host.lower()) else MILVUS


def warn_ignored_tls_files(options: Dict[str, Any]) -> None:
    """Warn about the TLS files among the connection options that the connection does not use."""
    names = ("server_pem_path", "client_pem_path", "client_key_path", "ca_pem_path")
    ignored = [name for name in names if options.get(name)]
    if not options.get("secure"):
        reason = "secure is False, the connection is not encrypted"
    elif "server_pem_path" in ignored:
        ignored.remove("server_pem_path")
        reason = "server_pem_path selects one-way TLS, without a client certificate"
    elif len(ignored) < 3:
        reason = (
            "two-way TLS needs client_pem_path, client_key_path and ca_pem_path together, "
            "one-way TLS uses server_pem_path"
        )
    else:
        return

    if ignored:
        logger.warning("TLS options ignored: %s (%s)", ", ".join(ignored), reason)


def dumps(v: Union[dict, str]) -> str:
    # Use JSON serialization for dicts to ensure proper formatting
    # For other types (strings, numbers, booleans), use str() to maintain compatibility
    if isinstance(v, dict):
        return json.dumps(v, ensure_ascii=False, separators=(",", ":"))
    return str(v)


class SciPyHelper:
    _checked = False

    # whether scipy.sparse.*_matrix classes exists
    _matrix_available = False
    # whether scipy.sparse.*_array classes exists
    _array_available = False

    @classmethod
    def _init(cls):
        if cls._checked:
            return
        scipy_spec = importlib.util.find_spec("scipy")
        if scipy_spec is not None:
            # when scipy is not installed, find_spec("scipy.sparse") directly
            # throws exception instead of returning None.
            sparse_spec = importlib.util.find_spec("scipy.sparse")
            if sparse_spec is not None:
                scipy_sparse = importlib.util.module_from_spec(sparse_spec)
                sparse_spec.loader.exec_module(scipy_sparse)
                # all scipy.sparse.*_matrix classes are introduced in the same scipy
                # version, so we only need to check one of them.
                cls._matrix_available = hasattr(scipy_sparse, "csr_matrix")
                # all scipy.sparse.*_array classes are introduced in the same scipy
                # version, so we only need to check one of them.
                cls._array_available = hasattr(scipy_sparse, "csr_array")

        cls._checked = True

    @classmethod
    def is_spmatrix(cls, data: Any):
        cls._init()
        if not cls._matrix_available:
            return False

        # ruff: noqa: PLC0415
        from scipy.sparse import isspmatrix

        return isspmatrix(data)

    @classmethod
    def is_sparray(cls, data: Any):
        cls._init()
        if not cls._array_available:
            return False

        # ruff: noqa: PLC0415
        from scipy.sparse import issparse, isspmatrix

        return issparse(data) and not isspmatrix(data)

    @classmethod
    def is_scipy_sparse(cls, data: Any):
        return cls.is_spmatrix(data) or cls.is_sparray(data)


# in search results, if output fields includes a sparse float vector field, we
# will return a SparseRowOutputType for each entity. Using Dict for readability.
# TODO(SPARSE): to allow the user to specify output format.
SparseRowOutputType = Dict[int, float]


# this import will be called only during static type checking
if TYPE_CHECKING:
    from scipy.sparse import (
        bsr_array,
        coo_array,
        csc_array,
        csr_array,
        dia_array,
        dok_array,
        lil_array,
        spmatrix,
    )

# we accept the following types as input for sparse matrix in user facing APIs
# such as insert, search, etc.:
# - scipy sparse array/matrix family: csr, csc, coo, bsr, dia, dok, lil
# - iterable of iterables, each element(iterable) is a sparse vector with index
#   as key and value as float.
#   dict example: [{2: 0.33, 98: 0.72, ...}, {4: 0.45, 198: 0.52, ...}, ...]
#   list of tuple example: [[(2, 0.33), (98, 0.72), ...], [(4, 0.45), ...], ...]
#   both index/value can be str numbers: {'2': '3.1'}
SparseMatrixInputType = Union[
    Iterable[
        Union[
            SparseRowOutputType,
            Iterable[Tuple[int, float]],  # only type hint, we accept int/float like types
        ]
    ],
    "csc_array",
    "coo_array",
    "bsr_array",
    "dia_array",
    "dok_array",
    "lil_array",
    "csr_array",
    "spmatrix",
]


# parses plain bytes to a sparse float vector(SparseRowOutputType)
def sparse_parse_single_row(data: bytes) -> SparseRowOutputType:
    if len(data) % 8 != 0:
        raise ParamError(message=f"The length of data must be a multiple of 8, got {len(data)}")

    return dict(struct.iter_unpack("If", data))


def type_schema_to_dict(schema: Any) -> Dict:
    result = {
        "nullable": schema.nullable,
        "params": {kv.key: kv.value for kv in schema.type_params},
    }
    kind = schema.WhichOneof("kind")
    if kind == "array_element":
        result[kind] = type_schema_to_dict(schema.array_element)
    elif kind == "leaf_type":
        result[kind] = DataType(schema.leaf_type)
    return result


def convert_struct_fields_to_user_format(struct_array_fields: List[Dict]) -> List[Dict]:
    """Convert internal struct array fields to a user-friendly format.

    Args:
        struct_array_fields (List[Dict]): Struct field information from the server.

    Returns:
        List[Dict]: User-friendly field dictionaries.
    """
    converted_fields = []

    for struct_field_info in struct_array_fields:
        # Convert to user perspective: a field of type ARRAY with element_type STRUCT
        user_struct_field = {
            "field_id": struct_field_info.get("field_id"),
            "name": struct_field_info["name"],
            "description": struct_field_info.get("description", ""),
            "type": DataType.ARRAY,
            "element_type": DataType.STRUCT,
            "params": {},
        }
        if struct_field_info.get("external_field"):
            user_struct_field["external_field"] = struct_field_info["external_field"]
        if struct_field_info.get("nullable", False):
            user_struct_field["nullable"] = True

        # Keep the struct's own params, such as mmap_enabled and warmup
        struct_params = struct_field_info.get("params")
        if isinstance(struct_params, dict):
            user_struct_field["params"].update(struct_params)

        # Extract max_capacity from first field (all fields should have the same value)
        max_capacity = None
        for f in struct_field_info.get("fields", []):
            params = f.get("type_schema", {}).get("params", f.get("params", {}))
            if isinstance(params, dict) and params.get("max_capacity"):
                max_capacity = params["max_capacity"]
                if f.get("type_schema"):
                    max_capacity = int(max_capacity)
                break

        if max_capacity:
            user_struct_field["params"]["max_capacity"] = max_capacity

        # Convert struct sub-fields to user-defined types
        struct_fields = []
        for f in struct_field_info.get("fields", []):
            # Struct fields are always ARRAY or ARRAY_OF_VECTOR, so element_type must exist
            # Handle both cases: element_type as dict key or already converted DataType
            user_field_type = f.get("element_type")

            if user_field_type:
                struct_sub_field = {
                    "field_id": f.get("field_id"),
                    "name": strip_struct_sub_field_name(struct_field_info["name"], f["name"]),
                    "type": user_field_type,
                    "description": f.get("description", ""),
                }

                if f.get("external_field"):
                    struct_sub_field["external_field"] = f["external_field"]
                if f.get("element_nullable", False):
                    struct_sub_field["nullable"] = True

                params = f.get("params", {})
                if params and isinstance(params, dict):
                    cleaned_params = {k: v for k, v in params.items() if k != "max_capacity"}
                    if cleaned_params:
                        struct_sub_field["params"] = cleaned_params

                if user_field_type == DataType.ARRAY:
                    inner = f.get("type_schema", {}).get("array_element", {})
                    leaf = inner.get("array_element", {})
                    if "leaf_type" not in leaf:
                        raise MilvusException(message="Nested Array sub-field has no leaf type")
                    struct_sub_field["element_type"] = leaf["leaf_type"]
                    struct_sub_field["element_nullable"] = leaf.get("nullable", False)
                    inner_params = dict(inner.get("params", {}))
                    inner_params.update(leaf.get("params", {}))
                    for key in ("max_capacity", "max_length"):
                        if key in inner_params:
                            inner_params[key] = int(inner_params[key])
                    struct_sub_field.setdefault("params", {}).update(inner_params)

                struct_fields.append(struct_sub_field)

        user_struct_field["struct_fields"] = struct_fields
        converted_fields.append(user_struct_field)

    return converted_fields


def strip_struct_sub_field_name(struct_name: str, field_name: str) -> str:
    prefix = f"{struct_name}["
    if field_name.startswith(prefix) and field_name.endswith("]"):
        return field_name[len(prefix) : -1]
    return field_name


def validate_iso_timestamp(s: str) -> bool:
    try:
        isoparse(s)
    except (ValueError, TypeError):
        return False
    else:
        return True


def immutable_message_to_dict(msg: common_pb2.ImmutableMessage) -> Dict:
    """Convert a common_pb2.ImmutableMessage proto to a plain dict.

    Returns {"message_id": {"id": str, "wal_name": str} or None,
    "payload": bytes, "properties": dict}, where wal_name is the WALName
    enum name ("Unknown" | "RocksMQ" | "Pulsar" | "Kafka" | "WoodPecker" | "Test").
    Returns message_id=None when the proto's id field is unset.
    """
    message_id = None
    if msg.HasField("id"):
        message_id = {
            "id": msg.id.id,
            "wal_name": common_pb2.WALName.Name(msg.id.WAL_name),
        }
    return {
        "message_id": message_id,
        "payload": msg.payload,
        "properties": dict(msg.properties),
    }


def replicate_checkpoint_to_dict(cp: Optional[common_pb2.ReplicateCheckpoint]) -> Optional[Dict]:
    """Convert a common_pb2.ReplicateCheckpoint proto to a plain dict, or None if empty.

    Returns None when the proto is None or has all default values (no cluster_id,
    no pchannel, time_tick=0). The nested message_id is itself a dict with
    {"id": str, "wal_name": str} keys, where wal_name is the WALName enum name
    ("Unknown" | "RocksMQ" | "Pulsar" | "Kafka" | "WoodPecker" | "Test").
    Returns message_id=None when the proto's message_id field is unset.
    """
    if cp is None:
        return None
    if (
        not cp.cluster_id
        and not cp.pchannel
        and cp.time_tick == 0
        and not cp.HasField("message_id")
    ):
        return None
    message_id = None
    if cp.HasField("message_id"):
        message_id = {
            "id": cp.message_id.id,
            "wal_name": common_pb2.WALName.Name(cp.message_id.WAL_name),
        }
    return {
        "cluster_id": cp.cluster_id,
        "pchannel": cp.pchannel,
        "message_id": message_id,
        "time_tick": cp.time_tick,
    }
