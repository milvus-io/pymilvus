"""Low-level FieldData result decoders.

This module owns policy-free reads from protobuf ``FieldData`` cells. Result
consumers decide materialization policy and call these helpers for the shared
type facts: protobuf slot, row width, and validity-mask handling.
"""

import json
from functools import cached_property
from typing import Any, Iterator, List, Optional, Tuple

import numpy as np

from pymilvus.client import type_info
from pymilvus.client.types import DataType
from pymilvus.client.utils import sparse_parse_single_row
from pymilvus.exceptions import MilvusException, ParamError


def get_field_data(field_data: Any) -> Any:
    """Return the protobuf payload recorded by TypeInfo for ``field_data``."""
    field_type = field_data.type
    try:
        scalar_attr = type_info.get_scalar_attr(field_type)
        if scalar_attr is not None:
            return getattr(field_data.scalars, scalar_attr).data
        vector_attr = type_info.get_vector_attr(field_type)
        if vector_attr is not None:
            obj = getattr(field_data.vectors, vector_attr)
            return obj.data if field_type == DataType.FLOAT_VECTOR else obj
        field_attr = type_info.get_field_attr(field_type)
        if field_attr is not None:
            return getattr(field_data, field_attr)
    except ParamError:
        pass
    msg = f"Unsupported field type: {field_type}"
    raise MilvusException(msg)


def row_validity(field_data: Any) -> Any:
    if len(field_data.valid_data) > 0:
        return field_data.valid_data
    field = field_data.WhichOneof("field")
    if field in ("scalars", "vectors"):
        validity = getattr(field_data, field).valid_data
        if len(validity) > 0:
            return validity
    return field_data.valid_data


def is_null_cell(field_data: Any, logical_index: int) -> bool:
    return _is_null(row_validity(field_data), logical_index)


def _is_null(validity: Any, logical_index: int) -> bool:
    if validity and logical_index >= len(validity):
        raise MilvusException(message=f"Row validity is shorter than row {logical_index}")
    return bool(validity) and validity[logical_index] is False


def physical_index(field_data: Any, logical_index: int) -> int:
    validity = row_validity(field_data)
    if len(validity) == 0:
        return logical_index
    return sum(validity[:logical_index])


def dense_vector_width(dtype: DataType, dim: int) -> Optional[int]:
    if not type_info.is_dense_vector_type(dtype):
        return None
    if not type_info.is_byte_vector_type(dtype):
        return dim
    return type_info.row_width(dtype, dim)


def array_cell_length(array_cell: Any) -> int:
    """Return the populated length of one ScalarField array cell."""
    attr = _populated_array_attr(array_cell)
    if attr is None:
        return 0
    return len(getattr(array_cell, attr).data)


def decode_array_value(array_cell: Any, index: int) -> Any:
    """Decode one value from a ScalarField array cell."""
    attr = _populated_array_attr(array_cell)
    if attr is None:
        return None
    data = getattr(array_cell, attr).data
    if len(data) <= index:
        return None
    return data[index]


def decode_scalar_array(array_cell: Any) -> List[Any]:
    """Decode dense scalar output, including each nested Array's own bitmap."""
    attr = array_cell.WhichOneof("data")
    if attr is None:
        if array_cell.valid_data:
            raise MilvusException(message="Array validity has no typed payload")
        return []
    data = getattr(array_cell, attr).data
    validity = array_cell.valid_data
    if not validity and attr != "array_data":
        return list(data)
    if validity and len(validity) != len(data):
        raise MilvusException(message="Dense Array payload and validity lengths differ")
    result = []
    for index, value in enumerate(data):
        if validity and not validity[index]:
            result.append(None)
        elif attr == "array_data":
            result.append(decode_scalar_array(value))
        else:
            result.append(value)
    return result


def vector_array_length(vector_data: Any, element_type: DataType) -> int:
    """Return the number of vector values stored in one VectorArray row."""
    element_type = _resolve_vector_array_element_type(vector_data, element_type)
    if element_type == DataType.NONE:
        return 0
    if not type_info.is_dense_vector_type(element_type):
        raise ParamError(message=f"Unsupported vector array element type: {element_type}")

    width = dense_vector_width(element_type, vector_data.dim)
    if not width:
        if vector_data.valid_data or _vector_array_payload(vector_data, element_type):
            raise MilvusException(message="Vector Array has no dimension")
        return 0
    payload = _vector_array_payload(vector_data, element_type)
    if len(payload) % width:
        raise MilvusException(message="Vector Array payload has an invalid width")
    physical_length = len(payload) // width
    validity = vector_data.valid_data
    if validity:
        if sum(validity) != physical_length:
            raise MilvusException(message="Compact Vector Array payload and validity differ")
        return len(validity)
    return physical_length


def decode_vector_array_value(vector_data: Any, element_type: DataType, index: int) -> Any:
    """Decode one vector value from a VectorArray row using TypeInfo width facts."""
    element_type = _resolve_vector_array_element_type(vector_data, element_type)
    if element_type == DataType.NONE:
        return None
    if not type_info.is_dense_vector_type(element_type):
        raise ParamError(message=f"Unsupported vector array element type: {element_type}")

    width = dense_vector_width(element_type, vector_data.dim)
    if not width:
        return None
    payload = _vector_array_payload(vector_data, element_type)
    start = index * width
    end = start + width
    if len(payload) < end:
        return None
    value = payload[start:end]
    if element_type == DataType.FLOAT_VECTOR:
        return list(value)
    return value


def decode_array_cell(field_data: Any, logical_index: int) -> Any:
    array_data = field_data.scalars.array_data
    if logical_index >= len(array_data.data):
        return None
    if array_data.element_type not in (DataType.NONE, DataType.ARRAY) and (
        type_info.get_array_element_attr(array_data.element_type) is None
    ):
        raise MilvusException(message=f"Unsupported data type: {array_data.element_type}")
    return decode_scalar_array(array_data.data[logical_index])


def decode_vector_array_cell(
    field_data: Any,
    logical_index: int,
    *,
    split_vectors: bool = True,
) -> Any:
    vector_array = field_data.vectors.vector_array
    if logical_index >= len(vector_array.data):
        return []

    vector_data = vector_array.data[logical_index]
    element_type = vector_array.element_type
    if element_type == DataType.NONE:
        element_type = _resolve_vector_array_element_type(vector_data, element_type)
    if element_type == DataType.NONE:
        return []

    if not split_vectors:
        return _vector_array_payload(vector_data, element_type)

    length = vector_array_length(vector_data, element_type)
    values = []
    physical = 0
    validity = vector_data.valid_data
    width = dense_vector_width(element_type, vector_data.dim)
    payload = _vector_array_payload(vector_data, element_type)
    for logical in range(length):
        if validity and not validity[logical]:
            values.append(None)
        else:
            value = payload[physical * width : (physical + 1) * width]
            values.append(list(value) if element_type == DataType.FLOAT_VECTOR else value)
            physical += 1
    return values


def _vector_payload(field_data: Any, dense_vector_data: Any = None) -> Tuple[Any, Optional[int]]:
    if type_info.is_sparse_vector_type(field_data.type):
        return field_data.vectors.sparse_float_vector.contents, None
    width = dense_vector_width(field_data.type, field_data.vectors.dim)
    data = dense_vector_data if dense_vector_data is not None else get_field_data(field_data)
    return data, width


def _vector_at(data: Any, width: Optional[int], physical: int) -> Any:
    if width is None:
        return None if physical >= len(data) else sparse_parse_single_row(data[physical])
    start = physical * width
    end = start + width
    return None if len(data) < end else data[start:end]


class VectorFieldDecoder:
    """Share a lazy vector payload and compact row offsets across queries in one result."""

    def __init__(self, field_data: Any):
        self._field = field_data

    @cached_property
    def _payload(self):
        return _vector_payload(self._field)

    @cached_property
    def _prefix(self):
        return np.cumsum(row_validity(self._field))

    def iter_range(self, start: int, end: int) -> Iterator[Any]:
        """Yield in logical order, preserving earlier hits if a later row is invalid."""
        validity = row_validity(self._field)
        physical = None
        for index in range(start, end):
            if _is_null(validity, index):
                yield None
                continue

            # Empty and all-null queries need neither a payload nor a valid dimension.
            if physical is None:
                data, width = self._payload
                physical = int(self._prefix[start - 1]) if start and validity else start
            yield _vector_at(data, width, physical)
            physical += 1


def decode_cell(
    field_data: Any,
    logical_index: int,
    *,
    physical_index_override: Optional[int] = None,
    dense_vector_data: Optional[Any] = None,
    wrap_byte_vectors: bool = False,
    split_array_vectors: bool = True,
) -> Any:
    """Decode one FieldData cell into the current public Python value shape."""
    if is_null_cell(field_data, logical_index):
        return None

    field_type = field_data.type

    if field_type == DataType.JSON:
        data = field_data.scalars.json_data.data
        return None if logical_index >= len(data) else json.loads(data[logical_index])

    if field_type == DataType.ARRAY:
        return decode_array_cell(field_data, logical_index)

    if type_info.is_scalar_type(field_type):
        data = get_field_data(field_data)
        return None if logical_index >= len(data) else data[logical_index]

    if type_info.is_vector_type(field_type):
        physical = (
            physical_index(field_data, logical_index)
            if physical_index_override is None
            else physical_index_override
        )
        data, width = _vector_payload(field_data, dense_vector_data)
        value = _vector_at(data, width, physical)
        if value is not None and wrap_byte_vectors and type_info.is_byte_vector_type(field_type):
            return [value]
        return value

    if field_type == DataType._ARRAY_OF_VECTOR:
        return decode_vector_array_cell(
            field_data,
            logical_index,
            split_vectors=split_array_vectors,
        )

    msg = f"Unsupported field type: {field_type}"
    raise MilvusException(msg)


def decode_range(field_data: Any, start: int, end: int) -> List[Any]:
    field_type = field_data.type
    if type_info.is_scalar_type(field_type) and field_type != DataType.JSON:
        # Scalar payloads stay aligned with logical rows, including nullable fields.
        payload = get_field_data(field_data)
        data = list(payload[start:end])
        validity = row_validity(field_data)
        if validity and len(validity) != len(payload):
            raise MilvusException(message="Dense scalar payload and row validity lengths differ")
        if len(validity) == 0:
            return data
        return [value if valid else None for value, valid in zip(data, validity[start:end])]

    return [decode_cell(field_data, index) for index in range(start, end)]


def _resolve_vector_array_element_type(vector_data: Any, element_type: DataType) -> DataType:
    if element_type != DataType.NONE:
        return element_type
    if len(vector_data.float_vector.data) > 0:
        return DataType.FLOAT_VECTOR
    if len(vector_data.float16_vector) > 0:
        return DataType.FLOAT16_VECTOR
    if len(vector_data.bfloat16_vector) > 0:
        return DataType.BFLOAT16_VECTOR
    if len(vector_data.binary_vector) > 0:
        return DataType.BINARY_VECTOR
    if len(vector_data.int8_vector) > 0:
        return DataType.INT8_VECTOR
    return DataType.NONE


def _populated_array_attr(array_cell: Any) -> Optional[str]:
    for info in type_info.TYPE_INFO.values():
        attr = info.array_element_attr
        if attr is None:
            continue
        data = getattr(array_cell, attr, None)
        if data is not None and len(data.data) > 0:
            return attr
    return None


def _vector_array_payload(vector_data: Any, element_type: DataType) -> Any:
    if element_type == DataType.FLOAT_VECTOR:
        return vector_data.float_vector.data
    attr = type_info.get_vector_attr(element_type)
    if attr is not None:
        return getattr(vector_data, attr)
    return []
