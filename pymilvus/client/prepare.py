import base64
import datetime
import json
import logging
import re
import warnings
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Union

import numpy as np

from pymilvus.decorators import warn_deprecated_namespace
from pymilvus.exceptions import DataNotMatchException, ExceptionsMessage, ParamError
from pymilvus.function_chain import FunctionChain, FunctionChainStage
from pymilvus.grpc_gen import common_pb2 as common_types
from pymilvus.grpc_gen import milvus_pb2 as milvus_types
from pymilvus.grpc_gen import schema_pb2 as schema_types
from pymilvus.orm.schema import (
    CollectionSchema,
    FieldSchema,
    Function,
    FunctionScore,
    Highlighter,
    StructFieldSchema,
    isVectorDataType,
)
from pymilvus.orm.types import infer_dtype_by_scalar_data

from . import __version__, blob, check, entity_helper, ts_utils, utils
from .abstract import BaseRanker
from .call_context import CallContext
from .check import (
    check_id_and_data,
    check_pass_param,
    is_legal_collection_properties,
    validate_str,
)
from .constants import (
    CLUSTER_ID,
    COLLECTION_ID,
    DEFAULT_CONSISTENCY_LEVEL,
    DYNAMIC_FIELD_NAME,
    GROUP_BY_FIELD,
    GROUP_SIZE,
    HINTS,
    IS_EMBEDDING_LIST,
    ITER_SEARCH_BATCH_SIZE_KEY,
    ITER_SEARCH_CURSOR_KEY,
    ITER_SEARCH_ID_KEY,
    ITER_SEARCH_LAST_BOUND_KEY,
    ITER_SEARCH_V2_KEY,
    ITERATOR_FIELD,
    JSON_PATH,
    JSON_TYPE,
    ORDER_BY_FIELDS,
    PAGE_RETAIN_ORDER_FIELD,
    QUERY_GROUP_BY_FIELDS,
    QUERY_ITER_LAST_ELEMENT_OFFSET,
    QUERY_ITER_LAST_PK,
    RANK_GROUP_SCORER,
    REDUCE_STOP_FOR_BEST,
    SEARCH_AGGREGATION,
    STRICT_CAST,
    STRICT_GROUP_SIZE,
)
from .embedding_list import EmbeddingList
from .entity_helper import convert_to_array, convert_to_array_of_vector
from .field_ops import FieldOpsInput, normalize_field_ops
from .search_aggregation import SearchAggregation
from .type_info import (
    is_byte_vector_type,
    require_placeholder_type,
    require_vector_type_for_numpy_dtype,
)
from .types import (
    DataType,
    PlaceholderType,
    ResourceGroupConfig,
    SegmentState,
    get_consistency_level,
)
from .utils import get_params, traverse_info, traverse_upsert_info

_JSON_TYPE_MAP = {
    DataType.INT8: "Int8",
    DataType.INT16: "Int16",
    DataType.INT32: "Int32",
    DataType.INT64: "Int64",
    DataType.BOOL: "Bool",
    DataType.VARCHAR: "VarChar",
    DataType.STRING: "VarChar",
}


_STRUCT_FIELD_RE = re.compile(r"^(.+)\[(.+)\]$")
logger = logging.getLogger(__name__)


@dataclass
class PreparedSearch:
    """Normalized, locally validated search parameters ready for schema fetch and proto build."""

    collection_name: str
    anns_field: str
    param: Dict[str, Any]
    limit: int
    data: Any
    ids: Any
    expr: Optional[str]
    partition_names: Optional[List[str]]
    output_fields: Optional[List[str]]
    round_decimal: int
    ranker: Optional[Union[Function, FunctionScore]]
    function_chains: Optional[Union[FunctionChain, List[FunctionChain]]]
    highlighter: Optional[Highlighter]
    use_default_consistency: bool
    db_name: Optional[str]
    effective_db: str
    context: Optional[CallContext]
    needs_schema: bool
    extra_kwargs: Dict[str, Any]

    def to_request(
        self,
        schema: Optional[dict] = None,
        *,
        prepare_cls: Any = None,
    ) -> milvus_types.SearchRequest:
        req_kwargs = dict(self.extra_kwargs)
        if schema is not None:
            req_kwargs["schema"] = schema
        if self.db_name:
            req_kwargs["db_name"] = self.db_name
        builder = Prepare if prepare_cls is None else prepare_cls
        return builder.search_requests_with_expr(
            collection_name=self.collection_name,
            anns_field=self.anns_field,
            param=self.param,
            limit=self.limit,
            data=self.data,
            ids=self.ids,
            expr=self.expr,
            partition_names=self.partition_names,
            output_fields=self.output_fields,
            round_decimal=self.round_decimal,
            ranker=self.ranker,
            function_chains=self.function_chains,
            highlighter=self.highlighter,
            use_default_consistency=self.use_default_consistency,
            **req_kwargs,
        )


def prepare_search(
    *,
    collection_name: str,
    anns_field: str,
    param: Dict[str, Any],
    limit: int,
    data: Any = None,
    ids: Any = None,
    expr: Optional[str] = None,
    partition_names: Optional[List[str]] = None,
    output_fields: Optional[List[str]] = None,
    round_decimal: int = -1,
    timeout: Optional[float] = None,
    ranker: Optional[Union[Function, FunctionScore]] = None,
    function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None,
    highlighter: Optional[Highlighter] = None,
    db_name: Optional[str] = None,
    server_address: str = "",
    context: Optional[CallContext] = None,
    extra_kwargs: Optional[Mapping[str, Any]] = None,
) -> PreparedSearch:
    """Validate and normalize search inputs shared by ``search()`` and ``execute_dql()``."""
    item_kwargs = dict(extra_kwargs) if extra_kwargs else {}

    if isinstance(ids, (int, str)):
        ids = [ids]
    check_id_and_data(ids, data)

    if item_kwargs.get("search_aggregation") is not None:
        logger.warning(
            "search_aggregation is set; search limit=%s is ignored and bucket count comes from SearchAggregation.size",
            limit,
        )

    if isinstance(data, list) and len(data) > 0 and isinstance(data[0], EmbeddingList):
        data = [emb_list.to_flat_array() for emb_list in data]
        item_kwargs[IS_EMBEDDING_LIST] = True

    needs_schema = (
        bool(anns_field)
        and not item_kwargs.get("schema")
        and data is not None
        and not entity_helper.entity_is_sparse_matrix(data)
        and isinstance(data, (list, tuple))
        and len(data) > 0
        and isinstance(data[0], bytes)
    )

    check_pass_param(
        limit=limit,
        round_decimal=round_decimal,
        anns_field=anns_field,
        partition_name_array=partition_names,
        output_fields=output_fields,
        guarantee_timestamp=item_kwargs.get("guarantee_timestamp"),
        timeout=timeout,
    )

    explicit_db = db_name or None
    if explicit_db:
        item_context = (
            context.with_db_name(explicit_db)
            if context is not None
            else CallContext(db_name=explicit_db)
        )
        effective_db = explicit_db
    else:
        effective_db = context.get_db_name() if context else ""
        item_context = context

    use_default_consistency = ts_utils.construct_guarantee_ts(
        collection_name, item_kwargs, server_address, effective_db
    )

    return PreparedSearch(
        collection_name=collection_name,
        anns_field=anns_field,
        param=param,
        limit=limit,
        data=data,
        ids=ids,
        expr=expr,
        partition_names=partition_names,
        output_fields=output_fields,
        round_decimal=round_decimal,
        ranker=ranker,
        function_chains=function_chains,
        highlighter=highlighter,
        use_default_consistency=use_default_consistency,
        db_name=explicit_db,
        effective_db=effective_db,
        context=item_context,
        needs_schema=needs_schema,
        extra_kwargs=item_kwargs,
    )


class Prepare:
    @staticmethod
    def _rls_context(kwargs: Mapping) -> Dict:
        context = {}
        for name, expected_type in (("rls_principal", str), ("skip_rls", bool)):
            if name in kwargs:
                value = kwargs[name]
                if not isinstance(value, expected_type):
                    raise ParamError(message=f"{name} must be a {expected_type.__name__}")
                context[name] = value
        return context

    @classmethod
    def create_collection_request(
        cls,
        collection_name: str,
        fields: Union[Dict[str, Iterable], CollectionSchema],
        **kwargs,
    ) -> milvus_types.CreateCollectionRequest:
        """
        Args:
            fields (Union(Dict[str, Iterable], CollectionSchema)).

                {"fields": [
                        {"name": "A", "type": DataType.INT32}
                        {"name": "B", "type": DataType.INT64, "auto_id": True, "is_primary": True},
                        {"name": "C", "type": DataType.FLOAT},
                        {"name": "Vec", "type": DataType.FLOAT_VECTOR, "params": {"dim": 128}}]
                }

        Returns:
            milvus_types.CreateCollectionRequest
        """

        if isinstance(fields, CollectionSchema):
            schema = cls.get_schema_from_collection_schema(collection_name, fields)
        else:
            schema = cls.get_schema(collection_name, fields, **kwargs)

        consistency_level = get_consistency_level(
            kwargs.get("consistency_level", DEFAULT_CONSISTENCY_LEVEL)
        )

        req = milvus_types.CreateCollectionRequest(
            collection_name=collection_name,
            schema=bytes(schema.SerializeToString()),
            consistency_level=consistency_level,
        )

        properties = kwargs.get("properties")
        if is_legal_collection_properties(properties):
            properties = [
                common_types.KeyValuePair(key=str(k), value=str(v)) for k, v in properties.items()
            ]
            req.properties.extend(properties)

        same_key = set(kwargs.keys()).intersection({"num_shards", "shards_num"})
        if len(same_key) > 0:
            if len(same_key) > 1:
                msg = "got both num_shards and shards_num in kwargs, expected only one of them"
                raise ParamError(message=msg)

            num_shards = kwargs[next(iter(same_key))]
            if not isinstance(num_shards, int):
                msg = f"invalid num_shards type, got {type(num_shards)}, expected int"
                raise ParamError(message=msg)
            req.shards_num = num_shards

        num_partitions = kwargs.get("num_partitions")
        if num_partitions is not None:
            if not isinstance(num_partitions, int) or isinstance(num_partitions, bool):
                msg = f"invalid num_partitions type, got {type(num_partitions)}, expected int"
                raise ParamError(message=msg)
            if num_partitions < 1:
                msg = f"The specified num_partitions should be greater than or equal to 1, got {num_partitions}"
                raise ParamError(message=msg)
            req.num_partitions = num_partitions

        return req

    @classmethod
    def get_schema_from_collection_schema(
        cls,
        collection_name: str,
        fields: CollectionSchema,
    ) -> schema_types.CollectionSchema:
        coll_description = fields.description
        if not isinstance(coll_description, (str, bytes)):
            msg = (
                f"description [{coll_description}] has type {type(coll_description).__name__}, "
                "but expected one of: bytes, str"
            )
            raise ParamError(message=msg)

        if fields.enable_namespace:
            warn_deprecated_namespace("enable_namespace")

        schema = schema_types.CollectionSchema(
            name=collection_name,
            autoID=fields.auto_id,
            description=coll_description,
            enable_dynamic_field=fields.enable_dynamic_field,
            enable_namespace=fields.enable_namespace,
            external_source=fields.external_source,
            external_spec=fields.external_spec,
        )
        for f in fields.fields:
            field_schema = schema_types.FieldSchema(
                name=f.name,
                data_type=f.dtype,
                description=f.description,
                is_primary_key=f.is_primary,
                default_value=f.default_value,
                nullable=f.nullable,
                element_nullable=f.element_nullable,
                autoID=f.auto_id,
                is_partition_key=f.is_partition_key,
                is_dynamic=f.is_dynamic,
                element_type=f.element_type,
                is_clustering_key=f.is_clustering_key,
                is_function_output=f.is_function_output,
                external_field=f.external_field,
            )
            for k, v in f.params.items():
                kv_pair = common_types.KeyValuePair(
                    key=str(k) if k != "mmap_enabled" else "mmap.enabled",
                    value=(
                        json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                        if not isinstance(v, str)
                        else str(v)
                    ),
                )
                field_schema.type_params.append(kv_pair)

            schema.fields.append(field_schema)

        for struct in fields.struct_fields:
            schema.struct_array_fields.append(cls.get_struct_array_field_schema(struct))

        for f in fields.functions:
            function_schema = cls.convert_function_to_function_schema(f)
            schema.functions.append(function_schema)

        return schema

    @staticmethod
    def get_struct_array_field_schema(
        struct: StructFieldSchema,
    ) -> schema_types.StructArrayFieldSchema:
        if struct.max_capacity is None:
            raise ParamError(message=f"max_capacity not set for struct field: {struct.name}")

        struct._check_fields()
        struct_schema = schema_types.StructArrayFieldSchema(
            name=struct.name,
            fields=[],
            description=struct.description,
            nullable=struct.nullable,
            external_field=struct.external_field,
        )

        if struct.params:
            for k, v in struct.params.items():
                kv_pair = common_types.KeyValuePair(
                    key=str(k) if k != "mmap_enabled" else "mmap.enabled",
                    value=(
                        json.dumps(v, ensure_ascii=False, separators=(",", ":"))
                        if not isinstance(v, str)
                        else str(v)
                    ),
                )
                struct_schema.type_params.append(kv_pair)

        for f in struct.fields:
            struct_schema.fields.append(
                Prepare.get_struct_sub_field_schema(f, struct.nullable, struct.max_capacity)
            )

        return struct_schema

    @staticmethod
    def get_struct_sub_field_schema(
        field: FieldSchema, row_nullable: bool, max_capacity: Optional[int] = None
    ) -> schema_types.FieldSchema:
        validation = StructFieldSchema()
        validation._fields = [field]
        validation._check_fields()
        proto, _, _ = Prepare.get_field_schema(field.to_dict())
        proto.nullable = row_nullable
        proto.element_nullable = field.nullable
        proto.element_type = field.dtype
        proto.data_type = (
            DataType._ARRAY_OF_VECTOR if isVectorDataType(field.dtype) else DataType.ARRAY
        )
        params = dict(field.params)
        if "max_capacity" in field._kwargs:
            params.setdefault("max_capacity", field._kwargs["max_capacity"])
        if field.dtype == DataType.ARRAY:
            if "max_capacity" not in params:
                raise ParamError(
                    message=f"max_capacity is required for Array sub-field {field.name}"
                )
            inner_capacity = params.pop("max_capacity")
            leaf_params = {}
            if "max_length" in params:
                leaf_params["max_length"] = params.pop("max_length")
            leaf = schema_types.TypeSchema(
                leaf_type=field.element_type,
                nullable=field.element_nullable,
                type_params=Prepare._schema_type_params(leaf_params),
            )
            inner = schema_types.TypeSchema(
                nullable=field.nullable,
                array_element=leaf,
                type_params=Prepare._schema_type_params({"max_capacity": inner_capacity}),
            )
            proto.type_schema.CopyFrom(
                schema_types.TypeSchema(nullable=row_nullable, array_element=inner)
            )
            if max_capacity is not None:
                proto.type_schema.type_params.extend(
                    Prepare._schema_type_params({"max_capacity": max_capacity})
                )
        if max_capacity is not None:
            params["max_capacity"] = max_capacity
        del proto.type_params[:]
        proto.type_params.extend(Prepare._schema_type_params(params))
        return proto

    @staticmethod
    def _schema_type_params(params: Dict) -> List:
        return [
            common_types.KeyValuePair(
                key="mmap.enabled" if key == "mmap_enabled" else str(key),
                value=value if isinstance(value, str) else json.dumps(value),
            )
            for key, value in params.items()
        ]

    @staticmethod
    def struct_field_path(field_name: str) -> Optional[tuple]:
        if "[" not in field_name and "]" not in field_name:
            return None
        match = re.fullmatch(r"([A-Za-z_][A-Za-z_0-9]*)\[([A-Za-z_][A-Za-z_0-9]*)\]", field_name)
        if match is None:
            raise ParamError(message=f"Invalid struct sub-field path: {field_name}")
        return match.groups()

    @staticmethod
    def prepare_collection_field(
        field: FieldSchema,
    ) -> Union[FieldSchema, schema_types.FieldSchema]:
        if Prepare.struct_field_path(field.name) is None:
            return field
        if not field.nullable:
            raise ParamError(message="Adding a struct sub-field requires nullable=True")
        # The proto keeps the name s[x]; the server resolves the parent struct
        # from it and normalizes row nullability.
        return Prepare.get_struct_sub_field_schema(field, row_nullable=False)

    @staticmethod
    def get_field_schema(
        field: Dict,
        primary_field: Optional[str] = None,
        auto_id_field: Optional[str] = None,
    ) -> (schema_types.FieldSchema, Optional[str], Optional[str]):
        field_name = field.get("name")
        if field_name is None:
            raise ParamError(message="You should specify the name of field!")

        data_type = field.get("type")
        if data_type is None:
            raise ParamError(message="You should specify the data type of field!")
        if not isinstance(data_type, (int, DataType)):
            raise ParamError(message="Field type must be of DataType!")

        is_primary = field.get("is_primary", False)
        if not isinstance(is_primary, bool):
            raise ParamError(message="is_primary must be boolean")
        if is_primary:
            if primary_field is not None:
                raise ParamError(message="A collection should only have one primary field")
            if DataType(data_type) not in [DataType.INT64, DataType.VARCHAR]:
                msg = "int64 and varChar are the only supported types of primary key"
                raise ParamError(message=msg)
            primary_field = field_name

        nullable = field.get("nullable", False)
        if not isinstance(nullable, bool):
            raise ParamError(message="nullable must be boolean")

        auto_id = field.get("auto_id", False)
        if not isinstance(auto_id, bool):
            raise ParamError(message="auto_id must be boolean")
        if auto_id:
            if auto_id_field is not None:
                raise ParamError(message="A collection should only have one autoID field")
            if DataType(data_type) != DataType.INT64:
                msg = "int64 is the only supported type of automatic generated id"
                raise ParamError(message=msg)
            auto_id_field = field_name

        field_schema = schema_types.FieldSchema(
            name=field_name,
            data_type=data_type,
            description=field.get("description", ""),
            is_primary_key=is_primary,
            autoID=auto_id,
            is_partition_key=field.get("is_partition_key", False),
            is_clustering_key=field.get("is_clustering_key", False),
            nullable=nullable,
            element_nullable=field.get("element_nullable", False),
            default_value=field.get("default_value"),
            element_type=field.get("element_type"),
            external_field=field.get("external_field", ""),
        )

        type_params = field.get("params", {})
        if not isinstance(type_params, dict):
            raise ParamError(message="params should be dictionary type")
        kvs = [
            common_types.KeyValuePair(
                key=str(k) if k != "mmap_enabled" else "mmap.enabled",
                value=str(v),
            )
            for k, v in type_params.items()
        ]
        field_schema.type_params.extend(kvs)

        return field_schema, primary_field, auto_id_field

    @classmethod
    def get_schema(
        cls,
        collection_name: str,
        fields: Dict[str, Iterable],
        **kwargs,
    ) -> schema_types.CollectionSchema:
        if not isinstance(fields, dict):
            raise ParamError(message="Param fields must be a dict")

        if (
            fields.get("struct_fields")
            or fields.get("struct_array_fields")
            or any(
                CollectionSchema._is_struct_array_field_dict(field)
                for field in fields.get("fields") or []
            )
        ):
            raise ParamError(
                message="Struct fields are not supported in a dict schema, "
                "define them with CollectionSchema and StructFieldSchema"
            )

        all_fields = fields.get("fields")
        if all_fields is None:
            raise ParamError(message="Param fields must contain key 'fields'")
        if len(all_fields) == 0:
            raise ParamError(message="Param fields value cannot be empty")

        enable_dynamic_field = kwargs.get("enable_dynamic_field", False)
        if "enable_dynamic_field" in fields:
            enable_dynamic_field = fields["enable_dynamic_field"]

        enable_namespace = kwargs.get("enable_namespace", False)
        if "enable_namespace" in fields:
            enable_namespace = fields["enable_namespace"]
        if enable_namespace:
            warn_deprecated_namespace("enable_namespace")

        schema = schema_types.CollectionSchema(
            name=collection_name,
            autoID=False,
            description=fields.get("description", ""),
            enable_dynamic_field=enable_dynamic_field,
            enable_namespace=enable_namespace,
        )

        primary_field, auto_id_field = None, None
        for field in all_fields:
            field_schema, primary_field, auto_id_field = cls.get_field_schema(
                field, primary_field, auto_id_field
            )
            schema.fields.append(field_schema)
        return schema

    @classmethod
    def alter_collection_schema_request(
        cls,
        collection_name: str,
        field_schema: Optional[FieldSchema] = None,
        func: Optional[Function] = None,
        drop_field_name: Optional[str] = None,
        drop_field_id: Optional[int] = None,
        drop_function_name: Optional[str] = None,
        drop_function_output_fields: bool = False,
        index_name: str = "",
        index_extra_params: Optional[Dict] = None,
    ) -> milvus_types.AlterCollectionSchemaRequest:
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

        if is_drop:
            valid_drop_identifiers = [
                drop_field_name is not None and drop_field_name != "",
                drop_field_id is not None and drop_field_id > 0,
                drop_function_name is not None and drop_function_name != "",
            ]
            if sum(valid_drop_identifiers) != 1:
                raise ParamError(
                    message="Must specify exactly one valid Drop identifier (drop_field_name/drop_field_id/drop_function_name)"
                )

            drop_request = milvus_types.AlterCollectionSchemaRequest.DropRequest()
            if drop_field_name is not None and drop_field_name != "":
                drop_request.field_name = drop_field_name
            elif drop_field_id is not None and drop_field_id > 0:
                drop_request.field_id = drop_field_id
            else:
                drop_request.function_name = drop_function_name
                drop_request.drop_function_output_fields = drop_function_output_fields

            action = milvus_types.AlterCollectionSchemaRequest.Action(drop_request=drop_request)
        else:
            field_infos = []
            func_schemas = []

            if field_schema is not None:
                if Prepare.struct_field_path(field_schema.name) is not None and (
                    func is not None or index_name or index_extra_params
                ):
                    raise ParamError(message="Struct sub-field add cannot bind a function or index")
                if isinstance(field_schema, schema_types.FieldSchema):
                    field_schema_proto = field_schema
                else:
                    field_schema_proto, _, _ = cls.get_field_schema(field_schema.to_dict())

                field_info = milvus_types.AlterCollectionSchemaRequest.FieldInfo(
                    field_schema=field_schema_proto,
                    index_name=index_name,
                )
                if index_extra_params:
                    for tk, tv in index_extra_params.items():
                        if tv is not None:
                            field_info.extra_params.append(
                                common_types.KeyValuePair(key=str(tk), value=utils.dumps(tv))
                            )
                field_infos.append(field_info)

            if func is not None:
                func_schemas.append(cls.convert_function_to_function_schema(func))

            add_request = milvus_types.AlterCollectionSchemaRequest.AddRequest(
                field_infos=field_infos,
                func_schema=func_schemas,
            )

            action = milvus_types.AlterCollectionSchemaRequest.Action(add_request=add_request)

        return milvus_types.AlterCollectionSchemaRequest(
            collection_name=collection_name,
            action=action,
        )

    @classmethod
    def drop_collection_request(cls, collection_name: str) -> milvus_types.DropCollectionRequest:
        return milvus_types.DropCollectionRequest(collection_name=collection_name)

    @classmethod
    def truncate_collection_request(
        cls, collection_name: str
    ) -> milvus_types.TruncateCollectionRequest:
        return milvus_types.TruncateCollectionRequest(collection_name=collection_name)

    @classmethod
    def drop_collection_function_request(
        cls, collection_name: str, function_name: str
    ) -> milvus_types.DropCollectionFunctionRequest:
        return milvus_types.DropCollectionFunctionRequest(
            collection_name=collection_name, function_name=function_name
        )

    @classmethod
    def add_collection_function_request(
        cls, collection_name: str, f: Function
    ) -> milvus_types.AddCollectionFunctionRequest:
        function_schema = cls.convert_function_to_function_schema(f)
        return milvus_types.AddCollectionFunctionRequest(
            collection_name=collection_name, functionSchema=function_schema
        )

    @classmethod
    def alter_collection_function_request(
        cls, collection_name: str, function_name: str, f: Function
    ) -> milvus_types.AlterCollectionFunctionRequest:
        function_schema = cls.convert_function_to_function_schema(f)
        return milvus_types.AlterCollectionFunctionRequest(
            collection_name=collection_name,
            function_name=function_name,
            functionSchema=function_schema,
        )

    @classmethod
    def add_collection_field_request(
        cls,
        collection_name: str,
        field_schema: FieldSchema,
    ) -> milvus_types.AddCollectionFieldRequest:
        field_schema_proto, _, _ = cls.get_field_schema(field=field_schema.to_dict())
        return milvus_types.AddCollectionFieldRequest(
            collection_name=collection_name,
            schema=bytes(field_schema_proto.SerializeToString()),
        )

    @classmethod
    def add_collection_struct_field_request(
        cls,
        collection_name: str,
        struct_field_schema: StructFieldSchema,
    ) -> milvus_types.AddCollectionStructFieldRequest:
        return milvus_types.AddCollectionStructFieldRequest(
            collection_name=collection_name,
            struct_array_field_schema=cls.get_struct_array_field_schema(struct_field_schema),
        )

    @classmethod
    def describe_collection_request(
        cls,
        collection_name: str,
    ) -> milvus_types.DescribeCollectionRequest:
        return milvus_types.DescribeCollectionRequest(collection_name=collection_name)

    @classmethod
    def alter_collection_request(
        cls,
        collection_name: str,
        properties: Optional[Dict] = None,
        delete_keys: Optional[List[str]] = None,
    ) -> milvus_types.AlterCollectionRequest:
        kvs = []
        if properties:
            kvs = [common_types.KeyValuePair(key=k, value=str(v)) for k, v in properties.items()]

        return milvus_types.AlterCollectionRequest(
            collection_name=collection_name, properties=kvs, delete_keys=delete_keys
        )

    @classmethod
    def alter_collection_field_request(
        cls, collection_name: str, field_name: str, field_param: Dict
    ) -> milvus_types.AlterCollectionFieldRequest:
        kvs = []
        if field_param:
            kvs = [common_types.KeyValuePair(key=k, value=str(v)) for k, v in field_param.items()]
        return milvus_types.AlterCollectionFieldRequest(
            collection_name=collection_name, field_name=field_name, properties=kvs
        )

    @classmethod
    def collection_stats_request(cls, collection_name: str):
        return milvus_types.CollectionStatsRequest(collection_name=collection_name)

    @classmethod
    def show_collections_request(cls, collection_names: Optional[List[str]] = None):
        req = milvus_types.ShowCollectionsRequest()
        if collection_names:
            if not isinstance(collection_names, (list,)):
                msg = f"collection_names must be a list of strings, but got: {collection_names}"
                raise ParamError(message=msg)
            for collection_name in collection_names:
                check_pass_param(collection_name=collection_name)
            req.collection_names.extend(collection_names)
            req.type = milvus_types.ShowType.InMemory
        return req

    @classmethod
    def rename_collections_request(cls, old_name: str, new_name: str, new_db_name: str):
        return milvus_types.RenameCollectionRequest(
            oldName=old_name, newName=new_name, newDBName=new_db_name
        )

    @classmethod
    def create_partition_request(cls, collection_name: str, partition_name: str):
        return milvus_types.CreatePartitionRequest(
            collection_name=collection_name, partition_name=partition_name
        )

    @classmethod
    def drop_partition_request(cls, collection_name: str, partition_name: str):
        return milvus_types.DropPartitionRequest(
            collection_name=collection_name, partition_name=partition_name
        )

    @classmethod
    def has_partition_request(cls, collection_name: str, partition_name: str):
        return milvus_types.HasPartitionRequest(
            collection_name=collection_name, partition_name=partition_name
        )

    @classmethod
    def partition_stats_request(cls, collection_name: str, partition_name: str):
        return milvus_types.PartitionStatsRequest(
            collection_name=collection_name, partition_name=partition_name
        )

    @classmethod
    def show_partitions_request(
        cls,
        collection_name: str,
        partition_names: Optional[List[str]] = None,
        type_in_memory: bool = False,
    ):
        check_pass_param(collection_name=collection_name, partition_name_array=partition_names)
        req = milvus_types.ShowPartitionsRequest(collection_name=collection_name)
        if partition_names:
            if not isinstance(partition_names, (list,)):
                msg = f"partition_names must be a list of strings, but got: {partition_names}"
                raise ParamError(message=msg)
            for partition_name in partition_names:
                check_pass_param(partition_name=partition_name)
            req.partition_names.extend(partition_names)
        if type_in_memory is False:
            req.type = milvus_types.ShowType.All
        else:
            req.type = milvus_types.ShowType.InMemory
        return req

    @classmethod
    def get_loading_progress(
        cls, collection_name: str, partition_names: Optional[List[str]] = None
    ):
        check_pass_param(collection_name=collection_name, partition_name_array=partition_names)
        req = milvus_types.GetLoadingProgressRequest(collection_name=collection_name)
        if partition_names:
            req.partition_names.extend(partition_names)
        return req

    @classmethod
    def get_load_state(cls, collection_name: str, partition_names: Optional[List[str]] = None):
        check_pass_param(collection_name=collection_name, partition_name_array=partition_names)
        req = milvus_types.GetLoadStateRequest(collection_name=collection_name)
        if partition_names:
            req.partition_names.extend(partition_names)
        return req

    @classmethod
    def empty(cls):
        warnings.warn(
            "Prepare.empty() is deprecated and will be removed in a future version.",
            DeprecationWarning,
            stacklevel=2,
        )

    @classmethod
    def register_link_request(cls):
        return milvus_types.RegisterLinkRequest()

    @classmethod
    def partition_name(cls, collection_name: str, partition_name: str):
        if not isinstance(collection_name, str):
            raise ParamError(message="collection_name must be of str type")
        if not isinstance(partition_name, str):
            raise ParamError(message="partition_name must be of str type")
        return milvus_types.PartitionName(collection_name=collection_name, tag=partition_name)

    @staticmethod
    def _is_input_field(field: Dict, is_upsert: bool):
        return (not field.get("auto_id", False) or is_upsert) and not field.get(
            "is_function_output", False
        )

    @staticmethod
    def _function_output_field_names(fields_info: List[Dict]):
        return [field["name"] for field in fields_info if field.get("is_function_output", False)]

    @staticmethod
    def _num_input_fields(fields_info: List[Dict], is_upsert: bool):
        return sum(1 for field in fields_info if Prepare._is_input_field(field, is_upsert))

    @staticmethod
    def _process_struct_field(
        field_name: str,
        values: Any,
        struct_info: Dict,
        struct_sub_field_info: Dict,
        struct_sub_fields_data: Dict,
    ):
        """Process a single struct field's data.

        Args:
            field_name: Name of the struct field
            values: List of struct values
            struct_info: Info about the struct field
            struct_sub_field_info: Two-level dict [struct_name][field_name] -> field info
            struct_sub_fields_data: Two-level dict [struct_name][field_name] -> FieldData
        """
        # Convert numpy ndarray to list if needed
        if isinstance(values, np.ndarray):
            values = values.tolist()

        relevant_field_info = struct_sub_field_info[field_name]
        relevant_fields_data = struct_sub_fields_data[field_name]
        if values is None:
            if not struct_info.get("nullable", False):
                msg = f"Field '{field_name}': Expected list, got NoneType"
                raise TypeError(msg)
            Prepare._add_empty_struct_data(relevant_field_info, relevant_fields_data, valid=False)
            return

        if not isinstance(values, list):
            msg = f"Field '{field_name}': Expected list, got {type(values).__name__}"
            raise TypeError(msg)

        # Get expected fields for this specific struct
        expected_fields = {field["name"]: field for field in struct_info["fields"]}

        # Handle empty array - create empty data structures
        if not values:
            Prepare._add_empty_struct_data(relevant_field_info, relevant_fields_data)
            return

        # Validate and collect values
        field_values = Prepare._validate_and_collect_struct_values(
            values, expected_fields, field_name
        )

        Prepare._process_struct_values(field_values, relevant_field_info, relevant_fields_data)

    @staticmethod
    def _add_empty_struct_data(
        struct_field_info: Dict, struct_sub_fields_data: Dict, valid: bool = True
    ):
        """Add empty data for struct fields."""
        for field_name, field_info in struct_field_info.items():
            field_data = struct_sub_fields_data[field_name]
            if field_info.get("nullable", False):
                field_data.valid_data.append(valid)

            if not valid:
                continue

            if field_info["type"] == DataType.ARRAY:
                field_data.scalars.array_data.element_type = field_info["element_type"]
                field_data.scalars.array_data.data.append(convert_to_array([], field_info))
            elif field_info["type"] == DataType._ARRAY_OF_VECTOR:
                field_data.vectors.dim = Prepare._get_dim_value(field_info)
                field_data.vectors.vector_array.dim = field_data.vectors.dim
                field_data.vectors.vector_array.element_type = field_info["element_type"]
                field_data.vectors.vector_array.data.append(
                    convert_to_array_of_vector([], field_info)
                )

    @staticmethod
    def _validate_and_collect_struct_values(
        values: List, expected_fields: Dict, struct_field_name: str = ""
    ) -> Dict[str, List]:
        """Validate struct items and collect field values."""
        field_values = {field: [] for field in expected_fields}
        field_prefix = f"Field '{struct_field_name}': " if struct_field_name else ""

        for idx, struct_item in enumerate(values):
            if not isinstance(struct_item, dict):
                msg = f"{field_prefix}Element at index {idx} must be dict, got {type(struct_item).__name__}"
                raise TypeError(msg)

            # Validate fields
            actual_fields = set(struct_item.keys())
            missing_fields = {
                name
                for name, info in expected_fields.items()
                if name not in actual_fields and not info.get("element_nullable", False)
            }
            extra_fields = actual_fields - expected_fields.keys()

            if missing_fields:
                msg = f"{field_prefix}Element at index {idx} missing required fields: {missing_fields}"
                raise ValueError(msg)
            if extra_fields:
                msg = f"{field_prefix}Element at index {idx} has unexpected fields: {extra_fields}"
                raise ValueError(msg)

            # Collect values
            for field_name, field_info in expected_fields.items():
                value = struct_item.get(field_name)
                if value is None and not field_info.get("element_nullable", False):
                    msg = f"{field_prefix}Field '{field_name}' in element at index {idx} cannot be None"
                    raise ValueError(msg)
                field_values[field_name].append(value)

        return field_values

    @staticmethod
    def _process_struct_values(
        field_values: Dict[str, List], struct_field_info: Dict, struct_sub_fields_data: Dict
    ):
        """Process collected struct field values."""
        for field_name, values in field_values.items():
            field_data = struct_sub_fields_data[field_name]
            field_info = struct_field_info[field_name]

            if field_info["type"] == DataType.ARRAY:
                field_data.scalars.array_data.element_type = field_info["element_type"]
                field_data.scalars.array_data.data.append(convert_to_array(values, field_info))
            elif field_info["type"] == DataType._ARRAY_OF_VECTOR:
                field_data.vectors.dim = Prepare._get_dim_value(field_info)
                field_data.vectors.vector_array.dim = field_data.vectors.dim
                field_data.vectors.vector_array.element_type = field_info["element_type"]
                field_data.vectors.vector_array.data.append(
                    convert_to_array_of_vector(values, field_info)
                )
            else:
                raise ParamError(message=f"Unsupported data type: {field_info['type']}")
            if field_info.get("nullable", False):
                field_data.valid_data.append(True)

    @staticmethod
    def _get_dim_value(field_info: Dict) -> int:
        """Extract dimension value from field info."""
        dim_value = field_info.get("params", {}).get("dim", 0)
        return int(dim_value) if isinstance(dim_value, str) else dim_value

    @staticmethod
    def _strip_struct_sub_field_name(struct_name: str, field_name: str) -> str:
        prefix = f"{struct_name}["
        if field_name.startswith(prefix) and field_name.endswith("]"):
            return field_name[len(prefix) : -1]
        return field_name

    @staticmethod
    def _match_struct_sub_field_name(
        field_name: str, struct_sub_field_info: Dict[str, Dict[str, Dict]]
    ) -> Optional[str]:
        """Return the parent struct when field_name uses known struct[sub-field] storage form."""
        m = _STRUCT_FIELD_RE.match(field_name)
        if m:
            struct_name, sub_field_name = m.groups()
            if sub_field_name in struct_sub_field_info.get(struct_name, {}):
                return struct_name
        return None

    @staticmethod
    def _raise_struct_sub_field_update_error(
        field_name: str, struct_name: str, partial_update: bool
    ) -> None:
        if partial_update:
            msg = (
                f"Partial struct update is unsupported for struct sub-field `{field_name}`; "
                f"update the whole struct field `{struct_name}` instead"
            )
        else:
            msg = (
                f"Struct sub-field `{field_name}` cannot be used as a top-level field; "
                f"write the whole struct field `{struct_name}` instead"
            )
        raise DataNotMatchException(message=msg)

    @staticmethod
    def _setup_struct_data_structures(struct_fields_info: Optional[List[Dict]]):
        """Setup common data structures for struct field processing.

        Returns:
            Tuple containing:
            - struct_fields_data: Dict of FieldData for struct fields
            - struct_info_map: Dict mapping struct field names to their info
            - struct_sub_fields_data: Two-level Dict of FieldData for
                sub-fields [struct_name][field_name]
            - struct_sub_field_info: Two-level Dict mapping sub-field names
                to their info [struct_name][field_name]
            - input_struct_field_info: List of struct fields info
        """
        struct_fields_data = {}
        struct_info_map = {}
        struct_sub_fields_data = {}
        struct_sub_field_info = {}
        input_struct_field_info = []

        if struct_fields_info:
            normalized_struct_fields_info = []
            for struct_field_info in struct_fields_info:
                struct_name = struct_field_info["name"]
                normalized_struct = dict(struct_field_info)
                normalized_struct["type"] = normalized_struct.get("type", DataType._ARRAY_OF_STRUCT)
                normalized_fields = []
                for field in struct_field_info["fields"]:
                    normalized_field = dict(field)
                    normalized_field["name"] = Prepare._strip_struct_sub_field_name(
                        struct_name, field["name"]
                    )
                    params = dict(normalized_field.get("params", {}) or {})
                    if "max_capacity" not in params and "max_capacity" in normalized_struct:
                        params["max_capacity"] = normalized_struct["max_capacity"]
                    normalized_field["params"] = params
                    normalized_fields.append(normalized_field)
                normalized_struct["fields"] = normalized_fields
                normalized_struct_fields_info.append(normalized_struct)

            struct_fields_data = {
                field["name"]: schema_types.FieldData(field_name=field["name"], type=field["type"])
                for field in normalized_struct_fields_info
            }
            input_struct_field_info = normalized_struct_fields_info
            struct_info_map = {struct["name"]: struct for struct in normalized_struct_fields_info}

            # Use two-level maps to avoid overwrite when different structs have fields
            # with same name
            # First level: struct name, Second level: field name
            for struct_field_info in normalized_struct_fields_info:
                struct_name = struct_field_info["name"]
                struct_sub_fields_data[struct_name] = {}
                struct_sub_field_info[struct_name] = {}

                for field in struct_field_info["fields"]:
                    field_name = field["name"]
                    field_data = schema_types.FieldData(field_name=field_name, type=field["type"])
                    struct_sub_fields_data[struct_name][field_name] = field_data
                    struct_sub_field_info[struct_name][field_name] = field

        return (
            struct_fields_data,
            struct_info_map,
            struct_sub_fields_data,
            struct_sub_field_info,
            input_struct_field_info,
        )

    @staticmethod
    def _parse_row_request(
        request: Union[milvus_types.InsertRequest, milvus_types.UpsertRequest],
        fields_info: List[Dict],
        struct_fields_info: List[Dict],
        enable_dynamic: bool,
        entities: List,
    ):
        input_fields_info = [
            field for field in fields_info if Prepare._is_input_field(field, is_upsert=False)
        ]
        # check if pk exists in entities
        primary_field_info = next(
            (field for field in fields_info if field.get("is_primary", False)), None
        )
        if (
            primary_field_info
            and primary_field_info.get("auto_id", False)
            and entities
            and primary_field_info["name"] in entities[0]
        ):
            input_fields_info.append(primary_field_info)

        function_output_field_names = Prepare._function_output_field_names(fields_info)
        fields_data = {
            field["name"]: schema_types.FieldData(field_name=field["name"], type=field["type"])
            for field in input_fields_info
        }
        field_info_map = {field["name"]: field for field in input_fields_info}

        # Local cache for temporary byte lists for bytes vector fields
        # key: field_data object id, value: list of bytes
        vector_bytes_cache: Dict[int, List[bytes]] = {}

        (
            struct_fields_data,
            struct_info_map,
            struct_sub_fields_data,
            struct_sub_field_info,
            input_struct_field_info,
        ) = Prepare._setup_struct_data_structures(struct_fields_info)

        if enable_dynamic:
            d_field = schema_types.FieldData(
                field_name=DYNAMIC_FIELD_NAME, is_dynamic=True, type=DataType.JSON
            )
            fields_data[d_field.field_name] = d_field
            field_info_map[d_field.field_name] = d_field

        try:
            for entity in entities:
                if not isinstance(entity, dict):
                    msg = f"expected Dict, got '{type(entity).__name__}'"
                    raise TypeError(msg)
                for k, v in entity.items():
                    if k not in fields_data and k not in struct_fields_data:
                        if k in function_output_field_names:
                            raise DataNotMatchException(
                                message=ExceptionsMessage.InsertUnexpectedFunctionOutputField % k
                            )

                        if not enable_dynamic:
                            raise DataNotMatchException(
                                message=ExceptionsMessage.InsertUnexpectedField % k
                            )

                    if k in fields_data:
                        field_info, field_data = field_info_map[k], fields_data[k]
                        if field_info.get("nullable", False) or field_info.get(
                            "default_value", None
                        ):
                            field_data.valid_data.append(v is not None)
                        entity_helper.pack_field_value_to_field_data(
                            v, field_data, field_info, vector_bytes_cache
                        )
                    elif k in struct_fields_data:
                        # Array of structs format
                        try:
                            Prepare._process_struct_field(
                                k,
                                v,
                                struct_info_map[k],
                                struct_sub_field_info,
                                struct_sub_fields_data,
                            )
                        except (TypeError, ValueError) as e:
                            raise DataNotMatchException(
                                message=f"{ExceptionsMessage.FieldDataInconsistent % (k, 'struct array', type(v))} Detail: {e!s}"
                            ) from e

                for field in input_fields_info:
                    key = field["name"]
                    if key in entity:
                        continue

                    field_info, field_data = field_info_map[key], fields_data[key]
                    if field_info.get("nullable", False) or field_info.get("default_value", None):
                        field_data.valid_data.append(False)
                        entity_helper.pack_field_value_to_field_data(
                            None, field_data, field_info, vector_bytes_cache
                        )
                    else:
                        raise DataNotMatchException(
                            message=ExceptionsMessage.InsertMissedField % key
                        )
                for struct in input_struct_field_info:
                    key = struct["name"]
                    if key in entity:
                        continue
                    if struct.get("nullable", False):
                        Prepare._add_empty_struct_data(
                            struct_sub_field_info[key], struct_sub_fields_data[key], valid=False
                        )
                    else:
                        raise DataNotMatchException(
                            message=ExceptionsMessage.InsertMissedField % key
                        )
                if enable_dynamic:
                    json_dict = {
                        k: v
                        for k, v in entity.items()
                        if k not in fields_data and k not in struct_fields_data
                    }
                    json_value = entity_helper.convert_to_json(json_dict)
                    d_field.scalars.json_data.data.append(json_value)

        except (TypeError, ValueError) as e:
            raise DataNotMatchException(message=ExceptionsMessage.DataTypeInconsistent) from e

        # reconstruct the struct array fields data
        for struct in input_struct_field_info:
            struct_name = struct["name"]
            struct_field_data = struct_fields_data[struct_name]
            for field_info in struct["fields"]:
                # Use two-level map to get the correct sub-field data
                field_name = field_info["name"]
                struct_field_data.struct_arrays.fields.append(
                    struct_sub_fields_data[struct_name][field_name]
                )

        # Flush all bytes vector field temporary byte lists to optimize memory usage
        for field_data in fields_data.values():
            entity_helper.flush_vector_bytes(field_data, vector_bytes_cache)

        request.fields_data.extend(fields_data.values())
        request.fields_data.extend(struct_fields_data.values())
        for field_data in request.fields_data:
            entity_helper.sync_row_validity(field_data)

        expected_num_input_fields = (
            len(input_fields_info) + len(input_struct_field_info) + (1 if enable_dynamic else 0)
        )

        if len(request.fields_data) != expected_num_input_fields:
            msg = f"{ExceptionsMessage.FieldsNumInconsistent}, expected {expected_num_input_fields} fields, got {len(request.fields_data)}"
            raise ParamError(message=msg)

        return request

    @staticmethod
    def _parse_upsert_row_request(
        request: Union[milvus_types.InsertRequest, milvus_types.UpsertRequest],
        fields_info: List[Dict],
        struct_fields_info: List[Dict],
        enable_dynamic: bool,
        entities: List,
        partial_update: bool = False,
    ):
        input_fields_info = [
            field for field in fields_info if Prepare._is_input_field(field, is_upsert=True)
        ]
        function_output_field_names = Prepare._function_output_field_names(fields_info)
        fields_data = {
            field["name"]: schema_types.FieldData(field_name=field["name"], type=field["type"])
            for field in input_fields_info
        }
        field_info_map = {field["name"]: field for field in input_fields_info}
        field_len = {field["name"]: 0 for field in input_fields_info}

        # Local cache for temporary byte lists for bytes vector fields
        # key: field_data object id, value: list of bytes
        vector_bytes_cache: Dict[int, List[bytes]] = {}

        (
            struct_fields_data,
            struct_info_map,
            struct_sub_fields_data,
            struct_sub_field_info,
            input_struct_field_info,
        ) = Prepare._setup_struct_data_structures(struct_fields_info)
        for struct in input_struct_field_info:
            field_len[struct["name"]] = 0

        if enable_dynamic:
            d_field = schema_types.FieldData(
                field_name=DYNAMIC_FIELD_NAME, is_dynamic=True, type=DataType.JSON
            )
            fields_data[d_field.field_name] = d_field
            field_info_map[d_field.field_name] = d_field
            field_len[DYNAMIC_FIELD_NAME] = 0

        try:
            for entity in entities:
                if not isinstance(entity, dict):
                    msg = f"expected Dict, got '{type(entity).__name__}'"
                    raise TypeError(msg)
                for k, v in entity.items():
                    if k not in fields_data and k not in struct_fields_data:
                        if k in function_output_field_names:
                            raise DataNotMatchException(
                                message=ExceptionsMessage.InsertUnexpectedFunctionOutputField % k
                            )

                        struct_name = Prepare._match_struct_sub_field_name(k, struct_sub_field_info)
                        if struct_name is not None:
                            Prepare._raise_struct_sub_field_update_error(
                                k, struct_name, partial_update
                            )

                        if not enable_dynamic:
                            raise DataNotMatchException(
                                message=ExceptionsMessage.InsertUnexpectedField % k
                            )

                    if k in fields_data:
                        field_info, field_data = field_info_map[k], fields_data[k]
                        if field_info.get("nullable", False) or field_info.get(
                            "default_value", None
                        ):
                            field_data.valid_data.append(v is not None)
                        entity_helper.pack_field_value_to_field_data(
                            v, field_data, field_info, vector_bytes_cache
                        )
                        field_len[k] += 1
                    elif k in struct_fields_data:
                        # Handle struct field (array of structs)
                        try:
                            Prepare._process_struct_field(
                                k,
                                v,
                                struct_info_map[k],
                                struct_sub_field_info,
                                struct_sub_fields_data,
                            )
                        except (TypeError, ValueError) as e:
                            raise DataNotMatchException(
                                message=f"{ExceptionsMessage.FieldDataInconsistent % (k, 'struct array', type(v))} Detail: {e!s}"
                            ) from e
                        field_len[k] += 1
                for field in input_fields_info:
                    key = field["name"]
                    if key in entity:
                        continue

                    # Skip missing field validation for partial updates
                    # Also skip set null value or default value for partial updates,
                    # in case of field is updated to null
                    if partial_update:
                        continue
                    field_info, field_data = field_info_map[key], fields_data[key]
                    if field_info.get("nullable", False) or field_info.get("default_value", None):
                        field_data.valid_data.append(False)
                        field_len[key] += 1
                        entity_helper.pack_field_value_to_field_data(
                            None, field_data, field_info, vector_bytes_cache
                        )
                    else:
                        raise DataNotMatchException(
                            message=ExceptionsMessage.InsertMissedField % key
                        )
                for struct in input_struct_field_info:
                    key = struct["name"]
                    if key in entity or partial_update:
                        continue
                    if struct.get("nullable", False):
                        Prepare._add_empty_struct_data(
                            struct_sub_field_info[key], struct_sub_fields_data[key], valid=False
                        )
                    else:
                        raise DataNotMatchException(
                            message=ExceptionsMessage.InsertMissedField % key
                        )
                if enable_dynamic:
                    json_dict = {
                        k: v
                        for k, v in entity.items()
                        if k not in fields_data and k not in struct_fields_data
                    }
                    json_value = entity_helper.convert_to_json(json_dict)
                    d_field.scalars.json_data.data.append(json_value)
                    field_len[DYNAMIC_FIELD_NAME] += 1

        except (TypeError, ValueError) as e:
            raise DataNotMatchException(message=ExceptionsMessage.DataTypeInconsistent) from e

        if partial_update:
            # cause partial_update won't set null for missing fields,
            # so the field_len must be the same
            row_counts = {v for v in field_len.values() if v > 0}
            if len(row_counts) > 1:
                counts = list(row_counts)
                raise DataNotMatchException(
                    message=ExceptionsMessage.InsertFieldsLenInconsistent % (counts[0], counts[1])
                )

        fields_data = {k: v for k, v in fields_data.items() if field_len[k] > 0}
        # Flush all bytes vector field temporary byte lists to optimize memory usage
        for field_data in fields_data.values():
            entity_helper.flush_vector_bytes(field_data, vector_bytes_cache)

        request.fields_data.extend(fields_data.values())

        if partial_update:
            struct_field_names = [
                struct["name"]
                for struct in input_struct_field_info
                if field_len[struct["name"]] > 0
            ]
        else:
            struct_field_names = [struct["name"] for struct in input_struct_field_info]

        if struct_field_names:
            # reconstruct the struct array fields data (same as in insert)
            for struct in input_struct_field_info:
                struct_name = struct["name"]
                if struct_name not in struct_field_names:
                    continue
                struct_field_data = struct_fields_data[struct_name]
                for field_info in struct["fields"]:
                    # Use two-level map to get the correct sub-field data
                    field_name = field_info["name"]
                    struct_field_data.struct_arrays.fields.append(
                        struct_sub_fields_data[struct_name][field_name]
                    )
            request.fields_data.extend(
                struct_fields_data[struct_name] for struct_name in struct_field_names
            )
        for field_data in request.fields_data:
            entity_helper.sync_row_validity(field_data)

        for field in input_fields_info:
            is_dynamic = False
            field_name = field["name"]

            if field.get("is_dynamic", False):
                is_dynamic = True

            for j, entity in enumerate(entities):
                if is_dynamic and field_name in entity:
                    raise ParamError(
                        message=f"dynamic field enabled, {field_name} shouldn't in entities[{j}]"
                    )

        # Include struct fields in expected count (if not partial update)
        struct_field_count = len(input_struct_field_info) if not partial_update else 0
        expected_num_input_fields = (
            len(input_fields_info) + struct_field_count + (1 if enable_dynamic else 0)
        )

        if not partial_update and len(request.fields_data) != expected_num_input_fields:
            msg = f"{ExceptionsMessage.FieldsNumInconsistent}, expected {expected_num_input_fields} fields, got {len(request.fields_data)}"
            raise ParamError(message=msg)

        return request

    @classmethod
    def row_insert_param(
        cls,
        collection_name: str,
        entities: List,
        partition_name: str,
        fields_info: Dict,
        struct_fields_info: Optional[Dict] = None,
        schema_timestamp: int = 0,
        enable_dynamic: bool = False,
        namespace: Optional[str] = None,
        **kwargs,
    ):
        if not fields_info:
            raise ParamError(message="Missing collection meta to validate entities")

        if namespace is not None:
            warn_deprecated_namespace("namespace")

        # insert_request.hash_keys won't be filled in client.
        p_name = partition_name if isinstance(partition_name, str) else ""
        request = milvus_types.InsertRequest(
            collection_name=collection_name,
            partition_name=p_name,
            num_rows=len(entities),
            schema_timestamp=schema_timestamp,
            namespace=namespace,
            **cls._rls_context(kwargs),
        )

        return cls._parse_row_request(
            request, fields_info, struct_fields_info, enable_dynamic, entities
        )

    @classmethod
    def row_upsert_param(
        cls,
        collection_name: str,
        entities: List,
        partition_name: str,
        fields_info: Any,
        struct_fields_info: Any = None,
        enable_dynamic: bool = False,
        schema_timestamp: int = 0,
        partial_update: bool = False,
        field_ops: FieldOpsInput = None,
        **kwargs,
    ):
        if not fields_info:
            raise ParamError(message="Missing collection meta to validate entities")

        # upsert_request.hash_keys won't be filled in client.
        p_name = partition_name if isinstance(partition_name, str) else ""
        ops = normalize_field_ops(field_ops)
        # Non-REPLACE ops imply partial_update semantics; auto-promote so
        # callers do not need to set both kwargs explicitly.
        effective_partial_update = (
            partial_update or bool(ops) or kwargs.get("write_condition") is not None
        )
        request = milvus_types.UpsertRequest(
            collection_name=collection_name,
            partition_name=p_name,
            num_rows=len(entities),
            schema_timestamp=schema_timestamp,
            partial_update=effective_partial_update,
            **cls._rls_context(kwargs),
        )

        struct_fields_info = cls._prepare_struct_path_replace(entities, struct_fields_info, ops)
        request = cls._parse_upsert_row_request(
            request,
            fields_info,
            struct_fields_info,
            enable_dynamic,
            entities,
            effective_partial_update,
        )
        cls._apply_field_ops(request, ops)
        cls._apply_write_condition(request, kwargs.get("write_condition"), fields_info)
        return request

    @staticmethod
    def _apply_write_condition(
        request: milvus_types.UpsertRequest, condition: Optional[Dict[str, Any]], fields_info: Any
    ):
        if condition is None:
            return
        if not isinstance(condition, dict) or set(condition) - {"field", "op", "on_missing"}:
            raise ParamError(
                message="write_condition must contain field, op and optional on_missing"
            )
        field = condition.get("field")
        op = condition.get("op")
        missing = condition.get("on_missing", "insert")
        if not isinstance(field, str) or not field:
            raise ParamError(message="write_condition.field must be a nonempty field name")
        if not isinstance(op, str) or op.lower() not in ("gt", "gte"):
            raise ParamError(message="write_condition.op must be gt or gte")
        if not isinstance(missing, str) or missing.lower() not in ("insert", "skip", "error"):
            raise ParamError(message="write_condition.on_missing must be insert, skip or error")
        if field not in {info["name"] for info in fields_info}:
            raise DataNotMatchException(
                message=f"write_condition field {field!r} is absent from cached schema"
            )
        if field not in {data.field_name for data in request.fields_data}:
            raise ParamError(message="write_condition version column must be supplied")
        op_value = {"gt": milvus_types.WriteCondition.GT, "gte": milvus_types.WriteCondition.GTE}[
            op.lower()
        ]
        for operation in request.field_ops:
            if operation.op != schema_types.FieldPartialUpdateOp.REPLACE and (
                operation.field_name == field or op_value == milvus_types.WriteCondition.GTE
            ):
                raise ParamError(message="write_condition is incompatible with field_ops")
        request.write_condition.CopyFrom(
            milvus_types.WriteCondition(
                field=field,
                op=op_value,
                on_missing={
                    "insert": milvus_types.WriteCondition.INSERT_IF_MISSING,
                    "skip": milvus_types.WriteCondition.SKIP_IF_MISSING,
                    "error": milvus_types.WriteCondition.ERROR_IF_MISSING,
                }[missing.lower()],
            )
        )

    @staticmethod
    def _pre_insert_batch_check(
        entities: List,
        fields_info: Any,
    ):
        for entity in entities:
            if (
                entity.get("name") is None
                or entity.get("values") is None
                or entity.get("type") is None
            ):
                raise ParamError(
                    message="Missing param in entities, a field must have type, name and values"
                )
        if not fields_info:
            raise ParamError(message="Missing collection meta to validate entities")

        location, primary_key_loc, _ = traverse_info(fields_info)

        # though impossible from sdk
        if primary_key_loc is None:
            raise ParamError(message="primary key not found")

        expected_num_input_fields = Prepare._num_input_fields(fields_info, is_upsert=False)

        if len(entities) != expected_num_input_fields:
            msg = f"expected number of fields: {expected_num_input_fields}, actual number of fields in entities: {len(entities)}"
            raise ParamError(message=msg)

        return location

    @staticmethod
    def _pre_upsert_batch_check(
        entities: List,
        fields_info: Any,
        partial_update: bool = False,
    ):
        for entity in entities:
            if (
                entity.get("name") is None
                or entity.get("values") is None
                or entity.get("type") is None
            ):
                raise ParamError(
                    message="Missing param in entities, a field must have type, name and values"
                )
        if not fields_info:
            raise ParamError(message="Missing collection meta to validate entities")

        location, primary_key_loc = traverse_upsert_info(fields_info)

        # though impossible from sdk
        if primary_key_loc is None:
            raise ParamError(message="primary key not found")

        # Skip field count validation for partial updates
        if not partial_update:
            expected_num_input_fields = Prepare._num_input_fields(fields_info, is_upsert=True)

            if len(entities) != expected_num_input_fields:
                msg = f"expected number of fields: {expected_num_input_fields}, actual number of fields in entities: {len(entities)}"
                raise ParamError(message=msg)

        return location

    @staticmethod
    def _parse_batch_request(
        request: Union[milvus_types.InsertRequest, milvus_types.UpsertRequest],
        entities: List,
        fields_info: Any,
        location: Dict,
    ):
        pre_field_size = 0
        try:
            for entity in entities:
                latest_field_size = entity_helper.get_input_num_rows(entity.get("values"))
                if latest_field_size != 0:
                    if pre_field_size not in (0, latest_field_size):
                        raise ParamError(
                            message=(
                                f"Field data size misaligned for field [{entity.get('name')}] "
                                f"got size=[{latest_field_size}] "
                                f"alignment size=[{pre_field_size}]"
                            )
                        )
                    pre_field_size = latest_field_size
            if pre_field_size == 0:
                raise ParamError(message=ExceptionsMessage.NumberRowsInvalid)
            request.num_rows = pre_field_size
            for entity in entities:
                field_name = entity.get("name")
                field_data = entity_helper.entity_to_field_data(
                    entity, fields_info[location[field_name]], request.num_rows
                )
                request.fields_data.append(field_data)
        except (TypeError, ValueError) as e:
            raise DataNotMatchException(message=ExceptionsMessage.DataTypeInconsistent) from e

        if pre_field_size == 0:
            raise ParamError(message=ExceptionsMessage.NumberRowsInvalid)
        request.num_rows = pre_field_size
        return request

    @classmethod
    def batch_insert_param(
        cls,
        collection_name: str,
        entities: List,
        partition_name: str,
        fields_info: Any,
        **kwargs,
    ):
        location = cls._pre_insert_batch_check(entities, fields_info)
        tag = partition_name if isinstance(partition_name, str) else ""
        request = milvus_types.InsertRequest(
            collection_name=collection_name, partition_name=tag, **cls._rls_context(kwargs)
        )

        return cls._parse_batch_request(
            request,
            entities,
            fields_info,
            location,
        )

    @classmethod
    def batch_upsert_param(
        cls,
        collection_name: str,
        entities: List,
        partition_name: str,
        fields_info: Any,
        partial_update: bool = False,
        field_ops: FieldOpsInput = None,
        **kwargs,
    ):
        ops = normalize_field_ops(field_ops)
        # Non-REPLACE ops imply partial_update semantics; auto-promote before
        # the arity check so callers can omit unchanged columns when passing
        # field_ops without also setting partial_update=True explicitly.
        effective_partial_update = partial_update or bool(ops)
        location = cls._pre_upsert_batch_check(entities, fields_info, effective_partial_update)
        tag = partition_name if isinstance(partition_name, str) else ""
        request = milvus_types.UpsertRequest(
            collection_name=collection_name,
            partition_name=tag,
            partial_update=effective_partial_update,
            **cls._rls_context(kwargs),
        )

        request = cls._parse_batch_request(request, entities, fields_info, location)
        cls._apply_field_ops(request, ops)
        return request

    @staticmethod
    def _prepare_struct_path_replace(
        entities: List,
        struct_fields_info: Optional[List[Dict]],
        field_ops: Dict[str, schema_types.FieldPartialUpdateOp],
    ) -> Optional[List[Dict]]:
        if not struct_fields_info or not field_ops:
            return struct_fields_info
        selected_structs = []
        for struct in struct_fields_info:
            name = struct["name"]
            op = field_ops.get(name)
            if op is None or op.op != schema_types.FieldPartialUpdateOp.PATH_REPLACE:
                selected_structs.append(struct)
                continue
            # Parse only the shape needed to select operand columns. The server
            # validates the index range and applies the replacement to old rows.
            match = re.fullmatch(r"\[(?:0|[1-9][0-9]*)\](?:\[([^\[\]\s]+)\])?", op.path)
            if match is None:
                raise ParamError(
                    message=f"PATH_REPLACE on struct {name!r} requires [index] or [index][child]"
                )
            child = match.group(1)
            selected_struct = struct
            if child is not None:
                fields = [
                    field
                    for field in struct["fields"]
                    if Prepare._strip_struct_sub_field_name(name, field["name"]) == child
                ]
                if not fields:
                    raise DataNotMatchException(
                        message=f"PATH_REPLACE child {child!r} not found in {name!r}"
                    )
                selected_struct = {**struct, "fields": fields}
            for entity in entities:
                if not isinstance(entity, dict):
                    continue  # The row parser reports invalid entity types.
                value = entity.get(name)
                is_array = isinstance(value, list) or (
                    isinstance(value, np.ndarray) and value.ndim > 0
                )
                if not is_array or len(value) != 1:
                    raise DataNotMatchException(
                        message=f"PATH_REPLACE requires exactly one element for struct field {name!r} in every row"
                    )
                if child is not None and isinstance(value[0], dict) and child not in value[0]:
                    raise ParamError(
                        message=f"PATH_REPLACE operand for struct field {name!r} must explicitly contain child {child!r}"
                    )
            selected_structs.append(selected_struct)
        return selected_structs

    @staticmethod
    def _apply_field_ops(
        request: Union[milvus_types.InsertRequest, milvus_types.UpsertRequest],
        field_ops: "dict[str, schema_types.FieldPartialUpdateOp]",
    ) -> None:
        """Append FieldPartialUpdateOp directives to ``request.field_ops``.

        The ops are emitted independently of the ``fields_data`` contents so
        an op targeting a field not present in ``fields_data`` reaches the
        server and produces a descriptive validation error — client-side
        filtering would hide user typos.
        """
        if not field_ops:
            return
        for field_name, op in field_ops.items():
            entry = request.field_ops.add()
            entry.CopyFrom(op)
            entry.field_name = field_name

    @classmethod
    def delete_request(
        cls,
        collection_name: str,
        filter: str,
        partition_name: Optional[str] = None,
        consistency_level: Optional[Union[int, str]] = None,
        **kwargs,
    ):
        check.validate_strs(
            collection_name=collection_name,
            filter=filter,
        )
        check.validate_nullable_strs(partition_name=partition_name)

        return milvus_types.DeleteRequest(
            collection_name=collection_name,
            partition_name=partition_name,
            expr=filter,
            consistency_level=get_consistency_level(consistency_level),
            expr_template_values=cls.prepare_expression_template(kwargs.get("expr_params", {})),
            **cls._rls_context(kwargs),
        )

    @classmethod
    def _prepare_placeholder_str(
        cls,
        data: Any,
        is_embedding_list: bool = False,
        vector_data_type: Optional[DataType] = None,
    ):
        # sparse vector
        if entity_helper.entity_is_sparse_matrix(data):
            pl_type = require_placeholder_type(DataType.SPARSE_FLOAT_VECTOR, is_embedding_list)
            pl_values = entity_helper.sparse_rows_to_proto(data).contents

        elif isinstance(data[0], np.ndarray):
            vector_type = require_vector_type_for_numpy_dtype(data[0].dtype)
            pl_type = require_placeholder_type(vector_type, is_embedding_list)
            if not is_byte_vector_type(vector_type):
                pl_values = (blob.vector_float_to_bytes(entity) for entity in data)
            else:
                pl_values = (array.tobytes() for array in data)

        elif isinstance(data[0], bytes):
            pl_type = require_placeholder_type(
                vector_data_type or DataType.BINARY_VECTOR, is_embedding_list
            )
            pl_values = data

        elif isinstance(data[0], str):
            pl_type = PlaceholderType.VARCHAR
            pl_values = (value.encode("utf-8") for value in data)

        else:
            pl_type = PlaceholderType.FloatVector
            pl_values = (blob.vector_float_to_bytes(entity) for entity in data)

        pl = common_types.PlaceholderValue(tag="$0", type=pl_type, values=pl_values)
        return common_types.PlaceholderGroup.SerializeToString(
            common_types.PlaceholderGroup(placeholders=[pl])
        )

    @staticmethod
    def _get_vector_type_from_schema(schema: dict, anns_field: str) -> Optional[DataType]:
        # Parse struct field: "items[embedding]" -> struct_name="items", sub_field="embedding"
        m = _STRUCT_FIELD_RE.match(anns_field)
        if m:
            struct_name, sub_field = m.groups()
            for sf in schema.get("struct_array_fields", []):
                if sf.get("name") == struct_name:
                    for f in sf.get("fields", []):
                        if f.get("name") == sub_field:
                            if f.get("type") == DataType._ARRAY_OF_VECTOR:
                                return f.get("element_type")
                            return f.get("type")
            return None
        # Regular field
        for f in schema.get("fields", []):
            if f.get("name") == anns_field:
                return f.get("type")
        return None

    @classmethod
    def prepare_expression_template(cls, values: Dict) -> Any:
        def all_elements_same_type(lst: List):
            return all(isinstance(item, type(lst[0])) for item in lst)

        def add_array_data(v: List) -> schema_types.TemplateArrayValue:
            data = schema_types.TemplateArrayValue()
            if len(v) == 0:
                return data
            element_type = (
                infer_dtype_by_scalar_data(v[0]) if all_elements_same_type(v) else schema_types.JSON
            )
            if element_type in (schema_types.Bool,):
                data.bool_data.data.extend(v)
                return data
            if element_type in (
                schema_types.Int8,
                schema_types.Int16,
                schema_types.Int32,
                schema_types.Int64,
            ):
                data.long_data.data.extend(v)
                return data
            if element_type in (schema_types.Float, schema_types.Double):
                data.double_data.data.extend(v)
                return data
            if element_type in (schema_types.VarChar, schema_types.String):
                data.string_data.data.extend(v)
                return data
            if element_type in (schema_types.Array,):
                for e in v:
                    data.array_data.data.append(add_array_data(e))
                return data
            if element_type in (schema_types.JSON,):
                for e in v:
                    data.json_data.data.append(entity_helper.convert_to_json(e))
                return data
            raise ParamError(message=f"Unsupported element type: {element_type}")

        def add_data(v: Any) -> schema_types.TemplateValue:
            dtype = infer_dtype_by_scalar_data(v)
            data = schema_types.TemplateValue()
            if dtype in (schema_types.Bool,):
                data.bool_val = v
                return data
            if dtype in (
                schema_types.Int8,
                schema_types.Int16,
                schema_types.Int32,
                schema_types.Int64,
            ):
                data.int64_val = v
                return data
            if dtype in (schema_types.Float, schema_types.Double):
                data.float_val = v
                return data
            if dtype in (schema_types.VarChar, schema_types.String):
                data.string_val = v
                return data
            if dtype in (schema_types.Array,):
                data.array_val.CopyFrom(add_array_data(v))
                return data
            if isinstance(v, bytes):
                data.bytes_val = v
                return data
            raise ParamError(message=f"Unsupported element type: {dtype}")

        expression_template_values = {}
        for k, v in values.items():
            expression_template_values[k] = add_data(v)
        return expression_template_values

    @staticmethod
    def function_chains_schema(
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]],
        ranker: Optional[Union[Function, FunctionScore]] = None,
    ) -> List[schema_types.FunctionChain]:
        if function_chains is None:
            return []
        if isinstance(function_chains, list) and len(function_chains) == 0:
            return []
        if ranker is not None:
            raise ParamError(message="function_chains and ranker cannot be used together")

        chains = (
            [function_chains] if isinstance(function_chains, FunctionChain) else function_chains
        )
        if not isinstance(chains, list) or not all(
            isinstance(chain, FunctionChain) for chain in chains
        ):
            raise ParamError(
                message="function_chains must be a FunctionChain or a list of FunctionChain"
            )

        for chain in chains:
            if chain.stage == FunctionChainStage.UNSPECIFIED:
                raise ParamError(
                    message="UNSPECIFIED function chain stage is not supported for search"
                )
        return [chain.to_proto() for chain in chains]

    @staticmethod
    def hybrid_function_chains_schema(
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]],
        rerank: Optional[Union[BaseRanker, Function]],
    ) -> List[schema_types.FunctionChain]:
        if function_chains is None or function_chains == []:
            return []
        if rerank is not None:
            raise ParamError(message="function_chains and ranker cannot be used together")

        chains = (
            [function_chains] if isinstance(function_chains, FunctionChain) else function_chains
        )
        if not isinstance(chains, list) or not all(
            isinstance(chain, FunctionChain) for chain in chains
        ):
            raise ParamError(
                message="function_chains must be a FunctionChain or a list of FunctionChain"
            )
        supported_stages = {
            FunctionChainStage.PRE_PROCESS,
            FunctionChainStage.L2_RERANK,
            FunctionChainStage.POST_PROCESS,
        }
        for chain in chains:
            if chain.stage not in supported_stages:
                stage_name = schema_types.FunctionChainStage.Name(int(chain.stage))
                raise ParamError(message=f"stage {stage_name} is not supported in hybrid_search")

        rerank_chains = [chain for chain in chains if chain.stage == FunctionChainStage.L2_RERANK]
        if len(rerank_chains) != 1:
            raise ParamError(message="hybrid_search requires exactly one L2_RERANK function chain")

        return [chain.to_proto() for chain in chains]

    @classmethod
    def search_requests_with_expr(
        cls,
        collection_name: str,
        anns_field: str,
        param: Dict,
        limit: int,
        data: Optional[Union[List[List[float]], utils.SparseMatrixInputType]] = None,
        ids: Optional[Union[List[int], List[str], str, int]] = None,
        expr: Optional[str] = None,
        partition_names: Optional[List[str]] = None,
        output_fields: Optional[List[str]] = None,
        round_decimal: int = -1,
        ranker: Optional[Union[Function, FunctionScore]] = None,
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None,
        highlighter: Optional[Highlighter] = None,
        use_default_consistency: bool = True,
        db_name: Optional[str] = None,
        **kwargs,
    ) -> milvus_types.SearchRequest:
        param = dict(param)
        ignore_growing = param.get("ignore_growing", False) or kwargs.get("ignore_growing", False)
        params = param.get("params", {})
        if not isinstance(params, dict):
            raise ParamError(message=f"Search params must be a dict, got {type(params)}")
        params = dict(params)
        param["params"] = params  # ensure modifications are visible to get_params()

        if PAGE_RETAIN_ORDER_FIELD in kwargs and PAGE_RETAIN_ORDER_FIELD in param:
            raise ParamError(
                message="Provide page_retain_order both in kwargs and param, expect just one"
            )
        page_retain_order = kwargs.get(PAGE_RETAIN_ORDER_FIELD) or param.get(
            PAGE_RETAIN_ORDER_FIELD
        )
        if page_retain_order is not None:
            if not isinstance(page_retain_order, bool):
                raise ParamError(
                    message=f"wrong type for page_retain_order, expect bool, got {type(page_retain_order)}"
                )
            params[PAGE_RETAIN_ORDER_FIELD] = page_retain_order

        search_params = {
            "topk": limit,
            "round_decimal": round_decimal,
            "ignore_growing": ignore_growing,
        }

        # parse offset
        if "offset" in kwargs and "offset" in param:
            raise ParamError(message="Provide offset both in kwargs and param, expect just one")

        offset = kwargs.get("offset") or param.get("offset")
        if offset is not None:
            if not isinstance(offset, int):
                raise ParamError(message=f"wrong type for offset, expect int, got {type(offset)}")
            search_params["offset"] = offset

        is_iterator = kwargs.get(ITERATOR_FIELD)
        if is_iterator is not None:
            search_params[ITERATOR_FIELD] = is_iterator

        collection_id = kwargs.get(COLLECTION_ID)
        if collection_id is not None:
            search_params[COLLECTION_ID] = str(collection_id)

        cluster_id = kwargs.get(CLUSTER_ID)
        if cluster_id is not None:
            search_params[CLUSTER_ID] = str(cluster_id)

        is_search_iter_v2 = kwargs.get(ITER_SEARCH_V2_KEY)
        if is_search_iter_v2 is not None:
            search_params[ITER_SEARCH_V2_KEY] = is_search_iter_v2

        search_iter_batch_size = kwargs.get(ITER_SEARCH_BATCH_SIZE_KEY)
        if search_iter_batch_size is not None:
            search_params[ITER_SEARCH_BATCH_SIZE_KEY] = search_iter_batch_size

        search_iter_last_bound = kwargs.get(ITER_SEARCH_LAST_BOUND_KEY)
        if search_iter_last_bound is not None:
            search_params[ITER_SEARCH_LAST_BOUND_KEY] = search_iter_last_bound

        search_iter_id = kwargs.get(ITER_SEARCH_ID_KEY)
        if search_iter_id is not None:
            search_params[ITER_SEARCH_ID_KEY] = search_iter_id

        search_iter_cursor = kwargs.get(ITER_SEARCH_CURSOR_KEY)
        if search_iter_cursor:
            search_params[ITER_SEARCH_CURSOR_KEY] = search_iter_cursor

        search_aggregation = kwargs.get(SEARCH_AGGREGATION)
        if search_aggregation is not None and not isinstance(search_aggregation, SearchAggregation):
            raise ParamError(
                message=(
                    f"search_aggregation must be a SearchAggregation instance, "
                    f"got {type(search_aggregation).__name__}"
                )
            )

        group_by_field = kwargs.get(GROUP_BY_FIELD)
        if search_aggregation is not None and group_by_field is not None:
            raise ParamError(message="search_aggregation and group_by_field are mutually exclusive")
        if group_by_field is not None:
            search_params[GROUP_BY_FIELD] = group_by_field

        # Plural group_by_fields must not be silently dropped on the search path.
        # Mirror the singular handling above: reject the search_aggregation combination
        # client-side, and otherwise forward the value so the proxy's group_by_fields
        # validation and group-by search apply. See milvus-io/milvus#50960.
        group_by_fields = kwargs.get(QUERY_GROUP_BY_FIELDS)
        if group_by_fields is not None:
            if not isinstance(group_by_fields, list):
                raise ParamError(message="group_by_fields must be a list")
            if len(group_by_fields) > 0:
                if search_aggregation is not None:
                    raise ParamError(
                        message="search_aggregation and group_by_fields are mutually exclusive"
                    )
                search_params[QUERY_GROUP_BY_FIELDS] = ",".join(group_by_fields)

        group_size = kwargs.get(GROUP_SIZE)
        if group_size is not None:
            search_params[GROUP_SIZE] = group_size

        strict_group_size = kwargs.get(STRICT_GROUP_SIZE)
        if strict_group_size is not None:
            search_params[STRICT_GROUP_SIZE] = strict_group_size

        order_by_fields = kwargs.get(ORDER_BY_FIELDS)
        if order_by_fields is not None:
            # Convert list of dict to field_name:direction format, separated by comma
            if isinstance(order_by_fields, list):
                formatted_fields = []
                for item in order_by_fields:
                    if isinstance(item, dict):
                        field_name = item.get("field")
                        if not field_name:
                            raise ParamError(
                                message="Invalid order_by_fields item: 'field' key is required and cannot be empty"
                            )
                        direction = item.get("order", "asc")
                        formatted_fields.append(f"{field_name}:{direction}")
                    else:
                        raise ParamError(
                            message=f"Invalid order_by_fields item format, expect dict with 'field' and 'order' keys, got {type(item)}"
                        )
                search_params[ORDER_BY_FIELDS] = ",".join(formatted_fields)
            else:
                search_params[ORDER_BY_FIELDS] = order_by_fields

        json_path = kwargs.get(JSON_PATH)
        if json_path is not None:
            search_params[JSON_PATH] = json_path

        json_type = kwargs.get(JSON_TYPE)
        if json_type is not None:
            json_type_name = _JSON_TYPE_MAP.get(json_type)
            if json_type_name is None:
                raise ParamError(message=f"Unsupported json cast type: {json_type}")
            search_params[JSON_TYPE] = json_type_name

        strict_cast = kwargs.get(STRICT_CAST)
        if strict_cast is not None:
            search_params[STRICT_CAST] = strict_cast

        if param.get("metric_type") is not None:
            search_params["metric_type"] = param["metric_type"]

        if anns_field:
            search_params["anns_field"] = anns_field

        if param.get(HINTS) is not None:
            search_params[HINTS] = param[HINTS]

        if param.get("analyzer_name") is not None:
            search_params["analyzer_name"] = param["analyzer_name"]

        if kwargs.get("timezone") is not None:
            search_params["timezone"] = kwargs["timezone"]

        if kwargs.get("time_fields") is not None:
            search_params["time_fields"] = kwargs["time_fields"]

        search_params["params"] = get_params(param)

        req_params = [
            common_types.KeyValuePair(key=str(key), value=utils.dumps(value))
            for key, value in search_params.items()
        ]

        expr_params = kwargs.get("expr_params")
        namespace = kwargs.get("namespace")
        if namespace is not None:
            warn_deprecated_namespace("namespace")

        request_kwargs = {
            "collection_name": collection_name,
            "partition_names": partition_names,
            "output_fields": output_fields,
            "guarantee_timestamp": kwargs.get("guarantee_timestamp", 0),
            "use_default_consistency": use_default_consistency,
            "consistency_level": kwargs.get("consistency_level", 0),
            "dsl_type": common_types.DslType.BoolExprV1,
            "search_params": req_params,
            "expr_template_values": cls.prepare_expression_template(
                {} if expr_params is None else expr_params
            ),
            "namespace": namespace,
        }
        if db_name:
            request_kwargs["db_name"] = db_name

        is_embedding_list = kwargs.get(IS_EMBEDDING_LIST, False)

        vector_data_type = None
        schema = kwargs.get("schema")
        if schema and anns_field:
            vector_data_type = cls._get_vector_type_from_schema(schema, anns_field)

        if data is not None:
            request_kwargs.update(
                nq=entity_helper.get_input_num_rows(data),
                placeholder_group=cls._prepare_placeholder_str(
                    data, is_embedding_list, vector_data_type
                ),
            )
        elif ids is not None:
            request_kwargs.update(
                nq=len(ids),
                ids=cls._build_ids_proto(ids),
            )
        else:
            err_msg = "Either data or ids must be provided"
            raise ValueError(err_msg)

        request = milvus_types.SearchRequest(**request_kwargs, **cls._rls_context(kwargs))

        if search_aggregation is not None:
            request.search_aggregation.CopyFrom(search_aggregation.to_proto())

        if expr is not None:
            request.dsl = expr

        request.function_chains.extend(Prepare.function_chains_schema(function_chains, ranker))

        if isinstance(ranker, Function):
            request.function_score.CopyFrom(Prepare.ranker_to_function_score(ranker))
        elif isinstance(ranker, FunctionScore):
            request.function_score.CopyFrom(Prepare.function_score_schema(ranker))
        elif ranker is not None:
            raise ParamError(message="The search ranker must be a Function or FunctionScore.")

        if highlighter is not None:
            request.highlighter.CopyFrom(Prepare.highlighter_schema(highlighter))

        return request

    @staticmethod
    def execute_dql_request(
        requests: Sequence[milvus_types.DQLRequest],
        max_concurrency: int = 0,
        timeout_ms: Optional[int] = None,
    ) -> milvus_types.ExecuteDQLRequest:
        req_kwargs: Dict[str, Any] = {
            "requests": list(requests),
            "max_concurrency": max_concurrency,
        }
        if timeout_ms is not None:
            req_kwargs["timeout_ms"] = timeout_ms
        return milvus_types.ExecuteDQLRequest(**req_kwargs)

    @staticmethod
    def _build_ids_proto(ids: List[Union[int, np.integer, str]]) -> schema_types.IDs:
        if not ids:
            raise ParamError(message="ids must not be empty")

        first = ids[0]

        if isinstance(first, (bool, np.bool_)):
            raise ParamError(message="ids must not contain boolean values")

        if isinstance(first, (int, np.integer)):
            return schema_types.IDs(
                int_id=schema_types.LongArray(data=[int(value) for value in ids])
            )

        if isinstance(first, str):
            return schema_types.IDs(str_id=schema_types.StringArray(data=list(ids)))

        raise ParamError(message=f"Unsupported id type: {type(first)}")

    @classmethod
    def hybrid_search_request_with_ranker(
        cls,
        collection_name: str,
        reqs: List,
        rerank: Union[BaseRanker, Function],
        limit: int,
        partition_names: Optional[List[str]] = None,
        output_fields: Optional[List[str]] = None,
        round_decimal: int = -1,
        use_default_consistency: bool = True,
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None,
        **kwargs,
    ) -> milvus_types.HybridSearchRequest:
        if rerank is not None and not isinstance(rerank, (Function, BaseRanker)):
            raise ParamError(message="The hybrid search rerank must be a Function or a Ranker.")
        if kwargs.get(SEARCH_AGGREGATION) is not None:
            raise ParamError(message="search_aggregation is not supported in hybrid_search")
        chain_protos = cls.hybrid_function_chains_schema(function_chains, rerank)
        for index, sub_request in enumerate(reqs):
            nested_chains = sub_request.function_chains
            if nested_chains and isinstance(rerank, Function):
                raise ParamError(
                    message=f"function_score cannot be used with function_chains in sub-search[{index}]"
                )
            seen_stages = set()
            for chain in nested_chains:
                stage = chain.stage
                stage_name = schema_types.FunctionChainStage.Name(stage)
                if stage in seen_stages:
                    raise ParamError(
                        message=f"stage {stage_name} appears more than once in hybrid sub-search[{index}]"
                    )
                if not chain.ops:
                    raise ParamError(
                        message=f"function chain in hybrid sub-search[{index}] must contain at least one op"
                    )
                seen_stages.add(stage)
        rerank_param = {}
        if isinstance(rerank, BaseRanker):
            rerank_param = rerank.dict()
        rerank_param["limit"] = limit
        rerank_param["round_decimal"] = round_decimal
        rerank_param["offset"] = kwargs.get("offset", 0)

        namespace = kwargs.get("namespace")
        if namespace is not None:
            warn_deprecated_namespace("namespace")

        request = milvus_types.HybridSearchRequest(
            collection_name=collection_name,
            partition_names=partition_names,
            requests=reqs,
            output_fields=output_fields,
            guarantee_timestamp=kwargs.get("guarantee_timestamp", 0),
            use_default_consistency=use_default_consistency,
            consistency_level=kwargs.get("consistency_level", 0),
            namespace=namespace,
            **cls._rls_context(kwargs),
        )

        request.rank_params.extend(
            [
                common_types.KeyValuePair(key=str(key), value=utils.dumps(value))
                for key, value in rerank_param.items()
            ]
        )
        request.function_chains.extend(chain_protos)

        for param_key in (RANK_GROUP_SCORER, GROUP_BY_FIELD, GROUP_SIZE, STRICT_GROUP_SIZE):
            val = kwargs.get(param_key)
            if val is not None:
                request.rank_params.append(
                    common_types.KeyValuePair(
                        key=param_key,
                        value=val if param_key == RANK_GROUP_SCORER else utils.dumps(val),
                    )
                )

        cluster_id = kwargs.get(CLUSTER_ID)
        if cluster_id is not None:
            request.rank_params.append(
                common_types.KeyValuePair(key=CLUSTER_ID, value=str(cluster_id))
            )

        if isinstance(rerank, Function):
            request.function_score.CopyFrom(Prepare.ranker_to_function_score(rerank))
        return request

    @staticmethod
    def common_kv_value(v: Any) -> str:
        if isinstance(v, (dict, list)):
            return json.dumps(v)
        return str(v)

    @staticmethod
    def highlighter_schema(highlighter: Highlighter) -> common_types.Highlighter:
        return common_types.Highlighter(
            type=highlighter.type,
            params=[
                common_types.KeyValuePair(key=str(k), value=Prepare.common_kv_value(v))
                for k, v in highlighter.params.items()
            ],
        )

    @staticmethod
    def function_score_schema(function_score: FunctionScore) -> schema_types.FunctionScore:
        functions = [
            schema_types.FunctionSchema(
                name=ranker.name,
                type=ranker.type,
                description=ranker.description,
                input_field_names=ranker.input_field_names,
                params=(
                    [
                        common_types.KeyValuePair(key=str(k), value=Prepare.common_kv_value(v))
                        for k, v in ranker.params.items()
                    ]
                    if ranker.params
                    else []
                ),
            )
            for ranker in function_score.functions
        ]

        return schema_types.FunctionScore(
            functions=functions,
            params=(
                [
                    common_types.KeyValuePair(key=str(k), value=Prepare.common_kv_value(v))
                    for k, v in function_score.params.items()
                ]
                if function_score.params
                else []
            ),
        )

    @staticmethod
    def ranker_to_function_score(ranker: Function) -> schema_types.FunctionScore:
        function_score = schema_types.FunctionScore(
            functions=[
                schema_types.FunctionSchema(
                    name=ranker.name,
                    type=ranker.type,
                    description=ranker.description,
                    input_field_names=ranker.input_field_names,
                )
            ],
        )
        for k, v in ranker.params.items():
            if isinstance(v, (dict, list)):
                kv_pair = common_types.KeyValuePair(key=str(k), value=json.dumps(v))
            else:
                kv_pair = common_types.KeyValuePair(key=str(k), value=str(v))
            function_score.functions[0].params.append(kv_pair)
        return function_score

    @classmethod
    def create_alias_request(cls, collection_name: str, alias: str):
        return milvus_types.CreateAliasRequest(collection_name=collection_name, alias=alias)

    @classmethod
    def drop_alias_request(cls, alias: str):
        return milvus_types.DropAliasRequest(alias=alias)

    @classmethod
    def alter_alias_request(cls, collection_name: str, alias: str):
        return milvus_types.AlterAliasRequest(collection_name=collection_name, alias=alias)

    @classmethod
    def describe_alias_request(cls, alias: str):
        return milvus_types.DescribeAliasRequest(alias=alias)

    @classmethod
    def list_aliases_request(cls, collection_name: str, db_name: str = ""):
        return milvus_types.ListAliasesRequest(collection_name=collection_name, db_name=db_name)

    @classmethod
    def create_index_request(cls, collection_name: str, field_name: str, params: Dict, **kwargs):
        index_params = milvus_types.CreateIndexRequest(
            collection_name=collection_name,
            field_name=field_name,
            index_name=kwargs.get("index_name", ""),
        )

        if isinstance(params, dict):
            for tk, tv in params.items():
                if tk == "dim" and (not tv or not isinstance(tv, int)):
                    raise ParamError(message="dim must be of int!")
                if tv is not None:
                    kv_pair = common_types.KeyValuePair(key=str(tk), value=utils.dumps(tv))
                    index_params.extra_params.append(kv_pair)

        return index_params

    @classmethod
    def alter_index_properties_request(
        cls, collection_name: str, index_name: str, properties: dict
    ):
        params = []
        for k, v in properties.items():
            params.append(common_types.KeyValuePair(key=str(k), value=utils.dumps(v)))
        return milvus_types.AlterIndexRequest(
            collection_name=collection_name, index_name=index_name, extra_params=params
        )

    @classmethod
    def drop_index_properties_request(
        cls, collection_name: str, index_name: str, delete_keys: List[str]
    ):
        return milvus_types.AlterIndexRequest(
            collection_name=collection_name, index_name=index_name, delete_keys=delete_keys
        )

    @classmethod
    def describe_index_request(
        cls, collection_name: str, index_name: str, timestamp: Optional[int] = None
    ):
        return milvus_types.DescribeIndexRequest(
            collection_name=collection_name, index_name=index_name, timestamp=timestamp
        )

    @classmethod
    def get_index_build_progress(cls, collection_name: str, index_name: str):
        return milvus_types.GetIndexBuildProgressRequest(
            collection_name=collection_name, index_name=index_name
        )

    @classmethod
    def get_index_state_request(cls, collection_name: str, index_name: str):
        return milvus_types.GetIndexStateRequest(
            collection_name=collection_name, index_name=index_name
        )

    @classmethod
    def load_collection(
        cls,
        collection_name: str,
        replica_number: Optional[int] = None,
        **kwargs,
    ):
        check_pass_param(collection_name=collection_name)
        req = milvus_types.LoadCollectionRequest(
            collection_name=collection_name,
        )

        if replica_number:
            check_pass_param(replica_number=replica_number)
            req.replica_number = replica_number

        # Keep underscore key for backward compatibility
        if "refresh" in kwargs or "_refresh" in kwargs:
            refresh = kwargs.get("refresh", kwargs.get("_refresh", False))
            req.refresh = refresh

        if "resource_groups" in kwargs or "_resource_groups" in kwargs:
            resource_groups = kwargs.get("resource_groups", kwargs.get("_resource_groups"))
            req.resource_groups.extend(resource_groups)

        if "load_fields" in kwargs or "_load_fields" in kwargs:
            load_fields = kwargs.get("load_fields", kwargs.get("_load_fields"))
            req.load_fields.extend(load_fields)

        if "skip_load_dynamic_field" in kwargs or "_skip_load_dynamic_field" in kwargs:
            skip_load_dynamic_field = kwargs.get(
                "skip_load_dynamic_field", kwargs.get("_skip_load_dynamic_field", False)
            )
            req.skip_load_dynamic_field = skip_load_dynamic_field

        if "priority" in kwargs:
            priority = kwargs.get("priority")
            req.load_params["load_priority"] = priority

        if "warmup" in kwargs:
            if kwargs["warmup"] != "sync":
                raise ParamError(message="load parameter warmup only supports sync")
            if req.refresh:
                raise ParamError(message="load parameter warmup cannot be used with refresh")
            req.load_params["warmup"] = "sync"

        return req

    @classmethod
    def release_collection(cls, db_name: str, collection_name: str):
        return milvus_types.ReleaseCollectionRequest(
            db_name=db_name, collection_name=collection_name
        )

    @classmethod
    def load_partitions(
        cls,
        collection_name: str,
        partition_names: List[str],
        replica_number: Optional[int] = None,
        **kwargs,
    ):
        check_pass_param(collection_name=collection_name)
        req = milvus_types.LoadPartitionsRequest(
            collection_name=collection_name,
        )

        if partition_names:
            check_pass_param(partition_name_array=partition_names)
            req.partition_names.extend(partition_names)

        if replica_number:
            check_pass_param(replica_number=replica_number)
            req.replica_number = replica_number

        # Keep underscore key for backward compatibility
        if "refresh" in kwargs or "_refresh" in kwargs:
            refresh = kwargs.get("refresh", kwargs.get("_refresh", False))
            req.refresh = refresh

        if "resource_groups" in kwargs or "_resource_groups" in kwargs:
            resource_groups = kwargs.get("resource_groups", kwargs.get("_resource_groups"))
            req.resource_groups.extend(resource_groups)

        if "load_fields" in kwargs or "_load_fields" in kwargs:
            load_fields = kwargs.get("load_fields", kwargs.get("_load_fields"))
            req.load_fields.extend(load_fields)

        if "skip_load_dynamic_field" in kwargs or "_skip_load_dynamic_field" in kwargs:
            skip_load_dynamic_field = kwargs.get(
                "skip_load_dynamic_field", kwargs.get("_skip_load_dynamic_field", False)
            )
            req.skip_load_dynamic_field = skip_load_dynamic_field

        if "priority" in kwargs:
            priority = kwargs.get("priority")
            req.load_params["load_priority"] = priority
        return req

    @classmethod
    def release_partitions(cls, db_name: str, collection_name: str, partition_names: List[str]):
        return milvus_types.ReleasePartitionsRequest(
            db_name=db_name, collection_name=collection_name, partition_names=partition_names
        )

    @classmethod
    def get_collection_stats_request(cls, collection_name: str):
        return milvus_types.GetCollectionStatisticsRequest(collection_name=collection_name)

    @classmethod
    def get_persistent_segment_info_request(
        cls,
        collection_name: str,
        states: Optional[Sequence[SegmentState]] = None,
    ):
        if states is None:
            normalized_states = []
        else:
            if isinstance(states, (str, bytes)) or not isinstance(states, Sequence):
                message = "states must be a sequence of SegmentState values"
                raise ParamError(message=message)
            if not states:
                message = "states must not be empty; use None for the default state filter"
                raise ParamError(message=message)

            normalized_states = []
            for state in states:
                if not isinstance(state, SegmentState):
                    message = f"invalid SegmentState value: {state!r}"
                    raise ParamError(message=message)
                normalized_states.append(state.value)

        return milvus_types.GetPersistentSegmentInfoRequest(
            collectionName=collection_name,
            states=normalized_states,
        )

    @classmethod
    def get_flush_state_request(cls, segment_ids: List[int], collection_name: str, flush_ts: int):
        return milvus_types.GetFlushStateRequest(
            segmentIDs=segment_ids, collection_name=collection_name, flush_ts=flush_ts
        )

    @classmethod
    def get_query_segment_info_request(cls, collection_name: str):
        return milvus_types.GetQuerySegmentInfoRequest(collectionName=collection_name)

    @classmethod
    def flush_param(cls, collection_names: List[str]):
        return milvus_types.FlushRequest(collection_names=collection_names)

    @classmethod
    def drop_index_request(cls, collection_name: str, field_name: str, index_name: str):
        return milvus_types.DropIndexRequest(
            db_name="",
            collection_name=collection_name,
            field_name=field_name,
            index_name=index_name,
        )

    @classmethod
    def get_partition_stats_request(cls, collection_name: str, partition_name: str):
        return milvus_types.GetPartitionStatisticsRequest(
            db_name="", collection_name=collection_name, partition_name=partition_name
        )

    @classmethod
    def dummy_request(cls, request_type: Any):
        return milvus_types.DummyRequest(request_type=request_type)

    @classmethod
    def query_request(
        cls,
        collection_name: str,
        expr: str,
        output_fields: List[str],
        partition_names: List[str],
        use_default_consistency: bool = True,
        function_chains: Optional[Union[FunctionChain, List[FunctionChain]]] = None,
        **kwargs,
    ):
        chains = (
            [function_chains] if isinstance(function_chains, FunctionChain) else function_chains
        )
        if chains is None:
            chains = []
        if not isinstance(chains, list) or not all(isinstance(c, FunctionChain) for c in chains):
            raise ParamError(
                message="function_chains must be a FunctionChain or a list of FunctionChain"
            )
        if len(chains) > 1:
            raise ParamError(message="query supports at most one QUERY_SCAN function chain")
        for chain in chains:
            if chain.stage != FunctionChainStage.QUERY_SCAN:
                raise ParamError(message="query function chains require QUERY_SCAN stage")
            if not chain.ops:
                raise ParamError(message="query function chain must contain at least one op")
        namespace = kwargs.get("namespace")
        if namespace is not None:
            warn_deprecated_namespace("namespace")

        req = milvus_types.QueryRequest(
            db_name="",
            collection_name=collection_name,
            expr=expr,
            output_fields=output_fields,
            partition_names=partition_names,
            guarantee_timestamp=kwargs.get("guarantee_timestamp", 0),
            use_default_consistency=use_default_consistency,
            consistency_level=kwargs.get("consistency_level", 0),
            expr_template_values=cls.prepare_expression_template(kwargs.get("expr_params", {})),
            function_chains=[chain.to_proto() for chain in chains],
            namespace=namespace,
            **cls._rls_context(kwargs),
        )
        collection_id = kwargs.get(COLLECTION_ID)
        if collection_id is not None:
            req.query_params.append(
                common_types.KeyValuePair(key=COLLECTION_ID, value=str(collection_id))
            )

        cluster_id = kwargs.get(CLUSTER_ID)
        if cluster_id is not None:
            req.query_params.append(
                common_types.KeyValuePair(key=CLUSTER_ID, value=str(cluster_id))
            )

        limit = kwargs.get("limit")
        if limit is not None:
            req.query_params.append(common_types.KeyValuePair(key="limit", value=str(limit)))

        offset = kwargs.get("offset")
        if offset is not None:
            req.query_params.append(common_types.KeyValuePair(key="offset", value=str(offset)))

        timezone = kwargs.get("timezone")
        if timezone is not None:
            req.query_params.append(common_types.KeyValuePair(key="timezone", value=timezone))

        timefileds = kwargs.get("time_fields")
        if timefileds is not None:
            req.query_params.append(common_types.KeyValuePair(key="time_fields", value=timefileds))

        ignore_growing = kwargs.get("ignore_growing", False)
        stop_reduce_for_best = kwargs.get(REDUCE_STOP_FOR_BEST, False)
        is_iterator = kwargs.get(ITERATOR_FIELD)
        if is_iterator is not None:
            req.query_params.append(
                common_types.KeyValuePair(key=ITERATOR_FIELD, value=is_iterator)
            )

        query_iter_last_pk = kwargs.get(QUERY_ITER_LAST_PK)
        query_iter_last_element_offset = kwargs.get(QUERY_ITER_LAST_ELEMENT_OFFSET)
        if query_iter_last_pk is not None:
            req.query_params.append(
                common_types.KeyValuePair(key=QUERY_ITER_LAST_PK, value=str(query_iter_last_pk))
            )
        if query_iter_last_element_offset is not None:
            req.query_params.append(
                common_types.KeyValuePair(
                    key=QUERY_ITER_LAST_ELEMENT_OFFSET,
                    value=str(query_iter_last_element_offset),
                )
            )

        req.query_params.append(
            common_types.KeyValuePair(key="ignore_growing", value=str(ignore_growing))
        )
        req.query_params.append(
            common_types.KeyValuePair(key=REDUCE_STOP_FOR_BEST, value=str(stop_reduce_for_best))
        )

        # parse order-by fields for query ORDER BY
        order_by_fields = kwargs.get(ORDER_BY_FIELDS) or kwargs.get("order_by")
        if order_by_fields is not None:
            if isinstance(order_by_fields, list):
                formatted = []
                for item in order_by_fields:
                    if isinstance(item, str):
                        formatted.append(item)
                    elif isinstance(item, dict):
                        field_name = item.get("field", "")
                        direction = item.get("order", "asc")
                        formatted.append(f"{field_name}:{direction}")
                formatted_str = ",".join(formatted)
            else:
                formatted_str = str(order_by_fields)
            req.query_params.append(
                common_types.KeyValuePair(key=ORDER_BY_FIELDS, value=formatted_str)
            )

        # parse query group-by fields
        query_group_by_fields = kwargs.get(QUERY_GROUP_BY_FIELDS, [])
        if not isinstance(query_group_by_fields, list):
            msg = "group_by_fields must be a list"
            raise TypeError(msg)
        if len(query_group_by_fields) > 0:
            query_group_by_fields_str = ",".join(query_group_by_fields)
            req.query_params.append(
                common_types.KeyValuePair(
                    key=QUERY_GROUP_BY_FIELDS, value=query_group_by_fields_str
                )
            )

        return req

    @classmethod
    def load_balance_request(
        cls,
        collection_name: str,
        src_node_id: int,
        dst_node_ids: List[int],
        sealed_segment_ids: List[int],
    ):
        return milvus_types.LoadBalanceRequest(
            collectionName=collection_name,
            src_nodeID=src_node_id,
            dst_nodeIDs=dst_node_ids,
            sealed_segmentIDs=sealed_segment_ids,
        )

    @classmethod
    def manual_compaction(
        cls,
        collection_name: str,
        is_clustering: bool,
        is_l0: bool,
        collection_id: Optional[int] = None,
        target_size: Optional[int] = None,
    ):
        if is_clustering is None or not isinstance(is_clustering, bool):
            raise ParamError(message=f"is_clustering value {is_clustering} is illegal")
        if is_l0 is None or not isinstance(is_l0, bool):
            raise ParamError(message=f"is_l0 value {is_l0} is illegal")

        request = milvus_types.ManualCompactionRequest(
            collection_name=collection_name,
            majorCompaction=is_clustering,
            l0Compaction=is_l0,
            target_size=target_size,
        )
        if collection_id is not None:
            request.collectionID = collection_id
        return request

    @classmethod
    def get_compaction_state(cls, compaction_id: int):
        if compaction_id is None or not isinstance(compaction_id, int):
            raise ParamError(message=f"compaction_id value {compaction_id} is illegal")

        request = milvus_types.GetCompactionStateRequest()
        request.compactionID = compaction_id
        return request

    @classmethod
    def get_compaction_state_with_plans(cls, compaction_id: int):
        if compaction_id is None or not isinstance(compaction_id, int):
            raise ParamError(message=f"compaction_id value {compaction_id} is illegal")

        request = milvus_types.GetCompactionPlansRequest()
        request.compactionID = compaction_id
        return request

    @classmethod
    def get_compaction_tasks(cls, collection_name: str):
        if not isinstance(collection_name, str) or not collection_name:
            raise ParamError(message=f"collection_name value {collection_name} is illegal")

        return milvus_types.GetCompactionPlansRequest(
            collection_name=collection_name,
        )

    @classmethod
    def list_running_requests_request(
        cls,
        db_name: Optional[str] = None,
        collection_name: Optional[str] = None,
        user: Optional[str] = None,
        min_elapsed_ms: int = 0,
    ):
        if isinstance(min_elapsed_ms, bool) or not isinstance(min_elapsed_ms, int):
            raise ParamError(message=f"min_elapsed_ms value {min_elapsed_ms} is illegal")
        if min_elapsed_ms < 0:
            raise ParamError(message=f"min_elapsed_ms value {min_elapsed_ms} is illegal")
        return milvus_types.ListRunningRequestsRequest(
            db_name=db_name or "",
            collection_name=collection_name or "",
            user=user or "",
            min_elapsed_ms=min_elapsed_ms,
        )

    @classmethod
    def cancel_requests_request(
        cls,
        request_ids: Sequence[str],
        reason: str = "",
        user: Optional[str] = None,
    ):
        if request_ids is None or isinstance(request_ids, (str, bytes)):
            raise ParamError(message="request_ids must be a list of str")
        request_ids = list(request_ids)
        if len(request_ids) == 0:
            raise ParamError(message="request_ids must not be empty")
        for request_id in request_ids:
            if not isinstance(request_id, str) or not request_id:
                raise ParamError(message=f"request_id value {request_id} is illegal")
        return milvus_types.CancelRequestsRequest(
            request_ids=request_ids,
            reason=reason or "",
            user=user or "",
        )

    @classmethod
    def get_replicas(cls, collection_id: int):
        if collection_id is None or not isinstance(collection_id, int):
            raise ParamError(message=f"collection_id value {collection_id} is illegal")

        return milvus_types.GetReplicasRequest(
            collectionID=collection_id,
            with_shard_nodes=True,
        )

    @classmethod
    def do_bulk_insert(cls, collection_name: str, partition_name: str, files: list, **kwargs):
        channel_names = kwargs.get("channel_names")
        req = milvus_types.ImportRequest(
            collection_name=collection_name,
            partition_name=partition_name,
            files=files,
        )
        if channel_names is not None:
            req.channel_names.extend(channel_names)

        for k, v in kwargs.items():
            if k in ("bucket", "backup", "sep", "nullkey"):
                kv_pair = common_types.KeyValuePair(key=str(k), value=str(v))
                req.options.append(kv_pair)

        for key, value in cls._rls_context(kwargs).items():
            req.options.append(
                common_types.KeyValuePair(
                    key=key, value=str(value).lower() if isinstance(value, bool) else value
                )
            )

        return req

    @classmethod
    def get_bulk_insert_state(cls, task_id: int):
        if task_id is None or not isinstance(task_id, int):
            msg = f"task_id value {task_id} is not an integer"
            raise ParamError(message=msg)

        return milvus_types.GetImportStateRequest(task=task_id)

    @classmethod
    def list_bulk_insert_tasks(cls, limit: int, collection_name: str):
        if limit is None or not isinstance(limit, int):
            msg = f"limit value {limit} is not an integer"
            raise ParamError(message=msg)

        return milvus_types.ListImportTasksRequest(
            collection_name=collection_name,
            limit=limit,
        )

    @classmethod
    def create_user_request(cls, user: str, password: str, description: Optional[str] = None):
        check_pass_param(user=user, password=password)
        request = milvus_types.CreateCredentialRequest(
            username=user, password=base64.b64encode(password.encode("utf-8"))
        )
        if description is not None:
            request.description = description
        return request

    @classmethod
    def update_password_request(
        cls,
        user: str,
        old_password: str,
        new_password: str,
        description: Optional[str] = None,
    ):
        check_pass_param(user=user)
        check_pass_param(password=old_password)
        check_pass_param(password=new_password)
        request = milvus_types.UpdateCredentialRequest(
            username=user,
            oldPassword=base64.b64encode(old_password.encode("utf-8")),
            newPassword=base64.b64encode(new_password.encode("utf-8")),
        )
        if description is not None:
            request.description = description
        return request

    @classmethod
    def delete_user_request(cls, user: str):
        if not isinstance(user, str):
            raise ParamError(message=f"invalid user {user}")
        return milvus_types.DeleteCredentialRequest(username=user)

    @classmethod
    def list_usernames_request(cls):
        return milvus_types.ListCredUsersRequest()

    @classmethod
    def _parse_row_policy_type(cls, policy_type: Union[str, int]):
        if isinstance(policy_type, bool):
            raise ParamError(message=f"invalid row policy type {policy_type}")
        if isinstance(policy_type, int):
            if policy_type not in (
                milvus_types.RowPolicyTypePermissive,
                milvus_types.RowPolicyTypeRestrictive,
            ):
                raise ParamError(message=f"invalid row policy type {policy_type}")
            return policy_type

        if not isinstance(policy_type, str):
            raise ParamError(message=f"invalid row policy type {policy_type}")

        normalized = policy_type.replace("_", "").replace("-", "").lower()
        mapping = {
            "permissive": milvus_types.RowPolicyTypePermissive,
            "rowpolicytypepermissive": milvus_types.RowPolicyTypePermissive,
            "restrictive": milvus_types.RowPolicyTypeRestrictive,
            "rowpolicytyperestrictive": milvus_types.RowPolicyTypeRestrictive,
        }
        if normalized not in mapping:
            raise ParamError(message=f"invalid row policy type {policy_type}")
        return mapping[normalized]

    @classmethod
    def _parse_row_policy_action(cls, action: Union[str, int]):
        if isinstance(action, bool):
            raise ParamError(message=f"invalid row policy action {action}")
        if isinstance(action, int):
            try:
                milvus_types.RowPolicyAction.Name(action)
            except ValueError as exc:
                raise ParamError(message=f"invalid row policy action {action}") from exc
            return action

        if not isinstance(action, str):
            raise ParamError(message=f"invalid row policy action {action}")

        normalized = action.replace("_", "").replace("-", "").lower()
        mapping = {name.lower(): value for name, value in milvus_types.RowPolicyAction.items()}
        if normalized not in mapping:
            raise ParamError(message=f"invalid row policy action {action}")
        return mapping[normalized]

    @classmethod
    def _parse_row_policy_actions(cls, actions: Union[str, int, List[Union[str, int]]]):
        if isinstance(actions, (str, int)) and not isinstance(actions, bool):
            actions = [actions]
        if not isinstance(actions, list) or len(actions) == 0:
            raise ParamError(message=f"invalid row policy actions {actions}")
        return [cls._parse_row_policy_action(action) for action in actions]

    @classmethod
    def _check_rls_collection(cls, db_name: str, collection_name: str):
        if not isinstance(db_name, str):
            raise ParamError(message=f"invalid db_name {db_name}")
        if not validate_str(collection_name):
            raise ParamError(message=f"invalid collection_name {collection_name}")

    @classmethod
    def _encode_rls_tags(cls, tags: Mapping[str, Any]) -> str:
        if not isinstance(tags, Mapping) or not tags:
            raise ParamError(message="tags must be a non-empty mapping")
        for key, value in tags.items():
            if not isinstance(key, str):
                raise ParamError(message="tag keys must be strings")
            values = value if isinstance(value, list) else [value]
            if any(isinstance(v, bool) or not isinstance(v, (str, int, float)) for v in values):
                raise ParamError(message="tag values must be strings, numbers, or arrays of them")
        try:
            return json.dumps(
                dict(tags), ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
        except (ValueError, OverflowError) as exc:
            raise ParamError(message="tag numbers must be finite JSON numbers") from exc

    @classmethod
    def _check_string_list(cls, name: str, values: Optional[List[str]]):
        if values is None:
            return
        if not isinstance(values, list):
            raise ParamError(message=f"invalid {name} {values}")
        for value in values:
            if not isinstance(value, str):
                raise ParamError(message=f"invalid {name} {values}")

    @classmethod
    def create_row_policy_request(
        cls,
        db_name: str,
        collection_name: str,
        policy_name: str,
        policy_type: Union[str, int],
        actions: Union[str, int, List[Union[str, int]]],
        using_expr: str = "",
        check_expr: str = "",
        description: str = "",
    ):
        cls._check_rls_collection(db_name, collection_name)
        if not validate_str(policy_name):
            raise ParamError(message=f"invalid policy_name {policy_name}")
        for name, value in {
            "using_expr": using_expr,
            "check_expr": check_expr,
            "description": description,
        }.items():
            if not isinstance(value, str):
                raise ParamError(message=f"invalid {name} {value}")

        return milvus_types.CreateRowPolicyRequest(
            db_name=db_name,
            collection_name=collection_name,
            policy_name=policy_name,
            policy_type=cls._parse_row_policy_type(policy_type),
            actions=cls._parse_row_policy_actions(actions),
            using_expr=using_expr,
            check_expr=check_expr,
            description=description,
        )

    @classmethod
    def update_row_policy_request(
        cls,
        db_name: str,
        collection_name: str,
        policy_name: str,
        policy_type: Union[str, int],
        actions: Union[str, int, List[Union[str, int]]],
        using_expr: str = "",
        check_expr: str = "",
        description: str = "",
    ):
        cls._check_rls_collection(db_name, collection_name)
        if not validate_str(policy_name):
            raise ParamError(message=f"invalid policy_name {policy_name}")
        for name, value in {
            "using_expr": using_expr,
            "check_expr": check_expr,
            "description": description,
        }.items():
            if not isinstance(value, str):
                raise ParamError(message=f"invalid {name} {value}")

        return milvus_types.UpdateRowPolicyRequest(
            db_name=db_name,
            collection_name=collection_name,
            policy_name=policy_name,
            policy_type=cls._parse_row_policy_type(policy_type),
            actions=cls._parse_row_policy_actions(actions),
            using_expr=using_expr,
            check_expr=check_expr,
            description=description,
        )

    @classmethod
    def drop_row_policy_request(cls, db_name: str, collection_name: str, policy_name: str):
        cls._check_rls_collection(db_name, collection_name)
        if not validate_str(policy_name):
            raise ParamError(message=f"invalid policy_name {policy_name}")
        return milvus_types.DropRowPolicyRequest(
            db_name=db_name,
            collection_name=collection_name,
            policy_name=policy_name,
        )

    @classmethod
    def list_row_policies_request(cls, db_name: str, collection_name: str):
        cls._check_rls_collection(db_name, collection_name)
        return milvus_types.ListRowPoliciesRequest(
            db_name=db_name,
            collection_name=collection_name,
        )

    @classmethod
    def set_rls_principal_tags_request(
        cls, db_name: str, collection_name: str, principal_name: str, tags: Mapping[str, Any]
    ):
        cls._check_rls_collection(db_name, collection_name)
        if not validate_str(principal_name):
            raise ParamError(message=f"invalid principal_name {principal_name}")
        return milvus_types.SetRLSPrincipalTagsRequest(
            db_name=db_name,
            collection_name=collection_name,
            principal_name=principal_name,
            tags=cls._encode_rls_tags(tags),
        )

    @classmethod
    def get_rls_principal_tags_request(
        cls, db_name: str, collection_name: str, principal_name: str
    ):
        cls._check_rls_collection(db_name, collection_name)
        if not validate_str(principal_name):
            raise ParamError(message=f"invalid principal_name {principal_name}")
        return milvus_types.GetRLSPrincipalTagsRequest(
            db_name=db_name,
            collection_name=collection_name,
            principal_name=principal_name,
        )

    @classmethod
    def list_rls_principals_request(cls, db_name: str, collection_name: str):
        cls._check_rls_collection(db_name, collection_name)
        return milvus_types.ListRLSPrincipalsRequest(
            db_name=db_name,
            collection_name=collection_name,
        )

    @classmethod
    def delete_rls_principal_tags_request(
        cls, db_name: str, collection_name: str, principal_name: str, tag_keys: Optional[List[str]]
    ):
        cls._check_rls_collection(db_name, collection_name)
        if not validate_str(principal_name):
            raise ParamError(message=f"invalid principal_name {principal_name}")
        cls._check_string_list("tag_keys", tag_keys)
        return milvus_types.DeleteRLSPrincipalTagsRequest(
            db_name=db_name,
            collection_name=collection_name,
            principal_name=principal_name,
            tag_keys=tag_keys or [],
        )

    @classmethod
    def create_role_request(cls, role_name: str, description: str = ""):
        check_pass_param(role_name=role_name)
        return milvus_types.CreateRoleRequest(
            entity=milvus_types.RoleEntity(name=role_name, description=description)
        )

    @classmethod
    def alter_role_request(cls, role_name: str, description: str):
        check_pass_param(role_name=role_name)
        return milvus_types.AlterRoleRequest(role_name=role_name, description=description)

    @classmethod
    def drop_role_request(cls, role_name: str, force_drop: bool = False):
        check_pass_param(role_name=role_name)
        return milvus_types.DropRoleRequest(role_name=role_name, force_drop=force_drop)

    @classmethod
    def operate_user_role_request(cls, username: str, role_name: str, operate_user_role_type: Any):
        check_pass_param(user=username)
        check_pass_param(role_name=role_name)
        check_pass_param(operate_user_role_type=operate_user_role_type)
        return milvus_types.OperateUserRoleRequest(
            username=username, role_name=role_name, type=operate_user_role_type
        )

    @classmethod
    def select_role_request(cls, role_name: str, include_user_info: bool):
        if role_name:
            check_pass_param(role_name=role_name)
        check_pass_param(include_user_info=include_user_info)
        return milvus_types.SelectRoleRequest(
            role=milvus_types.RoleEntity(name=role_name) if role_name else None,
            include_user_info=include_user_info,
        )

    @classmethod
    def select_user_request(cls, username: str, include_role_info: bool):
        if username:
            check_pass_param(user=username)
        check_pass_param(include_role_info=include_role_info)
        return milvus_types.SelectUserRequest(
            user=milvus_types.UserEntity(name=username) if username else None,
            include_role_info=include_role_info,
        )

    @classmethod
    def operate_privilege_request(
        cls,
        role_name: str,
        object: Any,
        object_name: str,
        privilege: str,
        db_name: str,
        operate_privilege_type: Any,
    ):
        check_pass_param(role_name=role_name)
        check_pass_param(object=object)
        check_pass_param(object_name=object_name)
        check_pass_param(privilege=privilege)
        check_pass_param(operate_privilege_type=operate_privilege_type)
        return milvus_types.OperatePrivilegeRequest(
            entity=milvus_types.GrantEntity(
                role=milvus_types.RoleEntity(name=role_name),
                object=milvus_types.ObjectEntity(name=object),
                object_name=object_name,
                db_name=db_name,
                grantor=milvus_types.GrantorEntity(
                    privilege=milvus_types.PrivilegeEntity(name=privilege)
                ),
            ),
            type=operate_privilege_type,
        )

    @classmethod
    def operate_privilege_v2_request(
        cls,
        role_name: str,
        privilege: str,
        operate_privilege_type: Any,
        db_name: str,
        collection_name: str,
    ):
        check_pass_param(
            role_name=role_name,
            privilege=privilege,
            collection_name=collection_name,
            operate_privilege_type=operate_privilege_type,
        )
        if db_name:
            check_pass_param(db_name=db_name)
        return milvus_types.OperatePrivilegeV2Request(
            role=milvus_types.RoleEntity(name=role_name),
            grantor=milvus_types.GrantorEntity(
                privilege=milvus_types.PrivilegeEntity(name=privilege)
            ),
            type=operate_privilege_type,
            db_name=db_name,
            collection_name=collection_name,
        )

    @classmethod
    def select_grant_request(cls, role_name: str, object: str, object_name: str, db_name: str):
        check_pass_param(role_name=role_name)
        if object:
            check_pass_param(object=object)
        if object_name:
            check_pass_param(object_name=object_name)
        return milvus_types.SelectGrantRequest(
            entity=milvus_types.GrantEntity(
                role=milvus_types.RoleEntity(name=role_name),
                object=milvus_types.ObjectEntity(name=object) if object else None,
                object_name=object_name if object_name else None,
                db_name=db_name,
            ),
        )

    @classmethod
    def get_server_version(cls):
        return milvus_types.GetVersionRequest()

    @classmethod
    def create_resource_group(cls, name: str, **kwargs):
        check_pass_param(resource_group_name=name)
        return milvus_types.CreateResourceGroupRequest(
            resource_group=name,
            config=kwargs.get("config"),
        )

    @classmethod
    def update_resource_groups(cls, configs: Mapping[str, ResourceGroupConfig]):
        return milvus_types.UpdateResourceGroupsRequest(
            resource_groups=configs,
        )

    @classmethod
    def drop_resource_group(cls, name: str):
        check_pass_param(resource_group_name=name)
        return milvus_types.DropResourceGroupRequest(resource_group=name)

    @classmethod
    def list_resource_groups(cls):
        return milvus_types.ListResourceGroupsRequest()

    @classmethod
    def describe_resource_group(cls, name: str):
        check_pass_param(resource_group_name=name)
        return milvus_types.DescribeResourceGroupRequest(resource_group=name)

    @classmethod
    def transfer_node(cls, source: str, target: str, num_node: int):
        check_pass_param(resource_group_name=source)
        check_pass_param(resource_group_name=target)
        return milvus_types.TransferNodeRequest(
            source_resource_group=source, target_resource_group=target, num_node=num_node
        )

    @classmethod
    def transfer_replica(cls, source: str, target: str, collection_name: str, num_replica: int):
        check_pass_param(resource_group_name=source)
        check_pass_param(resource_group_name=target)
        return milvus_types.TransferReplicaRequest(
            source_resource_group=source,
            target_resource_group=target,
            collection_name=collection_name,
            num_replica=num_replica,
        )

    @classmethod
    def flush_all_request(cls, db_name: str):
        return milvus_types.FlushAllRequest(db_name=db_name)

    @classmethod
    def get_flush_all_state_request(cls, flush_all_ts: int, db_name: str):
        return milvus_types.GetFlushAllStateRequest(flush_all_ts=flush_all_ts, db_name=db_name)

    @classmethod
    def register_request(cls, user: str, host: str, **kwargs):
        reserved = {}
        for k, v in kwargs.items():
            reserved[k] = v
        now = datetime.datetime.now()
        this = common_types.ClientInfo(
            sdk_type="Python",
            sdk_version=__version__,
            local_time=now.__str__(),
            reserved=reserved,
        )
        if user is not None:
            this.user = user
        if host is not None:
            this.host = host
        return milvus_types.ConnectRequest(
            client_info=this,
        )

    @classmethod
    def create_database_req(cls, db_name: str, properties: Optional[dict] = None):
        req = milvus_types.CreateDatabaseRequest(db_name=db_name)

        if is_legal_collection_properties(properties):
            properties = [
                common_types.KeyValuePair(key=str(k), value=str(v)) for k, v in properties.items()
            ]
            req.properties.extend(properties)
        return req

    @classmethod
    def drop_database_req(cls, db_name: str):
        check_pass_param(db_name=db_name)
        return milvus_types.DropDatabaseRequest(db_name=db_name)

    @classmethod
    def list_database_req(cls):
        return milvus_types.ListDatabasesRequest()

    @classmethod
    def alter_database_properties_req(cls, db_name: str, properties: Dict):
        check_pass_param(db_name=db_name)
        kvs = [common_types.KeyValuePair(key=k, value=str(v)) for k, v in properties.items()]
        return milvus_types.AlterDatabaseRequest(db_name=db_name, properties=kvs)

    @classmethod
    def drop_database_properties_req(cls, db_name: str, property_keys: List[str]):
        check_pass_param(db_name=db_name)
        return milvus_types.AlterDatabaseRequest(db_name=db_name, delete_keys=property_keys)

    @classmethod
    def describe_database_req(cls, db_name: str):
        check_pass_param(db_name=db_name)
        return milvus_types.DescribeDatabaseRequest(db_name=db_name)

    @classmethod
    def create_privilege_group_req(cls, privilege_group: str):
        check_pass_param(privilege_group=privilege_group)
        return milvus_types.CreatePrivilegeGroupRequest(group_name=privilege_group)

    @classmethod
    def drop_privilege_group_req(cls, privilege_group: str):
        check_pass_param(privilege_group=privilege_group)
        return milvus_types.DropPrivilegeGroupRequest(group_name=privilege_group)

    @classmethod
    def list_privilege_groups_req(cls):
        return milvus_types.ListPrivilegeGroupsRequest()

    @classmethod
    def operate_privilege_group_req(
        cls, privilege_group: str, privileges: List[str], operate_privilege_group_type: Any
    ):
        check_pass_param(privilege_group=privilege_group)
        check_pass_param(privileges=privileges)
        check_pass_param(operate_privilege_group_type=operate_privilege_group_type)
        return milvus_types.OperatePrivilegeGroupRequest(
            group_name=privilege_group,
            privileges=[milvus_types.PrivilegeEntity(name=p) for p in privileges],
            type=operate_privilege_group_type,
        )

    @classmethod
    def run_analyzer(
        cls,
        texts: Union[str, List[str]],
        analyzer_params: Optional[Union[str, Dict]] = None,
        with_hash: bool = False,
        with_detail: bool = False,
        collection_name: Optional[str] = None,
        field_name: Optional[str] = None,
        analyzer_names: Optional[Union[str, List[str]]] = None,
    ):
        req = milvus_types.RunAnalyzerRequest(with_hash=with_hash, with_detail=with_detail)
        if isinstance(texts, str):
            req.placeholder.append(texts.encode("utf-8"))
        else:
            req.placeholder.extend([text.encode("utf-8") for text in texts])

        if analyzer_params is not None:
            if isinstance(analyzer_params, dict):
                req.analyzer_params = json.dumps(
                    analyzer_params, ensure_ascii=False, separators=(",", ":")
                )
            else:
                req.analyzer_params = analyzer_params

        if collection_name is not None:
            req.collection_name = collection_name

        if field_name is not None:
            req.field_name = field_name

        if analyzer_names is not None:
            if isinstance(analyzer_names, str):
                req.analyzer_names.extend([analyzer_names])
            else:
                req.analyzer_names.extend(analyzer_names)
        return req

    @classmethod
    def update_replicate_configuration_request(
        cls,
        clusters: Optional[List[Dict]] = None,
        cross_cluster_topology: Optional[List[Dict]] = None,
        force_promote: bool = False,
    ):
        if clusters is None:
            msg = "'clusters' must be provided"
            raise ParamError(message=msg)

        # Build ReplicateConfiguration from simplified parameters
        replicate_configuration = common_types.ReplicateConfiguration()

        # Add clusters
        if clusters is not None:
            for cluster_config in clusters:
                cluster = common_types.MilvusCluster()

                if "cluster_id" not in cluster_config:
                    msg = "cluster_id is required for each cluster"
                    raise ParamError(message=msg)
                cluster.cluster_id = cluster_config["cluster_id"]

                if "connection_param" not in cluster_config:
                    msg = "connection_param is required for each cluster"
                    raise ParamError(message=msg)
                conn_param = cluster_config["connection_param"]
                if "uri" not in conn_param:
                    msg = "uri is required in connection_param"
                    raise ParamError(message=msg)

                cluster.connection_param.uri = conn_param["uri"]
                cluster.connection_param.token = conn_param.get("token", "")

                if "pchannels" in cluster_config:
                    cluster.pchannels.extend(cluster_config["pchannels"])

                replicate_configuration.clusters.append(cluster)

        # Add cross-cluster topology
        if cross_cluster_topology is not None:
            for topology_config in cross_cluster_topology:
                topology = common_types.CrossClusterTopology()

                if "source_cluster_id" not in topology_config:
                    msg = "source_cluster_id is required for each topology"
                    raise ParamError(message=msg)
                topology.source_cluster_id = topology_config["source_cluster_id"]

                if "target_cluster_id" not in topology_config:
                    msg = "target_cluster_id is required for each topology"
                    raise ParamError(message=msg)
                topology.target_cluster_id = topology_config["target_cluster_id"]

                replicate_configuration.cross_cluster_topology.append(topology)

        return milvus_types.UpdateReplicateConfigurationRequest(
            replicate_configuration=replicate_configuration,
            force_promote=force_promote,
        )

    @classmethod
    def get_replicate_info_request(
        cls,
        source_cluster_id: Optional[str] = None,
        target_pchannel: Optional[str] = None,
    ):
        # Treat None and empty string as missing; empty IDs are meaningless to the server.
        if not source_cluster_id:
            msg = "'source_cluster_id' must be provided"
            raise ParamError(message=msg)
        if not target_pchannel:
            msg = "'target_pchannel' must be provided"
            raise ParamError(message=msg)
        return milvus_types.GetReplicateInfoRequest(
            source_cluster_id=source_cluster_id,
            target_pchannel=target_pchannel,
        )

    @classmethod
    def dump_messages_request(
        cls,
        pchannel: Optional[str] = None,
        start_message_id: Optional[Dict] = None,
        start_timetick: int = 0,
        end_timetick: int = 0,
    ):
        if not pchannel:
            msg = "'pchannel' must be provided"
            raise ParamError(message=msg)
        if not start_message_id or not isinstance(start_message_id, dict):
            msg = "'start_message_id' must be a non-empty dict with 'id' and 'wal_name' keys"
            raise ParamError(message=msg)
        if not start_message_id.get("id"):
            msg = "'start_message_id.id' must be provided"
            raise ParamError(message=msg)
        wal_name = start_message_id.get("wal_name")
        try:
            wal_name_value = common_types.WALName.Value(wal_name)
        except (ValueError, TypeError) as e:
            valid = ", ".join(common_types.WALName.keys())
            msg = f"'start_message_id.wal_name' must be one of [{valid}], got {wal_name!r}"
            raise ParamError(message=msg) from e
        return milvus_types.DumpMessagesRequest(
            pchannel=pchannel,
            start_message_id=common_types.MessageID(
                id=start_message_id["id"],
                WAL_name=wal_name_value,
            ),
            start_timetick=start_timetick,
            end_timetick=end_timetick,
        )

    @staticmethod
    def convert_function_to_function_schema(f: Function) -> schema_types.FunctionSchema:
        function_schema = schema_types.FunctionSchema(
            name=f.name,
            description=f.description,
            type=f.type,
            input_field_names=f.input_field_names,
            output_field_names=f.output_field_names,
        )
        for k, v in f.params.items():
            kv_pair = common_types.KeyValuePair(key=str(k), value=str(v))
            function_schema.params.append(kv_pair)
        return function_schema

    @classmethod
    def create_snapshot_req(
        cls,
        snapshot_name: str,
        collection_name: str,
        db_name: str = "",
        description: str = "",
        compaction_protection_seconds: int = 0,
    ):
        if not validate_str(snapshot_name):
            msg = "snapshot_name must be a non-empty string"
            raise ParamError(message=msg)
        if not validate_str(collection_name):
            msg = "collection_name must be a non-empty string"
            raise ParamError(message=msg)
        if (
            not isinstance(compaction_protection_seconds, int)
            or isinstance(compaction_protection_seconds, bool)
            or compaction_protection_seconds < 0
        ):
            msg = "compaction_protection_seconds must be a non-negative integer"
            raise ParamError(message=msg)
        return milvus_types.CreateSnapshotRequest(
            name=snapshot_name,
            db_name=db_name,
            collection_name=collection_name,
            description=description,
            compaction_protection_seconds=compaction_protection_seconds,
        )

    @classmethod
    def drop_snapshot_req(
        cls,
        snapshot_name: str,
        collection_name: str,
        db_name: str = "",
    ):
        if not validate_str(snapshot_name):
            msg = "snapshot_name must be a non-empty string"
            raise ParamError(message=msg)
        if not validate_str(collection_name):
            msg = "collection_name must be a non-empty string"
            raise ParamError(message=msg)
        return milvus_types.DropSnapshotRequest(
            name=snapshot_name,
            db_name=db_name,
            collection_name=collection_name,
        )

    @classmethod
    def list_snapshots_req(cls, collection_name: str = "", db_name: str = ""):
        return milvus_types.ListSnapshotsRequest(
            db_name=db_name,
            collection_name=collection_name,
        )

    @classmethod
    def describe_snapshot_req(
        cls,
        snapshot_name: str,
        collection_name: str,
        db_name: str = "",
    ):
        if not validate_str(snapshot_name):
            msg = "snapshot_name must be a non-empty string"
            raise ParamError(message=msg)
        if not validate_str(collection_name):
            msg = "collection_name must be a non-empty string"
            raise ParamError(message=msg)
        return milvus_types.DescribeSnapshotRequest(
            name=snapshot_name,
            db_name=db_name,
            collection_name=collection_name,
        )

    @classmethod
    def restore_snapshot_req(
        cls,
        snapshot_name: str,
        source_collection_name: str,
        target_collection_name: str,
        source_db_name: str = "",
        target_db_name: str = "",
    ):
        if not validate_str(snapshot_name):
            msg = "snapshot_name must be a non-empty string"
            raise ParamError(message=msg)
        if not validate_str(target_collection_name):
            msg = "target_collection_name must be a non-empty string"
            raise ParamError(message=msg)
        if not validate_str(source_collection_name):
            msg = "source_collection_name must be a non-empty string"
            raise ParamError(message=msg)
        return milvus_types.RestoreSnapshotRequest(
            name=snapshot_name,
            db_name=source_db_name,
            collection_name=source_collection_name,
            target_db_name=target_db_name,
            target_collection_name=target_collection_name,
        )

    @classmethod
    def get_restore_snapshot_state_req(cls, job_id: int):
        if not isinstance(job_id, int) or job_id <= 0:
            msg = "job_id must be a positive integer"
            raise ParamError(message=msg)
        return milvus_types.GetRestoreSnapshotStateRequest(job_id=job_id)

    @classmethod
    def list_restore_snapshot_jobs_req(cls, collection_name: str = "", db_name: str = ""):
        return milvus_types.ListRestoreSnapshotJobsRequest(
            db_name=db_name,
            collection_name=collection_name,
        )

    @classmethod
    def pin_snapshot_data_req(
        cls,
        snapshot_name: str,
        collection_name: str,
        db_name: str = "",
        ttl_seconds: int = 0,
    ):
        if not validate_str(snapshot_name):
            msg = "snapshot_name must be a non-empty string"
            raise ParamError(message=msg)
        if not validate_str(collection_name):
            msg = "collection_name must be a non-empty string"
            raise ParamError(message=msg)
        if not isinstance(ttl_seconds, int) or isinstance(ttl_seconds, bool) or ttl_seconds < 0:
            msg = "ttl_seconds must be a non-negative integer"
            raise ParamError(message=msg)
        return milvus_types.PinSnapshotDataRequest(
            name=snapshot_name,
            db_name=db_name,
            collection_name=collection_name,
            ttl_seconds=ttl_seconds,
        )

    @classmethod
    def unpin_snapshot_data_req(cls, pin_id: int):
        if not isinstance(pin_id, int) or isinstance(pin_id, bool) or pin_id <= 0:
            msg = "pin_id must be a positive integer"
            raise ParamError(message=msg)
        return milvus_types.UnpinSnapshotDataRequest(pin_id=pin_id)

    @classmethod
    def add_file_resource(cls, name: str, path: str):
        return milvus_types.AddFileResourceRequest(name=name, path=path)

    @classmethod
    def remove_file_resource(cls, name: str):
        return milvus_types.RemoveFileResourceRequest(name=name)

    @classmethod
    def list_file_resources(cls):
        return milvus_types.ListFileResourcesRequest()

    @classmethod
    def refresh_external_collection_request(
        cls,
        collection_name: str,
        db_name: str = "",
        external_source: str = "",
        external_spec: str = "",
    ) -> milvus_types.RefreshExternalCollectionRequest:
        return milvus_types.RefreshExternalCollectionRequest(
            db_name=db_name,
            collection_name=collection_name,
            external_source=external_source,
            external_spec=external_spec,
        )

    @classmethod
    def get_refresh_external_collection_progress_request(
        cls,
        job_id: int,
    ) -> milvus_types.GetRefreshExternalCollectionProgressRequest:
        return milvus_types.GetRefreshExternalCollectionProgressRequest(
            job_id=job_id,
        )

    @classmethod
    def list_refresh_external_collection_jobs_request(
        cls,
        db_name: str = "",
        collection_name: str = "",
    ) -> milvus_types.ListRefreshExternalCollectionJobsRequest:
        return milvus_types.ListRefreshExternalCollectionJobsRequest(
            db_name=db_name,
            collection_name=collection_name,
        )
