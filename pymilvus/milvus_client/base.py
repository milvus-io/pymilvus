"""Base class for Milvus clients."""

import logging
from typing import Dict, List, Optional

from pymilvus.client.call_context import CallContext
from pymilvus.client.constants import CLUSTER_ID
from pymilvus.exceptions import ParamError
from pymilvus.function_chain import FunctionChain, FunctionChainStage
from pymilvus.orm.collection import CollectionSchema, FieldSchema
from pymilvus.orm.schema import StructFieldSchema
from pymilvus.orm.types import DataType

from .check import validate_param
from .index import IndexParams

logger = logging.getLogger(__name__)


class BaseMilvusClient:
    """Base class for Milvus clients (synchronous and asynchronous)."""

    @staticmethod
    def _prepare_grep_chain(
        text_field: str, args: str, match_field: str, **kwargs
    ) -> FunctionChain:
        if "function_chains" in kwargs:
            raise ParamError(message="grep does not accept function_chains")
        for name, value in (("text_field", text_field), ("match_field", match_field)):
            if not isinstance(value, str) or not value.strip():
                raise ParamError(message=f"{name} must be a non-empty string")
        if not isinstance(args, str):
            raise ParamError(message="grep args must be a string")
        return FunctionChain(
            FunctionChainStage.QUERY_SCAN, name="grep", output_columns=[match_field]
        ).grep(text_field, arguments=args, output=match_field)

    # Keyword arguments MilvusClient.query()/AsyncMilvusClient.query() forward
    # to the handler / Prepare.query_request. Anything else used to be
    # silently dropped, so a typo such as direction="DESC" (descending order
    # is order_by=["field:desc"]) looked like it had been accepted.
    _QUERY_KWARGS = frozenset(
        {
            "client-request-id",
            "client_request_id",
            "cluster_id",
            "collection_id",
            "consistency_level",
            "expr_params",
            "filter_params",
            "group_by_fields",
            "guarantee_timestamp",
            "ignore_growing",
            "iterator",
            "limit",
            "namespace",
            "offset",
            "order_by",
            "order_by_fields",
            "query_iter_last_element_offset",
            "query_iter_last_pk",
            "reduce_stop_for_best",
            "rls_principal",
            "skip_rls",
            "strict_float32",
            "time_fields",
            "timezone",
        }
    )

    @classmethod
    def _validate_query_kwargs(cls, kwargs: Dict) -> None:
        unknown = sorted(set(kwargs) - cls._QUERY_KWARGS)
        if unknown:
            raise TypeError(
                "query() got unexpected keyword argument(s): "
                + ", ".join(unknown)
                + ". Supported options include limit, offset, order_by "
                + '(e.g. order_by=["id:desc"] for descending order), '
                + "filter_params and consistency_level."
            )

    def _generate_call_context(self, **kwargs) -> CallContext:
        client_request_id = kwargs.get("client_request_id") or kwargs.get("client-request-id", "")
        return CallContext(db_name=self._config.db_name, client_request_id=client_request_id)

    def _generate_rls_call_context(self, db_name: Optional[str] = None, **kwargs) -> CallContext:
        client_request_id = kwargs.get("client_request_id") or kwargs.get("client-request-id", "")
        return CallContext(
            db_name=self._config.db_name if db_name is None else db_name,
            client_request_id=client_request_id,
        )

    def _with_cluster_id(self, kwargs: Dict) -> Dict:
        cluster_id = getattr(self, "_cluster_id", "")
        if cluster_id:
            kwargs.setdefault(CLUSTER_ID, cluster_id)
        return kwargs

    @classmethod
    def create_schema(cls, **kwargs):
        """Create a collection schema.

        Args:
            **kwargs: Additional keyword arguments for schema creation.

        Returns:
            CollectionSchema: The created collection schema.
        """
        kwargs["check_fields"] = False  # do not check fields for now
        return CollectionSchema([], **kwargs)

    @classmethod
    def create_struct_field_schema(cls, **kwargs) -> StructFieldSchema:
        """Create a struct field schema.

        Returns:
            StructFieldSchema: The created struct field schema.
        """
        return StructFieldSchema(**kwargs)

    @classmethod
    def create_field_schema(
        cls, name: str, data_type: DataType, desc: str = "", **kwargs
    ) -> FieldSchema:
        """Create a field schema. Wrapping orm.FieldSchema.

        Args:
            name (str): The name of the field.
            data_type (DataType): The data type of the field.
            desc (str): The description of the field.
            **kwargs: Additional keyword arguments.

        Returns:
            FieldSchema: the FieldSchema created.
        """
        return FieldSchema(name, data_type, desc, **kwargs)

    @classmethod
    def prepare_index_params(cls, field_name: str = "", **kwargs) -> IndexParams:
        """Prepare index parameters.

        Args:
            field_name (str): The name of the field to create index for.
            **kwargs: Additional keyword arguments for index creation.

        Returns:
            IndexParams: The created index parameters.
        """
        index_params = IndexParams()
        if field_name:
            validate_param("field_name", field_name, str)
            index_params.add_index(field_name, **kwargs)
        return index_params

    def get_server_type(self) -> str:
        """Get the server type.

        Returns:
            str: The server type (e.g., "milvus", "zilliz").
        """
        return self._get_connection().get_server_type()

    def _get_connection(self):
        """Get the connection handler. Subclasses must override."""
        raise NotImplementedError

    def _extract_primary_field(self, schema_dict: Dict) -> dict:
        """Extract the primary field from a schema dictionary.

        Args:
            schema_dict (Dict): The schema dictionary.

        Returns:
            dict: The primary field dictionary, or empty dict if not found.
        """
        fields = schema_dict.get("fields", [])
        if not fields:
            return {}

        for field_dict in fields:
            if field_dict.get("is_primary"):
                return field_dict

        return {}

    def _pack_pks_expr(self, schema_dict: Dict, pks: List) -> str:
        """Pack primary keys into an expression string.

        Args:
            schema_dict (Dict): The schema dictionary.
            pks (List): List of primary key values.

        Returns:
            str: The expression string for filtering by primary keys.
        """
        primary_field = self._extract_primary_field(schema_dict)
        pk_field_name = primary_field["name"]
        data_type = primary_field["type"]

        # Varchar pks need double quotes around the values
        if data_type == DataType.VARCHAR:
            ids = ["'" + str(entry) + "'" for entry in pks]
            expr = f"""{pk_field_name} in [{",".join(ids)}]"""
        else:
            ids = [str(entry) for entry in pks]
            expr = f"{pk_field_name} in [{','.join(ids)}]"
        return expr
