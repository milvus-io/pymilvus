"""Tests for data operation Prepare methods (insert, upsert, delete)."""

import json

import numpy as np
import pytest
from pymilvus import CollectionSchema, DataType, FieldSchema
from pymilvus.client.constants import DYNAMIC_FIELD_NAME
from pymilvus.client.prepare import Prepare
from pymilvus.exceptions import DataNotMatchException, ParamError
from pymilvus.orm.schema import StructFieldSchema

from .conftest import make_fields_info, make_struct_fields_info


class TestRowInsertParam:
    """Tests for row_insert_param."""

    def test_missing_fields_info(self):
        """Test row insert with no fields_info."""
        with pytest.raises(ParamError, match="Missing collection meta"):
            Prepare.row_insert_param("coll", [{"pk": 1}], "", fields_info=None)

    def test_empty_fields_info(self):
        """Test row insert with empty fields_info."""
        with pytest.raises(ParamError, match="Missing collection meta"):
            Prepare.row_insert_param("coll", [{"pk": 1}], "", fields_info=[])

    def test_insert_with_auto_id_pk_provided(self):
        """Test insert with auto_id when pk is provided in entities."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True, auto_id=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        rows = [
            {"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0]},
            {"pk": 2, "vector": [5.0, 6.0, 7.0, 8.0]},
        ]
        req = Prepare.row_insert_param("test_coll", rows, "", fields_info=make_fields_info(schema))
        assert req.num_rows == 2

    def test_insert_entity_not_dict(self):
        """Test insert with non-dict entity raises error."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        rows = ["not_a_dict"]
        with pytest.raises(DataNotMatchException):
            Prepare.row_insert_param("test_coll", rows, "", fields_info=make_fields_info(schema))

    def test_insert_unexpected_field_no_dynamic(self):
        """Test insert with unexpected field when dynamic is disabled."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        rows = [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0], "extra": "field"}]
        with pytest.raises(DataNotMatchException, match="unexpected field"):
            Prepare.row_insert_param(
                "test_coll",
                rows,
                "",
                fields_info=make_fields_info(schema),
                enable_dynamic=False,
            )

    def test_insert_nullable_struct_none_and_missing(self):
        """Test nullable struct rows encode null through sub-field valid_data."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        struct_fields_info = [
            {
                "name": "metadata",
                "type": DataType._ARRAY_OF_STRUCT,
                "nullable": True,
                "fields": [
                    {
                        "name": "score",
                        "type": DataType.ARRAY,
                        "element_type": DataType.FLOAT,
                        "nullable": True,
                        "params": {"max_capacity": 16},
                    },
                    {
                        "name": "embedding",
                        "type": DataType._ARRAY_OF_VECTOR,
                        "element_type": DataType.FLOAT_VECTOR,
                        "nullable": True,
                        "params": {"max_capacity": 16, "dim": 2},
                    },
                ],
            }
        ]
        rows = [
            {"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0], "metadata": None},
            {
                "pk": 2,
                "vector": [1.0, 2.0, 3.0, 4.0],
                "metadata": [
                    {"score": 1.0, "embedding": [1.0, 2.0]},
                    {"score": 2.0, "embedding": [3.0, 4.0]},
                ],
            },
            {"pk": 3, "vector": [1.0, 2.0, 3.0, 4.0]},
        ]

        req = Prepare.row_insert_param(
            "test_coll",
            rows,
            "",
            fields_info=make_fields_info(schema),
            struct_fields_info=struct_fields_info,
        )

        struct_data = next(field for field in req.fields_data if field.field_name == "metadata")
        score_data = struct_data.struct_arrays.fields[0]
        assert list(score_data.valid_data) == [False, True, False]
        assert len(score_data.scalars.array_data.data) == 1
        assert list(score_data.scalars.array_data.data[0].float_data.data) == [1.0, 2.0]
        embedding_data = struct_data.struct_arrays.fields[1]
        assert list(embedding_data.valid_data) == [False, True, False]
        assert embedding_data.vectors.vector_array.dim == 2
        assert embedding_data.vectors.vector_array.element_type == DataType.FLOAT_VECTOR
        assert len(embedding_data.vectors.vector_array.data) == 1
        assert list(embedding_data.vectors.vector_array.data[0].float_vector.data) == [
            1.0,
            2.0,
            3.0,
            4.0,
        ]

    def test_insert_nullable_struct_none_omits_vector_subfield_payload(self):
        """Test nullable struct None row does not partially populate vector sub-fields."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        struct_fields_info = [
            {
                "name": "clips",
                "type": DataType._ARRAY_OF_STRUCT,
                "nullable": True,
                "fields": [
                    {
                        "name": "score",
                        "type": DataType.ARRAY,
                        "element_type": DataType.FLOAT,
                        "nullable": True,
                        "params": {"max_capacity": 16},
                    },
                    {
                        "name": "embedding",
                        "type": DataType._ARRAY_OF_VECTOR,
                        "element_type": DataType.FLOAT_VECTOR,
                        "nullable": True,
                        "params": {"max_capacity": 16, "dim": 2},
                    },
                ],
            }
        ]
        rows = [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0], "clips": None}]

        req = Prepare.row_insert_param(
            "test_coll",
            rows,
            "",
            fields_info=make_fields_info(schema),
            struct_fields_info=struct_fields_info,
        )

        struct_data = next(field for field in req.fields_data if field.field_name == "clips")
        score_data = struct_data.struct_arrays.fields[0]
        embedding_data = struct_data.struct_arrays.fields[1]

        assert list(score_data.valid_data) == [False]
        assert list(score_data.scalars.valid_data) == [False]
        assert not score_data.scalars.array_data.data
        assert list(embedding_data.valid_data) == [False]
        assert list(embedding_data.vectors.valid_data) == [False]
        assert not embedding_data.vectors.vector_array.data
        assert embedding_data.vectors.dim == 0

    def test_insert_non_nullable_struct_none_or_missing_raises(self):
        """Test non-nullable struct cannot be None or missing."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        struct_fields_info = [
            {
                "name": "metadata",
                "type": DataType._ARRAY_OF_STRUCT,
                "nullable": False,
                "fields": [
                    {
                        "name": "score",
                        "type": DataType.ARRAY,
                        "element_type": DataType.FLOAT,
                        "params": {"max_capacity": 16},
                    },
                ],
            }
        ]

        with pytest.raises(DataNotMatchException, match="Expected list, got NoneType"):
            Prepare.row_insert_param(
                "test_coll",
                [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0], "metadata": None}],
                "",
                fields_info=make_fields_info(schema),
                struct_fields_info=struct_fields_info,
            )

        with pytest.raises(DataNotMatchException, match="Insert missed an field"):
            Prepare.row_insert_param(
                "test_coll",
                [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0]}],
                "",
                fields_info=make_fields_info(schema),
                struct_fields_info=struct_fields_info,
            )

    def test_insert_with_dynamic_field(self):
        """Test insert with dynamic field enabled."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ],
            enable_dynamic_field=True,
        )
        rows = [
            {"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0], "extra": "field"},
        ]
        req = Prepare.row_insert_param(
            "test_coll",
            rows,
            "",
            fields_info=make_fields_info(schema),
            enable_dynamic=True,
        )
        assert req.num_rows == 1

    def test_insert_missing_required_field(self):
        """Test insert with missing required field."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
                FieldSchema("required", DataType.VARCHAR, max_length=100),
            ]
        )
        rows = [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0]}]
        with pytest.raises(DataNotMatchException, match="Insert missed an field"):
            Prepare.row_insert_param("test_coll", rows, "", fields_info=make_fields_info(schema))

    def test_insert_with_nullable_field_missing(self):
        """Test insert with nullable field missing."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
                FieldSchema("nullable", DataType.VARCHAR, nullable=True, max_length=100),
            ]
        )
        rows = [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0]}]
        req = Prepare.row_insert_param("test_coll", rows, "", fields_info=make_fields_info(schema))
        assert req.num_rows == 1

    def test_insert_with_default_value_field_missing(self):
        """Test insert with default value field missing."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
                FieldSchema("with_default", DataType.INT64, default_value=0),
            ]
        )
        rows = [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0]}]
        req = Prepare.row_insert_param("test_coll", rows, "", fields_info=make_fields_info(schema))
        assert req.num_rows == 1

    def test_insert_function_output_field(self):
        """Test insert with function output field raises error."""
        # Manually construct fields_info with is_function_output to test the logic
        fields_info = [
            {"name": "pk", "type": DataType.INT64, "is_primary": True},
            {"name": "text", "type": DataType.VARCHAR, "params": {"max_length": 1000}},
            {
                "name": "embedding",
                "type": DataType.FLOAT_VECTOR,
                "params": {"dim": 4},
                "is_function_output": True,
            },
        ]
        rows = [{"pk": 1, "text": "hello", "embedding": [1.0, 2.0, 3.0, 4.0]}]
        with pytest.raises(DataNotMatchException, match="function output field"):
            Prepare.row_insert_param("test_coll", rows, "", fields_info=fields_info)

    @pytest.mark.parametrize(
        "vector_dtype,vector_data",
        [
            pytest.param(
                DataType.FLOAT16_VECTOR,
                np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16),
                id="float16",
            ),
            pytest.param(DataType.INT8_VECTOR, np.array([1, 2, 3, 4], dtype=np.int8), id="int8"),
        ],
    )
    def test_insert_special_vector_types(self, vector_dtype, vector_data):
        """Test insert with special vector types."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", vector_dtype, dim=4),
            ]
        )
        rows = [{"pk": 1, "vector": vector_data}]
        req = Prepare.row_insert_param("test_coll", rows, "", fields_info=make_fields_info(schema))
        assert req.num_rows == 1


class TestRowUpsertParam:
    """Tests for row_upsert_param."""

    def test_missing_fields_info(self):
        """Test row upsert with no fields_info."""
        with pytest.raises(ParamError, match="Missing collection meta"):
            Prepare.row_upsert_param("coll", [{"pk": 1}], "", fields_info=None)

    def test_upsert_entity_not_dict(self):
        """Test upsert with non-dict entity raises error."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        rows = ["not_a_dict"]
        with pytest.raises(DataNotMatchException):
            Prepare.row_upsert_param("test_coll", rows, "", fields_info=make_fields_info(schema))

    def test_upsert_function_output_field(self):
        """Test upsert with function output field raises error."""
        # Manually construct fields_info with is_function_output to test the logic
        fields_info = [
            {"name": "pk", "type": DataType.INT64, "is_primary": True},
            {"name": "text", "type": DataType.VARCHAR, "params": {"max_length": 1000}},
            {
                "name": "embedding",
                "type": DataType.FLOAT_VECTOR,
                "params": {"dim": 4},
                "is_function_output": True,
            },
        ]
        rows = [{"pk": 1, "text": "hello", "embedding": [1.0, 2.0, 3.0, 4.0]}]
        with pytest.raises(DataNotMatchException, match="function output field"):
            Prepare.row_upsert_param("test_coll", rows, "", fields_info=fields_info)

    def test_upsert_unexpected_field_no_dynamic(self):
        """Test upsert with unexpected field when dynamic is disabled."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        rows = [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0], "extra": "field"}]
        with pytest.raises(DataNotMatchException, match="unexpected field"):
            Prepare.row_upsert_param(
                "test_coll",
                rows,
                "",
                fields_info=make_fields_info(schema),
                enable_dynamic=False,
            )

    def test_upsert_with_dynamic_field(self):
        """Test upsert with dynamic field enabled."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        rows = [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0], "extra": "field"}]
        req = Prepare.row_upsert_param(
            "test_coll",
            rows,
            "",
            fields_info=make_fields_info(schema),
            enable_dynamic=True,
        )
        assert req.num_rows == 1

    def test_upsert_non_nullable_struct_missing_raises(self):
        """Test upsert rejects missing non-nullable struct."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        struct_fields_info = [
            {
                "name": "metadata",
                "type": DataType._ARRAY_OF_STRUCT,
                "nullable": False,
                "fields": [
                    {
                        "name": "score",
                        "type": DataType.ARRAY,
                        "element_type": DataType.FLOAT,
                        "params": {"max_capacity": 16},
                    },
                ],
            }
        ]

        with pytest.raises(DataNotMatchException, match="Insert missed an field"):
            Prepare.row_upsert_param(
                "test_coll",
                [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0]}],
                "",
                fields_info=make_fields_info(schema),
                struct_fields_info=struct_fields_info,
            )

    def test_upsert_partial_update_with_struct_schema_omits_struct_field(self):
        """Test partial update works when schema has struct fields but payload omits them."""
        struct_field = StructFieldSchema()
        struct_field.name = "metadata"
        struct_field.add_field("score", DataType.FLOAT)
        struct_field.max_capacity = 10

        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        schema.add_struct_field(struct_field)

        rows = [{"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0]}]
        req = Prepare.row_upsert_param(
            "test_coll",
            rows,
            "",
            fields_info=make_fields_info(schema),
            struct_fields_info=make_struct_fields_info(schema),
            partial_update=True,
        )

        assert req.partial_update is True
        assert req.num_rows == 1
        assert [field.field_name for field in req.fields_data] == ["pk", "vector"]

    def test_upsert_partial_update_struct_array_field(self):
        """Test partial update supports whole struct array fields."""
        struct_field = StructFieldSchema()
        struct_field.name = "metadata"
        struct_field.add_field("score", DataType.FLOAT)
        struct_field.max_capacity = 10

        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        schema.add_struct_field(struct_field)

        rows = [{"pk": 1, "metadata": [{"score": 1.0}, {"score": 2.0}]}]
        req = Prepare.row_upsert_param(
            "test_coll",
            rows,
            "",
            fields_info=make_fields_info(schema),
            struct_fields_info=make_struct_fields_info(schema),
            partial_update=True,
        )

        assert req.partial_update is True
        assert req.num_rows == 1
        assert [field.field_name for field in req.fields_data] == ["pk", "metadata"]
        metadata = req.fields_data[1]
        assert metadata.type == DataType._ARRAY_OF_STRUCT
        score_data = metadata.struct_arrays.fields[0]
        assert score_data.field_name == "score"
        assert list(score_data.scalars.array_data.data[0].float_data.data) == [1.0, 2.0]

    @pytest.mark.parametrize(
        "partial_update,row,error_match",
        [
            pytest.param(
                False,
                {
                    "pk": 1,
                    "vector": [1.0, 2.0, 3.0, 4.0],
                    "metadata": [{"score": 1.0}],
                    "metadata[score]": [1.0],
                },
                "cannot be used as a top-level field",
                id="full_upsert",
            ),
            pytest.param(
                True,
                {"pk": 1, "metadata[score]": [1.0, 2.0]},
                "Partial struct update is unsupported",
                id="partial_update",
            ),
        ],
    )
    def test_upsert_rejects_struct_storage_sub_field_with_dynamic(
        self, partial_update, row, error_match
    ):
        """Struct sub-field syntax must not fall back to the dynamic field."""
        struct_field = StructFieldSchema()
        struct_field.name = "metadata"
        struct_field.add_field("score", DataType.FLOAT)
        struct_field.max_capacity = 10

        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ],
            enable_dynamic_field=True,
        )
        schema.add_struct_field(struct_field)

        with pytest.raises(DataNotMatchException, match=error_match):
            Prepare.row_upsert_param(
                "test_coll",
                [row],
                "",
                fields_info=make_fields_info(schema),
                struct_fields_info=make_struct_fields_info(schema),
                enable_dynamic=True,
                partial_update=partial_update,
            )

    @pytest.mark.parametrize(
        "partial_update,row",
        [
            pytest.param(
                False,
                {
                    "pk": 1,
                    "vector": [1.0, 2.0, 3.0, 4.0],
                    "metadata": [{"score": 1.0}],
                    "score": "dynamic-value",
                },
                id="full_upsert",
            ),
            pytest.param(
                True,
                {"pk": 1, "score": "dynamic-value"},
                id="partial_update",
            ),
        ],
    )
    def test_upsert_dynamic_field_can_share_struct_sub_field_short_name(self, partial_update, row):
        """A top-level short name remains dynamic when dynamic fields are enabled."""
        struct_field = StructFieldSchema()
        struct_field.name = "metadata"
        struct_field.add_field("score", DataType.FLOAT)
        struct_field.max_capacity = 10

        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ],
            enable_dynamic_field=True,
        )
        schema.add_struct_field(struct_field)

        req = Prepare.row_upsert_param(
            "test_coll",
            [row],
            "",
            fields_info=make_fields_info(schema),
            struct_fields_info=make_struct_fields_info(schema),
            enable_dynamic=True,
            partial_update=partial_update,
        )

        dynamic_data = next(
            field for field in req.fields_data if field.field_name == DYNAMIC_FIELD_NAME
        )
        assert json.loads(dynamic_data.scalars.json_data.data[0]) == {"score": "dynamic-value"}

    def test_upsert_partial_update_struct_array_field_len_inconsistent(self):
        """Test partial update rejects rows with inconsistent struct array field presence."""
        struct_field = StructFieldSchema()
        struct_field.name = "metadata"
        struct_field.add_field("score", DataType.FLOAT)
        struct_field.max_capacity = 10

        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
            ]
        )
        schema.add_struct_field(struct_field)

        rows = [{"pk": 1, "metadata": [{"score": 1.0}]}, {"pk": 2}]
        with pytest.raises(DataNotMatchException, match="inconsistent"):
            Prepare.row_upsert_param(
                "test_coll",
                rows,
                "",
                fields_info=make_fields_info(schema),
                struct_fields_info=make_struct_fields_info(schema),
                partial_update=True,
            )

    def test_upsert_partial_update_field_len_inconsistent(self):
        """Test partial update with inconsistent field lengths."""
        schema = CollectionSchema(
            [
                FieldSchema("pk", DataType.INT64, is_primary=True),
                FieldSchema("vector", DataType.FLOAT_VECTOR, dim=4),
                FieldSchema("name", DataType.VARCHAR, max_length=100),
            ]
        )
        # Different rows have different fields
        rows = [
            {"pk": 1, "vector": [1.0, 2.0, 3.0, 4.0]},
            {"pk": 2, "name": "test"},
        ]
        with pytest.raises(DataNotMatchException, match="inconsistent"):
            Prepare.row_upsert_param(
                "test_coll",
                rows,
                "",
                fields_info=make_fields_info(schema),
                partial_update=True,
            )


@pytest.mark.parametrize(
    "build", [Prepare.row_insert_param, Prepare.row_upsert_param], ids=["insert", "upsert"]
)
def test_row_request_sets_array_element_type(build, schema_with_struct):
    """Test row requests carry the element type of ARRAY fields and struct sub-fields."""
    schema_with_struct.add_field("ids", DataType.ARRAY, element_type=DataType.INT64, max_capacity=4)
    schema_with_struct.add_field(
        "tags", DataType.ARRAY, element_type=DataType.VARCHAR, max_capacity=4, max_length=16
    )
    schema_with_struct.add_field(
        "flags", DataType.ARRAY, element_type=DataType.BOOL, max_capacity=4, nullable=True
    )
    vector = [1.0, 2.0, 3.0, 4.0]
    rows = [
        {
            "pk": 1,
            "vector": vector,
            "ids": [1, 2],
            "tags": ["a"],
            "flags": None,
            "metadata": [{"score": 1.0, "label": "x"}],
        },
        {"pk": 2, "vector": vector, "ids": [], "tags": ["b"], "flags": [True], "metadata": []},
    ]

    req = build(
        "test_coll",
        rows,
        "",
        fields_info=make_fields_info(schema_with_struct),
        struct_fields_info=make_struct_fields_info(schema_with_struct),
    )

    fields = {field.field_name: field for field in req.fields_data}
    assert fields["ids"].scalars.array_data.element_type == DataType.INT64
    assert fields["tags"].scalars.array_data.element_type == DataType.VARCHAR
    assert fields["flags"].scalars.array_data.element_type == DataType.BOOL
    sub_fields = {field.field_name: field for field in fields["metadata"].struct_arrays.fields}
    assert sub_fields["score"].scalars.array_data.element_type == DataType.FLOAT
    assert sub_fields["label"].scalars.array_data.element_type == DataType.VARCHAR


class TestBatchInsertParam:
    """Tests for batch_insert_param."""

    @pytest.mark.parametrize(
        "entity,missing_key",
        [
            pytest.param({"values": [1, 2], "type": DataType.INT64}, "name", id="missing_name"),
            pytest.param({"name": "id", "type": DataType.INT64}, "values", id="missing_values"),
            pytest.param({"name": "id", "values": [1, 2]}, "type", id="missing_type"),
        ],
    )
    def test_missing_entity_field(self, entity, missing_key):
        """Test batch insert with missing entity field."""
        fields_info = [{"name": "id", "type": DataType.INT64, "is_primary": True}]
        with pytest.raises(ParamError, match="must have type, name and values"):
            Prepare.batch_insert_param("coll", [entity], "", fields_info)

    def test_missing_fields_info(self):
        """Test batch insert with no fields_info."""
        entities = [{"name": "id", "values": [1, 2], "type": DataType.INT64}]
        with pytest.raises(ParamError, match="Missing collection meta"):
            Prepare.batch_insert_param("coll", entities, "", None)

    def test_field_count_mismatch(self):
        """Test batch insert with field count mismatch."""
        entities = [{"name": "id", "values": [1, 2], "type": DataType.INT64}]
        fields_info = [
            {"name": "id", "type": DataType.INT64, "is_primary": True},
            {"name": "vector", "type": DataType.FLOAT_VECTOR, "params": {"dim": 4}},
        ]
        with pytest.raises(ParamError, match="expected number of fields"):
            Prepare.batch_insert_param("coll", entities, "", fields_info)

    def test_field_size_mismatch(self):
        """Test batch insert with different field sizes."""
        entities = [
            {"name": "id", "values": [1, 2, 3], "type": DataType.INT64},
            {
                "name": "vector",
                "values": [[1.0, 2.0], [3.0, 4.0]],
                "type": DataType.FLOAT_VECTOR,
            },
        ]
        fields_info = [
            {"name": "id", "type": DataType.INT64, "is_primary": True},
            {"name": "vector", "type": DataType.FLOAT_VECTOR, "params": {"dim": 2}},
        ]
        with pytest.raises(ParamError, match="misaligned") as exc_info:
            Prepare.batch_insert_param("coll", entities, "", fields_info)
        assert isinstance(exc_info.value.message, str)
        assert exc_info.value.message == (
            "Field data size misaligned for field [vector] got size=[2] alignment size=[3]"
        )

    def test_zero_rows(self):
        """Test batch insert with zero rows."""
        entities = [
            {"name": "id", "values": [], "type": DataType.INT64},
            {"name": "vector", "values": [], "type": DataType.FLOAT_VECTOR},
        ]
        fields_info = [
            {"name": "id", "type": DataType.INT64, "is_primary": True},
            {"name": "vector", "type": DataType.FLOAT_VECTOR, "params": {"dim": 2}},
        ]
        with pytest.raises(ParamError):
            Prepare.batch_insert_param("coll", entities, "", fields_info)


class TestBatchUpsertParam:
    """Tests for batch_upsert_param."""

    def test_upsert_field_count_mismatch_no_partial(self):
        """Test batch upsert with field count mismatch without partial update."""
        entities = [{"name": "id", "values": [1, 2], "type": DataType.INT64}]
        fields_info = [
            {"name": "id", "type": DataType.INT64, "is_primary": True},
            {"name": "vector", "type": DataType.FLOAT_VECTOR, "params": {"dim": 4}},
        ]
        with pytest.raises(ParamError, match="expected number of fields"):
            Prepare.batch_upsert_param("coll", entities, "", fields_info, partial_update=False)

    def test_upsert_partial_update_skip_count_check(self):
        """Test batch upsert with partial update skips field count check."""
        entities = [{"name": "id", "values": [1, 2], "type": DataType.INT64}]
        fields_info = [
            {"name": "id", "type": DataType.INT64, "is_primary": True},
            {"name": "vector", "type": DataType.FLOAT_VECTOR, "params": {"dim": 4}},
        ]
        # This should work with partial_update=True
        req = Prepare.batch_upsert_param("coll", entities, "", fields_info, partial_update=True)
        assert req.partial_update is True


class TestDeleteRequest:
    """Tests for delete_request."""

    @pytest.mark.parametrize(
        "collection_name",
        [
            pytest.param(None, id="none"),
            pytest.param("", id="empty"),
        ],
    )
    def test_invalid_collection_name(self, collection_name):
        """Test delete with invalid collection name."""
        with pytest.raises(ParamError):
            Prepare.delete_request(collection_name, "id > 0", None, 0)

    @pytest.mark.parametrize(
        "filter_expr",
        [
            pytest.param(None, id="none"),
            pytest.param("", id="empty"),
        ],
    )
    def test_invalid_filter(self, filter_expr):
        """Test delete with invalid filter."""
        with pytest.raises(ParamError):
            Prepare.delete_request("coll", filter_expr, None, 0)

    def test_delete_with_expr_params(self):
        """Test delete with expression parameters."""
        req = Prepare.delete_request(
            "coll",
            "id in {ids}",
            None,
            0,
            expr_params={"ids": [1, 2, 3]},
        )
        assert req.collection_name == "coll"
        assert req.expr == "id in {ids}"


class TestStructFieldProcessing:
    """Tests for struct field processing methods."""

    def test_process_struct_field_not_list(self):
        """Test struct field with non-list value."""
        struct_info = {
            "name": "metadata",
            "fields": [{"name": "score", "type": DataType.FLOAT}],
        }
        with pytest.raises(TypeError, match="Expected list"):
            Prepare._process_struct_field(
                "metadata",
                "not_a_list",
                struct_info,
                {"metadata": {"score": {"type": DataType.ARRAY}}},
                {"metadata": {"score": None}},
            )

    @pytest.mark.parametrize(
        "values,required_fields,field_name,error_type,error_match",
        [
            pytest.param(
                ["not_a_dict"],
                {"score"},
                "metadata",
                TypeError,
                "must be dict",
                id="not_dict",
            ),
            pytest.param(
                [{"other": 1.0}],
                {"score"},
                "metadata",
                ValueError,
                "missing required fields",
                id="missing_fields",
            ),
            pytest.param(
                [{"score": 1.0, "extra": "field"}],
                {"score"},
                "metadata",
                ValueError,
                "unexpected fields",
                id="extra_fields",
            ),
            pytest.param(
                [{"score": None}],
                {"score"},
                "metadata",
                ValueError,
                "cannot be None",
                id="none_value",
            ),
        ],
    )
    def test_validate_struct_values_errors(
        self, values, required_fields, field_name, error_type, error_match
    ):
        """Test struct values validation error cases."""
        with pytest.raises(error_type, match=error_match):
            Prepare._validate_and_collect_struct_values(
                values, {name: {} for name in required_fields}, field_name
            )

    @pytest.mark.parametrize(
        "field_info,expected",
        [
            pytest.param({"params": {"dim": "128"}}, 128, id="string_dim"),
            pytest.param({"params": {"dim": 128}}, 128, id="int_dim"),
            pytest.param({"params": {"dim": 256}}, 256, id="larger_dim"),
            pytest.param({"params": {}}, 0, id="missing_dim"),
            pytest.param({}, 0, id="no_params"),
        ],
    )
    def test_get_dim_value(self, field_info, expected):
        """Test get_dim_value with various inputs."""
        assert Prepare._get_dim_value(field_info) == expected

    def test_strip_struct_sub_field_name(self):
        """Test stored struct sub-field names are normalized."""
        assert Prepare._strip_struct_sub_field_name("metadata", "metadata[score]") == "score"
        assert Prepare._strip_struct_sub_field_name("metadata", "score") == "score"

    def test_process_struct_values_unsupported_type(self):
        """Test process_struct_values with unsupported type."""
        with pytest.raises(ParamError, match="Unsupported data type"):
            Prepare._process_struct_values(
                {"field": [1, 2]},
                {"field": {"type": DataType.JSON}},
                {"field": type("MockFieldData", (), {"scalars": None, "vectors": None})()},
            )
