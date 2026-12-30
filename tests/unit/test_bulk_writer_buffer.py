import csv
import json
import tempfile
from pathlib import Path
from unittest.mock import patch

import ml_dtypes
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from pymilvus.bulk_writer.buffer import Buffer
from pymilvus.bulk_writer.constants import DYNAMIC_FIELD_NAME, MB, BulkFileType
from pymilvus.bulk_writer.local_bulk_writer import LocalBulkWriter
from pymilvus.client.types import DataType
from pymilvus.exceptions import MilvusException
from pymilvus.orm.schema import CollectionSchema, FieldSchema


class TestBuffer:
    @pytest.fixture
    def simple_schema(self):
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=128),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=512),
        ]
        return CollectionSchema(fields=fields)

    @pytest.fixture
    def complex_schema(self):
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="bool_field", dtype=DataType.BOOL),
            FieldSchema(name="int8_field", dtype=DataType.INT8),
            FieldSchema(name="int16_field", dtype=DataType.INT16),
            FieldSchema(name="int32_field", dtype=DataType.INT32),
            FieldSchema(name="float_field", dtype=DataType.FLOAT),
            FieldSchema(name="double_field", dtype=DataType.DOUBLE),
            FieldSchema(name="json_field", dtype=DataType.JSON),
            FieldSchema(
                name="array_field",
                dtype=DataType.ARRAY,
                max_capacity=100,
                element_type=DataType.INT64,
            ),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=128),
            FieldSchema(name="binary_vector", dtype=DataType.BINARY_VECTOR, dim=128),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
            FieldSchema(name="float16_vector", dtype=DataType.FLOAT16_VECTOR, dim=128),
            FieldSchema(name="bfloat16_vector", dtype=DataType.BFLOAT16_VECTOR, dim=128),
            FieldSchema(name="int8_vector", dtype=DataType.INT8_VECTOR, dim=128),
        ]
        return CollectionSchema(fields=fields)

    @pytest.fixture
    def dynamic_schema(self):
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=128),
        ]
        return CollectionSchema(fields=fields, enable_dynamic_field=True)

    @pytest.mark.parametrize(
        "file_type",
        [
            BulkFileType.NUMPY,
            BulkFileType.JSON,
            BulkFileType.JSONL,
            BulkFileType.PARQUET,
            BulkFileType.CSV,
        ],
    )
    def test_buffer_init_file_types(self, simple_schema: CollectionSchema, file_type):
        buffer = Buffer(simple_schema, file_type)
        assert buffer._file_type == file_type
        assert len(buffer._buffer) == 3
        assert "id" in buffer._buffer
        assert "vector" in buffer._buffer
        assert "text" in buffer._buffer

    def test_buffer_init_with_dynamic_field(self, dynamic_schema: CollectionSchema):
        buffer = Buffer(dynamic_schema, BulkFileType.JSON)
        assert DYNAMIC_FIELD_NAME in buffer._buffer
        assert len(buffer._buffer) == 3  # id, vector, $meta

    def test_buffer_init_auto_id_field(self):
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=128),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.JSON)
        assert "id" not in buffer._buffer
        assert "vector" in buffer._buffer

    def test_buffer_init_function_output_field(self):
        # Test that fields marked with is_function_output=True are skipped in buffer
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=128),
            FieldSchema(name="output", dtype=DataType.FLOAT),
        ]
        # Manually mark the output field as function output
        # (This would normally be done by CollectionSchema when functions are provided)
        fields[2].is_function_output = True

        schema = CollectionSchema(fields=fields)

        # Verify that the field is marked as function output
        output_field = None
        for field in schema.fields:
            if field.name == "output":
                output_field = field
                break

        assert output_field is not None
        assert output_field.is_function_output is True

        # Create buffer and verify function output field is NOT included
        buffer = Buffer(schema, BulkFileType.JSON)
        assert "output" not in buffer._buffer
        assert "id" in buffer._buffer
        assert "vector" in buffer._buffer

    def test_buffer_init_only_auto_id_field(self):
        # Test with only an auto_id primary field (which gets skipped in buffer)
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=True),
        ]
        schema = CollectionSchema(fields=fields)
        # Buffer should raise exception because no fields remain after filtering
        with pytest.raises(MilvusException, match="fields list is empty"):
            Buffer(schema, BulkFileType.JSON)

    def test_append_row_simple(self, simple_schema: CollectionSchema):
        buffer = Buffer(simple_schema, BulkFileType.JSON)
        row = {"id": 1, "vector": [1.0] * 128, "text": "test text"}
        buffer.append_row(row)
        assert buffer.row_count == 1
        assert buffer._buffer["id"][0] == 1
        assert buffer._buffer["vector"][0] == [1.0] * 128
        assert buffer._buffer["text"][0] == "test text"

    def test_append_row_with_numpy(self, simple_schema: CollectionSchema):
        buffer = Buffer(simple_schema, BulkFileType.JSON)
        row = {
            "id": np.int64(1),
            "vector": np.array([1.0] * 128, dtype=np.float32),
            "text": "test text",
        }
        buffer.append_row(row)
        assert buffer.row_count == 1
        assert buffer._buffer["id"][0] == 1
        assert len(buffer._buffer["vector"][0]) == 128

    def test_append_row_dynamic_field(self, dynamic_schema: CollectionSchema):
        buffer = Buffer(dynamic_schema, BulkFileType.JSON)
        row = {"id": 1, "vector": [1.0] * 128, "extra_field": "extra_value", "another_field": 123}
        buffer.append_row(row)
        assert buffer.row_count == 1
        assert buffer._buffer[DYNAMIC_FIELD_NAME][0]["extra_field"] == "extra_value"
        assert buffer._buffer[DYNAMIC_FIELD_NAME][0]["another_field"] == 123

    def test_append_row_dynamic_field_dict(self, dynamic_schema: CollectionSchema):
        buffer = Buffer(dynamic_schema, BulkFileType.JSON)
        row = {
            "id": 1,
            "vector": [1.0] * 128,
            DYNAMIC_FIELD_NAME: {"field1": "value1", "field2": 2},
        }
        buffer.append_row(row)
        assert buffer.row_count == 1
        assert buffer._buffer[DYNAMIC_FIELD_NAME][0]["field1"] == "value1"
        assert buffer._buffer[DYNAMIC_FIELD_NAME][0]["field2"] == 2

    def test_append_row_invalid_dynamic_field(self, dynamic_schema: CollectionSchema):
        buffer = Buffer(dynamic_schema, BulkFileType.JSON)
        row = {"id": 1, "vector": [1.0] * 128, DYNAMIC_FIELD_NAME: "not_a_dict"}
        with pytest.raises(MilvusException):
            buffer.append_row(row)

    def test_persist_npy(self, simple_schema):
        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = Buffer(simple_schema, BulkFileType.NUMPY)
            buffer.append_row({"id": 1, "vector": [1.0] * 128, "text": "test"})

            files = buffer.persist(temp_dir)
            assert len(files) == 3
            # Check files were created
            for f in files:
                pf = Path(f)
                assert pf.exists()
                assert pf.suffix == ".npy"

    def test_persist_json_rows(self, simple_schema):
        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = Buffer(simple_schema, BulkFileType.JSON)
            buffer.append_row({"id": 1, "vector": [1.0] * 128, "text": "test"})

            files = buffer.persist(temp_dir)
            assert len(files) == 1
            assert files[0].endswith(".json")
            # Verify file was created and contains correct data
            file = Path(files[0])
            assert file.exists()
            with file.open("r") as f:
                data = json.load(f)
                assert "rows" in data
                assert len(data["rows"]) == 1
                assert data["rows"][0]["id"] == 1

    def test_persist_json_lines(self, simple_schema):
        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = Buffer(simple_schema, BulkFileType.JSONL)
            buffer.append_row({"id": 1, "vector": [1.0] * 128, "text": "first"})
            buffer.append_row({"id": 2, "vector": np.array([2.0] * 128), "text": "second"})

            files = buffer.persist(temp_dir)

            assert len(files) == 1
            assert files[0].endswith(".jsonl")
            file = Path(files[0])
            assert file.exists()
            with file.open("r") as f:
                rows = [json.loads(line) for line in f]

            assert rows[0]["id"] == 1
            assert rows[0]["text"] == "first"
            assert rows[1]["id"] == 2
            assert rows[1]["text"] == "second"
            assert rows[1]["vector"] == [2.0] * 128

    @patch("pandas.DataFrame.to_parquet")
    def test_persist_parquet(self, mock_to_parquet, simple_schema):
        buffer = Buffer(simple_schema, BulkFileType.PARQUET)
        buffer.append_row({"id": 1, "vector": [1.0] * 128, "text": "test"})

        files = buffer.persist("/tmp/test")
        assert len(files) == 1
        assert files[0].endswith(".parquet")
        assert mock_to_parquet.called

    @patch("pandas.DataFrame.to_csv")
    def test_persist_csv(self, mock_to_csv, simple_schema):
        buffer = Buffer(simple_schema, BulkFileType.CSV)
        buffer.append_row({"id": 1, "vector": [1.0] * 128, "text": "test"})

        with patch.object(buffer, "_persist_csv", return_value=["/tmp/test.csv"]):
            files = buffer.persist("/tmp/test")
            assert len(files) == 1
            assert files[0].endswith(".csv")

    def test_persist_unsupported_type(self, simple_schema):
        buffer = Buffer(simple_schema, BulkFileType.JSON)
        buffer._file_type = 999  # Invalid type
        buffer.append_row({"id": 1, "vector": [1.0] * 128, "text": "test"})

        with pytest.raises(MilvusException):
            buffer.persist("/tmp/test")

    def test_persist_mismatched_row_count(self, simple_schema):
        buffer = Buffer(simple_schema, BulkFileType.JSON)
        buffer._buffer["id"].append(1)
        buffer._buffer["vector"].append([1.0] * 128)
        # Missing text field value

        with pytest.raises(MilvusException):
            buffer.persist("/tmp/test")

    def test_row_count_empty(self, simple_schema):
        buffer = Buffer(simple_schema, BulkFileType.JSON)
        assert buffer.row_count == 0

    def test_row_count_multiple(self, simple_schema):
        buffer = Buffer(simple_schema, BulkFileType.JSON)
        for i in range(5):
            buffer.append_row({"id": i, "vector": [1.0] * 128, "text": f"test {i}"})
        assert buffer.row_count == 5

    def test_complex_data_types(self, complex_schema):
        buffer = Buffer(complex_schema, BulkFileType.JSON)
        row = {
            "id": 1,
            "bool_field": True,
            "int8_field": 127,
            "int16_field": 32767,
            "int32_field": 2147483647,
            "float_field": 3.14,
            "double_field": 2.718281828,
            "json_field": {"key": "value"},
            "array_field": [1, 2, 3, 4, 5],
            "vector": [1.0] * 128,
            "binary_vector": [1] * 128,
            "sparse_vector": {1: 0.5, 10: 0.3},
            "float16_vector": bytes([1] * 32),
            "bfloat16_vector": bytes([1] * 32),
            "int8_vector": [1] * 128,
        }
        buffer.append_row(row)
        assert buffer.row_count == 1

    def test_persist_json_with_special_vectors(self, complex_schema):
        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = Buffer(complex_schema, BulkFileType.JSON)
            row = {
                "id": 1,
                "bool_field": True,
                "int8_field": 127,
                "int16_field": 32767,
                "int32_field": 2147483647,
                "float_field": 3.14,
                "double_field": 2.718281828,
                "json_field": {"key": "value"},
                "array_field": [1, 2, 3],
                "vector": [1.0] * 128,
                "binary_vector": [1] * 128,
                "sparse_vector": {1: 0.5},
                "float16_vector": bytes([1] * 32),
                "bfloat16_vector": bytes([1] * 32),
                "int8_vector": [1] * 128,
            }
            buffer.append_row(row)

            files = buffer.persist(temp_dir)
            assert len(files) == 1
            assert Path(files[0]).exists()

    def test_persist_with_kwargs(self, simple_schema):
        buffer = Buffer(simple_schema, BulkFileType.PARQUET)
        buffer.append_row({"id": 1, "vector": [1.0] * 128, "text": "test"})

        with patch("pandas.DataFrame.to_parquet") as mock_to_parquet:
            files = buffer.persist(
                "/tmp/test", buffer_size=1024, buffer_row_count=1, row_group_bytes=32 * 1024 * 1024
            )
            assert len(files) == 1
            mock_to_parquet.assert_called_once()

    def test_raw_obj_conversion(self, simple_schema):
        buffer = Buffer(simple_schema, BulkFileType.JSON)

        # Test numpy array conversion
        arr = np.array([1, 2, 3])
        result = buffer._raw_obj(arr)
        assert result == [1, 2, 3]

        # Test numpy scalar conversion
        scalar = np.int64(42)
        result = buffer._raw_obj(scalar)
        assert result == 42

        # Test regular object
        obj = {"key": "value"}
        result = buffer._raw_obj(obj)
        assert result == {"key": "value"}


class TestBufferExtended:
    """Extended tests to cover additional edge cases and error paths in buffer.py"""

    @pytest.fixture
    def schema_with_array(self):
        """Schema with array field for testing array error handling"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(
                name="array_field",
                dtype=DataType.ARRAY,
                max_capacity=100,
                element_type=DataType.INT64,
            ),
        ]
        return CollectionSchema(fields=fields)

    @pytest.fixture
    def schema_with_sparse(self):
        """Schema with sparse vector field"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
        ]
        return CollectionSchema(fields=fields)

    def test_persist_npy_with_array_field_error(self, schema_with_array):
        """Test that array field raises error in numpy format"""
        buffer = Buffer(schema_with_array, BulkFileType.NUMPY)
        buffer.append_row({"id": 1, "array_field": [1, 2, 3, 4, 5]})

        with tempfile.TemporaryDirectory() as temp_dir, pytest.raises(
            MilvusException, match="doesn't support parsing array type"
        ):
            buffer.persist(temp_dir)

    def test_persist_npy_with_sparse_vector_error(self, schema_with_sparse):
        """Test that sparse vector field raises error in numpy format"""
        buffer = Buffer(schema_with_sparse, BulkFileType.NUMPY)
        buffer.append_row({"id": 1, "sparse_vector": {1: 0.5, 10: 0.3}})

        with tempfile.TemporaryDirectory() as temp_dir, pytest.raises(
            MilvusException, match="Failed to persist file"
        ):
            # The error happens because SPARSE_FLOAT_VECTOR is not in NUMPY_TYPE_CREATOR
            # This causes a KeyError which is caught and re-raised as MilvusException
            buffer.persist(temp_dir)

    def test_persist_npy_with_json_field(self):
        """Test persisting JSON field as numpy"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="json_field", dtype=DataType.JSON),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.NUMPY)
        buffer.append_row({"id": 1, "json_field": {"key": "value", "nested": {"data": 123}}})

        with tempfile.TemporaryDirectory() as temp_dir:
            files = buffer.persist(temp_dir)
            assert len(files) == 2
            # Verify JSON field was persisted
            json_file = next(f for f in files if "json_field" in f)
            assert Path(json_file).exists()

    def test_text_field_persists_npy_and_has_arrow_mapping(self):
        """Test bulk writer buffer can persist TEXT and deduce parquet schema."""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="text_field", dtype=DataType.TEXT),
        ]
        schema = CollectionSchema(fields=fields)
        long_text = "x" * 70000

        with tempfile.TemporaryDirectory() as temp_dir:
            buffer = Buffer(schema, BulkFileType.NUMPY)
            buffer.append_row({"id": 1, "text_field": long_text})
            files = buffer.persist(temp_dir)

            text_file = next(f for f in files if "text_field" in f)
            assert np.load(text_file).tolist() == [long_text]

        buffer = Buffer(schema, BulkFileType.PARQUET)
        arrow_schema = buffer._deduce_arrow_schema()
        assert arrow_schema.field("text_field").type == pa.string()

    def test_persist_npy_with_float16_vectors(self):
        """Test persisting float16 and bfloat16 vectors as numpy"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="float16_vector", dtype=DataType.FLOAT16_VECTOR, dim=4),
            FieldSchema(name="bfloat16_vector", dtype=DataType.BFLOAT16_VECTOR, dim=4),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.NUMPY)

        # Add data with bytes for float16/bfloat16 vectors
        float16_data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16).tobytes()
        bfloat16_data = bytes([1, 2, 3, 4, 5, 6, 7, 8])  # 4 bfloat16 values = 8 bytes

        buffer.append_row(
            {
                "id": 1,
                "float16_vector": float16_data,
                "bfloat16_vector": bfloat16_data,
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            files = buffer.persist(temp_dir)
            assert len(files) == 3
            for f in files:
                assert Path(f).exists()

    def test_persist_npy_with_fp16_list_vectors(self):
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="float16_vector", dtype=DataType.FLOAT16_VECTOR, dim=4),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.NUMPY)
        buffer.append_row({"id": 1, "float16_vector": [1.0, 2.0, 3.0, 4.0]})

        with tempfile.TemporaryDirectory() as temp_dir:
            files = buffer.persist(temp_dir)
            vector_file = next(f for f in files if "float16_vector" in f)
            arr = np.load(vector_file)

        assert arr.dtype == np.float32
        np.testing.assert_array_equal(arr, np.array([[1.0, 2.0, 3.0, 4.0]], dtype=np.float32))

    def test_persist_npy_with_none_values(self):
        """Test persisting None values in numpy format"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="nullable_field", dtype=DataType.INT64),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.NUMPY)
        buffer.append_row({"id": 1, "nullable_field": None})
        buffer.append_row({"id": 2, "nullable_field": 100})

        with tempfile.TemporaryDirectory() as temp_dir:
            files = buffer.persist(temp_dir)
            assert len(files) == 2

    @patch("numpy.save")
    def test_persist_npy_exception_handling(self, mock_save):
        """Test exception handling in numpy persist"""
        mock_save.side_effect = Exception("Save failed")

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.NUMPY)
        buffer.append_row({"id": 1})

        with tempfile.TemporaryDirectory() as temp_dir, pytest.raises(
            MilvusException, match="Failed to persist file"
        ):
            buffer.persist(temp_dir)

    def test_persist_npy_cleanup_on_partial_failure(self):
        """Test that files are cleaned up if not all fields persist successfully"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=2),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.NUMPY)
        buffer.append_row({"id": 1, "vector": [1.0, 2.0]})

        with tempfile.TemporaryDirectory() as temp_dir, patch("numpy.save") as mock_save:
            # Make the second save fail
            mock_save.side_effect = [None, Exception("Second save failed")]

            with pytest.raises(MilvusException, match="Failed to persist file"):
                buffer.persist(temp_dir)

    def test_persist_json_with_float16_list_vectors(self):
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="float16_vector", dtype=DataType.FLOAT16_VECTOR, dim=4),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.JSON)
        buffer.append_row({"id": 1, "float16_vector": [1.0, 2.0, 3.0, 4.0]})

        with tempfile.TemporaryDirectory() as temp_dir:
            files = buffer.persist(temp_dir)
            with Path(files[0]).open("r") as f:
                data = json.load(f)

        assert data["rows"][0]["float16_vector"] == [1.0, 2.0, 3.0, 4.0]

    def test_persist_json_with_float16_vectors(self):
        """Test JSON persist with float16 vectors only"""
        # Skip bfloat16 as numpy doesn't have native support
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="float16_vector", dtype=DataType.FLOAT16_VECTOR, dim=4),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.JSON)

        float16_data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16).tobytes()

        buffer.append_row(
            {
                "id": 1,
                "float16_vector": float16_data,
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            files = buffer.persist(temp_dir)
            assert len(files) == 1

            # Verify the JSON content
            with Path(files[0]).open("r") as f:
                data = json.load(f)
                assert "rows" in data
                assert len(data["rows"]) == 1
                assert isinstance(data["rows"][0]["float16_vector"], list)

    @patch("pathlib.Path.open")
    def test_persist_json_exception_handling(self, mock_open):
        """Test exception handling in JSON persist"""
        mock_open.side_effect = Exception("Failed to open file")

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.JSON)
        buffer.append_row({"id": 1})

        with pytest.raises(MilvusException, match="Failed to persist file"):
            buffer.persist("/tmp/test")

    @pytest.mark.parametrize(
        "fields,rows,row_count",
        [
            (
                "json_and_sparse",
                [{"id": 1, "json_field": {"key": "value"}, "sparse_vector": {1: 0.5, 10: 0.3}}],
                1,
            ),
            (
                "float16",
                [{"id": 1, "float16_vector": None}],  # data set in test body
                1,
            ),
            (
                "array",
                [{"id": 1, "array_field": [1, 2, 3, 4, 5]}, {"id": 2, "array_field": None}],
                2,
            ),
            (
                "varchar_json",
                [{"id": 1, "field1": "test_value", "field2": {"key": "value"}}],
                1,
            ),
        ],
    )
    def test_persist_parquet_variants(self, fields, rows, row_count):
        """Test Parquet persist with various field type combinations"""
        schema_map = {
            "json_and_sparse": CollectionSchema(
                fields=[
                    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
                    FieldSchema(name="json_field", dtype=DataType.JSON),
                    FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
                ]
            ),
            "float16": CollectionSchema(
                fields=[
                    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
                    FieldSchema(name="float16_vector", dtype=DataType.FLOAT16_VECTOR, dim=4),
                ]
            ),
            "array": CollectionSchema(
                fields=[
                    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
                    FieldSchema(
                        name="array_field",
                        dtype=DataType.ARRAY,
                        max_capacity=100,
                        element_type=DataType.INT64,
                    ),
                ]
            ),
            "varchar_json": CollectionSchema(
                fields=[
                    FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
                    FieldSchema(name="field1", dtype=DataType.VARCHAR, max_length=100),
                    FieldSchema(name="field2", dtype=DataType.JSON),
                ]
            ),
        }
        schema = schema_map[fields]
        buffer = Buffer(schema, BulkFileType.PARQUET)

        if fields == "float16":
            float16_data = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16).tobytes()
            rows = [{"id": 1, "float16_vector": float16_data}]

        for row in rows:
            buffer.append_row(row)

        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "pandas.DataFrame.to_parquet"
        ) as mock_to_parquet:
            files = buffer.persist(temp_dir, buffer_size=1024, buffer_row_count=row_count)
            assert len(files) == 1
            mock_to_parquet.assert_called_once()

    def test_persist_csv_with_all_field_types(self):
        """Test CSV persist with common field types"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="bool_field", dtype=DataType.BOOL),
            FieldSchema(name="int8_field", dtype=DataType.INT8),
            FieldSchema(name="int16_field", dtype=DataType.INT16),
            FieldSchema(name="int32_field", dtype=DataType.INT32),
            FieldSchema(name="float_field", dtype=DataType.FLOAT),
            FieldSchema(name="double_field", dtype=DataType.DOUBLE),
            FieldSchema(name="varchar_field", dtype=DataType.VARCHAR, max_length=512),
            FieldSchema(name="json_field", dtype=DataType.JSON),
            FieldSchema(
                name="array_field",
                dtype=DataType.ARRAY,
                max_capacity=100,
                element_type=DataType.INT64,
            ),
            FieldSchema(name="float_vector", dtype=DataType.FLOAT_VECTOR, dim=128),
            FieldSchema(name="binary_vector", dtype=DataType.BINARY_VECTOR, dim=128),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
            FieldSchema(name="float16_vector", dtype=DataType.FLOAT16_VECTOR, dim=128),
            FieldSchema(name="bfloat16_vector", dtype=DataType.BFLOAT16_VECTOR, dim=128),
            FieldSchema(name="int8_vector", dtype=DataType.INT8_VECTOR, dim=128),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.CSV)

        row = {
            "id": 1,
            "bool_field": True,
            "int8_field": 127,
            "int16_field": 32767,
            "int32_field": 2147483647,
            "float_field": 3.14,
            "double_field": 2.718281828,
            "varchar_field": "test string",
            "json_field": {"key": "value"},
            "array_field": [1, 2, 3],
            "float_vector": [1.0] * 128,
            "binary_vector": [1] * 128,
            "sparse_vector": {1: 0.5},
            "float16_vector": np.array([1.0] * 128, dtype=np.float16).tobytes(),
            "bfloat16_vector": np.array([1.0] * 128, dtype=np.dtype("bfloat16")).tobytes(),
            "int8_vector": [1] * 128,
        }
        buffer.append_row(row)

        # Add row with None values
        row_with_none = row.copy()
        row_with_none["array_field"] = None
        buffer.append_row(row_with_none)

        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "pandas.DataFrame.to_csv"
        ) as mock_to_csv:
            files = buffer.persist(temp_dir)
            assert len(files) == 1
            mock_to_csv.assert_called_once()

    def test_persist_csv_with_float16_list_vectors(self):
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="float16_vector", dtype=DataType.FLOAT16_VECTOR, dim=4),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.CSV)
        buffer.append_row({"id": 1, "float16_vector": [1.0, 2.0, 3.0, 4.0]})

        with tempfile.TemporaryDirectory() as temp_dir:
            files = buffer.persist(temp_dir)
            with Path(files[0]).open(newline="") as csv_file:
                rows = list(csv.reader(csv_file))

        value_row = dict(zip(rows[0], rows[1]))
        assert json.loads(value_row["float16_vector"]) == [1.0, 2.0, 3.0, 4.0]

    @patch("pandas.DataFrame.to_parquet")
    def test_persist_parquet_with_float16_list_vectors(self, mock_to_parquet):
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="float16_vector", dtype=DataType.FLOAT16_VECTOR, dim=4),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.PARQUET)
        buffer.append_row({"id": 1, "float16_vector": [1.0, 2.0, 3.0, 4.0]})

        with tempfile.TemporaryDirectory() as temp_dir:
            files = buffer.persist(temp_dir)

        assert len(files) == 1
        schema_arg = mock_to_parquet.call_args.kwargs["schema"]
        assert schema_arg.field("float16_vector").type == pa.list_(pa.float32())

    @pytest.mark.parametrize(
        ("vector_type", "np_dtype"),
        [
            pytest.param(DataType.FLOAT16_VECTOR, np.float16, id="float16"),
            pytest.param(DataType.BFLOAT16_VECTOR, ml_dtypes.bfloat16, id="bfloat16"),
        ],
    )
    def test_persist_parquet_nullable_half_precision_vectors(self, vector_type, np_dtype):
        """Test Parquet persist preserves None for nullable float16/bfloat16 vectors."""
        schema = CollectionSchema(
            fields=[
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
                FieldSchema(name="vec", dtype=vector_type, dim=4, nullable=True),
            ]
        )
        raw_bytes = np.array([1.0, 2.0, 3.0, 4.0], dtype=np_dtype).tobytes()

        # Mixed null + bytes
        buffer_bytes = Buffer(schema, BulkFileType.PARQUET)
        buffer_bytes.append_row({"id": 1, "vec": None})
        buffer_bytes.append_row({"id": 2, "vec": raw_bytes})

        # Mixed null + float list
        buffer_list = Buffer(schema, BulkFileType.PARQUET)
        buffer_list.append_row({"id": 1, "vec": None})
        buffer_list.append_row({"id": 2, "vec": [1.0, 2.0, 3.0, 4.0]})

        # All-null batch
        buffer_all_null = Buffer(schema, BulkFileType.PARQUET)
        buffer_all_null.append_row({"id": 1, "vec": None})
        buffer_all_null.append_row({"id": 2, "vec": None})

        with tempfile.TemporaryDirectory() as temp_dir:
            bytes_file = buffer_bytes.persist(str(Path(temp_dir) / "bytes"))[0]
            list_file = buffer_list.persist(str(Path(temp_dir) / "list"))[0]
            null_file = buffer_all_null.persist(str(Path(temp_dir) / "all_null"))[0]

            bytes_table = pq.read_table(bytes_file)
            assert bytes_table.schema.field("vec").type == pa.list_(pa.uint8())
            assert bytes_table.to_pydict()["vec"] == [None, list(raw_bytes)]

            list_table = pq.read_table(list_file)
            assert list_table.schema.field("vec").type == pa.list_(pa.float32())
            assert list_table.to_pydict()["vec"] == [None, [1.0, 2.0, 3.0, 4.0]]

            null_table = pq.read_table(null_file)
            assert null_table.schema.field("vec").type == pa.list_(pa.uint8())
            assert null_table.to_pydict()["vec"] == [None, None]

    @pytest.mark.parametrize(
        ("vector_type", "np_dtype"),
        [
            pytest.param(DataType.FLOAT16_VECTOR, np.float16, id="float16"),
            pytest.param(DataType.BFLOAT16_VECTOR, ml_dtypes.bfloat16, id="bfloat16"),
        ],
    )
    def test_local_bulk_writer_parquet_nullable_half_precision_vectors(self, vector_type, np_dtype):
        """Test LocalBulkWriter end-to-end Parquet persistence with nullable half-precision vectors."""
        schema = CollectionSchema(
            fields=[
                FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
                FieldSchema(name="vec", dtype=vector_type, dim=4, nullable=True),
            ]
        )
        vec = np.array([1.0, 2.0, 3.0, 4.0], dtype=np_dtype)
        with tempfile.TemporaryDirectory() as temp_dir:
            writer = LocalBulkWriter(
                schema=schema,
                local_path=temp_dir,
                chunk_size=128 * MB,
                file_type=BulkFileType.PARQUET,
            )
            writer.append_row({"id": 1})
            writer.append_row({"id": 2, "vec": None})
            writer.append_row({"id": 3, "vec": vec})

            parquet_file = writer._buffer.persist(str(Path(temp_dir) / "e2e"))[0]
            table = pq.read_table(parquet_file)
            assert table.to_pydict() == {
                "id": [1, 2, 3],
                "vec": [None, None, list(vec.tobytes())],
            }

    def test_persist_csv_nullable_vectors_use_default_nullkey(self):
        """Test CSV persist keeps nullable vectors empty by default"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="float_vector", dtype=DataType.FLOAT_VECTOR, dim=4, nullable=True),
            FieldSchema(name="binary_vector", dtype=DataType.BINARY_VECTOR, dim=8, nullable=True),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR, nullable=True),
            FieldSchema(name="float16_vector", dtype=DataType.FLOAT16_VECTOR, dim=4, nullable=True),
            FieldSchema(
                name="bfloat16_vector", dtype=DataType.BFLOAT16_VECTOR, dim=4, nullable=True
            ),
            FieldSchema(name="int8_vector", dtype=DataType.INT8_VECTOR, dim=4, nullable=True),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.CSV)

        buffer.append_row(
            {
                "id": 1,
                "float_vector": None,
                "binary_vector": None,
                "sparse_vector": None,
                "float16_vector": None,
                "bfloat16_vector": None,
                "int8_vector": None,
            }
        )
        buffer.append_row(
            {
                "id": 2,
                "float_vector": [1.0, 2.0, 3.0, 4.0],
                "binary_vector": [255],
                "sparse_vector": {1: 0.5},
                "float16_vector": np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float16).tobytes(),
                "bfloat16_vector": np.array(
                    [1.0, 2.0, 3.0, 4.0], dtype=np.dtype("bfloat16")
                ).tobytes(),
                "int8_vector": [1, 2, 3, 4],
            }
        )

        with tempfile.TemporaryDirectory() as temp_dir:
            files = buffer.persist(temp_dir)
            with Path(files[0]).open(newline="") as csv_file:
                rows = list(csv.reader(csv_file))

        header = rows[0]
        null_row = dict(zip(header, rows[1]))
        value_row = dict(zip(header, rows[2]))

        assert null_row["float_vector"] == ""
        assert null_row["binary_vector"] == ""
        assert null_row["sparse_vector"] == ""
        assert null_row["float16_vector"] == ""
        assert null_row["bfloat16_vector"] == ""
        assert null_row["int8_vector"] == ""
        assert value_row["float_vector"] != "null"
        assert json.loads(value_row["float_vector"]) == [1.0, 2.0, 3.0, 4.0]
        assert json.loads(value_row["binary_vector"]) == [255]
        assert json.loads(value_row["sparse_vector"]) == {"1": 0.5}
        assert json.loads(value_row["float16_vector"]) == [1.0, 2.0, 3.0, 4.0]
        assert json.loads(value_row["bfloat16_vector"]) == [1.0, 2.0, 3.0, 4.0]
        assert json.loads(value_row["int8_vector"]) == [1, 2, 3, 4]

    def test_persist_csv_nullable_vector_uses_custom_nullkey(self):
        """Test CSV persist writes nullable vectors with configured nullkey"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="float_vector", dtype=DataType.FLOAT_VECTOR, dim=4, nullable=True),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.CSV, config={"nullkey": "NULL"})

        buffer.append_row({"id": 1, "float_vector": None})
        buffer.append_row({"id": 2, "float_vector": [1.0, 2.0, 3.0, 4.0]})

        with tempfile.TemporaryDirectory() as temp_dir:
            files = buffer.persist(temp_dir)
            with Path(files[0]).open(newline="") as csv_file:
                rows = list(csv.reader(csv_file))

        assert rows[1][1] == "NULL"
        assert json.loads(rows[2][1]) == [1.0, 2.0, 3.0, 4.0]

    @patch("pandas.DataFrame.to_csv")
    def test_persist_csv_exception_handling(self, mock_to_csv):
        """Test exception handling in CSV persist"""
        mock_to_csv.side_effect = Exception("CSV write failed")

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.CSV)
        buffer.append_row({"id": 1})

        with pytest.raises(MilvusException, match="Failed to persist file"):
            buffer.persist("/tmp/test")

    def test_persist_csv_with_custom_config(self):
        """Test CSV persist with custom separator and null key"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="nullable_field", dtype=DataType.INT64),
        ]
        schema = CollectionSchema(fields=fields)

        # Create buffer with custom CSV config
        config = {"sep": "|", "nullkey": "NULL"}
        buffer = Buffer(schema, BulkFileType.CSV, config=config)

        buffer.append_row({"id": 1, "nullable_field": None})
        buffer.append_row({"id": 2, "nullable_field": 100})

        with tempfile.TemporaryDirectory() as temp_dir, patch(
            "pandas.DataFrame.to_csv"
        ) as mock_to_csv:
            files = buffer.persist(temp_dir)
            assert len(files) == 1

            # Verify custom config was used
            call_kwargs = mock_to_csv.call_args[1]
            assert call_kwargs.get("sep") == "|"
            assert call_kwargs.get("na_rep") == "NULL"

    def test_get_field_schema(self):
        """Test accessing fields from buffer"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=128),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.JSON)

        # Test that fields are stored in the buffer
        assert "id" in buffer._fields
        assert "vector" in buffer._fields
        assert buffer._fields["id"].name == "id"
        assert buffer._fields["vector"].name == "vector"

        # Test that non-existent field is not in buffer
        assert "non_existent" not in buffer._fields

    def test_throw_method(self):
        """Test the _throw method raises MilvusException"""
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True),
        ]
        schema = CollectionSchema(fields=fields)
        buffer = Buffer(schema, BulkFileType.JSON)

        with pytest.raises(MilvusException, match="Test error message"):
            buffer._throw("Test error message")
