from pathlib import Path

import pyarrow.parquet as pq
import pytest
from pymilvus import DataType, MilvusClient
from pymilvus.bulk_writer import BulkFileType, LocalBulkWriter
from pymilvus.exceptions import MilvusException


def _schema(**field_kwargs):
    schema = MilvusClient.create_schema(auto_id=False)
    schema.add_field("id", DataType.INT64, is_primary=True)
    schema.add_field("vector", DataType.FLOAT_VECTOR, dim=2)
    schema.add_field("score", DataType.INT64, **field_kwargs)
    return schema


def _write_one(schema, row, tmp_path):
    writer = LocalBulkWriter(
        schema=schema, local_path=str(tmp_path / "out"), file_type=BulkFileType.PARQUET
    )
    writer.append_row(row)
    writer.commit()
    files = sorted(Path(tmp_path / "out").rglob("*.parquet"))
    assert files, "the writer produced no parquet file"
    return pq.read_table(files[0]).to_pydict()


class TestDefaultsAreWritten:
    def test_a_nullable_field_left_out_takes_its_default(self, tmp_path):
        data = _write_one(
            _schema(nullable=True, default_value=7),
            {"id": 1, "vector": [0.1, 0.2]},
            tmp_path,
        )

        assert data["score"] == [7]

    def test_a_nullable_field_sent_as_none_takes_its_default(self, tmp_path):
        data = _write_one(
            _schema(nullable=True, default_value=7),
            {"id": 1, "vector": [0.1, 0.2], "score": None},
            tmp_path,
        )

        assert data["score"] == [7]

    def test_a_non_nullable_field_left_out_takes_its_default(self, tmp_path):
        data = _write_one(
            _schema(nullable=False, default_value=7),
            {"id": 1, "vector": [0.1, 0.2]},
            tmp_path,
        )

        assert data["score"] == [7]

    def test_a_value_in_the_row_wins_over_the_default(self, tmp_path):
        data = _write_one(
            _schema(nullable=True, default_value=7),
            {"id": 1, "vector": [0.1, 0.2], "score": 3},
            tmp_path,
        )

        assert data["score"] == [3]

    def test_a_nullable_field_without_a_default_stays_null(self, tmp_path):
        data = _write_one(
            _schema(nullable=True),
            {"id": 1, "vector": [0.1, 0.2]},
            tmp_path,
        )

        assert data["score"] == [None]


class TestRejectedRows:
    def test_a_missing_non_nullable_field_without_a_default_is_an_error(self, tmp_path):
        writer = LocalBulkWriter(
            schema=_schema(nullable=False),
            local_path=str(tmp_path / "out"),
            file_type=BulkFileType.PARQUET,
        )

        with pytest.raises(MilvusException, match="not nullable"):
            writer.append_row({"id": 1, "vector": [0.1, 0.2]})

    def test_a_primary_key_on_an_auto_id_schema_is_an_error(self, tmp_path):
        schema = MilvusClient.create_schema(auto_id=True)
        schema.add_field("id", DataType.INT64, is_primary=True)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=2)
        writer = LocalBulkWriter(
            schema=schema, local_path=str(tmp_path / "out"), file_type=BulkFileType.PARQUET
        )

        with pytest.raises(MilvusException, match="auto-id"):
            writer.append_row({"id": 1, "vector": [0.1, 0.2]})
