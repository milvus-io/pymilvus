import pyarrow.parquet as pq
import pytest
from pymilvus.bulk_writer.buffer import Buffer
from pymilvus.bulk_writer.constants import BulkFileType
from pymilvus.client.types import DataType
from pymilvus.orm.schema import CollectionSchema, FieldSchema

BIG = 4611686018427387905


@pytest.fixture
def schema():
    fields = [
        FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
        FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=2),
        FieldSchema(name="n", dtype=DataType.INT64, nullable=True),
    ]
    return CollectionSchema(fields=fields)


def _write(schema, rows, tmp_path):
    buffer = Buffer(schema, BulkFileType.PARQUET)
    for row in rows:
        buffer.append_row(row)
    buffer.persist(str(tmp_path / "out"))
    files = sorted(tmp_path.glob("*.parquet"))
    assert files, "the writer produced no parquet file"
    return pq.read_table(files[0])


def test_a_large_int64_value_is_written_exactly(schema, tmp_path):
    table = _write(schema, [{"id": 1, "vector": [0.1, 0.2], "n": BIG}], tmp_path)

    assert table.column("n").to_pylist() == [BIG]


def test_a_large_int64_value_next_to_a_null_is_written_exactly(schema, tmp_path):
    table = _write(
        schema,
        [{"id": 1, "vector": [0.1, 0.2], "n": None}, {"id": 2, "vector": [0.3, 0.4], "n": BIG}],
        tmp_path,
    )

    assert table.column("n").to_pylist() == [None, BIG]
