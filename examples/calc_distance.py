"""
calc_distance example (mirrors milvus-sdk-csharp examples/v2/CalcDistanceExample.cs)

Demonstrates the calc_distance query param (milvus-io/milvus#54878), which returns a
per-row distance/similarity column from query(). A single collection carries six
vector fields and the example runs calc_distance on each via the calc_distance
keyword argument:

  - FloatVector        - L2 / COSINE, reference is a float32 array
  - Int8Vector         - L2, reference is an integer array
  - Float16Vector / BFloat16Vector - L2, reference is a float32 array (rounded server-side)
  - BinaryVector       - HAMMING, reference is a byte array (dim/8, 0-255)
  - SparseFloatVector  - IP, reference is a {index: value} object

Also demonstrates the expression-form reference ("vector": "id == 2", resolved
server-side) and a query_iterator carrying the same param (every page includes
the synthetic distance column).

Prerequisite: a server fully upgraded with the calc_distance feature
(milvus-io/milvus#54878). On servers without it (e.g. 2.6, which also caps vector
fields at 4) the example fails cleanly at collection creation, and if a server
returns query rows without the "distance" column the example prints a hint and
exits with a non-zero code instead of crashing.
"""

import logging
import sys

import numpy as np

from pymilvus import DataType, MilvusClient

logging.getLogger("pymilvus").setLevel(logging.CRITICAL)

COLLECTION_NAME = "calc_distance_example"
ID_FIELD = "id"
FLOAT_FIELD = "vec_float"
INT8_FIELD = "vec_int8"
FP16_FIELD = "vec_fp16"
BF16_FIELD = "vec_bf16"
BINARY_FIELD = "vec_binary"
SPARSE_FIELD = "vec_sparse"
DISTANCE_FIELD = "distance"

DENSE_DIM = 4
BINARY_DIM = 64  # 8 packed bytes
ENTITY_COUNT = 50


def float_vector(pk: int) -> list[float]:
    return [0.1 * (pk + j + 1) for j in range(DENSE_DIM)]


def int8_vector(pk: int) -> list[int]:
    return [(pk + j + 1) % 20 for j in range(DENSE_DIM)]


def binary_vector(pk: int) -> list[int]:
    return [(pk * 13 + j * 7) % 256 for j in range(BINARY_DIM // 8)]


def sparse_vector(pk: int) -> tuple[list[int], list[float]]:
    indices = [pk % 8 + 1, pk % 3 + 9]
    values = [0.2 * (pk % 8 + 1), 0.3 * (pk % 3 + 1)]
    return indices, values


def sparse_json(indices: list[int], values: list[float]) -> dict[str, float]:
    return {str(i): v for i, v in zip(indices, values)}


def to_fp16(values: list[float]) -> bytes:
    return np.array(values, dtype=np.float16).tobytes()


def to_bf16(values: list[float]) -> bytes:
    # round float32 -> bfloat16 by keeping the top 16 bits; the server
    # rounds the reference vector the same way, so insert matches reference.
    return np.array(
        [np.uint16(np.float32(v).view(np.uint32) >> 16) for v in values],
        dtype=np.uint16,
    ).tobytes()


def calc_distance_param(metric_type: str, field: str, vector: object) -> dict:
    return {
        "metric_type": metric_type,
        "field": field,
        "vector": vector,
        "output_name": DISTANCE_FIELD,
    }


def print_calc_distance_results(response: list[dict], title: str) -> None:
    print("============================================================")
    print(title)
    print("============================================================")
    if response and DISTANCE_FIELD not in response[0]:
        print(
            "The connected Milvus server does not support calc_distance. "
            "Please use a server with the calc_distance feature."
        )
        sys.exit(1)
    for row in response:
        print(f"  {{id: {row[ID_FIELD]}, distance: {row[DISTANCE_FIELD]:.4f}}}")


def run_calc_distance(
    client: MilvusClient,
    metric_type: str,
    field: str,
    vector: object,
    title: str,
) -> None:
    response = client.query(
        COLLECTION_NAME,
        filter="id >= 0",
        output_fields=[ID_FIELD],
        consistency_level="Strong",
        calc_distance=calc_distance_param(metric_type, field, vector),
    )
    print_calc_distance_results(response, title)


def insert_rows(client: MilvusClient) -> None:
    print(f"Inserting {ENTITY_COUNT} rows...")
    rows = []
    for pk in range(ENTITY_COUNT):
        rows.append(
            {
                ID_FIELD: pk,
                FLOAT_FIELD: float_vector(pk),
                INT8_FIELD: np.array(int8_vector(pk), dtype=np.int8).tobytes(),
                FP16_FIELD: to_fp16(float_vector(pk)),
                BF16_FIELD: to_bf16(float_vector(pk)),
                BINARY_FIELD: binary_vector(pk),
                SPARSE_FIELD: sparse_json(*sparse_vector(pk)),
            }
        )
    client.insert(COLLECTION_NAME, rows)


def calc_distance_examples(client: MilvusClient) -> None:
    # FloatVector with L2 and the vector field also requested, so it stays in the output.
    reference_float = float_vector(2)
    l2_response = client.query(
        COLLECTION_NAME,
        filter="id >= 0",
        output_fields=[ID_FIELD, FLOAT_FIELD],
        consistency_level="Strong",
        calc_distance=calc_distance_param("L2", FLOAT_FIELD, reference_float),
    )
    print_calc_distance_results(
        l2_response, "FloatVector calc_distance L2 (reference is the vector of row 2)"
    )

    # The COSINE metric reports cosine similarity in [-1, 1], 1 means identical.
    run_calc_distance(
        client,
        "COSINE",
        FLOAT_FIELD,
        reference_float,
        "FloatVector calc_distance COSINE (reference is the vector of row 2)",
    )

    # Int8Vector, the reference vector is an integer array.
    run_calc_distance(
        client,
        "L2",
        INT8_FIELD,
        int8_vector(2),
        "Int8Vector calc_distance L2 (reference is the vector of row 2)",
    )

    # Float16Vector/BFloat16Vector, the reference is always a float32 array,
    # rounding happens server-side.
    run_calc_distance(
        client,
        "L2",
        FP16_FIELD,
        reference_float,
        "Float16Vector calc_distance L2 (reference is the vector of row 2)",
    )
    run_calc_distance(
        client,
        "L2",
        BF16_FIELD,
        reference_float,
        "BFloat16Vector calc_distance L2 (reference is the vector of row 2)",
    )

    # BinaryVector, the reference is an array of byte values 0-255 (length dim/8).
    run_calc_distance(
        client,
        "HAMMING",
        BINARY_FIELD,
        binary_vector(2),
        "BinaryVector calc_distance HAMMING (reference is the vector of row 2)",
    )

    # SparseFloatVector, the reference is a {index: value} object.
    run_calc_distance(
        client,
        "IP",
        SPARSE_FIELD,
        sparse_json(*sparse_vector(2)),
        "SparseFloatVector calc_distance IP (reference is the vector of row 2)",
    )

    # Expression form: vector is a string selecting exactly one row, resolved server-side.
    run_calc_distance(
        client,
        "L2",
        FLOAT_FIELD,
        "id == 2",
        'Expression form (vector: "id == 2") on FloatVector L2',
    )


def iterate_calc_distance(client: MilvusClient) -> None:
    print("============================================================")
    print("query_iterator with calc_distance L2 (reference is the vector of row 2)")
    iterator = client.query_iterator(
        COLLECTION_NAME,
        batch_size=10,
        filter="id >= 0",
        output_fields=[ID_FIELD],
        calc_distance=calc_distance_param("L2", FLOAT_FIELD, float_vector(2)),
    )

    pages = 0
    total_count = 0
    while True:
        page = iterator.next()
        if not page:
            print("query iteration finished")
            break
        pages += 1
        total_count += len(page)
        for row in page:
            if DISTANCE_FIELD not in row:
                print(
                    "The connected Milvus server does not support calc_distance. "
                    "Please use a server with the calc_distance feature."
                )
                sys.exit(1)
            print(f"  {{id: {row[ID_FIELD]}, distance: {row[DISTANCE_FIELD]:.4f}}}")
    iterator.close()

    print(f"Total fetched rows: {total_count} in {pages} pages")
    print("============================================================")


def run(uri: str) -> None:
    client = MilvusClient(uri=uri)
    print("Connecting...")

    if client.has_collection(COLLECTION_NAME):
        client.drop_collection(COLLECTION_NAME)

    print("Creating collection...")
    schema = client.create_schema()
    schema.add_field(ID_FIELD, DataType.INT64, is_primary=True)
    schema.add_field(FLOAT_FIELD, DataType.FLOAT_VECTOR, dim=DENSE_DIM)
    schema.add_field(INT8_FIELD, DataType.INT8_VECTOR, dim=DENSE_DIM)
    schema.add_field(FP16_FIELD, DataType.FLOAT16_VECTOR, dim=DENSE_DIM)
    schema.add_field(BF16_FIELD, DataType.BFLOAT16_VECTOR, dim=DENSE_DIM)
    schema.add_field(BINARY_FIELD, DataType.BINARY_VECTOR, dim=BINARY_DIM)
    schema.add_field(SPARSE_FIELD, DataType.SPARSE_FLOAT_VECTOR)

    index_params = client.prepare_index_params()
    index_params.add_index(FLOAT_FIELD, index_type="FLAT", index_name="float_idx", metric_type="L2")
    index_params.add_index(INT8_FIELD, index_type="HNSW", index_name="int8_idx", metric_type="L2")
    index_params.add_index(FP16_FIELD, index_type="AUTOINDEX", index_name="fp16_idx", metric_type="L2")
    index_params.add_index(BF16_FIELD, index_type="AUTOINDEX", index_name="bf16_idx", metric_type="L2")
    index_params.add_index(
        BINARY_FIELD, index_type="BIN_IVF_FLAT", index_name="binary_idx", metric_type="HAMMING"
    )
    index_params.add_index(
        SPARSE_FIELD, index_type="SPARSE_INVERTED_INDEX", index_name="sparse_idx", metric_type="IP"
    )

    client.create_collection(COLLECTION_NAME, schema=schema, index_params=index_params)
    client.load_collection(COLLECTION_NAME)
    print("Collection created")

    insert_rows(client)
    calc_distance_examples(client)
    iterate_calc_distance(client)

    print("Dropping collection...")
    client.drop_collection(COLLECTION_NAME)
    print("Done.")


if __name__ == "__main__":
    uri = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:19530"
    run(uri)
