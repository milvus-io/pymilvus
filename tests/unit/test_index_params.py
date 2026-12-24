import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from pymilvus.client.prepare import Prepare
from pymilvus.exceptions import ParamError
from pymilvus.milvus_client.async_milvus_client import AsyncMilvusClient
from pymilvus.milvus_client.index import IndexParams, extract_bound_index_param
from pymilvus.milvus_client.milvus_client import MilvusClient
from pymilvus.orm.collection import Collection


class TestExtractBoundIndexParam:
    """Tests for the shared bound-index validation used by add_function_field."""

    def _valid_params(self, field_name: str = "sparse") -> IndexParams:
        index_params = IndexParams()
        index_params.add_index(
            field_name=field_name,
            index_type="SPARSE_INVERTED_INDEX",
            index_name="sparse_idx",
            metric_type="BM25",
        )
        return index_params

    def test_happy_path(self):
        index_name, configs = extract_bound_index_param("sparse", self._valid_params())
        assert index_name == "sparse_idx"
        assert configs["index_type"] == "SPARSE_INVERTED_INDEX"
        assert configs["metric_type"] == "BM25"

    def test_empty_field_name_matches_output_field(self):
        index_name, configs = extract_bound_index_param("sparse", self._valid_params(field_name=""))
        assert index_name == "sparse_idx"
        assert configs["index_type"] == "SPARSE_INVERTED_INDEX"

    def test_returns_copy_of_index_configs(self):
        index_params = self._valid_params()
        _, configs = extract_bound_index_param("sparse", index_params)
        configs["metric_type"] = "IP"
        _, configs_again = extract_bound_index_param("sparse", index_params)
        assert configs_again["metric_type"] == "BM25"

    def test_wrong_type_rejected(self):
        with pytest.raises(ParamError, match="wrong type of argument index_params"):
            extract_bound_index_param("sparse", {"index_type": "SPARSE_INVERTED_INDEX"})

    def test_empty_index_params_rejected(self):
        with pytest.raises(ParamError, match="exactly one index"):
            extract_bound_index_param("sparse", IndexParams())

    def test_multiple_entries_rejected(self):
        index_params = self._valid_params()
        index_params.add_index(field_name="sparse", index_type="SPARSE_WAND")
        with pytest.raises(ParamError, match="exactly one index"):
            extract_bound_index_param("sparse", index_params)

    def test_field_name_mismatch_rejected(self):
        with pytest.raises(ParamError, match="does not match"):
            extract_bound_index_param("other_field", self._valid_params())

    def test_missing_index_type_rejected(self):
        index_params = IndexParams()
        index_params.add_index(field_name="sparse", metric_type="BM25")
        with pytest.raises(ParamError, match="explicit index_type is required"):
            extract_bound_index_param("sparse", index_params)


class TestClusteringSDKParams:
    """Tests for Cluster Index SDK clustering projection, field alter, and compact deprecation."""

    def test_add_index_with_clustering_projection_fields_wire_serialization(self):
        index_params = IndexParams()
        index_params.add_index(
            field_name="text_vector",
            index_name="text_idx",
            index_type="HNSW",
            metric_type="COSINE",
            params={"M": 16, "efConstruction": 200},
            clustering={"projection_fields": ["id", "text_vector", "category_id", "price"]},
        )
        assert len(index_params) == 1
        configs = index_params[0].get_index_configs()
        assert configs["clustering"] == {
            "projection_fields": ["id", "text_vector", "category_id", "price"]
        }

        req = Prepare.create_index_request(
            "products",
            index_params[0].field_name,
            configs,
            index_name=index_params[0].index_name,
        )
        kv_map = {kv.key: kv.value for kv in req.extra_params}
        assert json.loads(kv_map["clustering"]) == {
            "projection_fields": ["id", "text_vector", "category_id", "price"]
        }

    def test_add_index_empty_clustering_omitted(self):
        index_params = IndexParams()
        index_params.add_index(
            field_name="image_vector",
            index_name="image_idx",
            index_type="HNSW",
            metric_type="COSINE",
            clustering={},
        )
        configs = index_params[0].get_index_configs()
        assert "clustering" not in configs

        req = Prepare.create_index_request(
            "products", "image_vector", {"index_type": "HNSW", "clustering": {}}
        )
        kv_map = {kv.key: kv.value for kv in req.extra_params}
        assert "clustering" not in kv_map

    @pytest.mark.parametrize(
        ("clustering_arg", "err_match"),
        [
            (["id", "text_vector"], "clustering must be a dict"),
            ({"unknown_key": 1}, "unsupported clustering config keys"),
            ({"projection_fields": []}, "non-empty list"),
            ({"projection_fields": ["id", ""]}, "non-empty strings"),
            ({"projection_fields": ["id", "text_vector", "id"]}, "duplicate field"),
            ({"projection_fields": ["id", "category_id"]}, "must include indexed field"),
        ],
    )
    def test_add_index_invalid_clustering_rejected(self, clustering_arg, err_match):
        index_params = IndexParams()
        with pytest.raises(ParamError, match=err_match):
            index_params.add_index(
                field_name="text_vector",
                index_type="HNSW",
                metric_type="COSINE",
                clustering=clustering_arg,
            )

    def test_duplicate_clustering_in_argument_and_params_rejected(self):
        index_params = IndexParams()
        with pytest.raises(ParamError, match="params must be a dict or None"):
            index_params.add_index(
                field_name="text_vector",
                index_type="HNSW",
                params="not_a_dict",
            )
        with pytest.raises(ParamError, match="cannot be specified in both"):
            index_params.add_index(
                field_name="text_vector",
                index_type="HNSW",
                params={"clustering": {"projection_fields": ["id", "text_vector"]}},
                clustering={"projection_fields": ["id", "text_vector"]},
            )

    def test_alter_collection_field_is_clustering_key_one_way_validation(self):
        req = Prepare.alter_collection_field_request(
            "products", "image_vector", {"is_clustering_key": True, "mmap.enabled": True}
        )
        assert req.collection_name == "products"
        assert req.field_name == "image_vector"
        assert [(kv.key, kv.value) for kv in req.properties] == [
            ("is_clustering_key", "true"),
            ("mmap.enabled", "True"),
        ]

        with pytest.raises(ParamError, match="can only be set to True"):
            Prepare.alter_collection_field_request(
                "products", "image_vector", {"is_clustering_key": False}
            )

        with pytest.raises(ParamError, match="is_clustering_key must be True"):
            Prepare.alter_collection_field_request(
                "products", "image_vector", {"is_clustering_key": 123}
            )

    def test_compact_is_clustering_emits_deprecation_warning(self):
        client = MilvusClient.__new__(MilvusClient)
        mock_conn = MagicMock()
        mock_conn.compact.return_value = 42
        client._get_connection = MagicMock(return_value=mock_conn)
        client._generate_call_context = MagicMock(return_value=None)

        with pytest.warns(
            DeprecationWarning, match="compact\\(is_clustering=True\\) is deprecated"
        ):
            job_id = client.compact("products", is_clustering=True)
        assert job_id == 42

        async_client = AsyncMilvusClient.__new__(AsyncMilvusClient)
        async_conn = MagicMock()
        async_conn.compact = AsyncMock(return_value=99)
        async_client._get_connection = AsyncMock(return_value=async_conn)
        async_client._generate_call_context = MagicMock(return_value=None)

        with pytest.warns(
            DeprecationWarning, match="compact\\(is_clustering=True\\) is deprecated"
        ):
            async_job_id = asyncio.run(async_client.compact("products", is_clustering=True))
        assert async_job_id == 99

        orm_col = Collection.__new__(Collection)
        orm_col._name = "products"
        orm_conn = MagicMock()
        orm_conn.compact.return_value = 77
        orm_col._get_connection = MagicMock(return_value=(orm_conn, None))

        with pytest.warns(
            DeprecationWarning, match="compact\\(is_clustering=True\\) is deprecated"
        ):
            orm_col.compact(is_clustering=True)
        assert orm_col.clustering_compaction_id == 77
