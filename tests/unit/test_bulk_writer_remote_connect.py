from unittest.mock import MagicMock, patch

import pytest
from pymilvus.bulk_writer.remote_bulk_writer import RemoteBulkWriter
from pymilvus.exceptions import MilvusException


def _writer(connect_param):
    writer = RemoteBulkWriter.__new__(RemoteBulkWriter)
    writer._connect_param = connect_param
    writer._client = None
    return writer


class TestS3ConnectParam:
    def test_defaults(self):
        param = RemoteBulkWriter.S3ConnectParam()

        assert param._bucket_name == "a-bucket"
        assert param._endpoint is None
        assert param._secure == (False,)

    def test_connect_param_alias_still_points_at_the_s3_class(self):
        assert RemoteBulkWriter.ConnectParam is RemoteBulkWriter.S3ConnectParam


class TestGetClientForS3:
    @patch("pymilvus.bulk_writer.remote_bulk_writer.Minio")
    def test_arguments_reach_the_minio_client(self, minio):
        param = RemoteBulkWriter.S3ConnectParam(
            bucket_name="bucket",
            endpoint="storage.example.com:9000",
            access_key="ak",
            secret_key="sk",
            secure=True,
            region="us-east-1",
        )
        writer = _writer(param)

        client = writer._get_client()

        assert client is minio.return_value
        minio.assert_called_once()
        kwargs = minio.call_args.kwargs
        assert kwargs["endpoint"] == "storage.example.com:9000"
        assert kwargs["access_key"] == "ak"
        assert kwargs["secret_key"] == "sk"
        assert kwargs["secure"] is True
        assert kwargs["region"] == "us-east-1"

    @patch("pymilvus.bulk_writer.remote_bulk_writer.Minio")
    def test_secure_defaults_to_false_rather_than_a_wrapped_value(self, minio):
        writer = _writer(RemoteBulkWriter.S3ConnectParam(endpoint="storage.example.com:9000"))

        writer._get_client()

        assert minio.call_args.kwargs["secure"] is False

    @patch("pymilvus.bulk_writer.remote_bulk_writer.Minio")
    def test_virtual_style_endpoint_is_enabled_when_asked_for(self, minio):
        writer = _writer(
            RemoteBulkWriter.S3ConnectParam(endpoint="s3.example.com", enable_virtual_style_endpoint=True)
        )

        writer._get_client()

        minio.return_value.enable_virtual_style_endpoint.assert_called_once_with()

    @patch("pymilvus.bulk_writer.remote_bulk_writer.Minio")
    def test_virtual_style_endpoint_is_left_alone_by_default(self, minio):
        writer = _writer(RemoteBulkWriter.S3ConnectParam(endpoint="s3.example.com"))

        writer._get_client()

        minio.return_value.enable_virtual_style_endpoint.assert_not_called()

    @patch("pymilvus.bulk_writer.remote_bulk_writer.Minio")
    def test_the_client_is_built_once_and_reused(self, minio):
        writer = _writer(RemoteBulkWriter.S3ConnectParam(endpoint="s3.example.com"))

        first = writer._get_client()
        second = writer._get_client()

        assert first is second
        minio.assert_called_once()


class TestGetClientForAzure:
    @patch("pymilvus.bulk_writer.remote_bulk_writer.BlobServiceClient")
    def test_a_connection_string_is_used_when_one_is_given(self, blob):
        param = RemoteBulkWriter.AzureConnectParam(container_name="c", conn_str="DefaultEndpointsProtocol=https")
        writer = _writer(param)

        client = writer._get_client()

        assert client is blob.from_connection_string.return_value
        blob.from_connection_string.assert_called_once()
        assert blob.from_connection_string.call_args.kwargs["conn_str"].startswith("DefaultEndpoints")

    @patch("pymilvus.bulk_writer.remote_bulk_writer.BlobServiceClient")
    def test_an_account_url_is_used_when_there_is_no_connection_string(self, blob):
        param = RemoteBulkWriter.AzureConnectParam(container_name="c", conn_str="", account_url="https://acct.blob.core.windows.net")
        writer = _writer(param)

        writer._get_client()

        blob.assert_called_once()
        assert blob.call_args.kwargs["account_url"] == "https://acct.blob.core.windows.net"

    @patch("pymilvus.bulk_writer.remote_bulk_writer.BlobServiceClient")
    def test_neither_parameter_is_an_error(self, blob):
        param = RemoteBulkWriter.AzureConnectParam(container_name="c", conn_str="", account_url="")
        writer = _writer(param)

        with pytest.raises(MilvusException, match="Illegal connection parameters"):
            writer._get_client()


class TestOperationsBeforeAClientExists:
    def test_stat_object_says_the_client_is_not_initialised(self):
        writer = _writer(RemoteBulkWriter.S3ConnectParam())

        with pytest.raises(MilvusException, match="not initialized"):
            writer._stat_object("a.parquet")
