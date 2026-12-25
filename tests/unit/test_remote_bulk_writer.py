from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, call, patch

import pytest
from minio import Minio
from minio.error import S3Error
from pymilvus.bulk_writer.constants import BulkFileType
from pymilvus.bulk_writer.remote_bulk_writer import RemoteBulkWriter
from pymilvus.client.types import DataType
from pymilvus.exceptions import MilvusException
from pymilvus.orm.schema import CollectionSchema, FieldSchema


class TestRemoteBulkWriter:
    def _simple_schema(self) -> CollectionSchema:
        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="vector", dtype=DataType.FLOAT_VECTOR, dim=4),
        ]
        return CollectionSchema(fields=fields)

    @patch("pymilvus.bulk_writer.remote_bulk_writer.Minio")
    def test_enable_virtual_style_endpoint_when_flag_true(self, mock_minio, tmp_path):
        mock_client = MagicMock()
        mock_minio.return_value = mock_client

        connect_param = RemoteBulkWriter.S3ConnectParam(
            bucket_name="test-bucket",
            endpoint="localhost:9000",
            access_key="ak",
            secret_key="sk",
            secure=True,
            enable_virtual_style_endpoint=True,
            session_token="token",
            region="us-west-2",
        )

        RemoteBulkWriter(
            schema=self._simple_schema(),
            remote_path="bulk/test",
            connect_param=connect_param,
            local_path=str(tmp_path),
        )

        mock_minio.assert_called_once()
        mock_client.enable_virtual_style_endpoint.assert_called_once()

    @patch("pymilvus.bulk_writer.remote_bulk_writer.Minio")
    def test_not_enable_virtual_style_endpoint_when_flag_false(self, mock_minio, tmp_path):
        mock_client = MagicMock()
        mock_minio.return_value = mock_client

        connect_param = RemoteBulkWriter.S3ConnectParam(
            bucket_name="test-bucket",
            endpoint="localhost:9000",
            access_key="ak",
            secret_key="sk",
            enable_virtual_style_endpoint=False,
        )

        RemoteBulkWriter(
            schema=self._simple_schema(),
            remote_path="bulk/test",
            connect_param=connect_param,
            local_path=str(tmp_path),
        )

        mock_minio.assert_called_once()
        mock_client.enable_virtual_style_endpoint.assert_not_called()

    @patch("pymilvus.bulk_writer.remote_bulk_writer.Minio")
    def test_minio_init_args_are_parsed_correctly(self, mock_minio, tmp_path):
        mock_minio.return_value = MagicMock()

        connect_param = RemoteBulkWriter.S3ConnectParam(
            bucket_name="test-bucket",
            endpoint="localhost:9000",
            access_key="ak",
            secret_key="sk",
            secure=True,
            session_token="token",
            region="us-west-2",
        )

        RemoteBulkWriter(
            schema=self._simple_schema(),
            remote_path="bulk/test",
            connect_param=connect_param,
            local_path=str(tmp_path),
        )

        _, kwargs = mock_minio.call_args
        assert kwargs["endpoint"] == "localhost:9000"
        assert kwargs["access_key"] == "ak"
        assert kwargs["secret_key"] == "sk"
        assert kwargs["secure"] is True
        assert kwargs["session_token"] == "token"
        assert kwargs["region"] == "us-west-2"

    def test_upload_jsonl_file(self, tmp_path):
        writer = RemoteBulkWriter(
            schema=self._simple_schema(),
            remote_path="bulk/test",
            connect_param=None,
            file_type=BulkFileType.JSONL,
            local_path=str(tmp_path),
        )
        jsonl_file = writer._local_path / "1.jsonl"
        jsonl_file.write_text('{"id":1,"vector":[1.0,2.0,3.0,4.0]}\n')

        with ExitStack() as stack:
            stack.enter_context(patch.object(writer, "_bucket_exists", return_value=True))
            stack.enter_context(patch.object(writer, "_object_exists", return_value=False))
            mock_upload_object = stack.enter_context(patch.object(writer, "_upload_object"))
            mock_local_rm = stack.enter_context(patch.object(writer, "_local_rm"))
            uploaded_files = writer._upload([str(jsonl_file)])

        assert len(uploaded_files) == 1
        assert uploaded_files[0].endswith("/1.jsonl")
        mock_upload_object.assert_called_once()
        _, kwargs = mock_upload_object.call_args
        assert kwargs["file_path"].endswith(".jsonl")
        assert kwargs["object_name"] == uploaded_files[0]
        assert kwargs["object_name"].endswith("/1.jsonl")
        assert "bulk/test/" in kwargs["object_name"]
        assert "\\" not in kwargs["object_name"]
        mock_local_rm.assert_called_once_with(str(jsonl_file))
        assert writer.batch_files[0][0] == uploaded_files[0]

    def test_upload_jsonl_file_with_relative_local_path(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        relative_local_path = Path("relative-bulk")

        writer = RemoteBulkWriter(
            schema=self._simple_schema(),
            remote_path="bulk/test",
            connect_param=None,
            file_type=BulkFileType.JSONL,
            local_path=str(relative_local_path),
        )
        jsonl_file = writer._local_path / "1.jsonl"
        jsonl_file.write_text('{"id":1,"vector":[1.0,2.0,3.0,4.0]}\n')

        with ExitStack() as stack:
            stack.enter_context(patch.object(writer, "_bucket_exists", return_value=True))
            stack.enter_context(patch.object(writer, "_object_exists", return_value=False))
            mock_upload_object = stack.enter_context(patch.object(writer, "_upload_object"))
            stack.enter_context(patch.object(writer, "_local_rm"))
            uploaded_files = writer._upload([str(jsonl_file)])

        assert len(uploaded_files) == 1
        _, kwargs = mock_upload_object.call_args
        assert kwargs["object_name"] == uploaded_files[0]
        assert kwargs["object_name"].endswith("/1.jsonl")
        assert "bulk/test/" in kwargs["object_name"]
        assert "\\" not in kwargs["object_name"]

    def test_upload_retries_transient_s3_error(self, tmp_path):

        writer = RemoteBulkWriter(
            schema=self._simple_schema(),
            remote_path="bulk/test",
            connect_param=None,
            local_path=str(tmp_path),
        )

        writer._connect_param = RemoteBulkWriter.S3ConnectParam(
            bucket_name="test-bucket",
        )

        mock_client = MagicMock(spec=Minio)

        writer._client = mock_client

        error = S3Error(
            response=MagicMock(status=503),
            code="SlowDown",
            message="Temporary storage throttling",
            resource="/test-bucket/test.jsonl",
            request_id="test-request",
            host_id="test-host",
        )

        mock_client.fput_object.side_effect = [
            error,
            None,
        ]

        with patch("pymilvus.bulk_writer.remote_bulk_writer.time.sleep") as mock_sleep:
            writer._upload_object(
                file_path=str(tmp_path / "test.jsonl"),
                object_name="bulk/test/test.jsonl",
            )

        assert mock_client.fput_object.call_count == 2

        mock_sleep.assert_called_once_with(1.0)

    @pytest.mark.parametrize(
        "error_code,failures,max_retries,expected_calls,expected_delays,success",
        [
            ("SlowDown", 0, 2, 1, [], True),
            ("SlowDown", 1, 2, 2, [1.0], True),
            ("SlowDown", 2, 2, 3, [1.0, 2.0], True),
            ("SlowDown", 3, 2, 3, [1.0, 2.0], False),
            ("AccessDenied", 1, 2, 1, [], False),
            ("SlowDown", 1, 0, 1, [], False),
            ("SlowDown", 7, 7, 8, [1.0, 2.0, 4.0, 8.0, 16.0, 30.0, 30.0], True),
        ],
        ids=[
            "immediate_success",
            "single_retry",
            "multiple_retries",
            "retry_exhaustion",
            "permanent_error",
            "retries_disabled",
            "backoff_cap",
        ],
    )
    def test_upload_retry_policy(
        self,
        tmp_path,
        error_code,
        failures,
        max_retries,
        expected_calls,
        expected_delays,
        success,
    ):
        writer = RemoteBulkWriter(
            schema=self._simple_schema(),
            remote_path="bulk/test",
            connect_param=None,
            local_path=str(tmp_path),
            max_retries=max_retries,
            retry_interval=1.0,
        )

        writer._connect_param = RemoteBulkWriter.S3ConnectParam(
            bucket_name="test-bucket",
        )

        mock_client = MagicMock(spec=Minio)
        writer._client = mock_client

        error = S3Error(
            response=MagicMock(status=403 if error_code == "AccessDenied" else 503),
            code=error_code,
            message="Simulated storage failure",
            resource="/test-bucket/test.jsonl",
            request_id="test-request",
            host_id="test-host",
        )

        mock_client.fput_object.side_effect = [error] * failures + [None]

        file_path = tmp_path / "test.jsonl"
        file_path.write_text(
            '{"id":1,"vector":[1.0,2.0,3.0,4.0]}\n',
            encoding="utf-8",
        )

        with patch("pymilvus.bulk_writer.remote_bulk_writer.time.sleep") as mock_sleep:
            if success:
                writer._upload_object(
                    file_path=str(file_path),
                    object_name="bulk/test/test.jsonl",
                )
            else:
                with pytest.raises(S3Error) as exc_info:
                    writer._upload_object(
                        file_path=str(file_path),
                        object_name="bulk/test/test.jsonl",
                    )

                assert exc_info.value is error

        assert mock_client.fput_object.call_count == expected_calls

        assert mock_sleep.call_args_list == [call(delay) for delay in expected_delays]

    @pytest.mark.parametrize(
        "error_code,failures,success",
        [
            ("SlowDown", 1, True),
            ("SlowDown", 3, False),
            ("AccessDenied", 1, False),
        ],
        ids=[
            "batch_recovers",
            "batch_retry_exhausted",
            "batch_permanent_failure",
        ],
    )
    def test_batch_upload_retry_integrity(self, tmp_path, error_code, failures, success):
        writer = RemoteBulkWriter(
            schema=self._simple_schema(),
            remote_path="bulk/test",
            connect_param=None,
            file_type=BulkFileType.JSONL,
            local_path=str(tmp_path),
            max_retries=2,
        )

        writer._connect_param = RemoteBulkWriter.S3ConnectParam(bucket_name="test-bucket")

        mock_client = MagicMock(spec=Minio)
        writer._client = mock_client

        files = []

        for i in range(1, 4):
            file_path = writer._local_path / f"{i}.jsonl"
            file_path.write_text(
                '{"id":1,"vector":[1.0,2.0,3.0,4.0]}\n',
                encoding="utf-8",
            )
            files.append(file_path)

        error = S3Error(
            response=MagicMock(status=403 if error_code == "AccessDenied" else 503),
            code=error_code,
            message="Simulated storage failure",
            resource="/test-bucket/2.jsonl",
            request_id="test-request",
            host_id="test-host",
        )

        mock_client.fput_object.side_effect = [None] + [error] * failures + [None, None]

        with ExitStack() as stack:
            stack.enter_context(patch.object(writer, "_bucket_exists", return_value=True))
            stack.enter_context(patch.object(writer, "_object_exists", return_value=False))
            stack.enter_context(patch("pymilvus.bulk_writer.remote_bulk_writer.time.sleep"))

            if success:
                uploaded = writer._upload([str(f) for f in files])
                assert len(uploaded) == 3
                assert len(writer.batch_files[0]) == 3
            else:
                with pytest.raises(MilvusException, match="Failed to upload files"):
                    writer._upload([str(f) for f in files])

        attempted_files = [
            Path(record.kwargs["file_path"]).name
            for record in mock_client.fput_object.call_args_list
        ]

        if success:
            assert attempted_files == [
                "1.jsonl",
                "2.jsonl",
                "2.jsonl",
                "3.jsonl",
            ]
            assert all(not f.exists() for f in files)
        else:
            assert attempted_files == (["1.jsonl"] + ["2.jsonl"] * failures)

            assert not files[0].exists()
            assert files[1].exists()
            assert files[2].exists()

    @pytest.mark.parametrize(
        "configuration,exception,parameter",
        [
            ({"max_retries": -1}, ValueError, "max_retries"),
            ({"max_retries": 1.5}, TypeError, "max_retries"),
            ({"max_retries": True}, TypeError, "max_retries"),
            ({"retry_interval": -1.0}, ValueError, "retry_interval"),
            ({"retry_interval": float("inf")}, ValueError, "retry_interval"),
            ({"retry_interval": float("nan")}, ValueError, "retry_interval"),
        ],
    )
    def test_invalid_retry_configuration(self, tmp_path, configuration, exception, parameter):
        with patch.object(RemoteBulkWriter, "_get_client") as mock_get_client:
            with pytest.raises(exception, match=parameter):
                RemoteBulkWriter(
                    schema=self._simple_schema(),
                    remote_path="bulk/test",
                    connect_param=None,
                    local_path=str(tmp_path),
                    **configuration,
                )

            mock_get_client.assert_not_called()
