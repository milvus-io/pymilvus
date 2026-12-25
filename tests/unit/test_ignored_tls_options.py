"""Tests for the warning about TLS files that are given but not used by the connection."""

from unittest.mock import MagicMock, patch

import pytest
from pymilvus.client.async_grpc_handler import AsyncGrpcHandler
from pymilvus.client.grpc_handler import GrpcHandler

CLIENT_FILES = ["client_pem_path", "client_key_path", "ca_pem_path"]


@pytest.fixture(params=[GrpcHandler, AsyncGrpcHandler])
def connect(request, tmp_path):
    """Open a sync or async connection, with an existing file for each named option."""

    def _connect(*files, **kwargs):
        for name in files:
            (tmp_path / name).write_bytes(b"pem")
            kwargs[name] = str(tmp_path / name)
        with patch("grpc.ssl_channel_credentials"), patch("grpc.secure_channel"), patch(
            "grpc.aio.secure_channel"
        ), patch("grpc.insecure_channel"), patch("grpc.aio.insecure_channel"):
            return request.param(address="milvus.test:19530", **kwargs)

    return _connect


@pytest.mark.parametrize(
    ("secure", "given", "ignored", "reason"),
    [
        (False, ["server_pem_path"], "server_pem_path", "not encrypted"),
        (False, CLIENT_FILES, "client_pem_path, client_key_path, ca_pem_path", "not encrypted"),
        (True, ["ca_pem_path"], "ca_pem_path", "one-way TLS uses server_pem_path"),
        (
            True,
            ["server_pem_path", *CLIENT_FILES],
            "client_pem_path, client_key_path, ca_pem_path",
            "server_pem_path selects one-way TLS",
        ),
    ],
)
def test_warning_names_the_ignored_files(connect, caplog, secure, given, ignored, reason):
    connect(*given, secure=secure)

    assert [record.levelname for record in caplog.records] == ["WARNING"]
    assert f"TLS options ignored: {ignored} (" in caplog.text
    assert reason in caplog.text


@pytest.mark.parametrize(
    ("given", "options"),
    [
        ([], {"secure": False, "server_pem_path": "", "ca_pem_path": None}),
        ([], {"secure": True}),
        (["server_pem_path"], {"secure": True}),
        (CLIENT_FILES, {"secure": True}),
        (["server_pem_path"], {"channel": MagicMock()}),
    ],
    ids=["no files", "system roots", "one-way TLS", "two-way TLS", "channel of the caller"],
)
def test_no_warning_when_nothing_is_ignored(connect, caplog, given, options):
    connect(*given, **options)

    assert caplog.records == []
