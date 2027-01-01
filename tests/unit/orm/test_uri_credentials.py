from urllib import parse

import pytest
from pymilvus import connections


@pytest.mark.parametrize("from_env", [False, True])
@pytest.mark.parametrize(
    "user,password",
    [
        ("user@example.com", "p@ss/word#?"),
        ("user+name", "literal%40+plus"),
        ("root", "plain-password"),
    ],
)
def test_uri_credentials_are_percent_decoded(
    from_env, user, password, monkeypatch, mock_grpc_connect, mock_grpc_close
):
    uri = f"http://{parse.quote(user, safe='')}:{parse.quote(password, safe='')}@localhost:19530"
    kwargs = {"uri": uri}
    if from_env:
        monkeypatch.setattr(connections, "_env_uri", ("localhost:19530", parse.urlparse(uri)))
        kwargs = {}

    connections.connect("encoded_credentials", keep_alive=False, **kwargs)

    grpc_init, _ = mock_grpc_connect
    assert grpc_init.call_args.kwargs["user"] == user
    assert grpc_init.call_args.kwargs["password"] == password
    assert connections.get_connection_addr("encoded_credentials")["user"] == user


def test_explicit_credentials_are_not_percent_decoded(mock_grpc_connect, mock_grpc_close):
    connections.connect(
        "literal_credentials",
        uri="http://localhost:19530",
        user="user%40example.com",
        password="literal%40+plus",
        keep_alive=False,
    )

    grpc_init, _ = mock_grpc_connect
    assert grpc_init.call_args.kwargs["user"] == "user%40example.com"
    assert grpc_init.call_args.kwargs["password"] == "literal%40+plus"
