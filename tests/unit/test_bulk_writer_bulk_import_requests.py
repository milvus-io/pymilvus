from unittest.mock import MagicMock, patch

import pytest
import requests
from pymilvus.bulk_writer.bulk_import import _get_request, _http_headers, _post_request
from pymilvus.exceptions import MilvusException

URL = "https://api.example.com/v2/vectordb/jobs/import/list"


class TestHeaders:
    def test_the_api_key_becomes_a_bearer_token(self):
        headers = _http_headers("key-123")

        assert headers["Authorization"] == "Bearer key-123"

    def test_a_database_name_is_sent_only_when_given(self):
        assert "DB-Name" not in _http_headers("key-123")
        assert _http_headers("key-123", db_name="db1")["DB-Name"] == "db1"

    def test_caller_headers_are_kept(self):
        headers = _http_headers("key-123", headers={"X-Trace": "abc"})

        assert headers["X-Trace"] == "abc"


class TestPostRequest:
    @patch("requests.post")
    def test_a_successful_post_returns_the_response(self, post):
        post.return_value = MagicMock(status_code=200)

        response = _post_request(URL, "key-123", {"collectionName": "c"})

        assert response.status_code == 200
        assert post.call_args.kwargs["json"] == {"collectionName": "c"}
        assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer key-123"

    @patch("requests.post")
    def test_a_failed_status_names_the_url_and_the_code(self, post):
        post.return_value = MagicMock(status_code=500)

        with pytest.raises(MilvusException, match="status code: 500"):
            _post_request(URL, "key-123", {})

    @patch("requests.post")
    def test_a_connection_error_names_the_url_and_the_reason(self, post):
        post.side_effect = requests.exceptions.ConnectionError("no route to host")

        with pytest.raises(MilvusException, match="no route to host"):
            _post_request(URL, "key-123", {})


class TestGetRequest:
    @patch("requests.get")
    def test_a_successful_get_returns_the_response(self, get):
        get.return_value = MagicMock(status_code=200)

        response = _get_request(URL, "key-123", {"pageSize": 10})

        assert response.status_code == 200
        assert get.call_args.kwargs["params"] == {"pageSize": 10}

    @patch("requests.get")
    def test_a_failed_status_names_the_url_and_the_code(self, get):
        get.return_value = MagicMock(status_code=403)

        with pytest.raises(MilvusException, match="status code: 403"):
            _get_request(URL, "key-123", {})

    @patch("requests.get")
    def test_a_connection_error_names_the_url_and_the_reason(self, get):
        get.side_effect = requests.exceptions.Timeout("timed out")

        with pytest.raises(MilvusException, match="timed out"):
            _get_request(URL, "key-123", {})
