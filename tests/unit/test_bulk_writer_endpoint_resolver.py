from unittest.mock import patch

import pytest
from pymilvus.bulk_writer.constants import ConnectType
from pymilvus.bulk_writer.endpoint_resolver import EndpointResolver


class TestResolveEndpoint:
    def test_other_clouds_keep_the_endpoint_they_were_given(self):
        endpoint = "https://in01-xxxx.aws-us-west-2.vectordb.zillizcloud.com:19530"

        resolved = EndpointResolver.resolve_endpoint(
            endpoint, cloud="gcp", region="us-west1", connect_type=ConnectType.AUTO
        )

        assert resolved == endpoint

    @patch.object(EndpointResolver, "_check_endpoint_reachable")
    def test_ali_internal_uses_the_internal_oss_endpoint(self, reachable):
        resolved = EndpointResolver.resolve_endpoint(
            "unused", cloud="ali", region="cn-hangzhou", connect_type=ConnectType.INTERNAL
        )

        assert resolved == "oss-cn-hangzhou-internal.aliyuncs.com"
        reachable.assert_called_once_with("oss-cn-hangzhou-internal.aliyuncs.com", True)

    @patch.object(EndpointResolver, "_check_endpoint_reachable")
    def test_ali_public_uses_the_public_oss_endpoint(self, reachable):
        resolved = EndpointResolver.resolve_endpoint(
            "unused", cloud="ali", region="cn-beijing", connect_type=ConnectType.PUBLIC
        )

        assert resolved == "oss-cn-beijing.aliyuncs.com"
        reachable.assert_called_once_with("oss-cn-beijing.aliyuncs.com", True)

    @patch.object(EndpointResolver, "_check_endpoint_reachable", return_value=True)
    def test_ali_auto_prefers_the_internal_endpoint_when_it_answers(self, reachable):
        resolved = EndpointResolver.resolve_endpoint(
            "unused", cloud="ali", region="cn-hangzhou", connect_type=ConnectType.AUTO
        )

        assert resolved == "oss-cn-hangzhou-internal.aliyuncs.com"
        reachable.assert_called_once_with("oss-cn-hangzhou-internal.aliyuncs.com", False)

    @patch.object(EndpointResolver, "_check_endpoint_reachable", return_value=False)
    def test_ali_auto_falls_back_to_the_public_endpoint(self, reachable):
        resolved = EndpointResolver.resolve_endpoint(
            "unused", cloud="ali", region="cn-shanghai", connect_type=ConnectType.AUTO
        )

        assert resolved == "oss-cn-shanghai.aliyuncs.com"
        assert reachable.call_args_list[0].args == ("oss-cn-shanghai-internal.aliyuncs.com", False)
        assert reachable.call_args_list[1].args == ("oss-cn-shanghai.aliyuncs.com", True)


class TestCheckEndpointReachable:
    @patch("pymilvus.bulk_writer.endpoint_resolver.http.client.HTTPSConnection")
    def test_a_refused_connection_stays_quiet_when_no_error_is_wanted(self, connection):
        connection.side_effect = OSError("connection refused")

        assert EndpointResolver._check_endpoint_reachable("oss-x.aliyuncs.com", False) is False

    @patch("pymilvus.bulk_writer.endpoint_resolver.http.client.HTTPSConnection")
    def test_a_refused_connection_raises_when_the_caller_asked_for_it(self, connection):
        connection.side_effect = OSError("connection refused")

        with pytest.raises(RuntimeError, match="connection refused"):
            EndpointResolver._check_endpoint_reachable("oss-x.aliyuncs.com", True)

    @patch("pymilvus.bulk_writer.endpoint_resolver.http.client.HTTPSConnection")
    def test_a_reachable_endpoint_sends_a_head_request(self, connection):
        connection.return_value.getresponse.return_value.status = 200

        assert EndpointResolver._check_endpoint_reachable("oss-x.aliyuncs.com", True) is True
        connection.return_value.request.assert_called_once_with("HEAD", "/")

    @patch("pymilvus.bulk_writer.endpoint_resolver.http.client.HTTPSConnection")
    def test_an_endpoint_answering_with_an_error_status_is_not_reachable(self, connection):
        connection.return_value.getresponse.return_value.status = 404

        assert EndpointResolver._check_endpoint_reachable("oss-x.aliyuncs.com", False) is False
