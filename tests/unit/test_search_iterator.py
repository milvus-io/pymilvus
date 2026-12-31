from unittest.mock import Mock, patch

import numpy as np
import pytest
from pymilvus.client.call_context import CallContext
from pymilvus.client.constants import (
    GUARANTEE_TIMESTAMP,
    ITER_SEARCH_CURSOR_KEY,
    ITER_SEARCH_ID_KEY,
)
from pymilvus.client.iterator import SearchPage
from pymilvus.client.search_iterator import SearchIteratorV2
from pymilvus.client.search_result import SearchResult
from pymilvus.exceptions import ParamError, ServerVersionIncompatibleException
from pymilvus.grpc_gen import schema_pb2


class TestSearchIteratorV2:
    @pytest.fixture
    def mock_connection(self):
        connection = Mock()
        connection.describe_collection.return_value = {"collection_id": "test_id"}
        return connection

    @pytest.fixture
    def search_data(self):
        rng = np.random.default_rng(seed=19530)
        return rng.random((1, 8)).tolist()

    def create_mock_search_result(self, num_results=10):
        # Create mock search results
        mock_ids = schema_pb2.IDs(int_id=schema_pb2.LongArray(data=list(range(num_results))))
        result = schema_pb2.SearchResultData(
            num_queries=1,
            top_k=num_results,
            scores=[1.0 * i for i in range(num_results)],
            ids=mock_ids,
            topks=[num_results],
        )

        # Create mock iterator info
        result.search_iterator_v2_results.token = "test_token"
        result.search_iterator_v2_results.last_bound = 0.5

        return SearchResult(result)

    def test_init_basic(self, mock_connection, search_data):
        mock_connection.search.return_value = self.create_mock_search_result()
        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=100,
        )

        assert iterator._batch_size == 100
        assert iterator._left_res_cnt is None
        assert iterator._collection_id == "test_id"

    def test_init_with_limit(self, mock_connection, search_data):
        mock_connection.search.return_value = self.create_mock_search_result()
        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=100,
            limit=50,
        )

        assert iterator._left_res_cnt == 50

    def test_invalid_batch_size(self, mock_connection, search_data):
        with pytest.raises(ParamError):
            SearchIteratorV2(
                handler=mock_connection,
                context=None,
                collection_name="test_collection",
                data=search_data,
                batch_size=-1,
            )

    def test_invalid_offset(self, mock_connection, search_data):
        with pytest.raises(ParamError):
            SearchIteratorV2(
                handler=mock_connection,
                context=None,
                collection_name="test_collection",
                data=search_data,
                batch_size=100,
                rpc_options={"offset": 10},
            )

    def test_multiple_vectors_error(self, mock_connection):
        with pytest.raises(ParamError):
            SearchIteratorV2(
                handler=mock_connection,
                context=None,
                collection_name="test_collection",
                data=[[1, 2], [3, 4]],  # Multiple vectors
                batch_size=100,
            )

    def test_context_and_timeout_passed_to_describe_collection(self, mock_connection, search_data):
        """Forward the database context and RPC timeout during iterator initialization."""
        ctx = CallContext(db_name="nondefault")
        mock_connection.search.return_value = self.create_mock_search_result()

        SearchIteratorV2(
            handler=mock_connection,
            context=ctx,
            collection_name="test_collection",
            data=search_data,
            batch_size=100,
            timeout=1.25,
        )

        mock_connection.describe_collection.assert_called_once_with(
            "test_collection", timeout=1.25, context=ctx
        )

    @patch("pymilvus.client.search_iterator.SearchIteratorV2._probe_for_compability")
    def test_next_without_external_filter(self, mock_probe, mock_connection, search_data):
        mock_connection.search.return_value = self.create_mock_search_result()
        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=100,
        )

        result = iterator.next()
        assert result is not None
        assert len(result) == 10  # Number of results from mock

    @patch("pymilvus.client.search_iterator.SearchIteratorV2._probe_for_compability")
    def test_next_with_limit(self, mock_probe, mock_connection, search_data):
        mock_connection.search.return_value = self.create_mock_search_result()
        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=100,
            limit=5,
        )

        result = iterator.next()
        assert result is not None
        assert len(result) == 5  # Limited to 5 results

    def test_limit_spans_pages_then_exhausts(self, mock_connection, search_data):
        mock_connection.search.side_effect = [
            self.create_mock_search_result(num_results=1),
            self.create_mock_search_result(num_results=2),
            self.create_mock_search_result(num_results=2),
        ]
        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=2,
            limit=3,
        )

        assert len(iterator.next()) == 2
        assert len(iterator.next()) == 1
        assert iterator.next() is None

    def test_token_stays_fixed_when_later_responses_change_it(self, mock_connection, search_data):
        probe_result = self.create_mock_search_result(num_results=1)
        first_page = self.create_mock_search_result(num_results=1)
        later_page = self.create_mock_search_result(num_results=1)
        probe_result._search_iterator_v2_results.token = "probe-token"
        first_page._search_iterator_v2_results.token = "page-token"
        later_page._search_iterator_v2_results.token = "changed-token"
        mock_connection.search.side_effect = [probe_result, first_page, later_page]

        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=1,
        )

        iterator.next()
        iterator.next()

        assert mock_connection.search.call_args_list[2].kwargs[ITER_SEARCH_ID_KEY] == "page-token"

    def test_cursor_updates_per_page_while_token_stays_fixed(self, mock_connection, search_data):
        probe_result = self.create_mock_search_result(num_results=1)
        first_page = self.create_mock_search_result(num_results=1)
        second_page = self.create_mock_search_result(num_results=1)
        third_page = self.create_mock_search_result(num_results=1)
        fourth_page = self.create_mock_search_result(num_results=1)
        probe_result._search_iterator_v2_results.token = "probe-token"
        first_page._search_iterator_v2_results.token = "page-token"
        first_page._search_iterator_v2_results.cursor = "c1:page1"
        second_page._search_iterator_v2_results.token = "ignored-token"
        second_page._search_iterator_v2_results.cursor = "c1:page2"
        third_page._search_iterator_v2_results.cursor = ""
        fourth_page._search_iterator_v2_results.cursor = ""
        mock_connection.search.side_effect = [
            probe_result,
            first_page,
            second_page,
            third_page,
            fourth_page,
        ]

        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=1,
        )

        iterator.next()
        iterator.next()
        iterator.next()
        iterator.next()

        assert ITER_SEARCH_CURSOR_KEY not in mock_connection.search.call_args_list[1].kwargs
        assert mock_connection.search.call_args_list[2].kwargs[ITER_SEARCH_ID_KEY] == "page-token"
        assert mock_connection.search.call_args_list[2].kwargs[ITER_SEARCH_CURSOR_KEY] == "c1:page1"
        assert mock_connection.search.call_args_list[3].kwargs[ITER_SEARCH_ID_KEY] == "page-token"
        assert mock_connection.search.call_args_list[3].kwargs[ITER_SEARCH_CURSOR_KEY] == "c1:page2"
        assert mock_connection.search.call_args_list[4].kwargs[ITER_SEARCH_ID_KEY] == "page-token"
        assert ITER_SEARCH_CURSOR_KEY not in mock_connection.search.call_args_list[4].kwargs

    def test_external_filter_surplus_is_cached_for_next_page(self, mock_connection, search_data):
        mock_connection.search.side_effect = [
            self.create_mock_search_result(num_results=1),
            self.create_mock_search_result(num_results=3),
            self.create_mock_search_result(num_results=1),
        ]
        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=2,
            external_filter_func=lambda hits: hits,
        )

        assert iterator.next().ids() == [0, 1]
        assert iterator.next().ids() == [2, 0]

    def test_empty_server_result_returns_empty_search_page(self, mock_connection, search_data):
        mock_connection.search.side_effect = [
            self.create_mock_search_result(num_results=1),
            self.create_mock_search_result(num_results=0),
        ]
        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=2,
        )

        page = iterator.next()

        assert isinstance(page, SearchPage)
        assert len(page) == 0

    def test_server_incompatible(self, mock_connection, search_data):
        # Mock search result with empty token
        mock_result = self.create_mock_search_result()
        mock_result._search_iterator_v2_results.token = ""
        mock_connection.search.return_value = mock_result

        with pytest.raises(ServerVersionIncompatibleException):
            SearchIteratorV2(
                handler=mock_connection,
                context=None,
                collection_name="test_collection",
                data=search_data,
                batch_size=100,
            )

    def test_probe_pins_guarantee_timestamp_from_session_ts(self, mock_connection, search_data):
        """Regression test for #3421: probe call must pin GUARANTEE_TIMESTAMP so the first
        next() call does not run with GUARANTEE_TIMESTAMP=0 (Bounded consistency).
        Without the fix, a segment reload between probe and next() can cause 1-ULP distance
        drift, which makes last_bound items pass the dist > last_bound filter again → duplicate PKs.
        """
        probe_result = self.create_mock_search_result(num_results=1)
        probe_result._session_ts = 12345678
        mock_connection.search.return_value = probe_result

        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=100,
        )

        # After construction the GUARANTEE_TIMESTAMP must be pinned to the probe's session_ts
        assert iterator._params[GUARANTEE_TIMESTAMP] == 12345678, (
            "GUARANTEE_TIMESTAMP must be pinned to probe session_ts to prevent "
            "duplicate PKs after segment reload (issue #3421)"
        )

    def test_probe_pins_guarantee_timestamp_fallback_when_session_ts_zero(
        self, mock_connection, search_data
    ):
        """When the server returns session_ts=0, _probe_for_compability must fall back to the
        client-side timestamp (fall_back_to_latest_session_ts) rather than leaving
        GUARANTEE_TIMESTAMP=0.
        """
        probe_result = self.create_mock_search_result(num_results=1)
        probe_result._session_ts = 0  # server returns zero
        mock_connection.search.return_value = probe_result

        with patch(
            "pymilvus.client.iterator.search_iterator.fall_back_to_latest_session_ts",
            return_value=99999,
        ) as mock_fallback:
            iterator = SearchIteratorV2(
                handler=mock_connection,
                context=None,
                collection_name="test_collection",
                data=search_data,
                batch_size=100,
            )
            mock_fallback.assert_called_once()

        assert (
            iterator._params[GUARANTEE_TIMESTAMP] == 99999
        ), "GUARANTEE_TIMESTAMP must be set to fallback ts when server session_ts is 0"

    def test_probe_preserves_explicit_guarantee_timestamp(self, mock_connection, search_data):
        """Customized consistency callers can provide an explicit snapshot timestamp."""
        probe_result = self.create_mock_search_result(num_results=1)
        probe_result._session_ts = 12345678
        mock_connection.search.return_value = probe_result

        with patch(
            "pymilvus.client.iterator.search_iterator.fall_back_to_latest_session_ts",
            return_value=99999,
        ) as mock_fallback:
            iterator = SearchIteratorV2(
                handler=mock_connection,
                context=None,
                collection_name="test_collection",
                data=search_data,
                batch_size=100,
                rpc_options={
                    "consistency_level": "Customized",
                    "guarantee_timestamp": 42,
                },
            )
            mock_fallback.assert_not_called()

        assert iterator._params[GUARANTEE_TIMESTAMP] == 42

    @patch("pymilvus.client.search_iterator.SearchIteratorV2._probe_for_compability")
    def test_external_filter(self, mock_probe, mock_connection, search_data):
        mock_connection.search.return_value = self.create_mock_search_result()

        def filter_func(hits):
            return [hit for hit in hits if hit["distance"] < 5.0]

        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=100,
            external_filter_func=filter_func,
        )

        result = iterator.next()
        assert result is not None
        assert all(hit["distance"] < 5.0 for hit in result)

    @patch("pymilvus.client.search_iterator.SearchIteratorV2._probe_for_compability")
    def test_filter_and_external_filter(self, mock_probe, mock_connection, search_data):
        # Create mock search result with field values
        mock_result = self.create_mock_search_result()
        for hit in mock_result[0]:
            hit["entity"]["field_1"] = hit["id"] % 2
        mock_result[0] = list(filter(lambda x: x["entity"]["field_1"] < 5, mock_result[0]))
        mock_connection.search.return_value = mock_result

        expr_filter = "field_1 < 5"

        def filter_func(hits):
            return [
                hit for hit in hits if hit["distance"] < 5.0
            ]  # Only hits with distance < 5.0 should pass

        iterator = SearchIteratorV2(
            handler=mock_connection,
            context=None,
            collection_name="test_collection",
            data=search_data,
            batch_size=100,
            filter=expr_filter,
            external_filter_func=filter_func,
        )

        result = iterator.next()
        assert result is not None
        assert all(hit["distance"] < 5.0 and hit["entity"]["field_1"] < 5 for hit in result)
