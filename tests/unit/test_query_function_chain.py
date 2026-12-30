"""QueryScan request transport and computed JSON result decoding."""

import json
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import pytest_asyncio
from pymilvus import AsyncMilvusClient, DataType, FunctionChain, FunctionChainStage, MilvusClient
from pymilvus.client.async_grpc_handler import AsyncGrpcHandler
from pymilvus.client.grpc_handler import GrpcHandler
from pymilvus.client.prepare import Prepare
from pymilvus.exceptions import ParamError
from pymilvus.function_chain import col, fn
from pymilvus.grpc_gen import milvus_pb2, schema_pb2


def _chain(export=True, arguments="-i -e 'timeout'"):
    return FunctionChain(
        FunctionChainStage.QUERY_SCAN,
        name="text_hits" if export else "",
        output_columns=["matches"] if export else None,
    ).grep(col("content"), arguments=arguments)


def test_grep_wire_contract_and_projection_ownership():
    columns = ["matches"]
    chain = FunctionChain(FunctionChainStage.QUERY_SCAN, "hits", output_columns=columns)
    chain.grep("content", arguments="-i -e '超时'", output="matches")
    columns.append("other")
    proto = chain.to_proto()
    assert proto.stage == schema_pb2.FunctionChainStageQueryScan
    assert list(proto.output_columns) == ["matches"]
    assert chain.output_columns == ("matches",)
    op = proto.ops[0]
    assert op.op == "grep"
    assert not op.HasField("expr")
    assert list(op.inputs) == ["content"]
    assert list(op.outputs) == ["matches"]
    assert op.params["arguments"].string_value == "-i -e '超时'"


@pytest.mark.parametrize(
    "columns", ["matches", [""], [1], ["matches", "matches"], ["_original_idx"], ["offset"]]
)
def test_invalid_projection(columns):
    with pytest.raises(ParamError, match="output_columns"):
        FunctionChain(FunctionChainStage.QUERY_SCAN, "hits", output_columns=columns)


@pytest.mark.parametrize(
    "stage, name",
    [
        (FunctionChainStage.QUERY_SCAN, ""),
        (FunctionChainStage.POST_PROCESS, ""),
        (FunctionChainStage.L0_RERANK, "hits"),
    ],
)
def test_projection_requires_named_query_scan_or_post_process(stage, name):
    with pytest.raises(ParamError, match="named QUERY_SCAN or POST_PROCESS"):
        FunctionChain(stage, name, output_columns=["matches"])


def test_post_process_output_columns_wire_contract():
    chain = (
        FunctionChain(
            FunctionChainStage.POST_PROCESS, name="post_score", output_columns=["final_score"]
        )
        .map(
            "raw_score",
            fn.num_combine(col("price"), col("views", data_type=DataType.INT64), mode="sum"),
        )
        .map("final_score", fn.round_decimal(col("raw_score"), decimal=2))
        .sort("final_score", desc=True)
    )
    proto = chain.to_proto()
    assert proto.name == "post_score"
    assert proto.stage == schema_pb2.FunctionChainStagePostProcess
    assert list(proto.output_columns) == ["final_score"]
    assert [v.int64_value for v in proto.ops[0].params["$input_data_types"].array_value.values] == [
        int(DataType.NONE),
        int(DataType.INT64),
    ]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"value": "", "arguments": "x"},
        {"value": "content", "arguments": 1},
        {"value": "content", "arguments": "x", "output": ""},
    ],
)
def test_invalid_grep_arguments(kwargs):
    with pytest.raises(ParamError):
        FunctionChain(FunctionChainStage.QUERY_SCAN).grep(**kwargs)


def test_grep_requires_query_scan():
    with pytest.raises(ParamError, match="QUERY_SCAN"):
        FunctionChain(FunctionChainStage.L0_RERANK).grep("content", arguments="x")


@pytest_asyncio.fixture(params=["sync", "async"])
async def query_call(request, monkeypatch):
    details = [
        {
            "items": [
                {
                    "type": "match",
                    "text": "timeout timeout",
                    "line_number": 2,
                    "absolute_offset": 6,
                    "starts": [0, 8],
                    "ends": [7, 15],
                }
            ]
        },
        {
            "items": [
                {
                    "type": "match",
                    "text": "超时",
                    "line_number": 1,
                    "absolute_offset": 0,
                    "starts": [0],
                    "ends": [6],
                }
            ]
        },
    ]

    def _build_response(extra_float_fields=None):
        response = milvus_pb2.QueryResults()
        ids = response.fields_data.add(field_name="id", type=schema_pb2.Int64)
        ids.scalars.long_data.data.extend([10, 20])
        matches = response.fields_data.add(field_name="matches", type=schema_pb2.JSON)
        matches.scalars.json_data.data.extend(json.dumps(d).encode() for d in details)
        for field_name, values in (extra_float_fields or {}).items():
            col_data = response.fields_data.add(field_name=field_name, type=schema_pb2.Float)
            col_data.scalars.float_data.data.extend(values)
        return response

    if request.param == "async":
        channel = MagicMock()
        channel._unary_unary_interceptors = []
        handler = AsyncGrpcHandler(channel=channel)
        handler._is_channel_ready = True
        handler._async_stub = MagicMock()
        rpc = AsyncMock(return_value=_build_response())
        handler._async_stub.Query = rpc
        client = AsyncMilvusClient()
        monkeypatch.setattr(client, "_get_connection", AsyncMock(return_value=handler))
        module = "pymilvus.client.async_grpc_handler"
    else:
        handler = GrpcHandler(channel=MagicMock())
        handler._stub = MagicMock()
        rpc = handler._stub.Query
        rpc.return_value = _build_response()
        with patch("pymilvus.client.grpc_handler.GrpcHandler", return_value=MagicMock()):
            client = MilvusClient()
        monkeypatch.setattr(client, "_get_connection", lambda: handler)
        module = "pymilvus.client.grpc_handler"
    monkeypatch.setattr(f"{module}.ts_utils.construct_guarantee_ts", lambda *a, **kw: True)

    async def call(use_grep=False, output_fields=None, extra_float_fields=None, **kwargs):
        rpc.return_value = _build_response(extra_float_fields=extra_float_fields)
        method = client.grep if use_grep else client.query
        result = method(
            "docs",
            filter="id > {minimum}",
            filter_params={"minimum": 0},
            output_fields=["id"] if output_fields is None else output_fields,
            limit=2,
            offset=1,
            timeout=5,
            **kwargs,
        )
        if request.param == "async":
            result = await result
        wire = rpc.call_args.args[0]
        return milvus_pb2.QueryRequest.FromString(wire.SerializeToString()), list(result)

    yield call, rpc, details


@pytest.mark.asyncio
async def test_grep_reaches_query_rpc(query_call):
    call, _, details = query_call
    wire, rows = await call(use_grep=True, text_field="content", args="-i -e 'timeout'")
    chain = wire.function_chains[0]
    assert chain.name == "grep"
    assert chain.stage == schema_pb2.FunctionChainStageQueryScan
    assert list(chain.output_columns) == ["matches"]
    assert chain.ops[0].params["arguments"].string_value == "-i -e 'timeout'"
    assert rows == [
        {"id": 10, "matches": details[0]},
        {"id": 20, "matches": details[1]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("as_list", [False, True])
async def test_query_chain_reaches_rpc_and_decodes_details(query_call, as_list):
    call, rpc, details = query_call
    chain = _chain()
    wire, rows = await call(function_chains=[chain] if as_list else chain)
    assert list(wire.function_chains) == [chain.to_proto()]
    assert list(wire.output_fields) == ["id"]
    assert wire.expr_template_values["minimum"].int64_val == 0
    params = {p.key: p.value for p in wire.query_params}
    assert params["limit"] == "2"
    assert params["offset"] == "1"
    assert rpc.call_args.kwargs["timeout"] == 5
    assert rows == [
        {"id": 10, "matches": details[0]},
        {"id": 20, "matches": details[1]},
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("chains", [None, []])
async def test_query_without_chains(query_call, chains):
    call, _, _ = query_call
    wire, _ = await call(function_chains=chains)
    assert not wire.function_chains


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chains",
    [
        "bad",
        [object()],
        [_chain(), _chain()],
        [
            FunctionChain(FunctionChainStage.POST_PROCESS, "p1", output_columns=["s"]).map(
                "s", fn.round_decimal(col("price"), decimal=2)
            ),
            FunctionChain(FunctionChainStage.POST_PROCESS, "p2", output_columns=["s2"]).map(
                "s2", fn.round_decimal(col("price"), decimal=2)
            ),
        ],
        FunctionChain(FunctionChainStage.L0_RERANK).limit(1),
        FunctionChain(FunctionChainStage.QUERY_SCAN),
        FunctionChain(FunctionChainStage.POST_PROCESS),
    ],
)
async def test_invalid_query_chain_rejected_before_rpc(query_call, chains):
    call, rpc, _ = query_call
    with pytest.raises(ParamError):
        await call(function_chains=chains)
    rpc.assert_not_called()


@pytest.mark.asyncio
async def test_query_scan_and_post_process_coexist(query_call):
    call, _, details = query_call
    scan_chain = _chain()
    post_chain = FunctionChain(
        FunctionChainStage.POST_PROCESS, name="post_score", output_columns=["final_score"]
    ).map("final_score", fn.round_decimal(col("price"), decimal=2))
    wire, rows = await call(
        output_fields=["id", "price"],
        extra_float_fields={"price": [1.251, 2.499], "final_score": [1.25, 2.5]},
        function_chains=[scan_chain, post_chain],
    )
    assert list(wire.output_fields) == ["id", "price"]
    assert list(wire.function_chains) == [scan_chain.to_proto(), post_chain.to_proto()]
    assert rows == [
        {"id": 10, "matches": details[0], "price": pytest.approx(1.251), "final_score": 1.25},
        {"id": 20, "matches": details[1], "price": pytest.approx(2.499), "final_score": 2.5},
    ]


@pytest.mark.asyncio
async def test_grep_json_path_reaches_query_rpc(query_call):
    call, _, _ = query_call
    wire, _ = await call(use_grep=True, text_field='payload["message"]', args="-C 2 -e 'error'")
    chain = wire.function_chains[0]
    assert list(chain.ops[0].inputs) == ['payload["message"]']
    assert chain.ops[0].params["arguments"].string_value == "-C 2 -e 'error'"


@pytest.mark.parametrize("arguments", ["", "-C 2", "-e '['", "-i -e '超时'"])
def test_filter_only_and_raw_arguments(arguments):
    chain = _chain(export=False, arguments=arguments)
    request = Prepare.query_request("docs", "", ["id"], [], function_chains=chain)
    assert not request.function_chains[0].output_columns
    assert request.function_chains[0].ops[0].params["arguments"].string_value == arguments
