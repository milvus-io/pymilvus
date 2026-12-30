import math

import pytest
from pymilvus import DataType, FunctionChain, FunctionChainStage, FunctionType, RRFRanker
from pymilvus.client.prepare import Prepare
from pymilvus.exceptions import ParamError
from pymilvus.function_chain import FunctionChainExpr, FunctionChainOp, col, fn
from pymilvus.grpc_gen import schema_pb2
from pymilvus.orm.schema import Function


def _prepare_search(**kwargs):
    base = {
        "collection_name": "c",
        "anns_field": "emb",
        "param": {"metric_type": "L2", "params": {"nprobe": 10}},
        "limit": 10,
        "data": [[0.1] * 4],
    }
    base.update(kwargs)
    return Prepare.search_requests_with_expr(**base)


class TestColumnRef:
    def test_col(self):
        ref = col("$score")
        assert ref.data_type is None
        proto = ref.to_proto()
        assert proto.WhichOneof("arg") == "column"
        assert proto.column.name == "$score"

    def test_col_with_data_type(self):
        ref = col('metadata["price"]', data_type=DataType.DOUBLE)
        assert ref.data_type == DataType.DOUBLE
        ref_int = col('$meta["views"]', data_type=int(DataType.INT64))
        assert ref_int.data_type == DataType.INT64
        ref_none = col("score", data_type=DataType.NONE)
        assert ref_none.data_type == DataType.NONE

    @pytest.mark.parametrize("bad", ["", None, 1])
    def test_bad_col(self, bad):
        with pytest.raises(ParamError):
            col(bad)

    @pytest.mark.parametrize("bad_type", [True, "DOUBLE", 1.5, 999999, DataType.UNKNOWN])
    def test_bad_col_data_type(self, bad_type):
        with pytest.raises(ParamError):
            col('metadata["price"]', data_type=bad_type)


class TestFnHelpers:
    def test_num_combine_sum(self):
        expr = fn.num_combine(col("$score"), col("ts"), mode="sum")
        proto = expr.to_proto()
        assert proto.name == "num_combine"
        assert [arg.column.name for arg in proto.args] == ["$score", "ts"]
        assert proto.params["mode"].string_value == "sum"

    def test_num_combine_weighted(self):
        expr = fn.num_combine(col("a"), col("b"), mode="weighted", weights=[0.7, 0.3])
        weights = expr.to_proto().params["weights"].array_value.values
        assert [value.double_value for value in weights] == [0.7, 0.3]

    def test_num_combine_extended_modes_literals_and_clamp(self):
        expr = fn.num_combine(
            2,
            col("$score"),
            0.5,
            mode="weighted_avg",
            weights=[0, 1, 2],
            null_policy="skip",
            min_value=0.0,
            max_value=1.5,
        )
        proto = expr.to_proto()
        assert proto.args[0].literal.int64_value == 2
        assert proto.args[1].column.name == "$score"
        assert proto.args[2].literal.double_value == 0.5
        assert proto.params["mode"].string_value == "weighted_avg"
        assert [v.double_value for v in proto.params["weights"].array_value.values] == [
            0.0,
            1.0,
            2.0,
        ]
        assert proto.params["null_policy"].string_value == "skip"
        assert proto.params["min_value"].double_value == 0.0
        assert proto.params["max_value"].double_value == 1.5

        single_clamp = fn.num_combine(col("raw"), min_value=0, max_value=1).to_proto()
        assert [arg.column.name for arg in single_clamp.args] == ["raw"]
        assert single_clamp.params["min_value"].double_value == 0.0
        assert single_clamp.params["max_value"].double_value == 1.0

        large_int_clamp = fn.num_combine(col("raw"), max_value=2**63).to_proto()
        assert large_int_clamp.params["max_value"].double_value == float(2**63)

        first_expr = fn.num_combine(col("blend"), 0.5, mode="first").to_proto()
        assert first_expr.params["mode"].string_value == "first"
        assert "null_policy" not in first_expr.params

        neg_weighted = fn.num_combine(
            col("a"), 1, mode="weighted", weights=[-1, 2], null_policy="as_zero"
        ).to_proto()
        assert [v.double_value for v in neg_weighted.params["weights"].array_value.values] == [
            -1.0,
            2.0,
        ]
        assert neg_weighted.params["null_policy"].string_value == "as_zero"

    @pytest.mark.parametrize(
        "call",
        [
            lambda: fn.num_combine(col("a")),
            lambda: fn.num_combine(1, 2),
            lambda: fn.num_combine(1, min_value=0),
            lambda: fn.num_combine(min_value=0),
            lambda: fn.num_combine(col("a"), col("b"), mode="unknown"),
            lambda: fn.num_combine(col("a"), col("b"), mode=[]),
            lambda: fn.num_combine(col("a"), col("b"), mode="weighted"),
            lambda: fn.num_combine(col("a"), col("b"), mode="weighted_avg"),
            lambda: fn.num_combine(col("a"), col("b"), mode="sum", weights=[1.0, 2.0]),
            lambda: fn.num_combine(col("a"), col("b"), null_policy="unknown"),
            lambda: fn.num_combine(col("a"), min_value=2, max_value=1),
            lambda: fn.num_combine(col("a"), min_value=math.nan),
            lambda: fn.num_combine(col("a"), max_value=math.inf),
            lambda: fn.num_combine(col("a"), min_value=10**400),
            lambda: fn.num_combine(col("a"), min_value=True),
        ],
    )
    def test_bad_num_combine(self, call):
        with pytest.raises(ParamError):
            call()

    @pytest.mark.parametrize(
        "call",
        [
            lambda: fn.num_combine(col("a"), "b"),
            lambda: fn.num_combine(col("a"), True),
            lambda: fn.num_combine(col("a"), math.nan),
            lambda: fn.num_combine(col("a"), math.inf),
            lambda: fn.num_combine(col("a"), 1 << 63),
            lambda: fn.num_combine(col("a"), col("b"), mode="weighted", weights=[1.0]),
            lambda: fn.num_combine(col("a"), col("b"), mode="weighted", weights=[1.0, True]),
            lambda: fn.num_combine(col("a"), col("b"), mode="weighted", weights=[1.0, math.nan]),
            lambda: fn.num_combine(col("a"), 1, mode="weighted_avg", weights=[1, -1]),
        ],
    )
    def test_bad_num_combine_inputs(self, call):
        with pytest.raises(ParamError):
            call()

    def test_boost_score(self):
        minimal = fn.boost_score(weight=2.5).to_proto()
        assert minimal.name == "boost_score"
        assert len(minimal.args) == 0
        assert minimal.params["weight"].double_value == 2.5
        assert "filter" not in minimal.params
        assert "random_score" not in minimal.params

        large_int_weight = fn.boost_score(weight=10**20).to_proto()
        assert large_int_weight.params["weight"].double_value == float(10**20)

        full = fn.boost_score(
            weight=1.5,
            filter='category == "featured"',
            random_score={"field": "id", "seed": 42},
        ).to_proto()
        assert full.params["weight"].double_value == 1.5
        assert full.params["filter"].string_value == 'category == "featured"'
        rs = full.params["random_score"].object_value.fields
        assert rs["field"].string_value == "id"
        assert rs["seed"].int64_value == 42

    @pytest.mark.parametrize(
        "call",
        [
            lambda: fn.boost_score(weight="1.0"),
            lambda: fn.boost_score(weight=True),
            lambda: fn.boost_score(weight=math.nan),
            lambda: fn.boost_score(weight=math.inf),
            lambda: fn.boost_score(weight=1e39),
            lambda: fn.boost_score(weight=10**400),
            lambda: fn.boost_score(weight=1.0, filter=123),
            lambda: fn.boost_score(weight=1.0, random_score="bad"),
            lambda: fn.boost_score(weight=1.0, random_score={"unknown": 1}),
            lambda: fn.boost_score(weight=1.0, random_score={"field": 123}),
            lambda: fn.boost_score(weight=1.0, random_score={"seed": True}),
            lambda: fn.boost_score(weight=1.0, random_score={"seed": "42"}),
            lambda: fn.boost_score(weight=1.0, random_score={"seed": 1 << 63}),
        ],
    )
    def test_bad_boost_score(self, call):
        with pytest.raises(ParamError):
            call()

    def test_py_udf(self):
        expr = fn.py_udf(
            col("$score"),
            col('metadata["ctr"]', data_type=DataType.DOUBLE),
            resource_name="my_udf_wheel",
            udf_params={"alpha": 0.5, "tags": ["a", "b"]},
        )
        proto = expr.to_proto()
        assert proto.name == "py_udf"
        assert [arg.column.name for arg in proto.args] == ["$score", 'metadata["ctr"]']
        assert proto.params["resource_name"].string_value == "my_udf_wheel"
        udf_fields = proto.params["udf_params"].object_value.fields
        assert udf_fields["alpha"].double_value == 0.5
        assert [v.string_value for v in udf_fields["tags"].array_value.values] == ["a", "b"]

        minimal = fn.py_udf(col("text"), resource_name="simple_udf").to_proto()
        assert "udf_params" not in minimal.params

    @pytest.mark.parametrize(
        "call",
        [
            lambda: fn.py_udf(resource_name="my_udf"),
            lambda: fn.py_udf("text", resource_name="my_udf"),
            lambda: fn.py_udf(col("text"), resource_name=""),
            lambda: fn.py_udf(col("text"), resource_name="   "),
            lambda: fn.py_udf(col("text"), resource_name=123),
            lambda: fn.py_udf(col("text"), resource_name="my_udf", udf_params=["bad"]),
        ],
    )
    def test_bad_py_udf(self, call):
        with pytest.raises(ParamError):
            call()

    def test_decay(self):
        expr = fn.decay(col("ts"), function="linear", origin=100, scale=10, offset=1, decay=0.5)
        proto = expr.to_proto()
        assert proto.name == "decay"
        assert proto.args[0].column.name == "ts"
        assert proto.params["function"].string_value == "linear"
        assert proto.params["origin"].int64_value == 100
        assert proto.params["scale"].int64_value == 10
        assert proto.params["offset"].int64_value == 1
        assert proto.params["decay"].double_value == 0.5

    @pytest.mark.parametrize(
        "call",
        [
            lambda: fn.decay("ts", function="linear", origin=100, scale=10),
            lambda: fn.decay(col("ts"), function="unknown", origin=100, scale=10),
            lambda: fn.decay(col("ts"), function=[], origin=100, scale=10),
            lambda: fn.decay(col("ts"), function="linear", origin=True, scale=10),
            lambda: fn.decay(col("ts"), function="linear", origin=100, scale="10"),
        ],
    )
    def test_bad_decay(self, call):
        with pytest.raises(ParamError):
            call()

    def test_round_decimal(self):
        expr = fn.round_decimal(col("$score"), decimal=3)
        proto = expr.to_proto()
        assert proto.name == "round_decimal"
        assert proto.params["decimal"].int64_value == 3

    @pytest.mark.parametrize("decimal", [-1, 7, True, 1.1])
    def test_bad_round_decimal(self, decimal):
        with pytest.raises(ParamError):
            fn.round_decimal(col("$score"), decimal=decimal)

    def test_bad_round_decimal_column(self):
        with pytest.raises(ParamError):
            fn.round_decimal("$score", decimal=3)

    def test_xgboost_default(self):
        expr = fn.xgboost(col("feature_1"), col("feature_2"), model_resource="xgb_model")
        proto = expr.to_proto()
        assert proto.name == "xgboost"
        assert [arg.column.name for arg in proto.args] == ["feature_1", "feature_2"]
        assert proto.params["model_resource"].string_value == "xgb_model"
        assert proto.params["output"].string_value == "default"

    def test_xgboost_raw(self):
        expr = fn.xgboost(col("feature"), model_resource="xgb_model", output="raw")
        proto = expr.to_proto()
        assert proto.name == "xgboost"
        assert proto.args[0].column.name == "feature"
        assert proto.params["model_resource"].string_value == "xgb_model"
        assert proto.params["output"].string_value == "raw"

    @pytest.mark.parametrize(
        "call",
        [
            lambda: fn.xgboost(model_resource="xgb_model"),
            lambda: fn.xgboost("feature", model_resource="xgb_model"),
            lambda: fn.xgboost(col("feature"), model_resource=""),
            lambda: fn.xgboost(col("feature"), model_resource=1),
            lambda: fn.xgboost(col("feature"), model_resource="xgb_model", output="prob"),
            lambda: fn.xgboost(col("feature"), model_resource="xgb_model", output=1),
            lambda: fn.xgboost(col("feature"), model_resource="xgb_model", output=[]),
        ],
    )
    def test_bad_xgboost(self, call):
        with pytest.raises(ParamError):
            call()

    def test_rerank_model(self):
        expr = fn.rerank_model(
            col("doc"),
            queries=["hello"],
            provider="voyageai",
            truncation=True,
            nested={"k": [1, "v"]},
        )
        proto = expr.to_proto()
        assert proto.name == "rerank_model"
        assert proto.params["queries"].array_value.values[0].string_value == "hello"
        assert proto.params["provider"].string_value == "voyageai"
        assert proto.params["truncation"].bool_value is True
        assert (
            proto.params["nested"].object_value.fields["k"].array_value.values[0].int64_value == 1
        )

    @pytest.mark.parametrize(
        "call",
        [
            lambda: fn.rerank_model("doc", queries=["hello"]),
            lambda: fn.rerank_model(col("doc"), queries=[]),
            lambda: fn.rerank_model(col("doc"), queries=[""]),
        ],
    )
    def test_bad_rerank_model(self, call):
        with pytest.raises(ParamError):
            call()


class TestFunctionChainExpr:
    def test_literal_args_and_param_values(self):
        expr = FunctionChainExpr(
            "literal_test",
            args=(True, 7, 1.5, "value", b"bytes", [1, "two"], {"nested": False}),
            params={"ok": True},
        )

        proto = expr.to_proto()

        assert proto.args[0].literal.bool_value is True
        assert proto.args[1].literal.int64_value == 7
        assert proto.args[2].literal.double_value == 1.5
        assert proto.args[3].literal.string_value == "value"
        assert proto.args[4].literal.bytes_value == b"bytes"
        assert proto.args[5].literal.array_value.values[1].string_value == "two"
        assert proto.args[6].literal.object_value.fields["nested"].bool_value is False
        assert proto.params["ok"].bool_value is True

    @pytest.mark.parametrize(
        "call",
        [
            lambda: FunctionChainExpr("", params={}),
            lambda: FunctionChainExpr("bad", params=[]),
            lambda: FunctionChainExpr("bad", args=(None,)).to_proto(),
            lambda: FunctionChainExpr("bad", args=(object(),)).to_proto(),
            lambda: FunctionChainExpr("bad", args=({"nested": {1: "bad"}},)).to_proto(),
            lambda: FunctionChainExpr("bad", params={"": 1}).to_proto(),
        ],
    )
    def test_bad_expr(self, call):
        with pytest.raises(ParamError):
            call()


class TestFunctionChainOp:
    def test_op_without_expr(self):
        proto = FunctionChainOp(op="noop", inputs=("score",), params={"enabled": True}).to_proto()

        assert proto.op == "noop"
        assert proto.inputs == ["score"]
        assert proto.params["enabled"].bool_value is True
        assert not proto.HasField("expr")

    def test_op_auto_populates_and_respects_explicit_input_data_types(self):
        expr = fn.num_combine(col('j["p"]', DataType.DOUBLE), 1)
        proto = FunctionChainOp(op="map", expr=expr, outputs=("foo",)).to_proto()
        assert [v.int64_value for v in proto.params["$input_data_types"].array_value.values] == [
            int(DataType.DOUBLE)
        ]

        explicit = FunctionChainOp(
            op="map",
            expr=expr,
            outputs=("foo",),
            params={"$input_data_types": [int(DataType.INT64)]},
        ).to_proto()
        assert [v.int64_value for v in explicit.params["$input_data_types"].array_value.values] == [
            int(DataType.INT64)
        ]

    @pytest.mark.parametrize(
        "call",
        [
            lambda: FunctionChainOp(op=""),
            lambda: FunctionChainOp(op="map", expr="bad"),
            lambda: FunctionChainOp(op="map", params=[]),
        ],
    )
    def test_bad_op(self, call):
        with pytest.raises(ParamError):
            call()


class TestFunctionChain:
    def test_properties(self):
        chain = FunctionChain(FunctionChainStage.L2_RERANK, name="props")

        assert chain.name == "props"
        assert chain.stage == FunctionChainStage.L2_RERANK
        assert chain.ops == ()

    def test_map_sort_limit_to_proto(self):
        chain = (
            FunctionChain(FunctionChainStage.L2_RERANK, name="c1")
            .map("freshness", fn.decay(col("ts"), function="linear", origin=100, scale=10))
            .map("$score", fn.num_combine(col("$score"), col("freshness"), mode="sum"))
            .sort(col("$score"), desc=True, tie_break_col=col("$id"))
            .limit(20, offset=2)
        )

        proto = chain.to_proto()
        assert proto.name == "c1"
        assert proto.stage == schema_pb2.FunctionChainStageL2Rerank
        assert [op.op for op in proto.ops] == ["map", "map", "sort", "limit"]
        assert proto.ops[0].outputs == ["freshness"]
        assert proto.ops[0].expr.name == "decay"
        assert proto.ops[2].inputs == ["$score", "$id"]
        assert proto.ops[2].params["column"].string_value == "$score"
        assert proto.ops[2].params["desc"].bool_value is True
        assert proto.ops[2].params["tie_break_col"].string_value == "$id"
        assert proto.ops[3].params["limit"].int64_value == 20
        assert proto.ops[3].params["offset"].int64_value == 2

    @pytest.mark.parametrize(
        "strategy, kwargs",
        [
            ("rrf", {}),
            ("weighted", {"weights": [0.4, 0.6]}),
            ("max", {}),
            ("sum", {}),
            ("avg", {}),
        ],
    )
    def test_merge_to_proto(self, strategy, kwargs):
        proto = FunctionChain(FunctionChainStage.L2_RERANK).merge(strategy, **kwargs).to_proto()

        assert proto.ops[0].op == "merge"
        assert proto.ops[0].params["strategy"].string_value == strategy
        if strategy == "rrf":
            assert proto.ops[0].params["k"].int64_value == 60
        else:
            assert proto.ops[0].params["norm_score"].bool_value is True

    @pytest.mark.parametrize(
        "call",
        [
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).merge("invalid"),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).merge("rrf", k=0),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).merge("rrf", weights=[1.0]),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).merge("weighted"),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).merge("weighted", weights=[True]),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).merge("max", weights=[1.0]),
        ],
    )
    def test_merge_defers_semantic_validation_to_server(self, call):
        proto = call().to_proto()
        assert proto.ops[0].op == "merge"

    def test_sort_with_string_columns(self):
        proto = (
            FunctionChain(FunctionChainStage.L2_RERANK).sort("score", tie_break_col="id").to_proto()
        )

        assert proto.ops[0].inputs == ["score", "id"]
        assert "$input_data_types" not in proto.ops[0].params

    def test_map_multi_output_and_input_data_types(self):
        chain = (
            FunctionChain(FunctionChainStage.L2_RERANK, name="typed_chain")
            .map(
                ["s1", "s2"],
                fn.py_udf(
                    col("$score"),
                    col('metadata["ctr"]', data_type=DataType.DOUBLE),
                    resource_name="multi_out_udf",
                ),
            )
            .map(
                "$score",
                fn.num_combine(
                    1.0,
                    col("s1"),
                    col('$meta["boost"]', data_type=DataType.INT64),
                    mode="sum",
                ),
            )
            .sort(col('metadata["rank"]', data_type=DataType.INT64), tie_break_col=col("$id"))
        )
        proto = chain.to_proto()

        assert list(proto.ops[0].outputs) == ["s1", "s2"]
        assert [
            v.int64_value for v in proto.ops[0].params["$input_data_types"].array_value.values
        ] == [int(DataType.NONE), int(DataType.DOUBLE)]

        # Literal arg (1.0) is excluded from $input_data_types, aligned with column refs only.
        assert [
            v.int64_value for v in proto.ops[1].params["$input_data_types"].array_value.values
        ] == [int(DataType.NONE), int(DataType.INT64)]

        assert [
            v.int64_value for v in proto.ops[2].params["$input_data_types"].array_value.values
        ] == [int(DataType.INT64), int(DataType.NONE)]

    @pytest.mark.parametrize(
        "call",
        [
            lambda: FunctionChain(999),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK, name=1),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).map(
                "", fn.round_decimal(col("$score"), decimal=3)
            ),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).map(
                [], fn.round_decimal(col("$score"), decimal=3)
            ),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).map(
                ["ok", ""], fn.round_decimal(col("$score"), decimal=3)
            ),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).map(
                ["a", "a"], fn.py_udf(col("text"), resource_name="udf")
            ),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).map("score", "bad"),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).sort("score", desc="yes"),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).sort(""),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).sort("score", tie_break_col=""),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).limit(0),
            lambda: FunctionChain(FunctionChainStage.L2_RERANK).limit(10, offset=-1),
        ],
    )
    def test_bad_chain(self, call):
        with pytest.raises(ParamError):
            call()

    def test_prepare_search_rejects_unspecified_stage(self):
        chain = FunctionChain(FunctionChainStage.UNSPECIFIED)
        with pytest.raises(ParamError, match="UNSPECIFIED"):
            _prepare_search(function_chains=[chain])

    @pytest.mark.parametrize(
        "stage",
        [
            FunctionChainStage.INGESTION,
            FunctionChainStage.PRE_PROCESS,
            FunctionChainStage.L0_RERANK,
            FunctionChainStage.L1_RERANK,
            FunctionChainStage.L2_RERANK,
            FunctionChainStage.POST_PROCESS,
        ],
    )
    def test_prepare_search_allows_all_specified_function_chain_stages(self, stage):
        chain = FunctionChain(stage)
        request = _prepare_search(function_chains=[chain])
        assert request.function_chains[0].stage == stage


class TestSearchIntegration:
    def test_prepare_search_with_function_chains(self):
        chain = FunctionChain(FunctionChainStage.L2_RERANK).map(
            "$score", fn.num_combine(col("$score"), col("ts"), mode="sum")
        )
        request = _prepare_search(function_chains=chain)
        assert len(request.function_chains) == 1
        assert request.function_chains[0].stage == schema_pb2.FunctionChainStageL2Rerank
        assert request.function_chains[0].ops[0].expr.name == "num_combine"

    def test_prepare_search_rejects_ranker_and_function_chains(self):
        chain = FunctionChain(FunctionChainStage.L2_RERANK)
        ranker = Function(
            name="rerank",
            function_type=FunctionType.RERANK,
            input_field_names=["text"],
            params={"provider": "mock"},
        )
        with pytest.raises(ParamError, match="function_chains and ranker"):
            _prepare_search(function_chains=[chain], ranker=ranker)

    def test_prepare_search_allows_empty_function_chains_with_ranker(self):
        ranker = Function(
            name="rerank",
            function_type=FunctionType.RERANK,
            input_field_names=["text"],
            params={"provider": "mock"},
        )

        request = _prepare_search(function_chains=[], ranker=ranker)

        assert len(request.function_chains) == 0
        assert len(request.function_score.functions) == 1
        assert request.function_score.functions[0].name == "rerank"

    @pytest.mark.parametrize("bad", [1, [object()], {"x": 1}])
    def test_prepare_search_rejects_bad_function_chains(self, bad):
        with pytest.raises(ParamError, match="function_chains"):
            _prepare_search(function_chains=bad)

    def test_prepare_hybrid_search_with_function_chain(self):
        sub_requests = [_prepare_search(), _prepare_search()]
        chain = FunctionChain(FunctionChainStage.L2_RERANK).merge("weighted", weights=[0.4, 0.6])

        request = Prepare.hybrid_search_request_with_ranker(
            "c", sub_requests, None, 10, function_chains=chain
        )

        assert len(request.function_chains) == 1
        assert request.function_chains[0].ops[0].op == "merge"
        assert not any(param.key == "strategy" for param in request.rank_params)

    def test_prepare_hybrid_search_with_weighted_rrf(self):
        chain = FunctionChain(FunctionChainStage.L2_RERANK).merge("rrf", k=80, weights=[0.7, 0.3])
        request = Prepare.hybrid_search_request_with_ranker(
            "c", [_prepare_search(), _prepare_search()], None, 10, function_chains=chain
        )
        request = type(request).FromString(request.SerializeToString())

        params = request.function_chains[0].ops[0].params
        assert params["strategy"].string_value == "rrf"
        assert params["k"].int64_value == 80
        assert [value.double_value for value in params["weights"].array_value.values] == [0.7, 0.3]
        assert "norm_score" not in params
        assert not request.HasField("function_score")
        assert not any(param.key in {"strategy", "params"} for param in request.rank_params)

    def test_prepare_hybrid_search_with_pre_and_post_process_chains(self):
        sub_requests = [_prepare_search(), _prepare_search()]
        chains = [
            FunctionChain(FunctionChainStage.PRE_PROCESS),
            FunctionChain(FunctionChainStage.L2_RERANK).merge("rrf"),
            FunctionChain(FunctionChainStage.POST_PROCESS),
        ]

        request = Prepare.hybrid_search_request_with_ranker(
            "c", sub_requests, None, 10, function_chains=chains
        )

        assert [chain.stage for chain in request.function_chains] == [
            schema_pb2.FunctionChainStagePreProcess,
            schema_pb2.FunctionChainStageL2Rerank,
            schema_pb2.FunctionChainStagePostProcess,
        ]

    def test_prepare_hybrid_search_rejects_ranker_and_function_chain(self):
        chain = FunctionChain(FunctionChainStage.L2_RERANK).merge("rrf")
        with pytest.raises(ParamError, match="function_chains and ranker"):
            Prepare.hybrid_search_request_with_ranker(
                "c", [_prepare_search()], RRFRanker(), 10, function_chains=chain
            )

    @pytest.mark.parametrize(
        "chain",
        [
            FunctionChain(FunctionChainStage.L2_RERANK).limit(2),
            FunctionChain(FunctionChainStage.L2_RERANK).limit(2).merge("rrf"),
            FunctionChain(FunctionChainStage.L2_RERANK).merge("rrf").merge("rrf"),
            FunctionChain(FunctionChainStage.L2_RERANK).merge("weighted", weights=[1.0]),
        ],
    )
    def test_prepare_hybrid_search_defers_merge_validation_to_server(self, chain):
        request = Prepare.hybrid_search_request_with_ranker(
            "c", [_prepare_search(), _prepare_search()], None, 10, function_chains=chain
        )

        assert len(request.function_chains) == 1

    @pytest.mark.parametrize(
        "chain, message",
        [
            (
                FunctionChain(FunctionChainStage.L1_RERANK).merge("rrf"),
                "is not supported",
            ),
            (
                [
                    FunctionChain(FunctionChainStage.L2_RERANK).merge("rrf"),
                    FunctionChain(FunctionChainStage.L2_RERANK).merge("rrf"),
                ],
                "exactly one L2_RERANK function chain",
            ),
            (
                FunctionChain(FunctionChainStage.POST_PROCESS),
                "exactly one L2_RERANK function chain",
            ),
        ],
    )
    def test_prepare_hybrid_search_rejects_invalid_chain(self, chain, message):
        with pytest.raises(ParamError, match=message):
            Prepare.hybrid_search_request_with_ranker(
                "c", [_prepare_search(), _prepare_search()], None, 10, function_chains=chain
            )
