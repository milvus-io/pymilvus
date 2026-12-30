import math
from typing import Any, List, Mapping, Optional, Sequence, Union

import numpy as np

from pymilvus.exceptions import ParamError

from .chain import ColumnRef, FunctionChainExpr

_NUM_COMBINE_MODES = {
    "multiply",
    "sum",
    "max",
    "min",
    "avg",
    "weighted",
    "weighted_avg",
    "first",
}
_NUM_COMBINE_NULL_POLICIES = {"propagate", "as_zero", "skip"}
_DECAY_FUNCTIONS = {"gauss", "exp", "linear"}
_XGBOOST_OUTPUTS = {"default", "raw"}
_INT64_MIN = -(1 << 63)
_INT64_MAX = (1 << 63) - 1
_MAX_FLOAT32 = float(np.finfo(np.float32).max)


def _is_numeric(value: Any) -> bool:
    return not isinstance(value, (bool, np.bool_)) and isinstance(
        value, (int, float, np.integer, np.floating)
    )


def _check_finite_number(value: Any, param_name: str) -> float:
    if not _is_numeric(value):
        raise ParamError(message=f"{param_name} must be numeric")
    try:
        fval = float(value)
    except OverflowError as err:
        raise ParamError(message=f"{param_name} is out of float range") from err
    if not math.isfinite(fval):
        raise ParamError(message=f"{param_name} must be finite")
    return fval


def _check_column_ref(value: Any, param_name: str) -> None:
    """Validate that a function argument is a column reference.

    Use this helper before building a function-chain expression that requires an
    input column. Callers should pass values created by ``col("field_name")``;
    raw strings are rejected so public helper functions can provide consistent
    error messages.

    Args:
        value: The value to validate.
        param_name: The argument name to include in the error message.

    Raises:
        ParamError: If ``value`` is not a ``ColumnRef`` created by ``col(...)``.
    """
    if not isinstance(value, ColumnRef):
        raise ParamError(message=f"{param_name} must be created by col(...)")


def num_combine(
    *inputs: Union[ColumnRef, int, float],
    mode: str = "sum",
    weights: Optional[Sequence[float]] = None,
    null_policy: Optional[str] = None,
    min_value: Optional[Union[int, float]] = None,
    max_value: Optional[Union[int, float]] = None,
) -> FunctionChainExpr:
    """Build a numeric combination expression for columns and optional numeric literals.

    Use this helper in ``FunctionChain.map`` when a function chain needs to
    combine multiple numeric values (columns and/or numeric literals), such as
    the current score and a freshness score, or clamp a single column.

    Supported ``mode`` values are:
        - ``"sum"``: Add all inputs.
        - ``"multiply"``: Multiply all inputs.
        - ``"max"``: Use the maximum input value.
        - ``"min"``: Use the minimum input value.
        - ``"avg"``: Use the average input value.
        - ``"weighted"``: Compute a weighted sum. ``weights`` is required and
          must contain one finite numeric value for each input.
        - ``"weighted_avg"``: Compute a weighted average over non-null inputs.
          ``weights`` is required and all weights must be finite and non-negative.
        - ``"first"``: Return the first non-null input in argument order.

    Supported ``null_policy`` values are ``"propagate"``, ``"as_zero"``, and
    ``"skip"``. When omitted, the server uses ``"skip"`` for ``"first"`` and
    ``"propagate"`` for other modes.

    Note:
        ``null_policy``, ``min_value``, ``max_value``, scalar literal inputs,
        and the ``"first"`` / ``"weighted_avg"`` modes require a Milvus server
        that supports them. Older servers (such as Milvus 3.0.x) reject literal
        inputs and new modes, but silently ignore ``null_policy``, ``min_value``,
        and ``max_value`` without applying them.

    Example:
        >>> from pymilvus.function_chain import FunctionChain, FunctionChainStage, col, fn
        >>> chain = (
        ...     FunctionChain(FunctionChainStage.L2_RERANK)
        ...     .map("quality", fn.num_combine(col("raw_quality"), min_value=0.0, max_value=1.0))
        ...     .map(
        ...         "blend",
        ...         fn.num_combine(
        ...             col("quality"),
        ...             col("freshness"),
        ...             mode="weighted_avg",
        ...             weights=[3.0, 1.0],
        ...             null_policy="skip",
        ...             max_value=0.9,
        ...         ),
        ...     )
        ...     .map("$score", fn.num_combine(col("blend"), 0.5, mode="first"))
        ... )

    Args:
        *inputs: Input columns created by ``col(...)`` and/or finite numeric
            literals. Must contain at least one ``ColumnRef``. At least two
            inputs are required unless ``min_value`` or ``max_value`` is set.
        mode: Combination strategy. Defaults to ``"sum"``.
        weights: Per-input weights. Required for ``mode="weighted"`` and
            ``mode="weighted_avg"``.
        null_policy: Optional null handling policy: ``"propagate"``,
            ``"as_zero"``, or ``"skip"``.
        min_value: Optional finite lower clamp bound.
        max_value: Optional finite upper clamp bound.

    Returns:
        A ``FunctionChainExpr`` that can be passed to ``FunctionChain.map``.

    Raises:
        ParamError: If arguments or parameters are invalid.
    """
    has_clamp = min_value is not None or max_value is not None
    min_inputs = 1 if has_clamp else 2
    if len(inputs) < min_inputs:
        if has_clamp:
            raise ParamError(message="fn.num_combine requires at least one input")
        raise ParamError(
            message=(
                "fn.num_combine requires at least two inputs "
                "(or one column when min_value/max_value is set)"
            )
        )

    has_column = False
    for value in inputs:
        if isinstance(value, ColumnRef):
            has_column = True
            continue
        if isinstance(value, (bool, np.bool_)):
            raise ParamError(
                message="fn.num_combine arguments must be col(...) or finite numeric literals"
            )
        if isinstance(value, (int, np.integer)):
            ival = int(value)
            if ival < _INT64_MIN or ival > _INT64_MAX:
                raise ParamError(message="fn.num_combine integer literal overflows int64")
            continue
        if isinstance(value, (float, np.floating)):
            if not math.isfinite(float(value)):
                raise ParamError(message="fn.num_combine numeric literals must be finite")
            continue
        raise ParamError(
            message="fn.num_combine arguments must be col(...) or finite numeric literals"
        )
    if not has_column:
        raise ParamError(message="fn.num_combine requires at least one column created by col(...)")

    if not isinstance(mode, str) or mode not in _NUM_COMBINE_MODES:
        raise ParamError(
            message=f"Unsupported num_combine mode: {mode}, expected one of {sorted(_NUM_COMBINE_MODES)}"
        )

    params: dict = {"mode": mode}
    requires_weights = mode in {"weighted", "weighted_avg"}
    if weights is not None:
        if not requires_weights:
            raise ParamError(
                message="num_combine weights can only be used with mode='weighted' or mode='weighted_avg'"
            )
        if not isinstance(weights, (list, tuple)) or len(weights) != len(inputs):
            raise ParamError(
                message="num_combine weights must be a list or tuple matching the input count"
            )
        normalized_weights: List[float] = []
        for weight in weights:
            fweight = _check_finite_number(weight, "num_combine weight")
            if mode == "weighted_avg" and fweight < 0:
                raise ParamError(
                    message="num_combine weights must be non-negative for mode='weighted_avg'"
                )
            normalized_weights.append(fweight)
        params["weights"] = normalized_weights
    elif requires_weights:
        raise ParamError(message=f"num_combine mode='{mode}' requires weights")

    if null_policy is not None:
        if not isinstance(null_policy, str) or null_policy not in _NUM_COMBINE_NULL_POLICIES:
            raise ParamError(
                message=(
                    f"Unsupported num_combine null_policy: {null_policy}, "
                    f"expected one of {sorted(_NUM_COMBINE_NULL_POLICIES)}"
                )
            )
        params["null_policy"] = null_policy

    min_f: Optional[float] = None
    max_f: Optional[float] = None
    if min_value is not None:
        min_f = _check_finite_number(min_value, "num_combine min_value")
        params["min_value"] = min_f
    if max_value is not None:
        max_f = _check_finite_number(max_value, "num_combine max_value")
        params["max_value"] = max_f
    if min_f is not None and max_f is not None and min_f > max_f:
        raise ParamError(message="num_combine min_value must be <= max_value")

    return FunctionChainExpr("num_combine", args=inputs, params=params)


def boost_score(
    *,
    weight: Union[int, float],
    filter: Optional[str] = None,
    random_score: Optional[Mapping[str, Any]] = None,
) -> FunctionChainExpr:
    """Build an L0 boost scoring expression with no public column arguments.

    Use this helper in an ``L0_RERANK`` chain to score candidates matching a
    filter expression with ``weight`` and/or deterministic ``random_score``.
    Non-matching rows produce ``NULL``; combine with ``col("$score")`` using
    ``fn.num_combine(..., null_policy="skip")`` to preserve original scores.

    Example:
        >>> from pymilvus.function_chain import FunctionChain, FunctionChainStage, col, fn
        >>> chain = (
        ...     FunctionChain(FunctionChainStage.L0_RERANK, name="promo_boost")
        ...     .map("boost", fn.boost_score(weight=2.0, filter='category == "featured"'))
        ...     .map(
        ...         "$score",
        ...         fn.num_combine(
        ...             col("$score"), col("boost"), mode="multiply", null_policy="skip"
        ...         ),
        ...     )
        ... )

    Args:
        weight: Finite Float32 boost weight applied to matching candidates.
        filter: Optional Milvus boolean filter expression string. When omitted,
            all candidates match.
        random_score: Optional mapping configuring deterministic random scoring.
            Supported keys are ``"field"`` (``str``) and ``"seed"`` (``int``).

    Returns:
        A ``FunctionChainExpr`` that can be passed to ``FunctionChain.map``.

    Raises:
        ParamError: If ``weight``, ``filter``, or ``random_score`` is invalid.
    """
    fweight = _check_finite_number(weight, "boost_score weight")
    if abs(fweight) > _MAX_FLOAT32:
        raise ParamError(message="boost_score weight must be a finite Float32 value")

    params: dict = {"weight": fweight}
    if filter is not None:
        if not isinstance(filter, str):
            raise ParamError(message="boost_score filter must be a string")
        params["filter"] = filter

    if random_score is not None:
        if not isinstance(random_score, Mapping):
            raise ParamError(message="boost_score random_score must be a mapping")
        validated_random: dict = {}
        for key, value in random_score.items():
            if key == "field":
                if not isinstance(value, str):
                    raise ParamError(message="boost_score random_score.field must be a string")
                validated_random[key] = value
            elif key == "seed":
                if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
                    raise ParamError(message="boost_score random_score.seed must be an integer")
                ival = int(value)
                if ival < _INT64_MIN or ival > _INT64_MAX:
                    raise ParamError(message="boost_score random_score.seed overflows int64")
                validated_random[key] = ival
            else:
                raise ParamError(message=f"Unknown boost_score random_score parameter: {key}")
        params["random_score"] = validated_random

    return FunctionChainExpr("boost_score", args=(), params=params)


def py_udf(
    *inputs: ColumnRef,
    resource_name: str,
    udf_params: Optional[Mapping[str, Any]] = None,
) -> FunctionChainExpr:
    """Build an expression that invokes a server-side Python UDF wheel resource.

    Supported in ``L2_RERANK`` and ``POST_PROCESS`` stages. Multi-output UDFs
    can be bound to multiple output columns via ``FunctionChain.map(["a", "b"], ...)``.

    Example:
        >>> from pymilvus.function_chain import FunctionChain, FunctionChainStage, col, fn
        >>> chain = FunctionChain(FunctionChainStage.L2_RERANK, name="custom_rerank").map(
        ...     "$score",
        ...     fn.py_udf(
        ...         col("$score"),
        ...         col("popularity"),
        ...         resource_name="my_rerank_udf",
        ...         udf_params={"alpha": 0.5},
        ...     ),
        ... )

    Args:
        *inputs: One or more input columns created by ``col(...)``.
        resource_name: Non-empty name of the Milvus FileResource pointing to the
            Python UDF wheel.
        udf_params: Optional mapping of typed parameters passed to the UDF.

    Returns:
        A ``FunctionChainExpr`` that can be passed to ``FunctionChain.map``.

    Raises:
        ParamError: If no input columns are provided, any input is not a
            ``ColumnRef``, ``resource_name`` is empty, or ``udf_params`` is not
            a mapping.
    """
    if not inputs:
        raise ParamError(message="fn.py_udf requires at least one input column")
    for value in inputs:
        _check_column_ref(value, "fn.py_udf argument")
    if not isinstance(resource_name, str) or not resource_name.strip():
        raise ParamError(message="py_udf resource_name must be a non-empty string")

    params: dict = {"resource_name": resource_name}
    if udf_params is not None:
        if not isinstance(udf_params, Mapping):
            raise ParamError(message="py_udf udf_params must be a mapping")
        params["udf_params"] = dict(udf_params)

    return FunctionChainExpr("py_udf", args=inputs, params=params)


def decay(
    value: ColumnRef,
    *,
    function: str,
    origin: Union[int, float],
    scale: Union[int, float],
    offset: Union[int, float] = 0,
    decay: float = 0.5,
) -> FunctionChainExpr:
    """Build a decay scoring expression for a numeric column.

    Use this helper in ``FunctionChain.map`` to turn a numeric value, such as a
    timestamp, distance, or popularity signal, into a score that decreases as
    the value moves away from ``origin``. The resulting expression can be mapped
    to an intermediate column and then combined with other scores.

    Supported decay functions are ``"gauss"``, ``"exp"``, and ``"linear"``.
    ``scale`` controls how quickly the score decays, ``offset`` defines a range
    around ``origin`` with no decay, and ``decay`` is the target score reached at
    ``scale``.

    Example:
        >>> from pymilvus.function_chain import FunctionChain, FunctionChainStage, col, fn
        >>> chain = (
        ...     FunctionChain(FunctionChainStage.L2_RERANK)
        ...     .map(
        ...         "freshness",
        ...         fn.decay(col("timestamp"), function="linear", origin=1700000000, scale=86400),
        ...     )
        ...     .map("$score", fn.num_combine(col("$score"), col("freshness"), mode="sum"))
        ... )

    Args:
        value: Input numeric column created by ``col(...)``.
        function: Decay function name: ``"gauss"``, ``"exp"``, or ``"linear"``.
        origin: Best or reference value where the decay score starts.
        scale: Distance from ``origin`` where the score reaches ``decay``.
        offset: Non-decaying distance around ``origin``. Defaults to ``0``.
        decay: Score value at ``scale``. Defaults to ``0.5``.

    Returns:
        A ``FunctionChainExpr`` that can be passed to ``FunctionChain.map``.

    Raises:
        ParamError: If ``value`` is not a ``ColumnRef``, ``function`` is
            unsupported, or any numeric parameter is not an int or float.
    """
    _check_column_ref(value, "fn.decay value")
    if not isinstance(function, str) or function not in _DECAY_FUNCTIONS:
        raise ParamError(
            message=f"Unsupported decay function: {function}, expected one of {sorted(_DECAY_FUNCTIONS)}"
        )
    for name, param in {
        "origin": origin,
        "scale": scale,
        "offset": offset,
        "decay": decay,
    }.items():
        if isinstance(param, bool) or not isinstance(param, (int, float)):
            raise ParamError(message=f"decay {name} must be numeric")

    return FunctionChainExpr(
        "decay",
        args=(value,),
        params={
            "function": function,
            "origin": origin,
            "scale": scale,
            "offset": offset,
            "decay": decay,
        },
    )


def round_decimal(value: ColumnRef, *, decimal: int) -> FunctionChainExpr:
    """Build an expression that rounds a numeric column to fixed decimals.

    Use this helper in ``FunctionChain.map`` when a function chain should round
    a floating-point score or feature before sorting, combining, or returning it.
    The number of decimal places must be between ``0`` and ``6``.

    Example:
        >>> from pymilvus.function_chain import FunctionChain, FunctionChainStage, col, fn
        >>> chain = FunctionChain(FunctionChainStage.L2_RERANK).map(
        ...     "rounded_score",
        ...     fn.round_decimal(col("$score"), decimal=3),
        ... )

    Args:
        value: Input numeric column created by ``col(...)``.
        decimal: Number of decimal places to keep. Must be an integer in
            ``[0, 6]``.

    Returns:
        A ``FunctionChainExpr`` that can be passed to ``FunctionChain.map``.

    Raises:
        ParamError: If ``value`` is not a ``ColumnRef`` or ``decimal`` is not an
            integer in ``[0, 6]``.
    """
    _check_column_ref(value, "fn.round_decimal value")
    if isinstance(decimal, bool) or not isinstance(decimal, int) or decimal < 0 or decimal > 6:
        raise ParamError(message="round_decimal decimal must be an integer in [0, 6]")
    return FunctionChainExpr("round_decimal", args=(value,), params={"decimal": decimal})


def xgboost(
    *features: ColumnRef,
    model_resource: str,
    output: str = "default",
) -> FunctionChainExpr:
    """Build an expression that scores feature columns with an XGBoost model.

    Use this helper in a function chain to evaluate an XGBoost model stored as
    a Milvus FileResource. Feature columns are positional: the order passed here
    is the feature order sent to XGBoost. The referenced model resource must
    point to a server-side UBJ XGBoost model.

    Example:
        >>> from pymilvus import FunctionChain, FunctionChainStage, MilvusClient
        >>> from pymilvus.function_chain import col, fn
        >>> client = MilvusClient("http://localhost:19530")
        >>> # Upload/register the UBJ model with client.add_file_resource(...)
        >>> # before referencing it as model_resource in fn.xgboost.
        >>> chain = FunctionChain(FunctionChainStage.L0_RERANK, name="xgb_rerank").map(
        ...     "$score",
        ...     fn.xgboost(
        ...         col("price"),
        ...         col("popularity"),
        ...         model_resource="xgb_ranker",
        ...         output="raw",
        ...     ),
        ... )
        >>> client.search(
        ...     collection_name="products",
        ...     data=[[0.1, 0.2, 0.3, 0.4]],
        ...     anns_field="embedding",
        ...     search_params={"metric_type": "L2"},
        ...     limit=100,
        ...     output_fields=["price", "popularity"],
        ...     function_chains=chain,
        ... )

    Args:
        *features: One or more feature columns created by ``col(...)``.
        model_resource: Name of the Milvus FileResource that contains the UBJ
            XGBoost model.
        output: Prediction output mode. ``"default"`` applies the model
            objective transform when supported; ``"raw"`` returns raw margin.

    Returns:
        A ``FunctionChainExpr`` that can be passed to ``FunctionChain.map``.

    Raises:
        ParamError: If no feature columns are provided, any feature is not a
            ``ColumnRef``, ``model_resource`` is empty or not a string, or
            ``output`` is not one of ``"default"`` or ``"raw"``.
    """
    if not features:
        raise ParamError(message="fn.xgboost requires at least one feature column")
    for value in features:
        _check_column_ref(value, "fn.xgboost feature")
    if not isinstance(model_resource, str) or not model_resource:
        raise ParamError(message="xgboost model_resource must be a non-empty string")
    if not isinstance(output, str) or output not in _XGBOOST_OUTPUTS:
        raise ParamError(
            message=f"Unsupported xgboost output: {output}, expected one of {sorted(_XGBOOST_OUTPUTS)}"
        )

    return FunctionChainExpr(
        "xgboost",
        args=features,
        params={"model_resource": model_resource, "output": output},
    )


def rerank_model(
    value: ColumnRef,
    *,
    queries: List[str],
    **provider_params,
) -> FunctionChainExpr:
    """Build an expression that reranks a column with an external rerank model.

    Use this helper in ``FunctionChain.map`` when a rerank stage should call a
    model provider using one input column, such as a document text field. Pass
    the search queries through ``queries`` and pass provider-specific options as
    keyword arguments. Provider options are forwarded as expression parameters.

    Example:
        >>> from pymilvus.function_chain import FunctionChain, FunctionChainStage, col, fn
        >>> chain = FunctionChain(FunctionChainStage.L2_RERANK).map(
        ...     "$score",
        ...     fn.rerank_model(
        ...         col("text"),
        ...         queries=["how to use Milvus function chains"],
        ...         provider="voyageai",
        ...         model="rerank-lite-1",
        ...         truncation=True,
        ...     ),
        ... )

    Args:
        value: Input column created by ``col(...)``. This is typically a text
            field used by the rerank provider.
        queries: Non-empty list of query strings to score against ``value``.
        **provider_params: Provider-specific parameters, such as ``provider``,
            ``model``, ``top_k``, or other options supported by the service.

    Returns:
        A ``FunctionChainExpr`` that can be passed to ``FunctionChain.map``.

    Raises:
        ParamError: If ``value`` is not a ``ColumnRef`` or ``queries`` is not a
            non-empty list of non-empty strings.
    """
    _check_column_ref(value, "fn.rerank_model value")
    if (
        not isinstance(queries, list)
        or not queries
        or not all(isinstance(query, str) and query for query in queries)
    ):
        raise ParamError(message="rerank_model queries must be a non-empty list of strings")
    params = {"queries": queries}
    params.update(provider_params)
    return FunctionChainExpr("rerank_model", args=(value,), params=params)
