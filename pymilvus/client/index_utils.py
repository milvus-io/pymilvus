from typing import Any, Mapping, Sequence, Tuple

from pymilvus.exceptions import AmbiguousIndexName, ExceptionsMessage

from .constants import INDEX_NAME
from .types import IndexState


def _get_str_attr(obj: Any, name: str) -> str:
    val = getattr(obj, name, None)
    return val if isinstance(val, str) else ""


def extract_created_index_name(status: Any) -> str:
    """Extract server-resolved index_name from CreateIndex Status.extra_info."""
    extra_info = getattr(status, "extra_info", None)
    if isinstance(extra_info, Mapping) or hasattr(extra_info, "get"):
        val = extra_info.get(INDEX_NAME)
        if isinstance(val, str):
            return val
    return ""


def _aggregate_index_states(targets: Sequence[Any]) -> Tuple[int, str]:
    all_finished = True
    for desc in targets:
        state = desc.state
        if state == IndexState.Failed:
            return state, desc.index_state_fail_reason
        if state != IndexState.Finished:
            all_finished = False
    if all_finished:
        return IndexState.Finished, ""
    if len(targets) == 1:
        return targets[0].state, targets[0].index_state_fail_reason
    return IndexState.InProgress, ""


def resolve_index_state(
    index_descriptions: Sequence[Any],
    index_name: str = "",
    field_name: str = "",
) -> Tuple[int, str]:
    """Resolve (IndexState, fail_reason) from DescribeIndex index_descriptions.

    When ``index_name`` is populated (explicitly by the caller or via CreateIndex
    ``Status.extra_info["index_name"]``), waits strictly for that exact index.

    IMPORTANT: Do NOT add server default index naming rules, build-parameter
    matching heuristics, or client-side JSON/dynamic field path parsers in the
    SDK; naming and schema-aware field filtering are owned solely by the server.

    Fallback behavior for older servers that omit ``Status.extra_info["index_name"]``
    on an unnamed ``create_index``: waits until every index with exact
    ``desc.field_name == field_name`` reaches ``Finished`` and fails if any
    matching index is ``Failed`` (so a pre-existing unrelated ``Failed`` or
    in-progress index on the same field can fail or delay the fallback wait). If
    no description matches ``field_name`` (for example, a dynamic ``$meta`` path
    index on an older server where the server reports the key name rather than
    ``$meta``), returns ``IndexState.Unissued`` and polling continues until the
    caller's ``timeout`` expires.
    """
    if index_name:
        exact = [d for d in index_descriptions if _get_str_attr(d, "index_name") == index_name]
        if exact:
            return _aggregate_index_states(exact)

        if len(index_descriptions) == 1:
            desc = index_descriptions[0]
            desc_name = _get_str_attr(desc, "index_name")
            if desc_name and desc_name != index_name:
                return IndexState.Unissued, ""
            return desc.state, desc.index_state_fail_reason

        if len(index_descriptions) == 0:
            return IndexState.Unissued, ""

        # Multiple descriptions without an exact index_name match.
        # If any description carries an explicit string index_name, our target
        # index simply has not appeared in DescribeIndex yet.
        has_named_descs = any(bool(_get_str_attr(d, "index_name")) for d in index_descriptions)
        if field_name:
            if has_named_descs:
                return IndexState.Unissued, ""
            targets = [
                d for d in index_descriptions if _get_str_attr(d, "field_name") == field_name
            ]
            if targets:
                return _aggregate_index_states(targets)
            return IndexState.Unissued, ""

        raise AmbiguousIndexName(message=ExceptionsMessage.AmbiguousIndexName)

    if field_name:
        targets = [d for d in index_descriptions if _get_str_attr(d, "field_name") == field_name]
        if not targets:
            return IndexState.Unissued, ""
        return _aggregate_index_states(targets)

    if len(index_descriptions) == 1:
        desc = index_descriptions[0]
        return desc.state, desc.index_state_fail_reason

    raise AmbiguousIndexName(message=ExceptionsMessage.AmbiguousIndexName)
