import json
import logging
import time
from dataclasses import asdict, dataclass, field
from enum import Enum, IntEnum
from typing import Any, ClassVar, Dict, List, Optional, TypeVar, Union

import numpy as np

from pymilvus.exceptions import (
    AutoIDException,
    ExceptionsMessage,
    InvalidConsistencyLevel,
)
from pymilvus.grpc_gen import common_pb2, rg_pb2, schema_pb2
from pymilvus.grpc_gen import milvus_pb2 as milvus_types

Status = TypeVar("Status")
ConsistencyLevel = common_pb2.ConsistencyLevel

logger = logging.getLogger(__name__)

ALWAYS_KEEP_ZERO_KEYS = frozenset(
    {"scanned_remote_bytes", "scanned_total_bytes", "cache_hit_ratio"}
)


# OmitZeroDict: ignore the key-value pairs with value as 0 when printing
class OmitZeroDict(dict):
    def omit_zero_len(self):
        return len({k: v for k, v in self.items() if v or k in ALWAYS_KEEP_ZERO_KEYS})

    # keep zero for specific keys, omit other zero values
    def __str__(self):
        return str({k: v for k, v in self.items() if v or k in ALWAYS_KEEP_ZERO_KEYS})

    # no filter
    def __repr__(self):
        return str(dict(self))


class Status:
    """
    :attribute code: int (optional) default as ok

    :attribute message: str (optional) current status message
    """

    SUCCESS = 0
    UNEXPECTED_ERROR = 1
    CONNECT_FAILED = 2
    PERMISSION_DENIED = 3
    COLLECTION_NOT_EXISTS = 4
    ILLEGAL_ARGUMENT = 5
    ILLEGAL_RANGE = 6
    ILLEGAL_DIMENSION = 7
    # TODO in new error code, 8 is for RATE_LIMIT, 9 for FORCE_DENY
    ILLEGAL_INDEX_TYPE = 8
    ILLEGAL_COLLECTION_NAME = 9
    ILLEGAL_TOPK = 10
    ILLEGAL_ROWRECORD = 11
    ILLEGAL_VECTOR_ID = 12
    ILLEGAL_SEARCH_RESULT = 13
    FILE_NOT_FOUND = 14
    META_FAILED = 15
    CACHE_FAILED = 16
    CANNOT_CREATE_FOLDER = 17
    CANNOT_CREATE_FILE = 18
    CANNOT_DELETE_FOLDER = 19
    CANNOT_DELETE_FILE = 20
    BUILD_INDEX_ERROR = 21
    ILLEGAL_NLIST = 22
    ILLEGAL_METRIC_TYPE = 23
    OUT_OF_MEMORY = 24
    INDEX_NOT_EXIST = 25
    EMPTY_COLLECTION = 26

    def __init__(self, code: int = SUCCESS, message: str = "Success") -> None:
        self.code = code
        self.message = message

    def __repr__(self) -> str:
        attr_list = [f"{key}={value}" for key, value in self.__dict__.items()]
        return f"{self.__class__.__name__}({', '.join(attr_list)})"

    def __eq__(self, other: Union[int, Status]):
        """Make Status comparable with self by code"""
        if isinstance(other, int):
            return self.code == other

        return isinstance(other, self.__class__) and self.code == other.code

    def OK(self):
        return self.code == Status.SUCCESS


class DataType(IntEnum):
    """
    String of DataType is str of its value, e.g.: str(DataType.BOOL) == "1"
    """

    NONE = 0  # schema_pb2.None, this is an invalid representation in python
    BOOL = schema_pb2.Bool
    INT8 = schema_pb2.Int8
    INT16 = schema_pb2.Int16
    INT32 = schema_pb2.Int32
    INT64 = schema_pb2.Int64

    FLOAT = schema_pb2.Float
    DOUBLE = schema_pb2.Double

    STRING = schema_pb2.String
    VARCHAR = schema_pb2.VarChar
    TEXT = schema_pb2.Text
    ARRAY = schema_pb2.Array
    JSON = schema_pb2.JSON
    GEOMETRY = schema_pb2.Geometry
    TIMESTAMPTZ = schema_pb2.Timestamptz

    BINARY_VECTOR = schema_pb2.BinaryVector
    FLOAT_VECTOR = schema_pb2.FloatVector
    FLOAT16_VECTOR = schema_pb2.Float16Vector
    BFLOAT16_VECTOR = schema_pb2.BFloat16Vector
    SPARSE_FLOAT_VECTOR = schema_pb2.SparseFloatVector
    INT8_VECTOR = schema_pb2.Int8Vector

    STRUCT = schema_pb2.Struct

    # Internal use only - not exposed to users
    _ARRAY_OF_VECTOR = schema_pb2.ArrayOfVector
    _ARRAY_OF_STRUCT = schema_pb2.ArrayOfStruct

    UNKNOWN = 999

    def __str__(self) -> str:
        return str(self.value)


class _ProtoIntEnum(IntEnum):
    @classmethod
    def _missing_(cls, value: object):
        if isinstance(value, int) and not isinstance(value, bool):
            return cls._value2member_map_[0]
        return None

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self._name_}>"

    def __str__(self) -> str:
        return self._name_


class CompactionType(_ProtoIntEnum):
    UndefinedCompaction = common_pb2.CompactionTypeUndefined
    MergeCompaction = common_pb2.CompactionTypeMerge
    MixCompaction = common_pb2.CompactionTypeMix
    SingleCompaction = common_pb2.CompactionTypeSingle
    MinorCompaction = common_pb2.CompactionTypeMinor
    MajorCompaction = common_pb2.CompactionTypeMajor
    Level0DeleteCompaction = common_pb2.CompactionTypeLevel0Delete
    ClusteringCompaction = common_pb2.CompactionTypeClustering
    SortCompaction = common_pb2.CompactionTypeSort
    PartitionKeySortCompaction = common_pb2.CompactionTypePartitionKeySort
    ClusteringPartitionKeySortCompaction = common_pb2.CompactionTypeClusteringPartitionKeySort
    BumpSchemaVersionCompaction = common_pb2.CompactionTypeBumpSchemaVersion


class CompactionTaskState(_ProtoIntEnum):
    Unknown = common_pb2.CompactionTaskStateUnknown
    Executing = common_pb2.CompactionTaskStateExecuting
    Pipelining = common_pb2.CompactionTaskStatePipelining
    Completed = common_pb2.CompactionTaskStateCompleted
    Failed = common_pb2.CompactionTaskStateFailed
    Timeout = common_pb2.CompactionTaskStateTimeout
    Analyzing = common_pb2.CompactionTaskStateAnalyzing
    Indexing = common_pb2.CompactionTaskStateIndexing
    Cleaned = common_pb2.CompactionTaskStateCleaned
    MetaSaved = common_pb2.CompactionTaskStateMetaSaved
    Statistic = common_pb2.CompactionTaskStateStatistic


class SegmentState(_ProtoIntEnum):
    SegmentStateNone = common_pb2.SegmentStateNone
    NotExist = common_pb2.NotExist
    Growing = common_pb2.Growing
    Sealed = common_pb2.Sealed
    Flushed = common_pb2.Flushed
    Flushing = common_pb2.Flushing
    Dropped = common_pb2.Dropped
    Importing = common_pb2.Importing


_DEFAULT_RETAINED_SEGMENT_STATES = (
    SegmentState.Growing,
    SegmentState.Sealed,
    SegmentState.Flushing,
    SegmentState.Flushed,
    SegmentState.Importing,
    SegmentState.Dropped,
)


class FunctionType(IntEnum):
    UNKNOWN = 0
    BM25 = 1
    TEXTEMBEDDING = 2
    RERANK = 3
    MINHASH = 4


class HighlightType(IntEnum):
    LEXICAL = 0
    SEMANTIC = 1


class RangeType(IntEnum):
    LT = 0  # less than
    LTE = 1  # less than or equal
    EQ = 2  # equal
    GT = 3  # greater than
    GTE = 4  # greater than or equal
    NE = 5  # not equal


class IndexType(IntEnum):
    INVALID = 0
    FLAT = 1
    IVFLAT = 2
    IVF_SQ8 = 3
    RNSG = 4
    IVF_SQ8H = 5
    IVF_PQ = 6
    HNSW = 11
    ANNOY = 12

    # alternative name
    IVF_FLAT = IVFLAT
    IVF_SQ8_H = IVF_SQ8H

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self._name_}>"

    def __str__(self) -> str:
        return self._name_


class MetricType(IntEnum):
    INVALID = 0
    L2 = 1
    IP = 2
    # Only supported for byte vectors
    HAMMING = 3
    JACCARD = 4
    TANIMOTO = 5
    SUBSTRUCTURE = 6
    SUPERSTRUCTURE = 7

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self._name_}>"

    def __str__(self) -> str:
        return self._name_


class IndexState(IntEnum):
    IndexStateNone = 0
    Unissued = 1
    InProgress = 2
    Finished = 3
    Failed = 4
    Deleted = 5


class PlaceholderType(IntEnum):
    NoneType = 0
    BinaryVector = 100
    FloatVector = 101
    FLOAT16_VECTOR = 102
    BFLOAT16_VECTOR = 103
    SparseFloatVector = 104
    Int8Vector = 105
    VARCHAR = 21

    EmbListBinaryVector = 300
    EmbListFloatVector = 301
    EmbListFloat16Vector = 302
    EmbListBFloat16Vector = 303
    EmbListSparseFloatVector = 304
    EmbListInt8Vector = 305


class State(IntEnum):
    """
    UndefiedState:  Unknown
    Executing:      indicating this compaction has undone plans.
    Completed:      indicating all the plans of this compaction are done,
                    no matter successful or not.
    """

    UndefiedState = 0
    Executing = 1
    Completed = 2

    @staticmethod
    def new(s: int):
        if s == State.Executing:
            return State.Executing
        if s == State.Completed:
            return State.Completed
        return State.UndefiedState

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self._name_}>"

    def __str__(self) -> str:
        return self._name_


class LoadState(IntEnum):
    """
    NotExist: collection or partition isn't existed
    NotLoad:  collection or partition isn't loaded
    Loading:  collection or partition is loading
    Loaded:   collection or partition is loaded
    """

    NotExist = 0
    NotLoad = 1
    Loading = 2
    Loaded = 3

    def __repr__(self) -> str:
        return f"<{self.__class__.__name__}: {self._name_}>"

    def __str__(self) -> str:
        return self._name_


class CompactionState:
    """
    in_executing: number of plans in executing
    in_timeout:   number of plans failed of timeout
    completed:    number of plans successfully completed
    """

    def __init__(
        self,
        compaction_id: int,
        state: State,
        in_executing: int,
        in_timeout: int,
        completed: int,
    ) -> None:
        self.compaction_id = compaction_id
        self.state = state
        self.in_executing = in_executing
        self.in_timeout = in_timeout
        self.completed = completed

    @property
    def state_name(self):
        return self.state.name

    def __repr__(self) -> str:
        return f"""
CompactionState
 - compaction id: {self.compaction_id}
 - State: {self.state.name}
 - executing plan number: {self.in_executing}
 - timeout plan number: {self.in_timeout}
 - complete plan number: {self.completed}
"""


class Plan:
    def __init__(
        self,
        sources: list,
        target: int,
        *,
        plan_id: int = 0,
        trigger_id: int = 0,
        collection_id: int = 0,
        partition_id: int = 0,
        channel: str = "",
        compaction_type: CompactionType = CompactionType.UndefinedCompaction,
        state: CompactionTaskState = CompactionTaskState.Unknown,
        failure_reason: str = "",
        targets: Optional[List[int]] = None,
    ) -> None:
        self.sources = sources
        self.target = target
        self.plan_id = plan_id
        self.task_id = plan_id
        self.trigger_id = trigger_id
        self.collection_id = collection_id
        self.partition_id = partition_id
        self.channel = channel
        self.compaction_type = CompactionType(compaction_type)
        self.state = CompactionTaskState(state)
        self.failure_reason = failure_reason
        self.targets = list(targets) if targets is not None else ([target] if target > 0 else [])

    def __repr__(self) -> str:
        return f"""
Plan:
 - plan id: {self.plan_id}
 - trigger id: {self.trigger_id}
 - type: {self.compaction_type}
 - state: {self.state}
 - sources: {self.sources}
 - targets: {self.targets}
"""


class CompactionPlans:
    def __init__(self, compaction_id: int, state: int, collection_name: str = "") -> None:
        self.compaction_id = compaction_id
        self.collection_name = collection_name
        self.state = State.new(state)
        self.plans = []

    def __repr__(self) -> str:
        return f"""
Compaction Plans:
 - compaction id: {self.compaction_id}
 - collection name: {self.collection_name}
 - state: {self.state.name}
 - plans: {self.plans}
  """


def parse_compaction_plans(
    response: milvus_types.GetCompactionPlansResponse,
    compaction_id: int = 0,
    collection_name: str = "",
) -> CompactionPlans:
    plans = CompactionPlans(compaction_id, response.state, collection_name=collection_name)
    plans.plans = [
        Plan(
            list(merge.sources),
            merge.target,
            plan_id=merge.plan_id,
            trigger_id=merge.trigger_id,
            collection_id=merge.collection_id,
            partition_id=merge.partition_id,
            channel=merge.channel,
            compaction_type=CompactionType(merge.type),
            state=CompactionTaskState(merge.state),
            failure_reason=merge.failure_reason,
            targets=list(merge.targets) or None,
        )
        for merge in response.mergeInfos
    ]
    return plans


def cmp_consistency_level(l1: Union[str, int], l2: Union[str, int]):
    if isinstance(l1, str):
        try:
            l1 = ConsistencyLevel.Value(l1)
        except ValueError:
            return False

    if isinstance(l2, str):
        try:
            l2 = ConsistencyLevel.Value(l2)
        except ValueError:
            return False

    if isinstance(l1, int) and l1 not in ConsistencyLevel.values():
        return False

    if isinstance(l2, int) and l2 not in ConsistencyLevel.values():
        return False

    return l1 == l2


def get_consistency_level(consistency_level: Union[str, int]):
    if isinstance(consistency_level, int):
        if consistency_level in ConsistencyLevel.values():
            return consistency_level
        raise InvalidConsistencyLevel(message=f"invalid consistency level: {consistency_level}")
    if isinstance(consistency_level, str):
        try:
            return ConsistencyLevel.Value(consistency_level)
        except ValueError as e:
            raise InvalidConsistencyLevel(
                message=f"invalid consistency level: {consistency_level}"
            ) from e
    raise InvalidConsistencyLevel(message="invalid consistency level")


class Shard:
    def __init__(self, channel_name: str, shard_nodes: list, shard_leader: int) -> None:
        self._channel_name = channel_name
        self._shard_nodes = set(shard_nodes)
        self._shard_leader = shard_leader

    def __repr__(self) -> str:
        return (
            f"Shard: <channel_name:{self.channel_name}>, "
            f"<shard_leader:{self.shard_leader}>, <shard_nodes:{self.shard_nodes}>"
        )

    @property
    def channel_name(self) -> str:
        return self._channel_name

    @property
    def shard_nodes(self):
        return self._shard_nodes

    @property
    def shard_leader(self) -> int:
        return self._shard_leader


class Group:
    """
    This class represents replica info in orm format api, which is deprecated in milvus client api.
    use `ReplicaInfo` instead.
    """

    def __init__(
        self,
        group_id: int,
        shards: List[str],
        group_nodes: List[tuple],
        resource_group: str,
        num_outbound_node: dict,
    ) -> None:
        self._id = group_id
        self._shards = shards
        self._group_nodes = tuple(group_nodes)
        self._resource_group = resource_group
        self._num_outbound_node = num_outbound_node

    def __repr__(self) -> str:
        return (
            f"Group: <group_id:{self.id}>, <group_nodes:{self.group_nodes}>, "
            f"<shards:{self.shards}>, <resource_group: {self.resource_group}>, "
            f"<num_outbound_node: {self.num_outbound_node}>"
        )

    @property
    def id(self):
        return self._id

    @property
    def group_nodes(self):
        return self._group_nodes

    @property
    def shards(self):
        return self._shards

    @property
    def resource_group(self):
        return self._resource_group

    @property
    def num_outbound_node(self):
        return self._num_outbound_node


class Replica:
    """
    This class represents replica info list in orm format api,
    which is deprecated in milvus client api.
    use `List[ReplicaInfo]` instead.

    Replica groups:
        - Group: <group_id:2>, <group_nodes:(1, 2, 3)>,
            <shards:[Shard: <shard_id:10>,
                <channel_name:channel-1>,
                <shard_leader:1>,
                <shard_nodes:(1, 2, 3)>]>
        - Group: <group_id:2>, <group_nodes:(1, 2, 3)>,
            <shards:[Shard:
                <shard_id:10>,
                <channel_name:channel-1>,
                <shard_leader:1>,
                <shard_nodes:(1, 2, 3)>]>
    """

    def __init__(self, groups: list) -> None:
        self._groups = groups

    def __repr__(self) -> str:
        s = "Replica groups:"
        for g in self.groups:
            s += f"\n- {g}"
        return s

    @property
    def groups(self):
        return self._groups


class ReplicaInfo:
    def __init__(
        self,
        replica_id: int,
        shards: List[str],
        nodes: List[tuple],
        resource_group: str,
        num_outbound_node: dict,
    ) -> None:
        self._id = replica_id
        self._shards = shards
        self._nodes = tuple(nodes)
        self._resource_group = resource_group
        self._num_outbound_node = num_outbound_node

    def __repr__(self) -> str:
        return (
            f"ReplicaInfo: <id:{self.id}>, <nodes:{self.group_nodes}>, "
            f"<shards:{self.shards}>, <resource_group: {self.resource_group}>, "
            f"<num_outbound_node: {self.num_outbound_node}>"
        )

    @property
    def id(self):
        return self._id

    @property
    def group_nodes(self):
        return self._nodes

    @property
    def shards(self):
        return self._shards

    @property
    def resource_group(self):
        return self._resource_group

    @property
    def num_outbound_node(self):
        return self._num_outbound_node


class BulkInsertState:
    """enum states of bulk insert task"""

    ImportPending = 0
    ImportFailed = 1
    ImportStarted = 2
    ImportPersisted = 5
    ImportCompleted = 6
    ImportFailedAndCleaned = 7
    ImportUnknownState = 100

    """pre-defined keys of bulk insert task info"""
    FAILED_REASON = "failed_reason"
    IMPORT_FILES = "files"
    IMPORT_COLLECTION = "collection"
    IMPORT_PARTITION = "partition"
    IMPORT_PROGRESS = "progress_percent"

    """
    Bulk insert state example:
        - taskID    : 44353845454358,
        - state     : "BulkLoadPersisted",
        - row_count : 1000,
        - infos     : {"files": "rows.json",
                       "collection": "c1",
                       "partition": "",
                       "failed_reason": ""},
        - id_list   : [44353845455401, 44353845456401]
        - create_ts : 1661398759,
    """

    state_2_state: ClassVar[Dict] = {
        common_pb2.ImportPending: ImportPending,
        common_pb2.ImportFailed: ImportFailed,
        common_pb2.ImportStarted: ImportStarted,
        common_pb2.ImportPersisted: ImportPersisted,
        common_pb2.ImportCompleted: ImportCompleted,
        common_pb2.ImportFailedAndCleaned: ImportFailedAndCleaned,
    }

    state_2_name: ClassVar[Dict] = {
        ImportPending: "Pending",
        ImportFailed: "Failed",
        ImportStarted: "Started",
        ImportPersisted: "Persisted",
        ImportCompleted: "Completed",
        ImportFailedAndCleaned: "Failed and cleaned",
        ImportUnknownState: "Unknown",
    }

    def __init__(
        self,
        task_id: int,
        state: State,
        row_count: int,
        id_ranges: list,
        infos: Dict,
        create_ts: int,
    ):
        self._task_id = task_id
        self._state = state
        self._row_count = row_count
        self._id_ranges = id_ranges
        self._create_ts = create_ts

        self._infos = {kv.key: kv.value for kv in infos}

    def __repr__(self) -> str:
        fmt = """<Bulk insert state:
    - taskID          : {},
    - state           : {},
    - row_count       : {},
    - infos           : {},
    - id_ranges       : {},
    - create_ts       : {}
>"""
        return fmt.format(
            self._task_id,
            self.state_name,
            self.row_count,
            self.infos,
            self.id_ranges,
            self.create_time_str,
        )

    @property
    def task_id(self):
        """
        Return unique id of this task.
        """
        return self._task_id

    @property
    def row_count(self):
        """
        If the task is finished, this value is the number of rows imported.
        If the task is not finished, this value is the number of rows parsed.
        """
        return self._row_count

    @property
    def state(self):
        return self.state_2_state.get(self._state, BulkInsertState.ImportUnknownState)

    @property
    def state_name(self) -> str:
        return self.state_2_name.get(self._state, "unknown state")

    @property
    def id_ranges(self):
        """
        auto generated id ranges if the primary key is auto generated

        the id list of response is id ranges
        for example, if the response return [1, 100, 200, 250]
        the full id list should be [1, 2, 3 ... , 99, 100, 200, 201, 202 ... , 249, 250]
        """
        return self._id_ranges

    @property
    def ids(self):
        """
        auto generated ids if the primary key is auto generated

        the id list of response is id ranges
        for example, if the response return [1, 100, 200, 250], the id ranges: [1,100),[200,250)
        the full id list should be [1, 2, 3 ... , 99, 200, 201, 202 ... , 249]
        """

        if len(self._id_ranges) % 2 != 0:
            raise AutoIDException(message=ExceptionsMessage.AutoIDIllegalRanges)

        ids = []
        for i in range(int(len(self._id_ranges) / 2)):
            begin = self._id_ranges[i * 2]
            end = self._id_ranges[i * 2 + 1]
            for j in range(begin, end):
                ids.append(j)

        return ids

    @property
    def infos(self):
        """more informations about the task, progress percentage, file path, failed reason, etc."""
        return self._infos

    @property
    def failed_reason(self):
        """failed reason of the bulk insert task."""
        return self._infos.get(BulkInsertState.FAILED_REASON, "")

    @property
    def files(self):
        """data files of the bulk insert task."""
        return self._infos.get(BulkInsertState.IMPORT_FILES, "")

    @property
    def collection_name(self):
        """target collection's name of the bulk insert task."""
        return self._infos.get(BulkInsertState.IMPORT_COLLECTION, "")

    @property
    def partition_name(self):
        """target partition's name of the bulk insert task."""
        return self._infos.get(BulkInsertState.IMPORT_PARTITION, "")

    @property
    def create_timestamp(self):
        """the integer timestamp when this task is created."""
        return self._create_ts

    @property
    def create_time_str(self):
        """A readable string converted from the timestamp when this task is created."""
        ts = time.localtime(self._create_ts)
        return time.strftime("%Y-%m-%d %H:%M:%S", ts)

    @property
    def progress(self):
        """working progress percent value."""
        percent = self._infos.get(BulkInsertState.IMPORT_PROGRESS, "0")
        return int(percent)


class GrantItem:
    def __init__(self, entity: Any) -> None:
        self._object = entity.object.name
        self._object_name = entity.object_name
        self._db_name = entity.db_name
        self._role_name = entity.role.name
        self._grantor_name = entity.grantor.user.name
        self._privilege = entity.grantor.privilege.name

    def __repr__(self) -> str:
        return (
            f"GrantItem: <object:{self.object}>, <object_name:{self.object_name}>, "
            f"<db_name:{self.db_name}>, "
            f"<role_name:{self.role_name}>, <grantor_name:{self.grantor_name}>, "
            f"<privilege:{self.privilege}>"
        )

    @property
    def object(self):
        return self._object

    @property
    def object_name(self):
        return self._object_name

    @property
    def db_name(self):
        return self._db_name

    @property
    def role_name(self):
        return self._role_name

    @property
    def grantor_name(self):
        return self._grantor_name

    @property
    def privilege(self):
        return self._privilege

    def __iter__(self):
        yield "object_type", self.object
        yield "object_name", self.object_name
        if self.db_name:
            yield "db_name", self.db_name

        yield "role_name", self.role_name
        yield "privilege", self.privilege
        if self.grantor_name:
            yield "grantor_name", self.grantor_name


class GrantInfo:
    """
    GrantInfo groups:
    - GrantItem: <object:Collection>, <object_name:foo>, <role_name:x>,
        <grantor_name:root>, <privilege:Load>
    - GrantItem: <object:Global>, <object_name:*>, <role_name:x>,
        <grantor_name:root>, <privilege:CreateCollection>
    """

    def __init__(self, entities: List[milvus_types.RoleEntity]) -> None:
        groups = []
        for entity in entities:
            if isinstance(entity, milvus_types.GrantEntity):
                groups.append(GrantItem(entity))

        self._groups = groups

    def __repr__(self) -> str:
        s = "GrantInfo groups:"
        for g in self.groups:
            s += f"\n- {g}"
        return s

    @property
    def groups(self):
        return self._groups


class PrivilegeGroupItem:
    def __init__(self, privilege_group: str, privileges: List[milvus_types.PrivilegeEntity]):
        self._privilege_group = privilege_group
        privielges = []
        for privilege in privileges:
            if isinstance(privilege, milvus_types.PrivilegeEntity):
                privielges.append(privilege.name)
        self._privileges = tuple(privielges)

    def __repr__(self) -> str:
        return f"PrivilegeGroupItem: <privilege_group:{self.privilege_group}>, <privileges:{self.privileges}>"

    @property
    def privilege_group(self):
        return self._privilege_group

    @property
    def privileges(self):
        return self._privileges


class PrivilegeGroupInfo:
    """
    PrivilegeGroupInfo groups:
    - PrivilegeGroupItem: <privilege_group:group>, <privileges:('Load', 'CreateCollection')>
    """

    def __init__(self, results: List[milvus_types.PrivilegeGroupInfo]) -> None:
        groups = []
        for result in results:
            if isinstance(result, milvus_types.PrivilegeGroupInfo):
                groups.append(PrivilegeGroupItem(result.group_name, result.privileges))
        self._groups = groups

    def __repr__(self) -> str:
        s = "PrivilegeGroupInfo groups:"
        for g in self.groups:
            s += f"\n- {g}"
        return s

    @property
    def groups(self):
        return self._groups


class UserItem:
    def __init__(
        self, username: str, entities: List[milvus_types.RoleEntity], description: str = ""
    ) -> None:
        self._username = username
        self._description = description
        roles = []
        for entity in entities:
            if isinstance(entity, milvus_types.RoleEntity):
                roles.append(entity.name)
        self._roles = tuple(roles)

    def __repr__(self) -> str:
        return f"UserItem: <username:{self.username}>, <roles:{self.roles}>"

    @property
    def username(self):
        return self._username

    @property
    def roles(self):
        return self._roles

    @property
    def description(self):
        return self._description


class UserInfo:
    """
    UserInfo groups:
    - UserItem: <username:root>, <roles:('admin', 'public')>
    """

    def __init__(self, results: List[milvus_types.UserResult]):
        groups = []
        for result in results:
            if isinstance(result, milvus_types.UserResult):
                groups.append(UserItem(result.user.name, result.roles, result.description))

        self._groups = groups

    def __repr__(self) -> str:
        s = "UserInfo groups:"
        for g in self.groups:
            s += f"\n- {g}"
        return s

    @property
    def groups(self):
        return self._groups


class RoleItem:
    def __init__(
        self, role_name: str, entities: List[milvus_types.UserEntity], description: str = ""
    ):
        self._role_name = role_name
        self._description = description
        users = []
        for entity in entities:
            if isinstance(entity, milvus_types.UserEntity):
                users.append(entity.name)
        self._users = tuple(users)

    def __repr__(self) -> str:
        return f"RoleItem: <role_name:{self.role_name}>, <users:{self.users}>"

    @property
    def role_name(self):
        return self._role_name

    @property
    def description(self):
        return self._description

    @property
    def users(self):
        return self._users


class RoleInfo:
    """
    RoleInfo groups:
    - UserItem: <role_name:admin>, <users:('root',)>
    """

    def __init__(self, results: List[milvus_types.RoleResult]) -> None:
        groups = []
        for result in results:
            if isinstance(result, milvus_types.RoleResult):
                groups.append(
                    RoleItem(
                        result.role.name,
                        result.users,
                        result.role.description,
                    )
                )

        self._groups = groups

    def __repr__(self) -> str:
        s = "RoleInfo groups:"
        for g in self.groups:
            s += f"\n- {g}"
        return s

    @property
    def groups(self):
        return self._groups


class ResourceGroupInfo:
    def __init__(self, resource_group: Any) -> None:
        self._name = resource_group.name
        self._capacity = resource_group.capacity
        self._num_available_node = resource_group.num_available_node
        self._num_loaded_replica = resource_group.num_loaded_replica
        self._num_outgoing_node = resource_group.num_outgoing_node
        self._num_incoming_node = resource_group.num_incoming_node
        self._config = resource_group.config
        self._nodes = [NodeInfo(node) for node in resource_group.nodes]

    def __repr__(self) -> str:
        return f"""ResourceGroupInfo:
<name:{self.name}>,
<capacity:{self.capacity}>,
<num_available_node:{self.num_available_node}>,
<num_loaded_replica:{self.num_loaded_replica}>,
<num_outgoing_node:{self.num_outgoing_node}>,
<num_incoming_node:{self.num_incoming_node}>,
<config:{self.config}>,
<nodes:{self.nodes}>"""

    @property
    def name(self):
        return self._name

    @property
    def capacity(self):
        return self._capacity

    @property
    def num_available_node(self):
        return self._num_available_node

    @property
    def num_loaded_replica(self):
        return self._num_loaded_replica

    @property
    def num_outgoing_node(self):
        return self._num_outgoing_node

    @property
    def num_incoming_node(self):
        return self._num_incoming_node

    @property
    def config(self):
        return self._config

    @property
    def nodes(self):
        return self._nodes


class NodeInfo:
    """
    Represents information about a node in the system.
    Attributes:
        node_id (int): The ID of the node.
        address (str): The ip address of the node.
        hostname (str): The hostname of the node.
    Example:
        NodeInfo(
            node_id=1,
            address="127.0.0.1",
            hostname="localhost",
        )
    """

    def __init__(self, info: Any) -> None:
        self._node_id = info.node_id
        self._address = info.address
        self._hostname = info.hostname

    def __repr__(self) -> str:
        return f"""NodeInfo:
<node_id:{self.node_id}>,
<address:{self.address}>,
<hostname:{self.hostname}>"""

    @property
    def node_id(self) -> int:
        return self._node_id

    @property
    def address(self) -> str:
        return self._address

    @property
    def hostname(self) -> str:
        return self._hostname


ResourceGroupConfig = rg_pb2.ResourceGroupConfig
"""
Represents the configuration of a resource group.
Attributes:
    requests (ResourceGroupLimit): The requests of the resource group.
    limits (ResourceGroupLimit): The limits of the resource group.
    transfer_from (List[ResourceGroupTransfer]): The transfer config that resource group
        can transfer node from the resource group of this field at high priority.
    transfer_to (List[ResourceGroupTransfer]): The transfer config that resource group
        can transfer node to the resource group of this field at high priority.
Example:
    ResourceGroupConfig(
        requests={"node_num": 1},
        limits={"node_num": 5},
        transfer_from=[{"resource_group": "__default_resource_group"}],
        transfer_to=[{"resource_group": "resource_group_2"}],
    )
"""

ResourceGroupLimit = rg_pb2.ResourceGroupLimit
"""
Represents the limit of a resource group.
Attributes:
    node_num (int): The number of nodes that the resource group can hold.
"""

ResourceGroupTransfer = rg_pb2.ResourceGroupTransfer
"""
Represents the transfer config of a resource group.
Attributes:
    resource_group (str): The name of the resource group that can be transferred to or from.
"""


_UNSET = object()


class ExplainLevel(str, Enum):
    """Verbosity level for execution explain output.

    ``DETAIL`` requires server support for detailed execution explain.
    """

    SUMMARY = "summary"
    DETAIL = "detail"

    def __str__(self) -> str:
        return self.value


class ExplainFormat(str, Enum):
    """Output encoding format for execution explain text."""

    TEXT = "text"
    JSON = "json"

    def __str__(self) -> str:
        return self.value


class ExplainResult:
    """Execution explain payload returned by Search, HybridSearch, or Query.

    Attributes:
        format (str): Output encoding format, typically ``"text"`` or ``"json"``.
        text (str): Rendered execution explain tree text or JSON document.
    """

    def __init__(self, format: str = "", text: str = "") -> None:
        self.format = format
        self.text = text
        self._parsed_data: Any = _UNSET

    @classmethod
    def from_proto(cls, pb: Optional[Any]) -> Optional["ExplainResult"]:
        if pb is None:
            return None
        if isinstance(pb, cls):
            return pb
        fmt = getattr(pb, "format", None)
        txt = getattr(pb, "text", None)
        if not isinstance(fmt, str) or not isinstance(txt, str):
            return None
        if not fmt and not txt:
            return None
        return cls(format=fmt, text=txt)

    def json(self) -> Any:
        """Parse and return the explain text as a JSON object.

        Raises:
            ValueError: If ``format`` is explicitly non-JSON or ``text`` is not valid JSON.
        """
        if self.format and self.format.lower() != ExplainFormat.JSON.value:
            msg = f"explain result format is {self.format!r}, not 'json'"
            raise ValueError(msg)
        return json.loads(self.text)

    @property
    def data(self) -> Any:
        """Parsed JSON payload when ``format == 'json'``, otherwise ``None``."""
        if self.format.lower() != ExplainFormat.JSON.value:
            return None
        if self._parsed_data is _UNSET:
            self._parsed_data = json.loads(self.text)
        return self._parsed_data

    def __bool__(self) -> bool:
        return bool(self.format or self.text)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, ExplainResult):
            return NotImplemented
        return self.format == other.format and self.text == other.text

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"ExplainResult(format={self.format!r}, text={self.text!r})"


def extract_explain_result(response: Any) -> Optional[ExplainResult]:
    """Safely extract an ExplainResult from a SearchResults or QueryResults response."""
    if response is None:
        return None
    if isinstance(response, (milvus_types.SearchResults, milvus_types.QueryResults)):
        if not response.HasField("explain"):
            return None
        return ExplainResult.from_proto(response.explain)
    raw = getattr(response, "explain", None)
    return ExplainResult.from_proto(raw)


class HybridExtraList(list):
    """
    A list that holds partially eager and partially lazy row data.

    - Primitive fields are extracted at initialization.
    - Variable-length fields (array/string/json) are extracted lazily on access.

    Attributes:
        extra (dict): Extra metadata associated with the result set.
        explain (ExplainResult, optional): Execution explain payload if requested.
    """

    def __init__(
        self,
        lazy_field_data: List[Any],  # lazy extract fields
        *args,
        extra: Optional[Dict] = None,
        dynamic_fields: Optional[List] = None,
        strict_float32: bool = False,
        explain: Optional[ExplainResult] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._lazy_field_data = lazy_field_data
        self._dynamic_fields = dynamic_fields
        self.extra = OmitZeroDict(extra or {})
        self.explain: Optional[ExplainResult] = ExplainResult.from_proto(explain)
        self._float_vector_np_array = {}
        self._has_materialized_float_vector = False
        self._strict_float32 = strict_float32
        self._materialized_bitmap = [False] * len(self)

    def _get_physical_index(self, field_data: Any, logical_index: int) -> int:
        """Calculate physical index for nullable vectors with sparse storage.

        Uses prefix sum for O(1) lookup instead of O(n) iteration.
        Caches prefix sum in instance variable using field_data id as key.
        """
        if not hasattr(self, "_prefix_sum_cache"):
            self._prefix_sum_cache = {}

        field_id = id(field_data)
        if field_id not in self._prefix_sum_cache:
            from .field_data_extractors import row_validity  # noqa: PLC0415

            validity = row_validity(field_data)
            if len(validity) == 0:
                self._prefix_sum_cache[field_id] = None
            else:
                self._prefix_sum_cache[field_id] = np.cumsum(
                    [0] + [1 if v else 0 for v in validity]
                )
        prefix_sum = self._prefix_sum_cache[field_id]
        if prefix_sum is None:
            return logical_index
        return int(prefix_sum[logical_index])

    def _extract_lazy_fields(self, index: int, field_data: Any, row_data: Dict) -> Any:
        from . import field_data_extractors  # noqa: PLC0415

        if field_data.type == DataType.JSON:
            json_dict = field_data_extractors.decode_cell(field_data, index)
            if json_dict is None:
                row_data[field_data.field_name] = None
                return
            if not field_data.is_dynamic:
                row_data[field_data.field_name] = json_dict
                return
            if not self._dynamic_fields:
                # Only update keys that don't exist in row_data
                row_data.update({k: v for k, v in json_dict.items() if k not in row_data})
                return
            # Only update keys that don't exist in row_data and are in dynamic_fields
            row_data.update(
                {
                    k: v
                    for k, v in json_dict.items()
                    if k in self._dynamic_fields and k not in row_data
                }
            )
        elif field_data.type in (
            DataType.FLOAT_VECTOR,
            DataType.FLOAT16_VECTOR,
            DataType.BFLOAT16_VECTOR,
            DataType.BINARY_VECTOR,
            DataType.SPARSE_FLOAT_VECTOR,
            DataType.INT8_VECTOR,
            DataType._ARRAY_OF_VECTOR,
        ):
            dense_vector_data = None
            if field_data.type == DataType.FLOAT_VECTOR and self._strict_float32:
                dense_vector_data = self._float_vector_np_array[field_data.field_name]
            row_data[field_data.field_name] = field_data_extractors.decode_cell(
                field_data,
                index,
                physical_index_override=self._get_physical_index(field_data, index),
                dense_vector_data=dense_vector_data,
                wrap_byte_vectors=True,
            )
        elif field_data.type == DataType._ARRAY_OF_STRUCT:
            # Handle struct arrays - convert column format back to array of structs
            if hasattr(field_data, "struct_arrays") and field_data.struct_arrays:
                # Import here to avoid circular imports
                from .entity_helper import extract_struct_array_from_column_data  # noqa: PLC0415

                row_data[field_data.field_name] = extract_struct_array_from_column_data(
                    field_data.struct_arrays, index
                )
            else:
                row_data[field_data.field_name] = None

    def __getitem__(self, index: Union[int, slice]):
        if isinstance(index, slice):
            results = []
            for i in range(*index.indices(len(self))):
                row = self[i]
                results.append(row)
            return results

        if self._materialized_bitmap[index]:
            return super().__getitem__(index)

        self._pre_materialize_float_vector()

        if index < 0:
            index = len(self) + index

        row = super().__getitem__(index)
        lazy_index = row.pop("_original_idx", index)
        for field_data in self._lazy_field_data:
            self._extract_lazy_fields(lazy_index, field_data, row)

        self._materialized_bitmap[index] = True
        return row

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __str__(self) -> str:
        preview = [str(self[i]) for i in range(min(10, len(self)))]
        return f"data: {preview}{' ...' if len(self) > 10 else ''}, extra_info: {self.extra}"

    def _pre_materialize_float_vector(self):
        if not self._strict_float32 or self._has_materialized_float_vector:
            return
        for field_data in self._lazy_field_data:
            if field_data.type == DataType.FLOAT_VECTOR:
                self._float_vector_np_array[field_data.field_name] = np.array(
                    field_data.vectors.float_vector.data, dtype=np.float32
                )
        self._has_materialized_float_vector = True

    def materialize(self):
        """Materializes all lazy-loaded fields for all rows."""
        for i in range(len(self)):
            # By simply accessing the item, __getitem__ will trigger
            # the one-time materialization logic if it hasn't been done yet.
            _ = self[i]
        return self

    __repr__ = __str__


class ExtraList(list):
    """
    A list that can hold extra information.
    Attributes:
        extra (dict): The extra information of the list.
        explain (ExplainResult, optional): Execution explain payload if requested.
    Example:
        ExtraList([1, 2, 3], extra={"total": 3})
    """

    def __init__(
        self,
        *args,
        extra: Optional[Dict] = None,
        explain: Optional[ExplainResult] = None,
        **kwargs,
    ) -> None:
        super().__init__(*args, **kwargs)
        self.extra = OmitZeroDict(extra or {})
        self.explain: Optional[ExplainResult] = ExplainResult.from_proto(explain)

    def __str__(self) -> str:
        """Only print at most 10 query results"""
        if self.extra and self.extra.omit_zero_len() != 0:
            return f"data: {list(map(str, self[:10]))}{' ...' if len(self) > 10 else ''}, extra_info: {self.extra}"
        return f"data: {list(map(str, self[:10]))}{' ...' if len(self) > 10 else ''}"

    __repr__ = __str__


def get_cost_from_status(status: Optional[common_pb2.Status] = None):
    return int(
        status.extra_info["report_value"]
        if status and status.extra_info and "report_value" in status.extra_info
        else "0"
    )


def get_extra_info(status: Optional[common_pb2.Status] = None):
    extra = {"cost": get_cost_from_status(status)}
    if status and status.extra_info:
        if "scanned_remote_bytes" in status.extra_info:
            extra["scanned_remote_bytes"] = int(status.extra_info["scanned_remote_bytes"])
        if "scanned_total_bytes" in status.extra_info:
            extra["scanned_total_bytes"] = int(status.extra_info["scanned_total_bytes"])
        if "cache_hit_ratio" in status.extra_info:
            extra["cache_hit_ratio"] = float(status.extra_info["cache_hit_ratio"])
    return extra


class DatabaseInfo:
    """
    Represents the information of a database.
    Atributes:
        name (str): The name of the database.
        properties (dict): The properties of the database.
    Example:
        DatabaseInfo(name="test_db", id=1, properties={"key": "value"})
    """

    @property
    def name(self) -> str:
        return self._name

    @property
    def properties(self) -> Dict:
        return self._properties

    def __init__(self, info: Any) -> None:
        self._name = info.db_name
        self._properties = {}

        for p in info.properties:
            self.properties[p.key] = p.value

    def __str__(self) -> str:
        return f"DatabaseInfo(name={self.name}, properties={self.properties})"

    def to_dict(self) -> Dict[str, Any]:
        """Converts the DatabaseInfo instance to a dictionary."""
        result = {"name": self.name}
        result.update(self.properties)
        return result


class AnalyzeToken:
    def __init__(
        self, token: milvus_types.AnalyzerToken, with_hash: bool = False, with_detail: bool = False
    ):
        self.dict = {"token": token.token}
        if with_detail:
            self.dict["start_offset"] = token.start_offset
            self.dict["end_offset"] = token.end_offset
            self.dict["position"] = token.position
            self.dict["position_length"] = token.position_length
        if with_hash:
            self.dict["hash"] = token.hash

    @property
    def token(self):
        return self.dict["token"]

    @property
    def start_offset(self):
        return self.dict["start_offset"]

    @property
    def end_offset(self):
        return self.dict["end_offset"]

    @property
    def position(self):
        return self.dict["position"]

    @property
    def position_length(self):
        return self.dict["position_length"]

    @property
    def hash(self):
        return self.dict["hash"]

    def __getitem__(self, key: str):
        return self.dict[key]

    def __str__(self):
        return str(self.dict)

    __repr__ = __str__


class AnalyzeResult:
    def __init__(
        self, info: milvus_types.AnalyzerResult, with_hash: bool = False, with_detail: bool = False
    ) -> None:
        if not with_detail and not with_hash:
            self.tokens = [token.token for token in info.tokens]
        else:
            self.tokens = [AnalyzeToken(token, with_hash, with_detail) for token in info.tokens]

    def __str__(self) -> str:
        return str(self.tokens)

    __repr__ = __str__


class FileResourceInfo:
    def __init__(self, info: milvus_types.FileResourceInfo) -> None:
        self.name = info.name
        self.path = info.path

    def __str__(self) -> str:
        return f"(name={self.name}, path={self.path})"

    def __repr__(self):
        return self.__str__()


@dataclass
class SegmentInfo:
    segment_id: int
    collection_id: int
    collection_name: str
    num_rows: int
    is_sorted: bool
    state: SegmentState
    level: common_pb2.SegmentLevel
    storage_version: int
    partition_id: int = 0
    insert_channel: str = ""
    compaction_from: List[int] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.state = SegmentState(self.state)

    @property
    def state_name(self) -> str:
        return self.state.name

    @property
    def level_name(self) -> str:
        return common_pb2.SegmentLevel.Name(self.level)

    def __repr__(self) -> str:
        return (
            f"SegmentInfo(segment_id={self.segment_id}, "
            f"collection_id={self.collection_id}, "
            f"collection_name='{self.collection_name}', "
            f"num_rows={self.num_rows}, "
            f"is_sorted={self.is_sorted}, "
            f"state='{self.state_name}', "
            f"level='{self.level_name}', "
            f"storage_version={self.storage_version}, "
            f"partition_id={self.partition_id}, "
            f"insert_channel='{self.insert_channel}', "
            f"compaction_from={self.compaction_from})"
        )


@dataclass
class LoadedSegmentInfo(SegmentInfo):
    partition_id: int = field()
    # Keep inherited defaults out of the legacy constructor's required positional fields.
    insert_channel: str = field(default="", init=False)
    compaction_from: List[int] = field(default_factory=list, init=False)
    index_name: str
    index_id: int
    node_ids: List[int]
    mem_size: int

    def __repr__(self) -> str:
        return (
            f"LoadedSegmentInfo(segment_id={self.segment_id}, "
            f"collection_id={self.collection_id}, "
            f"partition_id={self.partition_id}, "
            f"collection_name='{self.collection_name}', "
            f"num_rows={self.num_rows}, "
            f"is_sorted={self.is_sorted}, "
            f"state='{self.state_name}', "
            f"level='{self.level_name}', "
            f"index_name='{self.index_name}', "
            f"index_id={self.index_id}, "
            f"node_ids={self.node_ids}, "
            f"storage_version={self.storage_version}, "
            f"mem_size={self.mem_size})"
        )


@dataclass
class SnapshotInfo:
    """Information about a snapshot.

    Attributes:
        name: The snapshot name.
        description: Description of the snapshot.
        collection_name: The collection that was snapshotted.
        partition_names: List of partition names included in the snapshot.
        create_ts: Creation timestamp in milliseconds.
        s3_location: S3 storage location of the snapshot.
    """

    name: str
    description: str
    collection_name: str
    partition_names: List[str]
    create_ts: int
    s3_location: str


@dataclass
class RestoreSnapshotJobInfo:
    """Information about a restore snapshot job.

    Attributes:
        job_id: The restore job ID.
        snapshot_name: The snapshot name being restored.
        db_name: The target database name.
        collection_name: The target collection name.
        state: Current state of the restore job. Possible values:
            - 'RestoreSnapshotNone'
            - 'RestoreSnapshotPending'
            - 'RestoreSnapshotExecuting'
            - 'RestoreSnapshotCompleted'
            - 'RestoreSnapshotFailed'
        progress: Progress percentage (0-100).
        reason: Error reason if the job failed.
        start_time: Start timestamp in milliseconds.
        time_cost: Time cost in milliseconds.
    """

    job_id: int
    snapshot_name: str
    db_name: str
    collection_name: str
    state: str
    progress: int
    reason: str
    start_time: int
    time_cost: int


@dataclass
class RefreshExternalCollectionJobInfo:
    """Information about an external collection refresh job.

    Attributes:
        job_id: The refresh job ID.
        collection_name: The collection being refreshed.
        state: Current state (proto enum name, e.g. RefreshPending, RefreshCompleted).
        progress: Progress percentage (0-100).
        reason: Error message if failed.
        external_source: External source used for this job.
        external_spec: External spec used for this job.
        start_time: Job start timestamp in milliseconds.
        end_time: Job end timestamp in milliseconds (0 if not completed).
    """

    job_id: int
    collection_name: str
    state: str
    progress: int
    reason: str
    external_source: str
    start_time: int
    end_time: int
    external_spec: str = ""


def parse_refresh_job_info(
    info: "milvus_types.RefreshExternalCollectionJobInfo",
) -> RefreshExternalCollectionJobInfo:
    """Parse a protobuf RefreshExternalCollectionJobInfo into a dataclass."""
    return RefreshExternalCollectionJobInfo(
        job_id=info.job_id,
        collection_name=info.collection_name,
        state=milvus_types.RefreshExternalCollectionState.Name(info.state),
        progress=info.progress,
        reason=info.reason,
        external_source=info.external_source,
        external_spec=info.external_spec,
        start_time=info.start_time,
        end_time=info.end_time,
    )


# ------------------------------------------------------------------
# Running DQL requests (ListRunningRequests / CancelRequests)
# ------------------------------------------------------------------

_running_request_logger = logging.getLogger(__name__)


@dataclass
class RunningRequest:
    """A Search, HybridSearch or Query that a proxy is executing.

    Returned by ``MilvusClient.list_running_requests``; ``request_id`` is the
    handle that ``MilvusClient.cancel_requests`` takes. It is an opaque string
    such as ``"25-to03zu-rs"``; pass it back unchanged.
    """

    request_id: str
    proxy_id: int
    type: str
    db_name: str
    collection_name: str
    user: str
    client_addr: str
    nq: int
    topk: int
    expr: str
    start_time_ms: int
    queued_ms: int
    elapsed_ms: int
    state: str
    task_ids: List[int] = field(default_factory=list)
    trace_id: str = ""
    cancellable: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def __repr__(self) -> str:
        return (
            f"RunningRequest(request_id={self.request_id}, type='{self.type}', "
            f"db_name='{self.db_name}', collection_name='{self.collection_name}', "
            f"user='{self.user}', state='{self.state}', elapsed_ms={self.elapsed_ms}, "
            f"proxy_id={self.proxy_id})"
        )


@dataclass
class RequestNodeResult:
    """How one proxy answered a cluster-wide list or cancel.

    ``error`` is None when the proxy answered; otherwise its requests are
    missing from the list, or the ids it holds could not be canceled.
    ``unimplemented`` marks a proxy that predates the feature, typically
    during a rolling upgrade.
    """

    node_id: int
    error: Optional[str] = None
    unimplemented: bool = False

    @property
    def answered(self) -> bool:
        return self.error is None


@dataclass
class ListRunningRequestsResult:
    """Outcome of ``MilvusClient.list_running_requests``.

    The call succeeds as long as one proxy answered. ``node_results`` has one
    entry per proxy; a proxy that did not answer (``answered`` is False),
    including one that predates this feature during a rolling upgrade, has
    its requests missing from ``requests``.
    """

    requests: List[RunningRequest] = field(default_factory=list)
    node_results: List[RequestNodeResult] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        """True when every proxy answered, so ``requests`` covers the whole cluster.

        False when ``node_results`` is empty: a server sends one entry per proxy
        on every successful call, so an empty list means the server did not
        report per-proxy results and completeness cannot be confirmed.
        """
        return bool(self.node_results) and all(r.answered for r in self.node_results)

    def __repr__(self) -> str:
        return (
            f"ListRunningRequestsResult(requests={self.requests}, "
            f"unanswered={[r.node_id for r in self.node_results if not r.answered]})"
        )


@dataclass
class CancelRequestsResult:
    """Outcome of ``MilvusClient.cancel_requests``.

    Every requested id is in exactly one of ``canceled``, ``not_found`` and
    ``undetermined``. Cancellation is asynchronous: a canceled request stops
    at its next cancellation check, usually within milliseconds, and until
    then is listed in state ``Canceling``.
    """

    canceled: List[RunningRequest] = field(default_factory=list)
    not_found: List[str] = field(default_factory=list)
    undetermined: List[str] = field(default_factory=list)
    node_results: List[RequestNodeResult] = field(default_factory=list)

    def __repr__(self) -> str:
        return (
            f"CancelRequestsResult(canceled={[r.request_id for r in self.canceled]}, "
            f"not_found={list(self.not_found)}, undetermined={list(self.undetermined)})"
        )


def parse_running_request(info: "milvus_types.RunningRequestInfo") -> RunningRequest:
    return RunningRequest(
        request_id=info.request_id,
        proxy_id=info.proxy_id,
        type=info.type,
        db_name=info.db_name,
        collection_name=info.collection_name,
        user=info.user,
        client_addr=info.client_addr,
        nq=info.nq,
        topk=info.topk,
        expr=info.expr,
        start_time_ms=info.start_time_ms,
        queued_ms=info.queued_ms,
        elapsed_ms=info.elapsed_ms,
        state=info.state,
        task_ids=list(info.task_ids),
        trace_id=info.trace_id,
        cancellable=info.cancellable,
    )


def parse_request_node_result(
    result: "milvus_types.RunningRequestNodeResult",
) -> RequestNodeResult:
    status = result.status
    error = None
    if status.code != 0 or status.error_code != 0:
        error = status.reason or f"status code {status.code}"
    return RequestNodeResult(
        node_id=result.node_id, error=error, unimplemented=bool(result.unimplemented)
    )


def parse_list_running_requests_result(
    response: "milvus_types.ListRunningRequestsResponse",
) -> ListRunningRequestsResult:
    return ListRunningRequestsResult(
        requests=[parse_running_request(info) for info in response.requests],
        node_results=[parse_request_node_result(r) for r in response.node_results],
    )


def parse_cancel_requests_result(
    response: "milvus_types.CancelRequestsResponse",
) -> CancelRequestsResult:
    return CancelRequestsResult(
        canceled=[parse_running_request(info) for info in response.canceled],
        not_found=list(response.not_found),
        undetermined=list(response.undetermined),
        node_results=[parse_request_node_result(r) for r in response.node_results],
    )


def log_unanswered_request_nodes(node_results: List[RequestNodeResult], operation: str) -> None:
    """Warn once per proxy that did not answer a cluster-wide list or cancel.

    The call itself succeeds as long as one proxy answered, so the only
    trace of an incomplete answer is here and in the node results.
    """
    for r in node_results:
        if r.answered:
            continue
        detail = (
            " (not implemented by that proxy; rolling upgrade in progress?)"
            if r.unimplemented
            else ""
        )
        _running_request_logger.warning(
            "%s: proxy %d did not answer%s: %s", operation, r.node_id, detail, r.error
        )
