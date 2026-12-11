"""Connection manager for MilvusClient.

This module provides connection pooling, lifecycle management, and strategy-based
connection handling for MilvusClient, bypassing the legacy connections singleton.
"""

import asyncio
import contextlib
import logging
import pathlib
import sys
import threading
import time
import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, ClassVar, Dict, Optional, Tuple
from urllib.parse import urlparse

import grpc

if TYPE_CHECKING:
    from pymilvus.client.async_grpc_handler import AsyncGrpcHandler
    from pymilvus.client.grpc_handler import GrpcHandler

from pymilvus.client.global_topology import (
    GLOBAL_CLUSTER_IDENTIFIER,
    GlobalTopology,
    TopologyRefresher,
    fetch_topology,
)
from pymilvus.exceptions import ConnectionConfigException, MilvusException

logger = logging.getLogger(__name__)


DEFAULT_PORT = 19530
_DEFAULT_COMPRESSION = "grpc.default_compression_algorithm"
_ENABLED_COMPRESSIONS = "grpc.compression_enabled_algorithms_bitset"
_ALL_COMPRESSIONS = sum(1 << algorithm for algorithm in grpc.Compression)
_COMPRESSION_ALGORITHMS = {
    "identity": grpc.Compression.NoCompression,
    "deflate": grpc.Compression.Deflate,
    "gzip": grpc.Compression.Gzip,
}


def _parse_compression_algorithm(value: object) -> Optional[int]:
    """Read an integer or a wire name, as grpcio does for this channel option."""
    if isinstance(value, int):
        return int(value)
    if isinstance(value, bytes):
        value = value.decode("ascii", errors="replace")
    if isinstance(value, str):
        return _COMPRESSION_ALGORITHMS.get(value)
    return None


@dataclass
class ConnectionConfig:
    """Configuration for a Milvus connection.

    Attributes:
        uri: Original URI string (before parsing)
        address: Parsed host:port address
        token: Authentication token (from param or URI credentials)
        db_name: Database name (from param or URI path)
    """

    uri: str
    address: str
    token: str = ""
    db_name: str = ""
    handler_kwargs: Tuple = ()

    def get_handler_kwargs(self) -> Dict[str, Any]:
        """Return handler_kwargs as a dict."""
        return dict(self.handler_kwargs)

    @property
    def key(self) -> str:
        """Return deduplication key: address|token."""
        return f"{self.address}|{self.token}"

    @property
    def pool_key(self) -> Tuple[str, int, Optional[int], Optional[int]]:
        kwargs = self.get_handler_kwargs()
        options = kwargs.get("grpc_options", {})
        channel = kwargs.get("channel")
        algorithm = _parse_compression_algorithm(options.get(_DEFAULT_COMPRESSION))
        mask = options.get(_ENABLED_COMPRESSIONS)
        if not isinstance(mask, int) or mask == _ALL_COMPRESSIONS:
            mask = None
        return (
            self.key,
            algorithm if algorithm is not None else grpc.Compression.NoCompression,
            mask,
            id(channel) if channel is not None else None,
        )

    @property
    def is_global(self) -> bool:
        """Check if this is a global cluster endpoint."""
        return GLOBAL_CLUSTER_IDENTIFIER in self.uri.lower()

    @classmethod
    def from_uri(
        cls,
        uri: str,
        *,
        token: Optional[str] = None,
        db_name: Optional[str] = None,
        grpc_compression: Optional[str] = None,
        **kwargs,
    ) -> "ConnectionConfig":
        """Create ConnectionConfig from URI with optional overrides.

        Args:
            uri: Connection URI (e.g., https://user:pass@host:19530/mydb)
            token: Override token (default: extracted from URI)
            db_name: Override database name (default: extracted from URI path)
            grpc_compression: Set to "gzip" to compress outgoing gRPC messages.
            **kwargs: Additional keyword arguments forwarded to GrpcHandler
                (e.g., secure, server_pem_path, grpc_options)

        Returns:
            ConnectionConfig with parsed/overridden values

        Raises:
            ConnectionConfigException: If the URI format is invalid
        """
        if "grpc_options" in kwargs:
            # Snapshot the options so the connection's pool key is stable.
            kwargs["grpc_options"] = dict(kwargs["grpc_options"])
        if grpc_compression is not None:
            if grpc_compression != "gzip":
                raise ConnectionConfigException(
                    message=f"Unsupported grpc_compression {grpc_compression!r}. Use 'gzip' or None."
                )
            if kwargs.get("channel") is not None:
                raise ConnectionConfigException(
                    message="grpc_compression cannot configure an externally supplied channel"
                )
            algorithm = grpc.Compression.Gzip
            options = kwargs.setdefault("grpc_options", {})
            configured_algorithm = _parse_compression_algorithm(
                options.get(_DEFAULT_COMPRESSION, algorithm)
            )
            if configured_algorithm != algorithm:
                raise ConnectionConfigException(
                    message=f"{_DEFAULT_COMPRESSION} conflicts with grpc_compression"
                )
            if _ENABLED_COMPRESSIONS in options:
                mask = options[_ENABLED_COMPRESSIONS]
                if not isinstance(mask, int):
                    raise ConnectionConfigException(
                        message=f"{_ENABLED_COMPRESSIONS} must be an integer bitmask"
                    )
                if not (mask & (1 << algorithm)):
                    raise ConnectionConfigException(
                        message="grpc_options disables the requested gzip codec"
                    )
            options[_DEFAULT_COMPRESSION] = int(algorithm)

        # --- Milvus-Lite: rewrite .db URIs to a local gRPC endpoint ---
        if uri.endswith(".db"):
            parent = pathlib.Path(uri).parent
            if not parent.is_dir():
                raise ConnectionConfigException(
                    message=f"Open local milvus failed, dir: {parent} not exists"
                )
            try:
                from milvus_lite.server_manager import (  # noqa: PLC0415
                    server_manager_instance,
                )
            except ImportError as e:
                if sys.version_info < (3, 10):
                    raise ConnectionConfigException(
                        message="milvus-lite is required for local database connections, "
                        "and milvus-lite>=3.0.0 requires Python 3.10 or newer. "
                        "Please upgrade Python to 3.10+ and install it with: "
                        "pip install 'pymilvus[milvus_lite]'"
                    ) from e
                raise ConnectionConfigException(
                    message="milvus-lite is required for local database connections. "
                    "Please install it with: pip install 'pymilvus[milvus_lite]'"
                ) from e
            local_uri = server_manager_instance.start_and_get_uri(uri)
            if local_uri is None:
                raise ConnectionConfigException(message="Open local milvus failed")
            uri = local_uri  # continue below with the rewritten gRPC URI

        # --- Unix socket: pass raw string as address ---
        if uri.startswith("unix:"):
            return cls(
                uri=uri,
                address=uri,
                token=token or "",
                db_name=db_name or "",
                handler_kwargs=tuple(kwargs.items()),
            )

        # --- Normal URI parsing ---
        valid_schemes = ("http", "https", "tcp")
        parsed = urlparse(uri)

        if parsed.scheme.lower() not in valid_schemes:
            all_schemes = "[unix, " + ", ".join(valid_schemes) + "]"
            raise ConnectionConfigException(
                message=f"uri: {uri} is illegal, needs start with {all_schemes} "
                f"or a local file endswith [.db]"
            )

        # Extract host:port (default port depends on scheme)
        host = parsed.hostname or "localhost"
        default_port = 443 if parsed.scheme == "https" else DEFAULT_PORT
        port = parsed.port or default_port
        address = f"{host}:{port}"

        # Extract token from credentials if present
        uri_token = ""
        if parsed.username:
            uri_token = parsed.username
            if parsed.password:
                uri_token = f"{parsed.username}:{parsed.password}"

        # Extract db_name from path (first segment)
        uri_db_name = ""
        if parsed.path and parsed.path != "/":
            path_parts = parsed.path.strip("/").split("/")
            if path_parts and path_parts[0]:
                uri_db_name = path_parts[0]

        # Apply explicit overrides (explicit params win over URI)
        # For token and db_name, empty string means "use URI value"
        final_token = token if token else uri_token
        final_db_name = db_name if db_name else uri_db_name

        # Auto-detect secure from https:// scheme
        if parsed.scheme == "https" and "secure" not in kwargs:
            kwargs["secure"] = True

        return cls(
            uri=uri,
            address=address,
            token=final_token,
            db_name=final_db_name,
            handler_kwargs=tuple(kwargs.items()),
        )


@dataclass
class ManagedConnection:
    """A connection managed by ConnectionManager.

    Attributes:
        handler: The underlying GrpcHandler
        config: Original connection configuration
        strategy: Connection strategy (Regular or Global)
        created_at: Unix timestamp when connection was created
        last_used_at: Unix timestamp when connection was last accessed
        clients: WeakSet of MilvusClient instances using this connection
        connect_timeout: Timeout used for initial connection and later recovery
    """

    handler: "GrpcHandler"
    config: ConnectionConfig
    strategy: Any  # ConnectionStrategy, defined later
    created_at: float = field(default_factory=time.time)
    last_used_at: float = field(default_factory=time.time)
    clients: weakref.WeakSet = field(default_factory=weakref.WeakSet)
    recovery_gen: int = 0
    connect_timeout: Optional[float] = None

    def touch(self) -> None:
        """Update last_used_at to current time."""
        self.last_used_at = time.time()

    @property
    def idle_time(self) -> float:
        """Return seconds since last use."""
        return time.time() - self.last_used_at

    @property
    def has_clients(self) -> bool:
        """Return True if any clients reference this connection."""
        return len(self.clients) > 0

    def add_client(self, client: Any) -> None:
        """Add a client to the reference set."""
        self.clients.add(client)

    def remove_client(self, client: Any) -> None:
        """Remove a client from the reference set."""
        self.clients.discard(client)


class ConnectionStrategy(ABC):
    """Abstract base class for connection strategies.

    Strategies define how to create handlers and handle UNAVAILABLE errors.
    """

    @abstractmethod
    def create_handler(self, config: ConnectionConfig) -> "GrpcHandler":
        """Create a new GrpcHandler for the given config.

        Args:
            config: Connection configuration

        Returns:
            New GrpcHandler instance
        """

    @abstractmethod
    def on_unavailable(self, managed: ManagedConnection) -> bool:
        """Handle UNAVAILABLE error for a connection.

        Args:
            managed: The managed connection that encountered the error

        Returns:
            True if recovery should be triggered, False otherwise
        """

    @abstractmethod
    def close(self, managed: ManagedConnection) -> None:
        """Close resources for a managed connection (sync).

        Args:
            managed: The managed connection to close
        """

    def get_recovery_address(self, managed: ManagedConnection) -> Optional[str]:
        """Get address for in-place reconnection during recovery.

        Returns None to keep the current address (default for regular connections).
        Global strategies override this to return the new primary's address.

        Args:
            managed: The managed connection being recovered

        Returns:
            New address string, or None to keep current address
        """
        return None

    async def close_async(self, managed: ManagedConnection) -> None:
        """Close resources for a managed connection (async).

        Default implementation delegates to sync close().
        Async strategies should override this for proper async cleanup.

        Args:
            managed: The managed connection to close
        """
        self.close(managed)


class RegularStrategy(ConnectionStrategy):
    """Strategy for regular (non-global) connections.

    Creates direct connections to a single Milvus endpoint.
    Always triggers recovery on UNAVAILABLE errors.
    """

    def create_handler(self, config: ConnectionConfig) -> "GrpcHandler":
        """Create a GrpcHandler for the configured endpoint."""
        from pymilvus.client.grpc_handler import GrpcHandler  # noqa: PLC0415

        return GrpcHandler(
            uri=config.uri,
            address=config.address,
            token=config.token,
            db_name=config.db_name,
            **config.get_handler_kwargs(),
        )

    def on_unavailable(self, managed: ManagedConnection) -> bool:
        """Regular connections always need recovery on UNAVAILABLE."""
        return True

    def close(self, managed: ManagedConnection) -> None:
        """Close the handler."""
        managed.handler.close()


class _GlobalStrategyMixin:
    """Shared topology management for sync and async global strategies.

    Provides common init, topology refresh callback, on_unavailable logic,
    and topology fetch + refresher setup used by both GlobalStrategy and
    AsyncGlobalStrategy.
    """

    def __init__(self):
        self._topology: Optional[GlobalTopology] = None
        self._config: Optional[ConnectionConfig] = None
        self._refresher: Optional[TopologyRefresher] = None
        self._lock = threading.Lock()

    def _accept_topology(self, new_topology: GlobalTopology) -> bool:
        """Install new_topology only if it strictly advances the version.

        Every write to the shared topology funnels through this compare-and-set
        so no update path (initial fetch, background watcher, periodic refresh,
        UNAVAILABLE recovery) can roll the version back, however the threads
        interleave.
        """
        with self._lock:
            current = self._topology
            if current is None or new_topology.version > current.version:
                self._topology = new_topology
                return True
            logger.debug(
                f"Ignored stale topology version {new_topology.version} (current {current.version})"
            )
            return False

    def _fetch_and_start_refresher(self, config: ConnectionConfig) -> GlobalTopology:
        """Fetch initial topology and start background refresher.

        Returns:
            The accepted GlobalTopology (caller uses it to connect to primary).
        """
        topology = fetch_topology(
            config.uri, config.token, on_topology_change=self._on_topology_change
        )

        # The background watcher may already have installed a newer topology
        # via the callback while fetch_topology was returning the first answer.
        # Hand out the accepted cache, not the raw first answer, so the handler
        # is always built on the topology the cache actually routes on.
        self._accept_topology(topology)
        accepted = self.get_topology()
        with self._lock:
            self._config = config

        self._refresher = TopologyRefresher(
            global_endpoint=config.uri,
            token=config.token,
            get_current=self.get_topology,
            on_topology_change=self._on_topology_change,
        )
        self._refresher.start()
        return accepted

    def _on_topology_change(self, new_topology: GlobalTopology) -> bool:
        """Callback when topology changes via background refresh.

        Returns whether the compare-and-set accepted the new topology.
        """
        return self._accept_topology(new_topology)

    @staticmethod
    def _primary_host_port(topology: GlobalTopology) -> str:
        """Normalize the primary endpoint for handlers and recovery comparisons."""
        endpoint = topology.primary.endpoint.strip()
        if "://" not in endpoint:
            endpoint = f"https://{endpoint}"
        parsed = urlparse(endpoint)
        host = parsed.hostname or "localhost"
        default_port = 443 if parsed.scheme.lower() == "https" else DEFAULT_PORT
        port = parsed.port or default_port
        # urlparse().hostname strips the brackets from an IPv6 literal, but a
        # gRPC target needs them back, e.g. "[2001:db8::5]:443". Handlers use
        # the address verbatim, and on_unavailable compares it with
        # server_address, so one normalized form serves both.
        host = f"[{host}]" if ":" in host else host
        return f"{host}:{port}"

    def on_unavailable(self, managed: ManagedConnection) -> bool:
        """Refresh topology; recover if the handler is not on the current primary."""
        if self._config is None:
            return True  # No config, trigger recovery

        old_topology = self.get_topology()

        # Fetch fresh topology
        try:
            new_topology = fetch_topology(
                self._config.uri,
                self._config.token,
                cached_version=old_topology.version if old_topology else None,
                on_topology_change=self._on_topology_change,
            )
        except Exception:
            logger.warning("Failed to refresh topology on UNAVAILABLE", exc_info=True)
            return True  # Error fetching, trigger recovery anyway

        # None means no seed has anything newer; a stale answer is rejected by
        # the compare-and-set either way, so the cached topology never regresses.
        if new_topology is not None:
            self._accept_topology(new_topology)

        current = self.get_topology()
        if current is None:
            return True

        # The cache may have advanced past the handler via the watcher or the
        # refresher, so compare the current primary against the address the
        # handler is actually connected to - not against a previously cached
        # primary, which would leave a handler stuck on a demoted primary
        # looking healthy and never recovering.
        try:
            primary_address = self._primary_host_port(current)
        except ValueError:
            return True  # No writable cluster right now; recover and let it re-fail

        connected = managed.handler.server_address  # host:port, updated on reconnect
        if primary_address != connected:
            logger.info(f"Primary changed: {connected} -> {primary_address}")
            return True

        return False

    def get_topology(self) -> Optional[GlobalTopology]:
        """Get current topology (thread-safe)."""
        with self._lock:
            return self._topology

    def get_recovery_address(self, managed: ManagedConnection) -> Optional[str]:
        """Return the current primary's address for in-place reconnection."""
        topology = self.get_topology()
        if topology:
            try:
                return self._primary_host_port(topology)
            except ValueError:
                pass
        logger.warning("Global strategy has no topology; reconnecting to current address")
        return None

    def _stop_refresher(self) -> None:
        """Stop the background topology refresher."""
        if self._refresher:
            self._refresher.stop()
            self._refresher = None


class GlobalStrategy(_GlobalStrategyMixin, ConnectionStrategy):
    """Strategy for global cluster connections.

    Manages topology discovery, primary routing, and background refresh.
    On UNAVAILABLE, refreshes topology and triggers recovery only if primary changed.
    """

    def create_handler(self, config: ConnectionConfig) -> "GrpcHandler":
        """Fetch topology and create handler for primary cluster."""
        from pymilvus.client.grpc_handler import GrpcHandler  # noqa: PLC0415

        topology = self._fetch_and_start_refresher(config)
        try:
            primary = topology.primary
            return GrpcHandler(
                uri=primary.endpoint,
                address=self._primary_host_port(topology),
                token=config.token,
                db_name=config.db_name,
                **config.get_handler_kwargs(),
            )
        except Exception:
            self._stop_refresher()
            raise

    def close(self, managed: ManagedConnection) -> None:
        """Stop refresher and close handler."""
        self._stop_refresher()
        managed.handler.close()


# Health check constants
IDLE_THRESHOLD_SECONDS = 30.0
HEALTH_CHECK_TIMEOUT = 5.0


class ConnectionManager:
    """Manages connections for MilvusClient.

    Thread-safe singleton that handles:
    - Connection deduplication by address|token
    - Shared vs dedicated connection modes
    - Health checks on idle connections
    - UNAVAILABLE error recovery via strategies
    """

    _instance: Optional["ConnectionManager"] = None
    _instance_lock = threading.Lock()

    def __init__(self):
        self._lock = threading.RLock()
        self._registry: Dict[Tuple[str, int, Optional[int], Optional[int]], ManagedConnection] = {}
        self._dedicated: Dict[int, ManagedConnection] = {}  # handler_id -> ManagedConnection

    @classmethod
    def get_instance(cls) -> "ConnectionManager":
        """Get the singleton instance."""
        if cls._instance is None:
            with cls._instance_lock:
                if cls._instance is None:
                    cls._instance = cls()
        return cls._instance

    @classmethod
    def _reset_instance(cls) -> None:
        """Reset singleton for testing."""
        with cls._instance_lock:
            if cls._instance is not None:
                cls._instance.close_all()
            cls._instance = None

    def get_or_create(
        self,
        config: ConnectionConfig,
        dedicated: bool = False,
        client: Optional[Any] = None,
        timeout: Optional[float] = None,
    ) -> "GrpcHandler":
        """Get existing or create new connection.

        Args:
            config: Connection configuration
            dedicated: If True, create a new connection even if one exists
            client: MilvusClient instance to track (for shared connections)
            timeout: Connection timeout in seconds

        Returns:
            GrpcHandler for the connection
        """
        with self._lock:
            if dedicated:
                return self._create_dedicated(config, client, timeout)

            # Check for existing shared connection
            key = config.pool_key
            if key in self._registry:
                managed = self._registry[key]
                if client:
                    managed.add_client(client)

                # Health check if idle too long (before touch so idle_time is accurate)
                if managed.idle_time > IDLE_THRESHOLD_SECONDS and not self._check_health(managed):
                    self._recover(managed)

                managed.touch()
                return managed.handler

            # Create new shared connection
            return self._create_shared(config, client, timeout)

    def _register_error_callback(self, handler: "GrpcHandler") -> None:
        """Register an error callback on the handler.

        The retry_on_rpc_failure decorator calls handler._on_rpc_error(e)
        on gRPC errors and retryable MilvusExceptions. This routes errors
        to ConnectionManager.handle_error() which returns True if the error
        was handled and the caller should retry.
        """
        handler._on_rpc_error = lambda error: self.handle_error(handler, error)

    def _open_connection(
        self,
        config: ConnectionConfig,
        client: Optional[Any],
        timeout: Optional[float],
    ) -> ManagedConnection:
        """Create and ready a new managed connection.

        For global connections, if readiness fails while the background
        topology watcher has already moved the cache to a different primary,
        makes one bounded reconnect attempt against the updated primary.
        Cleans up the strategy (stopping any refresher and closing the
        handler) if the connection still cannot become ready.
        """
        strategy = self._get_strategy(config)
        handler = strategy.create_handler(config)
        self._register_error_callback(handler)

        managed = ManagedConnection(
            handler=handler,
            config=config,
            strategy=strategy,
            connect_timeout=timeout,
        )
        try:
            try:
                handler._wait_for_channel_ready(timeout=timeout)
            except Exception:
                new_address = strategy.get_recovery_address(managed)
                if new_address is None or new_address == handler.server_address:
                    raise
                logger.info(
                    f"Primary changed during initial connect: "
                    f"{handler.server_address} -> {new_address}; retrying"
                )
                handler.reconnect(address=new_address, timeout=timeout)
        except Exception:
            with contextlib.suppress(Exception):
                strategy.close(managed)
            raise

        if client:
            managed.add_client(client)
        return managed

    def _create_shared(
        self,
        config: ConnectionConfig,
        client: Optional[Any],
        timeout: Optional[float],
    ) -> "GrpcHandler":
        """Create a new shared connection."""
        managed = self._open_connection(config, client, timeout)
        self._registry[config.pool_key] = managed
        return managed.handler

    def _create_dedicated(
        self,
        config: ConnectionConfig,
        client: Optional[Any],
        timeout: Optional[float],
    ) -> "GrpcHandler":
        """Create a new dedicated connection."""
        managed = self._open_connection(config, client, timeout)
        self._dedicated[id(managed.handler)] = managed
        return managed.handler

    def _get_strategy(self, config: ConnectionConfig) -> ConnectionStrategy:
        """Get appropriate strategy for config."""
        if config.is_global:
            return GlobalStrategy()
        return RegularStrategy()

    def _get_managed(self, handler: "GrpcHandler") -> Optional[ManagedConnection]:
        """Get ManagedConnection for a handler."""
        # Check dedicated first
        handler_id = id(handler)
        if handler_id in self._dedicated:
            return self._dedicated[handler_id]

        # Check shared
        for managed in self._registry.values():
            if managed.handler is handler:
                return managed

        return None

    def release(
        self,
        handler: "GrpcHandler",
        client: Optional[Any] = None,
    ) -> None:
        """Release a connection.

        For shared connections, removes client reference.
        For dedicated connections, closes immediately.

        Args:
            handler: The handler to release
            client: The client releasing the connection
        """
        with self._lock:
            handler_id = id(handler)

            # Dedicated connection - close immediately
            if handler_id in self._dedicated:
                managed = self._dedicated.pop(handler_id)
                managed.strategy.close(managed)
                return

            # Shared connection - remove client reference
            managed = self._get_managed(handler)
            if managed and client:
                managed.remove_client(client)

    def close_all(self) -> None:
        """Close all connections."""
        with self._lock:
            # Close shared connections
            for managed in list(self._registry.values()):
                try:
                    managed.strategy.close(managed)
                except Exception:
                    logger.warning("Failed to close connection", exc_info=True)
            self._registry.clear()

            # Close dedicated connections
            for managed in list(self._dedicated.values()):
                try:
                    managed.strategy.close(managed)
                except Exception:
                    logger.warning("Failed to close dedicated connection", exc_info=True)
            self._dedicated.clear()

    def _check_health(self, managed: ManagedConnection) -> bool:
        """Check if connection is healthy.

        Args:
            managed: Connection to check

        Returns:
            True if healthy, False if needs recovery
        """
        try:
            # Check gRPC channel state
            channel = getattr(managed.handler, "_channel", None)
            if channel is None:
                return False

            state = channel.check_connectivity_state(True)
            if state.name == "SHUTDOWN":
                return False

            # Try GetVersion as health probe
            managed.handler.get_server_version(timeout=HEALTH_CHECK_TIMEOUT)

        except Exception:
            return False
        else:
            return True

    def _recover(self, managed: ManagedConnection) -> None:
        """Recover a connection by resetting the channel in-place.

        Reuses the existing handler object (closing and recreating its gRPC
        channel) so that all existing references — MilvusClient._handler and
        in-flight retry loops — continue to work with the new channel.

        Args:
            managed: Connection to recover
        """
        try:
            new_address = managed.strategy.get_recovery_address(managed)
            managed.handler.reconnect(address=new_address, timeout=managed.connect_timeout)
            managed.recovery_gen += 1
            managed.touch()
        except Exception:
            logger.warning("Connection recovery failed", exc_info=True)
            raise

    def handle_error(
        self,
        handler: "GrpcHandler",
        error: Exception,
    ) -> bool:
        """Handle an error from a connection.

        For gRPC UNAVAILABLE errors, triggers strategy-specific recovery.
        For STREAMING_CODE_REPLICATE_VIOLATION (MilvusException), triggers
        topology refresh and recovery on global connections so the retry
        decorator can re-route to the new primary.

        The lock is released before calling on_unavailable() so that
        strategy-level network I/O (e.g. GlobalStrategy topology fetch)
        does not block other threads.

        Args:
            handler: The handler that encountered the error
            error: The exception that occurred

        Returns:
            True if the error was handled and the caller should retry.
        """
        if isinstance(error, grpc.RpcError):
            if error.code() != grpc.StatusCode.UNAVAILABLE:
                return False
        elif isinstance(error, MilvusException):
            if "STREAMING_CODE_REPLICATE_VIOLATION" not in str(error.message):
                return False
        else:
            return False

        with self._lock:
            managed = self._get_managed(handler)
            if managed is None:
                return False
            saved_gen = managed.recovery_gen

        # Run strategy decision outside lock (may do network I/O)
        should_recover = managed.strategy.on_unavailable(managed)

        with self._lock:
            # Re-verify no other thread has already recovered this
            # connection while we were outside the lock. The original RPC
            # should retry after such a recovery even if this thread's
            # strategy no longer sees a need to recover again.
            if managed.recovery_gen != saved_gen:
                return True
            if should_recover:
                self._recover(managed)

        return should_recover

    def get_stats(self) -> Dict[str, Any]:
        """Get pool statistics.

        Returns:
            Dict with connection counts and details
        """
        with self._lock:
            shared = [
                {
                    "key": m.config.key,
                    "address": m.config.address,
                    "idle_time": m.idle_time,
                    "client_count": len(m.clients),
                    "dedicated": False,
                }
                for m in self._registry.values()
            ]
            dedicated = [
                {
                    "key": str(handler_id),
                    "address": m.config.address,
                    "idle_time": m.idle_time,
                    "client_count": len(m.clients),
                    "dedicated": True,
                }
                for handler_id, m in self._dedicated.items()
            ]
            return {
                "total_connections": len(self._registry) + len(self._dedicated),
                "shared_connections": len(self._registry),
                "dedicated_connections": len(self._dedicated),
                "connections": shared + dedicated,
            }


class AsyncRegularStrategy(ConnectionStrategy):
    """Async strategy for regular (non-global) connections."""

    # ClassVar set keeps references to fire-and-forget asyncio tasks so they
    # are not garbage-collected before completion.  Shared across all instances
    # intentionally — the discard callback removes each task when it finishes.
    _background_tasks: ClassVar[set] = set()

    def create_handler(self, config: ConnectionConfig) -> "AsyncGrpcHandler":
        """Create an AsyncGrpcHandler for the configured endpoint."""
        from pymilvus.client.async_grpc_handler import AsyncGrpcHandler  # noqa: PLC0415

        return AsyncGrpcHandler(
            uri=config.uri,
            address=config.address,
            token=config.token,
            db_name=config.db_name,
            **config.get_handler_kwargs(),
        )

    def on_unavailable(self, managed: ManagedConnection) -> bool:
        """Regular connections always need recovery on UNAVAILABLE."""
        return True

    async def close_async(self, managed: ManagedConnection) -> None:
        """Close the handler asynchronously."""
        await managed.handler.close()

    def close(self, managed: ManagedConnection) -> None:
        """Sync close - for interface compliance, shouldn't be used."""
        # Create event loop if needed for cleanup
        try:
            loop = asyncio.get_running_loop()
            # Fire-and-forget task - store reference to avoid gc
            task = loop.create_task(self.close_async(managed))
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        except RuntimeError:
            asyncio.run(self.close_async(managed))


class AsyncGlobalStrategy(_GlobalStrategyMixin, ConnectionStrategy):
    """Async strategy for global cluster connections.

    Reuses sync fetch_topology and TopologyRefresher (both use threading),
    which is acceptable since topology fetches are short-lived and the
    refresher runs in its own daemon thread.
    """

    # ClassVar set keeps references to fire-and-forget asyncio tasks so they
    # are not garbage-collected before completion.  Shared across all instances
    # intentionally — the discard callback removes each task when it finishes.
    _background_tasks: ClassVar[set] = set()

    def create_handler(self, config: ConnectionConfig) -> "AsyncGrpcHandler":
        """Fetch topology and create async handler for primary cluster."""
        from pymilvus.client.async_grpc_handler import AsyncGrpcHandler  # noqa: PLC0415

        topology = self._fetch_and_start_refresher(config)
        try:
            primary = topology.primary
            return AsyncGrpcHandler(
                uri=primary.endpoint,
                address=self._primary_host_port(topology),
                token=config.token,
                db_name=config.db_name,
                **config.get_handler_kwargs(),
            )
        except Exception:
            self._stop_refresher()
            raise

    async def close_async(self, managed: ManagedConnection) -> None:
        """Stop refresher and close handler asynchronously."""
        self._stop_refresher()
        await managed.handler.close()

    def close(self, managed: ManagedConnection) -> None:
        """Sync close - for interface compliance."""
        self._stop_refresher()
        try:
            loop = asyncio.get_running_loop()
            task = loop.create_task(managed.handler.close())
            self._background_tasks.add(task)
            task.add_done_callback(self._background_tasks.discard)
        except RuntimeError:
            asyncio.run(managed.handler.close())


class AsyncConnectionManager:
    """Async connection manager for AsyncMilvusClient.

    Uses asyncio.Lock for concurrency safety.
    """

    _instances: ClassVar[Dict[int, "AsyncConnectionManager"]] = {}
    _instances_lock: ClassVar[threading.Lock] = threading.Lock()

    def __init__(self):
        # Lazy-init because asyncio.Lock() requires an event loop to exist in
        # the current thread. Deferring creation to the first async call avoids
        # RuntimeError when get_instance() is called from sync code.
        self._lock: Optional[asyncio.Lock] = None
        self._registry: Dict[Tuple[str, int, Optional[int], Optional[int]], ManagedConnection] = {}
        self._dedicated: Dict[int, ManagedConnection] = {}

    def _get_lock(self) -> asyncio.Lock:
        """Return the asyncio.Lock, creating it lazily inside an async call."""
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    @classmethod
    def get_instance(cls) -> "AsyncConnectionManager":
        """Get singleton instance for current event loop."""
        try:
            loop = asyncio.get_running_loop()
            loop_id = id(loop)
        except RuntimeError:
            loop_id = 0

        with cls._instances_lock:
            if loop_id not in cls._instances:
                cls._instances[loop_id] = cls()
            return cls._instances[loop_id]

    @classmethod
    def _reset_instance(cls) -> None:
        """Reset all instances for testing.

        Best-effort cleanup: closes handlers synchronously via strategy.close()
        since we cannot reliably await async methods from a sync classmethod
        (the caller may or may not be inside a running event loop).
        """
        with cls._instances_lock:
            for instance in cls._instances.values():
                for managed in list(instance._registry.values()):
                    with contextlib.suppress(Exception):
                        managed.strategy.close(managed)
                instance._registry.clear()
                for managed in list(instance._dedicated.values()):
                    with contextlib.suppress(Exception):
                        managed.strategy.close(managed)
                instance._dedicated.clear()
            cls._instances.clear()

    async def get_or_create(
        self,
        config: ConnectionConfig,
        dedicated: bool = False,
        client: Optional[Any] = None,
        timeout: Optional[float] = None,
    ) -> "AsyncGrpcHandler":
        """Get existing or create new async connection."""
        async with self._get_lock():
            if dedicated:
                return await self._create_dedicated(config, client, timeout)

            key = config.pool_key
            if key in self._registry:
                managed = self._registry[key]
                if client:
                    managed.add_client(client)

                # Health check if idle too long (before touch so idle_time is accurate)
                if managed.idle_time > IDLE_THRESHOLD_SECONDS and not await self._check_health(
                    managed
                ):
                    await self._recover(managed)

                managed.touch()
                return managed.handler

            return await self._create_shared(config, client, timeout)

    def _register_error_callback(self, handler: "AsyncGrpcHandler") -> None:
        """Register an error callback on the handler.

        The async retry_on_rpc_failure decorator awaits handler._on_rpc_error(e)
        on gRPC errors and retryable MilvusExceptions. This routes errors to
        AsyncConnectionManager.handle_error() which returns True if the error
        was handled and the caller should retry.

        The closure captures ``handler`` by reference. Recovery reconnects the
        handler in-place (same object, new channel), so the closure remains
        valid and ``_get_managed(handler)`` continues to find the connection.
        Double recovery is prevented by the ``recovery_gen`` counter checked
        in ``handle_error()``.
        """

        async def _on_rpc_error(error: Exception) -> bool:
            return await self.handle_error(handler, error)

        handler._on_rpc_error = _on_rpc_error

    async def _open_connection(
        self,
        config: ConnectionConfig,
        client: Optional[Any],
        timeout: Optional[float],
    ) -> ManagedConnection:
        """Create and ready a new async managed connection.

        For global connections, if readiness fails while the background
        topology watcher has already moved the cache to a different primary,
        makes one bounded reconnect attempt against the updated primary.
        Cleans up the strategy (stopping any refresher and closing the
        handler) if the connection still cannot become ready.
        """
        strategy = self._get_strategy(config)
        handler = strategy.create_handler(config)
        self._register_error_callback(handler)

        managed = ManagedConnection(
            handler=handler,
            config=config,
            strategy=strategy,
            connect_timeout=timeout,
        )
        try:
            try:
                await handler.ensure_channel_ready(timeout=timeout)
            except Exception:
                new_address = strategy.get_recovery_address(managed)
                if new_address is None or new_address == handler.server_address:
                    raise
                logger.info(
                    f"Primary changed during initial async connect: "
                    f"{handler.server_address} -> {new_address}; retrying"
                )
                await handler.reconnect(address=new_address, timeout=timeout)
        except Exception:
            with contextlib.suppress(Exception):
                await strategy.close_async(managed)
            raise

        if client:
            managed.add_client(client)
        return managed

    async def _create_shared(
        self,
        config: ConnectionConfig,
        client: Optional[Any],
        timeout: Optional[float],
    ) -> "AsyncGrpcHandler":
        """Create new shared async connection."""
        managed = await self._open_connection(config, client, timeout)
        self._registry[config.pool_key] = managed
        return managed.handler

    async def _create_dedicated(
        self,
        config: ConnectionConfig,
        client: Optional[Any],
        timeout: Optional[float],
    ) -> "AsyncGrpcHandler":
        """Create new dedicated async connection."""
        managed = await self._open_connection(config, client, timeout)
        self._dedicated[id(managed.handler)] = managed
        return managed.handler

    def _get_strategy(self, config: ConnectionConfig) -> ConnectionStrategy:
        """Get appropriate async strategy for config."""
        if config.is_global:
            return AsyncGlobalStrategy()
        return AsyncRegularStrategy()

    def _get_managed(self, handler: "AsyncGrpcHandler") -> Optional[ManagedConnection]:
        """Get ManagedConnection for a handler."""
        handler_id = id(handler)
        if handler_id in self._dedicated:
            return self._dedicated[handler_id]

        for managed in self._registry.values():
            if managed.handler is handler:
                return managed

        return None

    async def _check_health(self, managed: ManagedConnection) -> bool:
        """Check if an async connection is healthy.

        Args:
            managed: Connection to check

        Returns:
            True if healthy, False if needs recovery
        """
        try:
            # AsyncGrpcHandler uses _async_channel (grpc.aio.Channel),
            # not _channel (grpc.Channel used by sync GrpcHandler).
            channel = getattr(managed.handler, "_async_channel", None)
            if channel is None:
                return False

            # grpc.aio.Channel uses get_state(), not check_connectivity_state()
            state = channel.get_state()
            if state.name == "SHUTDOWN":
                return False

            await managed.handler.get_server_version(timeout=HEALTH_CHECK_TIMEOUT)

        except Exception:
            return False
        else:
            return True

    async def release(
        self,
        handler: "AsyncGrpcHandler",
        client: Optional[Any] = None,
    ) -> None:
        """Release an async connection."""
        async with self._get_lock():
            handler_id = id(handler)

            if handler_id in self._dedicated:
                managed = self._dedicated.pop(handler_id)
                await managed.strategy.close_async(managed)
                return

            managed = self._get_managed(handler)
            if managed and client:
                managed.remove_client(client)

    async def handle_error(
        self,
        handler: "AsyncGrpcHandler",
        error: Exception,
    ) -> bool:
        """Handle an error from an async connection.

        For gRPC UNAVAILABLE errors, triggers strategy-specific recovery.
        For STREAMING_CODE_REPLICATE_VIOLATION (MilvusException), triggers
        topology refresh and recovery on global connections so the retry
        decorator can re-route to the new primary.

        Uses asyncio.Lock to prevent concurrent recovery attempts from
        multiple coroutines hitting the same error.

        Args:
            handler: The handler that encountered the error
            error: The exception that occurred

        Returns:
            True if the error was handled and the caller should retry.
        """
        if isinstance(error, grpc.RpcError):
            if error.code() != grpc.StatusCode.UNAVAILABLE:
                return False
        elif isinstance(error, MilvusException):
            if "STREAMING_CODE_REPLICATE_VIOLATION" not in str(error.message):
                return False
        else:
            return False

        async with self._get_lock():
            managed = self._get_managed(handler)
            if managed is None:
                return False

            # Run sync on_unavailable in executor to avoid blocking the
            # event loop (GlobalStrategy.on_unavailable does network I/O).
            # Unlike the sync path, the lock is held throughout, so no
            # concurrent recovery can happen — no recovery_gen guard needed.
            loop = asyncio.get_running_loop()
            should_recover = await loop.run_in_executor(
                None, managed.strategy.on_unavailable, managed
            )
            if should_recover:
                await self._recover(managed)

        return should_recover

    async def _recover(self, managed: ManagedConnection) -> None:
        """Recover an async connection by resetting the channel in-place.

        Reuses the existing handler object (closing and recreating its gRPC
        channel) so that all existing references — AsyncMilvusClient._handler
        and in-flight retry loops — continue to work with the new channel.

        Args:
            managed: Connection to recover
        """
        try:
            new_address = managed.strategy.get_recovery_address(managed)
            await managed.handler.reconnect(address=new_address, timeout=managed.connect_timeout)
            managed.recovery_gen += 1
            managed.touch()
        except Exception:
            logger.warning("Async connection recovery failed", exc_info=True)
            raise

    async def close_all(self) -> None:
        """Close all async connections."""
        async with self._get_lock():
            for managed in list(self._registry.values()):
                try:
                    await managed.strategy.close_async(managed)
                except Exception:
                    logger.warning("Failed to close async connection", exc_info=True)
            self._registry.clear()

            for managed in list(self._dedicated.values()):
                try:
                    await managed.strategy.close_async(managed)
                except Exception:
                    logger.warning("Failed to close dedicated async connection", exc_info=True)
            self._dedicated.clear()
