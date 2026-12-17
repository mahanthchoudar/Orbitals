"""Transports: where datagrams come from and go to.

The networking engine is written against :class:`Transport`, never a socket
directly. That gives two concrete implementations used throughout the project:

* :class:`SocketTransport`   - real UDP over the LAN.
* :class:`LoopbackTransport` - an in-memory pair, used by the test suite and
  the ``--simulate`` mode so the whole pipeline runs with no phone and no
  network permissions.

UDP is chosen for the pose/IMU/gesture channel: it has no head-of-line blocking
and no retransmit stalls, which matters far more than guaranteed delivery for
data that is superseded every few milliseconds. Reliability is layered *on top*
only where it earns its keep (handshake, calibration), not on the frame loop.
"""
from __future__ import annotations

import errno
import queue
import socket
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional, Tuple

from ..shared.logging_setup import get_logger

log = get_logger("net.transport")


@dataclass
class TransportStats:
    packets_sent: int = 0
    packets_received: int = 0
    bytes_sent: int = 0
    bytes_received: int = 0
    send_errors: int = 0
    recv_errors: int = 0
    last_peer: Optional[Tuple[str, int]] = None


class Transport(ABC):
    """Minimal non-blocking datagram interface."""

    def __init__(self):
        self.stats = TransportStats()

    @abstractmethod
    def send(self, data: bytes, addr: Optional[Tuple[str, int]] = None) -> bool:
        """Send one datagram. Returns ``True`` on success."""

    @abstractmethod
    def recv(self, max_bytes: int = 65507) -> Optional[Tuple[bytes, Tuple[str, int]]]:
        """Return the next datagram or ``None`` if none is waiting."""

    def close(self) -> None:  # pragma: no cover - trivial
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class SocketTransport(Transport):
    """Real UDP socket, non-blocking, with tuned buffers."""

    def __init__(self, bind_host: str = "0.0.0.0", bind_port: int = 47777,
                 peer: Optional[Tuple[str, int]] = None,
                 rcvbuf: int = 4 * 1024 * 1024, sndbuf: int = 4 * 1024 * 1024):
        super().__init__()
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        for opt, size in ((socket.SO_RCVBUF, rcvbuf), (socket.SO_SNDBUF, sndbuf)):
            try:
                self.sock.setsockopt(socket.SOL_SOCKET, opt, size)
            except OSError:  # pragma: no cover - platform dependent
                pass
        self.sock.bind((bind_host, bind_port))
        self.sock.setblocking(False)
        self.peer = peer
        self.local = self.sock.getsockname()
        self._warned_oversize = False

    def send(self, data: bytes, addr: Optional[Tuple[str, int]] = None) -> bool:
        target = addr or self.peer
        if target is None:
            return False
        try:
            self.sock.sendto(data, target)
        except (BlockingIOError, InterruptedError):
            return False
        except OSError as exc:  # pragma: no cover - network dependent
            self.stats.send_errors += 1
            # EMSGSIZE means the datagram is larger than this platform will
            # send (macOS: 9216 bytes, whatever UDP/IPv4 allows). Logging it at
            # debug level is how a frame path that sent 65 KB fragments looked
            # healthy while the phone received nothing, so say it once, loudly.
            if exc.errno == errno.EMSGSIZE and not self._warned_oversize:
                self._warned_oversize = True
                log.warning("sendto rejected a %d-byte datagram (EMSGSIZE): "
                            "too large for this platform. Fragments must stay "
                            "under protocol.SAFE_DATAGRAM (%d) bytes.",
                            len(data), 9216)
            else:
                log.debug("send error: %s", exc)
            return False
        self.stats.packets_sent += 1
        self.stats.bytes_sent += len(data)
        self.stats.last_peer = target
        return True

    def recv(self, max_bytes: int = 65507) -> Optional[Tuple[bytes, Tuple[str, int]]]:
        try:
            data, addr = self.sock.recvfrom(max_bytes)
        except (BlockingIOError, InterruptedError):
            return None
        except OSError as exc:  # pragma: no cover
            self.stats.recv_errors += 1
            log.debug("recv error: %s", exc)
            return None
        self.stats.packets_received += 1
        self.stats.bytes_received += len(data)
        self.stats.last_peer = addr
        if self.peer is None:
            self.peer = addr
        return data, addr

    def close(self) -> None:
        try:
            self.sock.close()
        except OSError:  # pragma: no cover
            pass


class LoopbackTransport(Transport):
    """In-memory endpoint. Two are created wired to each other by the network."""

    def __init__(self, name: str = "loopback", address: Tuple[str, int] = ("127.0.0.1", 0),
                 drop_rate: float = 0.0, latency_s: float = 0.0):
        super().__init__()
        self.name = name
        self.address = address
        self.drop_rate = drop_rate
        self.latency_s = latency_s
        self._inbox: "queue.Queue[bytes]" = queue.Queue()
        self._peer: Optional["LoopbackTransport"] = None
        self._rng = __import__("random").Random(1234)
        self.delivered: list = []

    # -- wiring --------------------------------------------------------- #
    def connect_to(self, other: "LoopbackTransport") -> None:
        self._peer = other
        other._peer = self

    def send(self, data: bytes, addr: Optional[Tuple[str, int]] = None) -> bool:
        if self._peer is None:
            return False
        if self.drop_rate and self._rng.random() < self.drop_rate:
            self.stats.packets_sent += 1
            return True  # "sent" but lost, exactly like real UDP
        self._peer._inbox.put(data)
        self.stats.packets_sent += 1
        self.stats.bytes_sent += len(data)
        return True

    def recv(self, max_bytes: int = 65507) -> Optional[Tuple[bytes, Tuple[str, int]]]:
        try:
            data = self._inbox.get_nowait()
        except queue.Empty:
            return None
        who = self._peer.address if self._peer else ("127.0.0.1", 0)
        self.stats.packets_received += 1
        self.stats.bytes_received += len(data)
        return data, who

    def pending(self) -> int:
        return self._inbox.qsize()


class LoopbackNetwork:
    """Convenience factory for a connected pair (used by tests and the sim)."""

    @staticmethod
    def pair(drop_rate: float = 0.0) -> Tuple[LoopbackTransport, LoopbackTransport]:
        a = LoopbackTransport("A", ("127.0.0.1", 47777), drop_rate=drop_rate)
        b = LoopbackTransport("B", ("127.0.0.1", 47778), drop_rate=drop_rate)
        a.connect_to(b)
        return a, b


def sleep_until(deadline: float) -> None:
    delay = deadline - time.monotonic()
    if delay > 0:
        time.sleep(delay)
