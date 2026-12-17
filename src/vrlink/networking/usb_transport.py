"""USB transport layer for direct phone-to-Mac communication.
Replaces Wi-Fi/UDP with direct USB Type-C connection using ADB/USB accessory mode.
"""
from __future__ import annotations

import asyncio
import struct
import threading
import time
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from enum import IntEnum
from typing import Callable, Dict, Optional, List, Any
from concurrent.futures import ThreadPoolExecutor

from ..shared.protocol import MsgType, Header, Packet, decode, encode, encode_pose, decode_pose, encode_imu_batch, decode_imu_batch
from ..shared.logging_setup import get_logger

log = get_logger("networking.usb")


class USBChannel(IntEnum):
    """Logical channels multiplexed over USB connection."""
    CONTROL = 0      # Commands, config, pairing
    POSE = 1         # SLAM pose updates (high priority, low latency)
    CAMERA = 2       # Camera video stream
    GESTURE = 3      # Hand gesture events
    RENDER = 4       # Rendered frames from Mac to phone
    DIAGNOSTIC = 5   # Diagnostics, stats, bandwidth


@dataclass
class USBFrame:
    """A framed USB packet with channel and sequence."""
    channel: USBChannel
    sequence: int
    timestamp_ns: int
    payload: bytes
    flags: int = 0

    def serialize(self) -> bytes:
        """Serialize frame for USB transport."""
        # Frame header: channel(1) + sequence(4) + timestamp(8) + flags(1) + length(4) = 18 bytes
        header = struct.pack('<BIQBI',
            self.channel.value,
            self.sequence & 0xFFFFFFFF,
            self.timestamp_ns & 0x7FFFFFFFFFFFFFFF,
            self.flags & 0xFF,
            len(self.payload)
        )
        return header + self.payload

    @staticmethod
    def deserialize(data: bytes) -> Optional['USBFrame']:
        """Deserialize frame from USB transport."""
        if len(data) < 18:
            return None
        channel_val, sequence, timestamp_ns, flags, length = struct.unpack('<BIQBI', data[:18])
        if len(data) < 18 + length:
            return None
        try:
            channel = USBChannel(channel_val)
        except ValueError:
            return None
        payload = data[18:18+length]
        return USBFrame(
            channel=channel,
            sequence=sequence,
            timestamp_ns=timestamp_ns,
            flags=flags,
            payload=payload
        )


class USBTransport(ABC):
    """Abstract USB transport interface."""

    @abstractmethod
    def connect(self) -> bool:
        """Establish USB connection."""
        pass

    @abstractmethod
    def disconnect(self) -> None:
        """Close USB connection."""
        pass

    @abstractmethod
    def send(self, frame: USBFrame) -> bool:
        """Send a frame over USB."""
        pass

    @abstractmethod
    def receive(self) -> Optional[USBFrame]:
        """Receive a frame from USB (blocking with timeout)."""
        pass

    @abstractmethod
    def is_connected(self) -> bool:
        """Check if USB connection is active."""
        pass

    @abstractmethod
    def get_stats(self) -> Dict[str, Any]:
        """Get transport statistics."""
        pass


class USBTransportManager:
    """Manages USB transport with channel multiplexing, prioritization, and reliability."""

    def __init__(self, transport: USBTransport):
        self.transport = transport
        self._running = False
        self._rx_thread: Optional[threading.Thread] = None
        self._tx_thread: Optional[threading.Thread] = None
        self._sequence_counters: Dict[USBChannel, int] = {ch: 0 for ch in USBChannel}
        self._pending_acks: Dict[int, USBFrame] = {}
        self._callbacks: Dict[USBChannel, List[Callable[[USBFrame], None]]] = {ch: [] for ch in USBChannel}
        self._tx_queues: Dict[USBChannel, deque] = {ch: deque() for ch in USBChannel}
        self._channel_priorities = {
            USBChannel.POSE: 0,      # Highest priority
            USBChannel.CONTROL: 1,
            USBChannel.GESTURE: 2,
            USBChannel.RENDER: 3,
            USBChannel.CAMERA: 4,
            USBChannel.DIAGNOSTIC: 5,  # Lowest priority
        }
        self._stats = {
            'frames_sent': 0,
            'frames_received': 0,
            'bytes_sent': 0,
            'bytes_received': 0,
            'errors': 0,
            'reconnects': 0,
        }
        self._lock = threading.RLock()

    def register_callback(self, channel: USBChannel, callback: Callable[[USBFrame], None]) -> None:
        """Register a callback for a specific channel."""
        with self._lock:
            self._callbacks[channel].append(callback)

    def send(self, channel: USBChannel, payload: bytes, flags: int = 0) -> bool:
        """Queue a frame for sending on a specific channel."""
        with self._lock:
            seq = self._sequence_counters[channel]
            self._sequence_counters[channel] = (seq + 1) & 0xFFFFFFFF
            frame = USBFrame(
                channel=channel,
                sequence=seq,
                timestamp_ns=time.time_ns(),
                payload=payload,
                flags=flags
            )
            self._tx_queues[channel].append(frame)
        return True

    def send_priority(self, channel: USBChannel, payload: bytes, flags: int = 0) -> bool:
        """Send a high-priority frame immediately (bypasses queue)."""
        frame = USBFrame(
            channel=channel,
            sequence=self._sequence_counters[channel] & 0xFFFFFFFF,
            timestamp_ns=time.time_ns(),
            payload=payload,
            flags=flags | 0x80  # Priority flag
        )
        self._sequence_counters[channel] = (self._sequence_counters[channel] + 1) & 0xFFFFFFFF
        return self.transport.send(frame)

    def _process_tx_queue(self) -> None:
        """Process transmit queues with priority scheduling."""
        while self._running:
            frame_sent = False
            # Process channels in priority order
            for channel in sorted(USBChannel, key=lambda c: self._channel_priorities[c]):
                with self._lock:
                    if self._tx_queues[channel]:
                        frame = self._tx_queues[channel].popleft()
                        frame_sent = True
                    else:
                        continue

                if self.transport.send(frame):
                    with self._lock:
                        self._stats['frames_sent'] += 1
                        self._stats['bytes_sent'] += len(frame.payload) + 18
                else:
                    # Re-queue on failure
                    with self._lock:
                        self._tx_queues[channel].appendleft(frame)
                    time.sleep(0.001)  # Brief backoff

            if not frame_sent:
                time.sleep(0.001)  # No frames to send

    def _process_rx_loop(self) -> None:
        """Main receive loop."""
        while self._running:
            frame = self.transport.receive()
            if frame is None:
                time.sleep(0.001)
                continue

            with self._lock:
                self._stats['frames_received'] += 1
                self._stats['bytes_received'] += len(frame.payload) + 18

            # Dispatch to channel callbacks
            callbacks = self._callbacks.get(frame.channel, [])
            for callback in callbacks:
                try:
                    callback(frame)
                except Exception as e:
                    log.error(f"Callback error on channel {frame.channel}: {e}")

    def start(self) -> bool:
        """Start the transport manager."""
        if not self.transport.connect():
            return False
        self._running = True
        self._rx_thread = threading.Thread(target=self._process_rx_loop, name="usb-rx", daemon=True)
        self._tx_thread = threading.Thread(target=self._process_tx_queue, name="usb-tx", daemon=True)
        self._rx_thread.start()
        self._tx_thread.start()
        return True

    def stop(self) -> None:
        """Stop the transport manager."""
        self._running = False
        if self._rx_thread:
            self._rx_thread.join(timeout=1.0)
        if self._tx_thread:
            self._tx_thread.join(timeout=1.0)
        self.transport.disconnect()

    def get_stats(self) -> Dict[str, Any]:
        """Get transport statistics."""
        with self._lock:
            stats = self._stats.copy()
            stats['queue_depths'] = {ch.name: len(q) for ch, q in self._tx_queues.items()}
        return stats


# Android USB Accessory implementation
class AndroidUSBTransport(USBTransport):
    """USB transport using Android USB Accessory mode."""

    def __init__(self, accessory_fd: int, vid: int = 0x18D1, pid: int = 0x4EE2):
        self._fd = accessory_fd
        self._vid = vid
        self._pid = pid
        self._connected = False
        self._rx_buffer = bytearray()
        self._lock = threading.Lock()
        self._read_thread: Optional[threading.Thread] = None
        self._running = False
        self._frame_queue: deque = deque()
        self._frame_lock = threading.Lock()

    def connect(self) -> bool:
        if self._connected:
            return True
        try:
            # In real implementation, this would use Android's USB Accessory API
            # via JNI or a Python-Android bridge (e.g., Chaquopy)
            self._connected = True
            self._running = True
            self._read_thread = threading.Thread(target=self._read_loop, name="usb-read", daemon=True)
            self._read_thread.start()
            return True
        except Exception as e:
            log.error(f"Failed to connect USB accessory: {e}")
            return False

    def disconnect(self) -> None:
        self._connected = False
        self._running = False
        if self._read_thread:
            self._read_thread.join(timeout=1.0)

    def send(self, frame: USBFrame) -> bool:
        if not self._connected:
            return False
        try:
            data = frame.serialize()
            # Write with length prefix for framing
            length_prefix = struct.pack('<I', len(data))
            os.write(self._fd, length_prefix + data)
            return True
        except Exception as e:
            log.error(f"USB send failed: {e}")
            return False

    def receive(self) -> Optional[USBFrame]:
        with self._frame_lock:
            if self._frame_queue:
                return self._frame_queue.popleft()
        return None

    def is_connected(self) -> bool:
        return self._connected

    def get_stats(self) -> Dict[str, Any]:
        with self._frame_lock:
            queue_depth = len(self._frame_queue)
        return {'connected': self._connected, 'queue_depth': queue_depth}

    def _read_loop(self) -> None:
        while self._running and self._connected:
            try:
                # Read length prefix
                length_bytes = os.read(self._fd, 4)
                if len(length_bytes) < 4:
                    time.sleep(0.001)
                    continue
                length = struct.unpack('<I', length_bytes)[0]

                # Read frame data
                data = bytearray()
                while len(data) < length:
                    chunk = os.read(self._fd, length - len(data))
                    if not chunk:
                        break
                    data.extend(chunk)

                if len(data) == length:
                    frame = USBFrame.deserialize(bytes(data))
                    if frame:
                        with self._frame_lock:
                            self._frame_queue.append(frame)
            except Exception as e:
                log.error(f"USB read error: {e}")
                time.sleep(0.01)


# macOS USB Host implementation
class MacUSBHostTransport(USBTransport):
    """USB transport for macOS acting as USB host."""

    def __init__(self, device_path: str = "/dev/cu.usbmodem*"):
        self._device_path = device_path
        self._serial = None
        self._connected = False
        self._running = False
        self._frame_queue: deque = deque()
        self._frame_lock = threading.Lock()
        self._read_thread: Optional[threading.Thread] = None
        self._write_lock = threading.Lock()

    def connect(self) -> bool:
        if self._connected:
            return True
        try:
            import serial
            # Find USB device
            import glob
            devices = glob.glob(self._device_path)
            if not devices:
                log.error(f"No USB device found at {self._device_path}")
                return False

            self._serial = serial.Serial(
                devices[0],
                baudrate=115200,  # Not used for USB CDC but required
                timeout=0.01,
                write_timeout=0.1
            )
            self._connected = True
            self._running = True
            self._read_thread = threading.Thread(target=self._read_loop, name="usb-read", daemon=True)
            self._read_thread.start()
            log.info(f"Connected to USB device: {devices[0]}")
            return True
        except Exception as e:
            log.error(f"Failed to connect USB host: {e}")
            return False

    def disconnect(self) -> None:
        self._connected = False
        self._running = False
        if self._read_thread:
            self._read_thread.join(timeout=1.0)
        if self._serial:
            try:
                self._serial.close()
            except:
                pass

    def send(self, frame: USBFrame) -> bool:
        if not self._connected or not self._serial:
            return False
        try:
            data = frame.serialize()
            # Length prefix for framing
            length_prefix = struct.pack('<I', len(data))
            with self._write_lock:
                self._serial.write(length_prefix + data)
                self._serial.flush()
            return True
        except Exception as e:
            log.error(f"USB send failed: {e}")
            return False

    def receive(self) -> Optional[USBFrame]:
        with self._frame_lock:
            if self._frame_queue:
                return self._frame_queue.popleft()
        return None

    def is_connected(self) -> bool:
        return self._connected and self._serial is not None and self._serial.is_open

    def get_stats(self) -> Dict[str, Any]:
        with self._frame_lock:
            queue_depth = len(self._frame_queue)
        return {'connected': self.is_connected(), 'queue_depth': queue_depth}

    def _read_loop(self) -> None:
        while self._running and self._connected and self._serial and self._serial.is_open:
            try:
                # Read length prefix (4 bytes)
                length_bytes = self._serial.read(4)
                if len(length_bytes) < 4:
                    time.sleep(0.001)
                    continue
                length = struct.unpack('<I', length_bytes)[0]

                # Read frame data
                data = bytearray()
                while len(data) < length:
                    chunk = self._serial.read(length - len(data))
                    if not chunk:
                        break
                    data.extend(chunk)

                if len(data) == length:
                    frame = USBFrame.deserialize(bytes(data))
                    if frame:
                        with self._frame_lock:
                            self._frame_queue.append(frame)
            except Exception as e:
                log.error(f"USB read error: {e}")
                time.sleep(0.01)


# Fallback USB transport using ADB
class ADBTransport(USBTransport):
    """USB transport using ADB port forwarding."""

    def __init__(self, local_port: int = 47777, remote_port: int = 47778):
        self._local_port = local_port
        self._remote_port = remote_port
        self._server_socket = None
        self._client_socket = None
        self._connected = False
        self._running = False
        self._frame_queue: deque = deque()
        self._frame_lock = threading.Lock()
        self._accept_thread: Optional[threading.Thread] = None
        self._read_thread: Optional[threading.Thread] = None

    def connect(self) -> bool:
        if self._connected:
            return True
        try:
            # Setup ADB reverse port forwarding
            import subprocess
            result = subprocess.run(
                ['adb', 'reverse', f'tcp:{self._remote_port}', f'tcp:{self._local_port}'],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode != 0:
                log.error(f"ADB reverse failed: {result.stderr}")
                return False

            # Start server socket
            self._server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self._server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            self._server_socket.bind(('127.0.0.1', self._local_port))
            self._server_socket.listen(1)
            self._server_socket.settimeout(1.0)

            self._connected = True
            self._running = True
            self._accept_thread = threading.Thread(target=self._accept_loop, name="adb-accept", daemon=True)
            self._accept_thread.start()
            log.info(f"ADB transport listening on port {self._local_port}")
            return True
        except Exception as e:
            log.error(f"ADB transport connect failed: {e}")
            return False

    def disconnect(self) -> None:
        self._running = False
        self._connected = False
        if self._accept_thread:
            self._accept_thread.join(timeout=1.0)
        if self._read_thread:
            self._read_thread.join(timeout=1.0)
        if self._client_socket:
            try:
                self._client_socket.close()
            except:
                pass
        if self._server_socket:
            try:
                self._server_socket.close()
            except:
                pass
        # Clean up ADB reverse
        try:
            subprocess.run(['adb', 'reverse', '--remove', f'tcp:{self._remote_port}'], timeout=2)
        except:
            pass

    def send(self, frame: USBFrame) -> bool:
        if not self._connected or not self._client_socket:
            return False
        try:
            data = frame.serialize()
            length_prefix = struct.pack('<I', len(data))
            self._client_socket.sendall(length_prefix + data)
            return True
        except Exception as e:
            log.error(f"ADB send failed: {e}")
            self._connected = False
            return False

    def receive(self) -> Optional[USBFrame]:
        with self._frame_lock:
            if self._frame_queue:
                return self._frame_queue.popleft()
        return None

    def is_connected(self) -> bool:
        return self._connected and self._client_socket is not None

    def get_stats(self) -> Dict[str, Any]:
        with self._frame_lock:
            queue_depth = len(self._frame_queue)
        return {'connected': self.is_connected(), 'queue_depth': queue_depth}

    def _accept_loop(self) -> None:
        while self._running:
            try:
                client, addr = self._server_socket.accept()
                log.info(f"ADB client connected from {addr}")
                self._client_socket = client
                self._client_socket.settimeout(0.1)
                self._read_thread = threading.Thread(target=self._read_loop, name="adb-read", daemon=True)
                self._read_thread.start()
            except socket.timeout:
                continue
            except Exception as e:
                if self._running:
                    log.error(f"ADB accept error: {e}")
                break

    def _read_loop(self) -> None:
        while self._running and self._connected and self._client_socket:
            try:
                length_bytes = self._recv_exact(4)
                if not length_bytes:
                    break
                length = struct.unpack('<I', length_bytes)[0]

                data = self._recv_exact(length)
                if not data or len(data) != length:
                    break

                frame = USBFrame.deserialize(data)
                if frame:
                    with self._frame_lock:
                        self._frame_queue.append(frame)
            except Exception as e:
                log.error(f"ADB read error: {e}")
                break

        self._connected = False

    def _recv_exact(self, n: int) -> Optional[bytes]:
        if not self._client_socket:
            return None
        data = bytearray()
        while len(data) < n:
            try:
                chunk = self._client_socket.recv(n - len(data))
                if not chunk:
                    return None
                data.extend(chunk)
            except socket.timeout:
                continue
            except Exception:
                return None
        return bytes(data)

    def is_connected(self) -> bool:
        return self._connected

    def get_stats(self) -> Dict[str, Any]:
        with self._frame_lock:
            queue_depth = len(self._frame_queue)
        return {'connected': self.is_connected(), 'queue_depth': queue_depth}


# Factory function
def create_usb_transport(platform: str = 'auto', **kwargs) -> USBTransport:
    """Create appropriate USB transport for the platform."""
    import sys
    if platform == 'auto':
        platform = sys.platform

    if platform == 'darwin':  # macOS
        return MacUSBHostTransport(**kwargs)
    elif platform == 'android' or platform.startswith('linux'):
        # Try ADB transport first (works for both USB accessory and tethering)
        return ADBTransport(**kwargs)
    else:
        raise ValueError(f"Unsupported platform: {platform}")


# Re-export for convenience
__all__ = [
    'USBChannel',
    'USBFrame',
    'USBTransport',
    'USBTransportManager',
    'AndroidUSBTransport',
    'MacUSBHostTransport',
    'ADBTransport',
    'create_usb_transport',
]