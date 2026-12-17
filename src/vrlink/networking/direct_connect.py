"""Direct phone-to-Mac connectivity without external router.

Supports multiple connection modes:
1. Wi-Fi Direct (P2P) - preferred for Android-to-Android, limited on macOS
2. Mac-hosted Wi-Fi hotspot (Internet Sharing) - most reliable on macOS
3. Ad-hoc IBSS network - legacy, limited support
4. USB tethering fallback - highest reliability, requires cable

Automatically detects capabilities and selects best available option.
"""
from __future__ import annotations

import subprocess
import socket
import time
import json
import platform
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional, List, Dict, Callable
from pathlib import Path


class ConnectionMode(Enum):
    WIFI_DIRECT = "wifi_direct"
    MAC_HOTSPOT = "mac_hotspot"
    ADHOC_IBSS = "adhoc_ibss"
    USB_TETHERING = "usb_tethering"
    EXISTING_WIFI = "existing_wifi"


@dataclass
class ConnectionProfile:
    mode: ConnectionMode
    ssid: str
    password: str
    mac_ip: str
    phone_ip: str
    subnet: str = "255.255.255.0"
    gateway: str = ""
    dns: str = ""
    bandwidth_mbps: float = 0.0
    latency_ms: float = 0.0
    is_active: bool = False
    last_seen: float = 0.0


@dataclass
class DirectConnectConfig:
    # Connection preferences (in priority order)
    preferred_modes: List[ConnectionMode] = field(default_factory=lambda: [
        ConnectionMode.MAC_HOTSPOT,
        ConnectionMode.WIFI_DIRECT,
        ConnectionMode.ADHOC_IBSS,
        ConnectionMode.USB_TETHERING,
    ])

    # Hotspot settings (macOS Internet Sharing)
    hotspot_ssid: str = "Orbitals-VR"
    hotspot_password: str = "orbitals123"
    hotspot_channel: int = 6  # 2.4 GHz for better range
    hotspot_band: str = "2.4"  # or "5"

    # Wi-Fi Direct settings
    wifi_direct_device_name: str = "Orbitals-Phone"
    wifi_direct_timeout_s: int = 30

    # Ad-hoc settings
    adhoc_ssid: str = "Orbitals-Adhoc"
    adhoc_password: str = "orbitals123"

    # Network settings
    mac_static_ip: str = "192.168.42.1"
    phone_static_ip: str = "192.168.42.2"
    subnet_mask: str = "255.255.255.0"

    # Ports
    vr_port: int = 47777
    vr_phone_port: int = 47778

    # Auto-reconnect
    auto_reconnect: bool = True
    reconnect_interval_s: float = 5.0
    max_reconnect_attempts: int = 10

    # Connection validation
    validate_on_connect: bool = True
    ping_timeout_ms: int = 1000


class DirectConnectManager:
    """Manages direct phone-to-Mac connectivity."""

    def __init__(self, config: DirectConnectConfig = None):
        self.config = config or DirectConnectConfig()
        self.current_profile: Optional[ConnectionProfile] = None
        self._callbacks: List[Callable[[ConnectionProfile, bool], None]] = []
        self._monitoring = False
        self._monitor_thread = None

    def add_callback(self, callback: Callable[[ConnectionProfile, bool], None]):
        """Register callback for connection state changes."""
        self._callbacks.append(callback)

    def _notify(self, profile: ConnectionProfile, connected: bool):
        for cb in self._callbacks:
            try:
                cb(profile, connected)
            except Exception:
                pass

    def detect_capabilities(self) -> Dict[str, bool]:
        """Detect available connectivity capabilities on this Mac."""
        caps = {
            "wifi_direct": False,
            "hotspot": False,
            "adhoc": False,
            "usb_tethering": False,
        }

        system = platform.system().lower()

        if system == "darwin":  # macOS
            # Check for Internet Sharing capability
            caps["hotspot"] = self._check_macos_hotspot_support()

            # Check for ad-hoc (IBSS) support
            caps["adhoc"] = self._check_macos_adhoc_support()

            # USB tethering (Android USB tethering appears as network interface)
            caps["usb_tethering"] = True  # Generally supported

            # Wi-Fi Direct on macOS is very limited
            caps["wifi_direct"] = False

        elif system == "linux":
            caps["wifi_direct"] = self._check_linux_wifi_direct()
            caps["hotspot"] = self._check_linux_hotspot()
            caps["adhoc"] = True
            caps["usb_tethering"] = True

        return caps

    def _check_macos_hotspot_support(self) -> bool:
        """Check if macOS can create a Wi-Fi hotspot via Internet Sharing."""
        try:
            # Check if Wi-Fi interface exists
            result = subprocess.run(
                ["networksetup", "-listallhardwareports"],
                capture_output=True, text=True, timeout=5
            )
            if "Wi-Fi" in result.stdout or "AirPort" in result.stdout:
                return True
        except Exception:
            pass
        return False

    def _check_macos_adhoc_support(self) -> bool:
        """Check if macOS supports IBSS/ad-hoc networks."""
        try:
            result = subprocess.run(
                ["/System/Library/PrivateFrameworks/Apple80211.framework/Versions/Current/Resources/airport", "-I"],
                capture_output=True, text=True, timeout=5
            )
            return "IBSS" in result.stdout or "adhoc" in result.stdout.lower()
        except Exception:
            pass
        return False

    def _check_linux_wifi_direct(self) -> bool:
        """Check Linux Wi-Fi Direct (P2P) support via wpa_supplicant."""
        try:
            result = subprocess.run(
                ["wpa_cli", "-i", "p2p-dev-wlan0", "status"],
                capture_output=True, text=True, timeout=5
            )
            return result.returncode == 0
        except Exception:
            pass
        return False

    def _check_linux_hotspot(self) -> bool:
        """Check Linux hotspot support via hostapd."""
        try:
            result = subprocess.run(
                ["which", "hostapd"],
                capture_output=True, text=True, timeout=2
            )
            return result.returncode == 0
        except Exception:
            pass
        return False

    def get_best_mode(self) -> Optional[ConnectionMode]:
        """Determine the best available connection mode."""
        caps = self.detect_capabilities()
        for mode in self.config.preferred_modes:
            if caps.get(mode.value, False):
                return mode
        # Fallback to existing Wi-Fi
        return ConnectionMode.EXISTING_WIFI

    def setup_mac_hotspot(self) -> Optional[ConnectionProfile]:
        """Configure macOS Internet Sharing for direct phone connection."""
        system = platform.system().lower()
        if system != "darwin":
            return None

        try:
            # This requires manual setup via System Preferences on macOS
            # We can only detect and guide, not fully automate due to permissions
            profile = ConnectionProfile(
                mode=ConnectionMode.MAC_HOTSPOT,
                ssid=self.config.hotspot_ssid,
                password=self.config.hotspot_password,
                mac_ip=self.config.mac_static_ip,
                phone_ip=self.config.phone_static_ip,
                subnet=self.config.subnet_mask,
                gateway=self.config.mac_static_ip,
                is_active=False,
            )

            # Try to verify if hotspot is already running
            if self._verify_hotspot_active():
                profile.is_active = True

            return profile

        except Exception as e:
            print(f"Hotspot setup failed: {e}")
            return None

    def _verify_hotspot_active(self) -> bool:
        """Check if the hotspot is currently active."""
        try:
            # Check if the static IP is assigned to Wi-Fi interface
            result = subprocess.run(
                ["ifconfig", "en0"],  # en0 is usually Wi-Fi on macOS
                capture_output=True, text=True, timeout=5
            )
            return self.config.mac_static_ip in result.stdout
        except Exception:
            pass
        return False

    def setup_adhoc_network(self) -> Optional[ConnectionProfile]:
        """Create an IBSS ad-hoc network."""
        system = platform.system().lower()

        try:
            if system == "darwin":
                # macOS ad-hoc via airport command
                cmd = [
                    "/System/Library/PrivateFrameworks/Apple80211.framework/Versions/Current/Resources/airport",
                    "--ibss", self.config.adhoc_ssid,
                    "--password", self.config.adhoc_password
                ]
            elif system == "linux":
                # Linux ad-hoc via iw/iwconfig
                cmd = ["sudo", "iwconfig", "wlan0", "mode", "ad-hoc",
                       "essid", self.config.adhoc_ssid,
                       "key", self.config.adhoc_password]
            else:
                return None

            result = subprocess.run(cmd, capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                return ConnectionProfile(
                    mode=ConnectionMode.ADHOC_IBSS,
                    ssid=self.config.adhoc_ssid,
                    password=self.config.adhoc_password,
                    mac_ip=self.config.mac_static_ip,
                    phone_ip=self.config.phone_static_ip,
                    subnet=self.config.subnet_mask,
                    is_active=True,
                )
        except Exception as e:
            print(f"Ad-hoc setup failed: {e}")
        return None

    def detect_usb_tethering(self) -> Optional[ConnectionProfile]:
        """Detect Android USB tethering connection."""
        try:
            # Look for USB ethernet/RNDIS interfaces
            result = subprocess.run(
                ["ifconfig"], capture_output=True, text=True, timeout=5
            )
            interfaces = result.stdout

            # Common USB tethering interface names
            usb_interfaces = ["enx", "usb", "rndis", "enp0s20", "enp0s21"]
            for line in interfaces.split('\n'):
                if any(iface in line for iface in usb_interfaces) and "inet " in line:
                    # Extract IP
                    parts = line.split()
                    ip = None
                    for i, part in enumerate(parts):
                        if part == "inet" and i + 1 < len(parts):
                            ip = parts[i + 1]
                            break
                    if ip and not ip.startswith("127."):
                        # Phone is typically .1 or .2 in tethering subnet
                        phone_ip = ".".join(ip.split(".")[:-1]) + ".1"
                        if phone_ip == ip:
                            phone_ip = ".".join(ip.split(".")[:-1]) + ".2"

                        return ConnectionProfile(
                            mode=ConnectionMode.USB_TETHERING,
                            ssid="USB-Tethering",
                            password="",
                            mac_ip=ip,
                            phone_ip=phone_ip,
                            subnet="255.255.255.0",
                            is_active=True,
                        )
        except Exception as e:
            print(f"USB tethering detection failed: {e}")
        return None

    def validate_connection(self, profile: ConnectionProfile) -> bool:
        """Validate connection by pinging the phone."""
        if not self.config.validate_on_connect:
            return True

        try:
            # Ping the phone IP
            result = subprocess.run(
                ["ping", "-c", "2", "-W", str(self.config.ping_timeout_ms // 1000), profile.phone_ip],
                capture_output=True, timeout=5
            )
            return result.returncode == 0
        except Exception:
            pass
        return False

    def connect(self, mode: Optional[ConnectionMode] = None) -> Optional[ConnectionProfile]:
        """Establish direct connection using specified or best mode."""
        if mode is None:
            mode = self.get_best_mode()

        print(f"Attempting connection via {mode.value}")

        profile = None
        if mode == ConnectionMode.MAC_HOTSPOT:
            profile = self.setup_mac_hotspot()
        elif mode == ConnectionMode.ADHOC_IBSS:
            profile = self.setup_adhoc_network()
        elif mode == ConnectionMode.USB_TETHERING:
            profile = self.detect_usb_tethering()
        elif mode == ConnectionMode.WIFI_DIRECT:
            profile = self._setup_wifi_direct()
        else:
            # Existing Wi-Fi - just validate
            profile = self._get_existing_wifi_profile()

        if profile and self.validate_connection(profile):
            profile.is_active = True
            profile.last_seen = time.time()
            self.current_profile = profile
            self._notify(profile, True)
            print(f"Connected via {profile.mode.value}: Mac={profile.mac_ip}, Phone={profile.phone_ip}")
            return profile
        elif profile:
            print(f"Connection validation failed for {mode.value}")
            profile.is_active = False
            self._notify(profile, False)

        return None

    def _setup_wifi_direct(self) -> Optional[ConnectionProfile]:
        """Setup Wi-Fi Direct (P2P) - limited on macOS."""
        # Wi-Fi Direct requires specific hardware/driver support
        # On macOS, this is generally not available
        # On Linux, would use wpa_cli p2p_find/p2p_connect
        return None

    def _get_existing_wifi_profile(self) -> ConnectionProfile:
        """Get profile for existing Wi-Fi network."""
        try:
            result = subprocess.run(
                ["ifconfig", "en0"], capture_output=True, text=True, timeout=5
            )
            # Extract IP from output
            ip = "192.168.1.100"  # placeholder
            for line in result.stdout.split('\n'):
                if "inet " in line and "127.0.0.1" not in line:
                    ip = line.split()[1]
                    break

            return ConnectionProfile(
                mode=ConnectionMode.EXISTING_WIFI,
                ssid="Existing-WiFi",
                password="",
                mac_ip=ip,
                phone_ip=ip,  # Will be different on phone
                subnet="255.255.255.0",
                is_active=True,
            )
        except Exception:
            pass
        return ConnectionProfile(
            mode=ConnectionMode.EXISTING_WIFI,
            ssid="Unknown",
            password="",
            mac_ip="0.0.0.0",
            phone_ip="0.0.0.0",
        )

    def auto_connect(self) -> Optional[ConnectionProfile]:
        """Automatically try all preferred modes until one works."""
        for mode in self.config.preferred_modes:
            print(f"Trying {mode.value}...")
            profile = self.connect(mode)
            if profile and profile.is_active:
                return profile
            time.sleep(1)

        # Last resort: existing Wi-Fi
        print("Trying existing Wi-Fi...")
        return self.connect(ConnectionMode.EXISTING_WIFI)

    def start_monitoring(self):
        """Start background connection monitoring with auto-reconnect."""
        if self._monitoring:
            return
        self._monitoring = True
        # Would start a background thread here
        # For now, just a placeholder

    def stop_monitoring(self):
        """Stop background monitoring."""
        self._monitoring = False

    def get_status(self) -> Dict:
        """Get current connection status."""
        if self.current_profile:
            return {
                "connected": self.current_profile.is_active,
                "mode": self.current_profile.mode.value,
                "mac_ip": self.current_profile.mac_ip,
                "phone_ip": self.current_profile.phone_ip,
                "ssid": self.current_profile.ssid,
                "last_seen": self.current_profile.last_seen,
            }
        return {"connected": False, "mode": "none"}

    def disconnect(self):
        """Disconnect current connection."""
        if self.current_profile:
            self.current_profile.is_active = False
            self._notify(self.current_profile, False)
            self.current_profile = None


def create_direct_connect(config: DirectConnectConfig = None) -> DirectConnectManager:
    """Factory function to create a DirectConnectManager."""
    return DirectConnectManager(config)


def quick_connect() -> Optional[ConnectionProfile]:
    """Quick one-shot connection attempt with defaults."""
    manager = create_direct_connect()
    return manager.auto_connect()