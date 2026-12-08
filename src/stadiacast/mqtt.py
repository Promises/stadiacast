"""The controllers as MQTT topics, with Home Assistant discovery (``--mqtt``, the ``mqtt`` extra).

Every controller is published under its serial number, which it keeps across boots, receivers
and slots: a retained JSON state (battery, whether it charges, whether it is connected, the
headset, when it was last heard from) and a retained availability (``online`` while it is
connected). The receiver's own status topic is ``online`` while it runs and its last will
``offline``. With discovery on, Home Assistant makes a device of every controller with a battery
sensor, a charging and a connected binary sensor, and a device of the receiver with an online
binary sensor.

The bridge follows the controllers through :meth:`Receiver.watch_controllers` alone, and runs in
a task of its own: a broker that cannot be reached, refuses the login or goes away is logged and
tried again with a growing pause, and the controllers never wait for it. aiomqtt is imported only
when the bridge starts, so the rest of the module needs no extra.

With ``--lobby``, :class:`LobbyBridge` carries the pad lobby (:mod:`stadiacast.lobby`) on a
connection of its own, whose last will clears the lobby's retained state.
"""

from __future__ import annotations

import asyncio
import contextlib
import datetime
import json
import re
import socket
import ssl
import time
from collections import deque
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from stadiacast import __version__
from stadiacast.controller import ControllerSnapshot
from stadiacast.errors import SetupError
from stadiacast.lobby import OFFLINE_STATE

if TYPE_CHECKING:
    from stadiacast.config import Config
    from stadiacast.lobby import Lobby
    from stadiacast.log import EventLog
    from stadiacast.receiver import Receiver

#: Seconds between two publications of a controller's state when nothing in it changed, so its
#: ``last_seen`` stays current and a retained state that was lost is put back.
HEARTBEAT = 60.0
#: The pause before the first new attempt after the broker went away or could not be reached, and
#: the longest it grows to (seconds).
RETRY_FIRST, RETRY_MAX = 2.0, 60.0
#: Seconds the bridge waits for the broker to take its last messages when the receiver stops.
STOP_TIMEOUT = 3.0
#: What a topic segment or an id is made of here; anything else becomes ``_``.
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]+")
DEFAULT_PORTS = {"mqtt": 1883, "mqtts": 8883}
ONLINE, OFFLINE = "online", "offline"
PROJECT_URL = "https://github.com/jkfran/stadiacast"


def parse_broker_url(url: str) -> tuple[str, int, bool]:
    """``mqtt://HOST[:PORT]`` or ``mqtts://HOST[:PORT]`` (TLS): the host, the port and whether TLS is
    used. A user or a password in the URL is refused: a password on the command line is in ``ps``
    and in the service manager's journal, so it comes from ``--mqtt-password-file``."""
    parts = urlsplit(url)
    if parts.scheme not in DEFAULT_PORTS:
        raise ValueError(f"{url!r}: give the broker as mqtt://HOST[:PORT] or mqtts://HOST[:PORT]")
    if parts.username is not None or parts.password is not None:
        raise ValueError(f"{url!r}: give the user with --mqtt-username and the password with --mqtt-password-file")
    try:
        port = parts.port or DEFAULT_PORTS[parts.scheme]
    except ValueError:
        raise ValueError(f"{url!r}: the port is not a number from 1 to 65535") from None
    if not parts.hostname or parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ValueError(f"{url!r}: give the broker as mqtt://HOST[:PORT] or mqtts://HOST[:PORT]")
    return parts.hostname, port, parts.scheme == "mqtts"


def safe_id(text: str) -> str:
    """``text`` as a topic segment and a part of an id: letters, digits, ``_`` and ``-``."""
    return _UNSAFE.sub("_", text.strip()).strip("_") or "_"


@dataclass(frozen=True)
class MqttSettings:
    """Where the bridge publishes, and as whom."""

    host: str
    port: int = 1883
    tls: bool = False
    username: str | None = None
    password: str | None = field(default=None, repr=False)  # never in a traceback or a log
    prefix: str = "stadiacast"
    discovery_prefix: str | None = "homeassistant"  # None: no Home Assistant discovery
    node: str = "stadiacast"  # this receiver in topics and ids: its host name

    @classmethod
    def from_config(cls, cfg: Config) -> MqttSettings:
        """The settings of ``--mqtt``, with the password read from its file."""
        host, port, tls = parse_broker_url(cfg.mqtt)
        password = None
        if cfg.mqtt_password_file:
            try:
                with open(cfg.mqtt_password_file, encoding="utf-8") as fh:
                    password = fh.readline().rstrip("\r\n")
            except OSError as e:
                raise SetupError(f"--mqtt-password-file: {e.strerror or e} ({cfg.mqtt_password_file})") from None
        return cls(
            host=host,
            port=port,
            tls=tls,
            username=cfg.mqtt_username or None,
            password=password,
            prefix=cfg.mqtt_prefix.strip("/") or "stadiacast",
            discovery_prefix=cfg.mqtt_discovery_prefix.strip("/") or None,
            node=safe_id(socket.gethostname().split(".")[0].lower()),
        )

    @property
    def client_id(self) -> str:
        return f"stadiacast-{self.node}"

    @property
    def status_topic(self) -> str:
        """The receiver's ``online`` / ``offline``, its last will the second."""
        return f"{self.prefix}/receiver/{self.node}/status"

    def controller_topic(self, serial: str, leaf: str) -> str:
        return f"{self.prefix}/controller/{safe_id(serial)}/{leaf}"


def iso_time(epoch: float) -> str:
    return datetime.datetime.fromtimestamp(epoch, datetime.UTC).isoformat(timespec="seconds")


def state_payload(snap: ControllerSnapshot, now: float | None = None) -> dict[str, Any]:
    """The retained state of one controller. A connected controller is heard from every second
    or two, so it was last seen now; one that is not, when it was."""
    now = time.time() if now is None else now
    return {
        "serial": snap.serial,
        "controller": snap.label,
        "connected": snap.connected,
        "battery_percent": snap.battery_percent,
        "charging": snap.charging,
        "charge_state": snap.charge_state,
        "headset": snap.headset,
        "firmware": snap.firmware,
        "last_seen": iso_time(now if snap.connected else snap.last_seen),
    }


def _origin() -> dict[str, str]:
    return {"name": "Stadiacast", "sw_version": __version__, "support_url": PROJECT_URL}


def receiver_device(settings: MqttSettings) -> dict[str, Any]:
    return {
        "identifiers": [f"stadiacast_{settings.node}"],
        "name": f"Stadiacast {settings.node}",
        "manufacturer": "Stadiacast",
        "model": "Stadiacast receiver",
        "sw_version": __version__,
    }


def controller_device(settings: MqttSettings, snap: ControllerSnapshot) -> dict[str, Any]:
    assert snap.serial is not None
    device: dict[str, Any] = {
        "identifiers": [snap.serial],
        "name": f"Stadia Controller {snap.serial[-4:]}",
        "manufacturer": "Google",
        "model": "Stadia Controller",
        "serial_number": snap.serial,
        "via_device": f"stadiacast_{settings.node}",
    }
    if snap.firmware:
        device["sw_version"] = snap.firmware
    if snap.hardware:
        device["hw_version"] = snap.hardware
    return device


def discovery_messages(settings: MqttSettings, snap: ControllerSnapshot) -> list[tuple[str, dict[str, Any]]]:
    """Home Assistant's discovery configs for one controller: ``(topic, config)`` pairs, retained.

    Battery and charging are unavailable while the controller is not connected (nothing is known
    of either then); connected itself is there for as long as the receiver is.
    """
    assert settings.discovery_prefix is not None and snap.serial is not None
    serial = safe_id(snap.serial)
    state = settings.controller_topic(snap.serial, "state")
    receiver = {"topic": settings.status_topic}
    controller = {"topic": settings.controller_topic(snap.serial, "availability")}
    common = {"state_topic": state, "device": controller_device(settings, snap), "origin": _origin()}
    entities: list[tuple[str, str, dict[str, Any]]] = [
        (
            "sensor",
            "battery",
            {
                "name": "Battery",
                "device_class": "battery",
                "unit_of_measurement": "%",
                "state_class": "measurement",
                "value_template": "{{ value_json.battery_percent }}",
                "availability": [receiver, controller],
                "availability_mode": "all",
            },
        ),
        (
            "binary_sensor",
            "charging",
            {
                "name": "Charging",
                "device_class": "battery_charging",
                # None is Home Assistant's word for unknown: a controller that never said
                "value_template": (
                    "{% if value_json.charging is none %}None{% elif value_json.charging %}ON{% else %}OFF{% endif %}"
                ),
                "availability": [receiver, controller],
                "availability_mode": "all",
            },
        ),
        (
            "binary_sensor",
            "connected",
            {
                "name": "Connected",
                "device_class": "connectivity",
                "value_template": "{{ 'ON' if value_json.connected else 'OFF' }}",
                "availability": [receiver],
            },
        ),
    ]
    return [
        (
            f"{settings.discovery_prefix}/{component}/stadiacast_{serial}/{key}/config",
            {**config, "unique_id": f"stadiacast_{serial}_{key}", **common},
        )
        for component, key, config in entities
    ]


def receiver_discovery(settings: MqttSettings) -> tuple[str, dict[str, Any]]:
    """The receiver's own device, with whether it runs: the controllers' devices hang off it."""
    assert settings.discovery_prefix is not None
    return (
        f"{settings.discovery_prefix}/binary_sensor/stadiacast_{settings.node}/online/config",
        {
            "name": "Online",
            "unique_id": f"stadiacast_{settings.node}_online",
            "device_class": "connectivity",
            "entity_category": "diagnostic",
            "state_topic": settings.status_topic,
            "payload_on": ONLINE,
            "payload_off": OFFLINE,
            "device": receiver_device(settings),
            "origin": _origin(),
        },
    )


def _encode(payload: dict[str, Any] | str) -> str:
    return payload if isinstance(payload, str) else json.dumps(payload, separators=(",", ":"), sort_keys=True)


class MqttBridge:
    """Publishes the controllers a receiver watches (:meth:`Receiver.watch_controllers`)."""

    def __init__(self, settings: MqttSettings, log: EventLog, client_factory: Any = None) -> None:
        self.settings = settings
        self.log = log
        self._client_factory = client_factory  # tests hand in a fake client; None is aiomqtt's
        self._controllers: dict[str, ControllerSnapshot] = {}  # serial -> the latest snapshot
        self._pending: set[str] = set()  # serials whose state is to be published
        #: Per serial, the device its discovery configs described on this connection: they are sent
        #: again when it changes (the firmware is known from READY on, after the controller was first seen).
        self._discovered: dict[str, dict[str, Any]] = {}
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._unwatch: Any = None
        self.connected = False
        self.published = 0
        self.error: str | None = None

    # ---- the receiver's side -----------------------------------------------------------
    def check_available(self) -> None:
        """Raise :class:`SetupError` when the client library (the ``mqtt`` extra) is missing."""
        if self._client_factory is None:
            self._client_factory = _aiomqtt_client_factory()

    def start(self, receiver: Receiver) -> None:
        """Follow the receiver's controllers and connect to the broker, in a task of its own."""
        self.check_available()
        self._unwatch = receiver.watch_controllers(self.on_controller)
        self._task = asyncio.get_running_loop().create_task(self._run())
        self.log(
            "mqtt_start",
            broker=f"{self.settings.host}:{self.settings.port}",
            tls=self.settings.tls,
            client_id=self.settings.client_id,
            status_topic=self.settings.status_topic,
            discovery=self.settings.discovery_prefix,
        )

    def on_controller(self, _event: str, snap: ControllerSnapshot) -> None:
        """A watcher of the receiver: note the controller, and wake the publisher. Never waits. Every
        event is news for the state topic, so which one it was does not matter here."""
        if snap.serial is None:  # nothing to key it by yet: its serial comes with its next request
            return
        self._controllers[snap.serial] = snap
        self._pending.add(snap.serial)
        self._wake.set()

    async def stop(self) -> None:
        """Say ``offline`` for the receiver and its controllers, and disconnect."""
        if self._unwatch is not None:
            self._unwatch()
            self._unwatch = None
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, TimeoutError):
            await asyncio.wait_for(task, STOP_TIMEOUT + 1)

    def state(self) -> dict[str, Any]:
        """What ``/_status`` shows under ``mqtt``."""
        return {
            "broker": f"{self.settings.host}:{self.settings.port}",
            "connected": self.connected,
            "published": self.published,
            "controllers": sorted(self._controllers),
            "error": self.error,
        }

    # ---- the broker's side -------------------------------------------------------------
    async def _run(self) -> None:
        retry = RETRY_FIRST
        while True:
            try:
                client = self._client_factory(self.settings)
                async with client:
                    self.connected, self.error = True, None
                    self.log("mqtt_connected", broker=f"{self.settings.host}:{self.settings.port}")
                    retry = RETRY_FIRST
                    await self._session(client)
            except Exception as e:  # aiomqtt's MqttError, and anything else: the receiver goes on
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self.connected = False
            self.log("mqtt_unavailable", error=self.error, retry_s=retry)
            await asyncio.sleep(retry)
            retry = min(RETRY_MAX, retry * 2)

    async def _session(self, client: Any) -> None:
        """One connection: announce, then publish whatever changed and the heartbeat until it ends."""
        settings = self.settings
        try:
            await self._publish(client, settings.status_topic, ONLINE)
            if settings.discovery_prefix is not None:
                await self._publish(client, *receiver_discovery(settings))
            self._discovered.clear()  # a broker that was started again may have lost them
            self._pending.update(self._controllers)
            last_beat = time.monotonic()
            while True:
                if not self._pending:
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(self._wake.wait(), max(0.0, last_beat + HEARTBEAT - time.monotonic()))
                self._wake.clear()
                if time.monotonic() - last_beat >= HEARTBEAT:
                    self._pending.update(self._controllers)
                    last_beat = time.monotonic()
                while self._pending:
                    serial = self._pending.pop()
                    try:
                        await self._publish_controller(client, self._controllers[serial])
                    except BaseException:
                        self._pending.add(serial)  # still to do, on this connection or the next
                        raise
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):  # the receiver stops: say so while the link is up
                await asyncio.wait_for(self._goodbye(client), STOP_TIMEOUT)
            raise

    async def _publish_controller(self, client: Any, snap: ControllerSnapshot) -> None:
        assert snap.serial is not None
        settings = self.settings
        device = controller_device(settings, snap)
        if settings.discovery_prefix is not None and self._discovered.get(snap.serial) != device:
            for topic, config in discovery_messages(settings, snap):
                await self._publish(client, topic, config)
            self._discovered[snap.serial] = device
        await self._publish(
            client, settings.controller_topic(snap.serial, "availability"), ONLINE if snap.connected else OFFLINE
        )
        await self._publish(client, settings.controller_topic(snap.serial, "state"), state_payload(snap))

    async def _goodbye(self, client: Any) -> None:
        """The receiver stops: its controllers are not connected to it any more, and a state that
        said they were would be read as theirs after its next start."""
        for serial, snap in self._controllers.items():
            await self._publish(client, self.settings.controller_topic(serial, "availability"), OFFLINE)
            await self._publish(
                client,
                self.settings.controller_topic(serial, "state"),
                state_payload(
                    replace(snap, connected=False, last_seen=time.time() if snap.connected else snap.last_seen)
                ),
            )
        await self._publish(client, self.settings.status_topic, OFFLINE)
        self.log("mqtt_offline", controllers=len(self._controllers))

    async def _publish(self, client: Any, topic: str, payload: dict[str, Any] | str) -> None:
        await client.publish(topic, _encode(payload), qos=1, retain=True)
        self.published += 1


#: Where each seat of the Steam box says whether it is there: ``steambox/seat/<seat_id>``, retained,
#: published by the seat's own plugin. Not under ``--mqtt-prefix``: the seats are not the receiver's.
SEAT_TOPIC = "steambox/seat"
#: How many lobby events wait for the broker at most; they are news only while it is there.
LOBBY_EVENTS_KEPT = 32


class LobbyBridge:
    """The pad lobby (:class:`~stadiacast.lobby.Lobby`) over MQTT: it hears the seats' presence and
    the commands, and publishes the lobby's retained state and its events.

    It has a connection of its own, next to :class:`MqttBridge`'s: a connection has one last will,
    that one says the receiver is offline, and the lobby's state needs its own. A receiver that
    dies would otherwise leave a retained state behind with a code that a seat goes on showing.
    """

    def __init__(self, settings: MqttSettings, log: EventLog, lobby: Lobby, client_factory: Any = None) -> None:
        self.settings = settings
        self.log = log
        self.lobby = lobby
        self._client_factory = client_factory  # tests hand in a fake client; None is aiomqtt's
        self._dirty = True
        self._events: deque[dict[str, Any]] = deque(maxlen=LOBBY_EVENTS_KEPT)
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self.connected = False
        self.published = 0
        self.received = 0
        self.error: str | None = None
        lobby.on_change = self._on_change
        lobby.on_event = self._on_event

    @property
    def state_topic(self) -> str:
        return f"{self.settings.prefix}/lobby"

    @property
    def event_topic(self) -> str:
        return f"{self.settings.prefix}/lobby/event"

    @property
    def command_topic(self) -> str:
        return f"{self.settings.prefix}/lobby/set"

    # ---- the receiver's side -----------------------------------------------------------
    def check_available(self) -> None:
        if self._client_factory is None:
            self._client_factory = _aiomqtt_client_factory(lobby=True)

    def start(self) -> None:
        self.check_available()
        self._task = asyncio.get_running_loop().create_task(self._run())
        self.log(
            "lobby_mqtt_start",
            client_id=lobby_client_id(self.settings),
            state_topic=self.state_topic,
            seats=f"{SEAT_TOPIC}/+",
            commands=self.command_topic,
        )

    async def stop(self) -> None:
        """Say the lobby is offline, and disconnect."""
        task, self._task = self._task, None
        if task is None:
            return
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError, TimeoutError):
            await asyncio.wait_for(task, STOP_TIMEOUT + 1)

    def state(self) -> dict[str, Any]:
        return {
            "connected": self.connected,
            "published": self.published,
            "received": self.received,
            "error": self.error,
        }

    def _on_change(self) -> None:
        self._dirty = True
        self._wake.set()

    def _on_event(self, event: dict[str, Any]) -> None:
        self._events.append(event)
        self._wake.set()

    # ---- the broker's side -------------------------------------------------------------
    async def _run(self) -> None:
        retry = RETRY_FIRST
        while True:
            try:
                client = self._client_factory(self.settings)
                async with client:
                    self.connected, self.error = True, None
                    self.log("lobby_mqtt_connected")
                    retry = RETRY_FIRST
                    await self._session(client)
            except Exception as e:  # aiomqtt's MqttError, and anything else: the lobby goes on without it
                self.error = f"{type(e).__name__}: {e}"
            finally:
                self.connected = False
            self.log("lobby_mqtt_unavailable", error=self.error, retry_s=retry)
            await asyncio.sleep(retry)
            retry = min(RETRY_MAX, retry * 2)

    async def _session(self, client: Any) -> None:
        """One connection: listen to the seats and the commands, then publish what changes."""
        try:
            await client.subscribe(f"{SEAT_TOPIC}/+", qos=1)
            await client.subscribe(self.command_topic, qos=1)
            # What happened while the broker was away is not news any more; the state is.
            self._events.clear()
            self._dirty = True
            reader = asyncio.ensure_future(self._read(client))
            try:
                while True:
                    await self._flush(client)
                    waiter = asyncio.ensure_future(self._wake.wait())
                    done, _ = await asyncio.wait({waiter, reader}, return_when=asyncio.FIRST_COMPLETED)
                    if reader in done:
                        waiter.cancel()
                        reader.result()  # the connection's error, if it ended in one
                        raise ConnectionError("the broker stopped sending messages")
                    self._wake.clear()
            finally:
                reader.cancel()
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):  # the receiver stops: no pads are left, and no codes
                await asyncio.wait_for(self._publish(client, self.state_topic, OFFLINE_STATE), STOP_TIMEOUT)
                self.log("lobby_mqtt_offline")
            raise

    async def _flush(self, client: Any) -> None:
        if self._dirty:
            self._dirty = False
            await self._publish(client, self.state_topic, self.lobby.payload())
        while self._events:
            event = self._events.popleft()
            try:
                await self._publish(client, self.event_topic, event, retain=False)
            except BaseException:
                self._events.appendleft(event)
                raise

    async def _read(self, client: Any) -> None:
        async for message in client.messages:
            self.received += 1
            self.on_message(str(message.topic), message.payload, bool(getattr(message, "retain", False)))

    def on_message(self, topic: str, payload: Any, retain: bool = False) -> None:
        """A message on a topic the bridge listens to: a seat's presence, or a command."""
        if isinstance(payload, (bytes, bytearray)):
            payload = bytes(payload).decode("utf-8", "replace")
        text = str(payload) if payload is not None else ""
        try:
            data = json.loads(text) if text.strip() else None
        except ValueError:
            data = text
        if topic.startswith(f"{SEAT_TOPIC}/"):
            seat = topic[len(SEAT_TOPIC) + 1 :]
            if data is not None and not isinstance(data, dict):
                self.log("lobby_seat_unreadable", seat=seat, payload=text[:200])
                return
            self.lobby.seat_presence(seat, data)  # an empty payload: the seat's presence was cleared
        elif topic == self.command_topic:
            if retain:  # a command is for now: one kept by the broker would be carried out at every connect
                self.log("lobby_command_refused", command=data, reason="a retained command")
                return
            self.lobby.command(data)

    async def _publish(self, client: Any, topic: str, payload: dict[str, Any], *, retain: bool = True) -> None:
        await client.publish(topic, _encode(payload), qos=1, retain=retain)
        self.published += 1


def lobby_client_id(settings: MqttSettings) -> str:
    return f"{settings.client_id}-lobby"


def _aiomqtt_client_factory(*, lobby: bool = False) -> Any:
    """How a bridge makes a client: aiomqtt's, with the receiver's last will, or with ``lobby``
    the lobby's (:data:`~stadiacast.lobby.OFFLINE_STATE`) on a client id of its own."""
    try:
        import aiomqtt
    except ImportError:
        raise SetupError("--mqtt needs the mqtt extra: pip install 'stadiacast[mqtt]'") from None

    def make(settings: MqttSettings) -> aiomqtt.Client:
        if lobby:
            identifier = lobby_client_id(settings)
            will = aiomqtt.Will(f"{settings.prefix}/lobby", _encode(OFFLINE_STATE), qos=1, retain=True)
        else:
            identifier = settings.client_id
            will = aiomqtt.Will(settings.status_topic, OFFLINE, qos=1, retain=True)
        return aiomqtt.Client(
            settings.host,
            settings.port,
            username=settings.username,
            password=settings.password,
            identifier=identifier,
            will=will,
            tls_context=ssl.create_default_context() if settings.tls else None,
            keepalive=30,
        )

    return make


__all__ = [
    "HEARTBEAT",
    "SEAT_TOPIC",
    "LobbyBridge",
    "MqttBridge",
    "MqttSettings",
    "discovery_messages",
    "lobby_client_id",
    "parse_broker_url",
    "receiver_discovery",
    "state_payload",
]
