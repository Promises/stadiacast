"""Shield mode's sink over UDP (``--shield-sink udp://HOST:PORT``): a controller's whole input
state to a receiver on the Shield, and the Shield's rumble back.

A controller in Shield mode whose Shield does not stream (:mod:`stadiacast.lobby`) has no virtual
pad here; a receiver on the Shield makes one there (root, uinput) from what this sink sends. The
wire format is ``docs/shield-sink.md``, version :data:`VERSION`, and :func:`encode` /
:func:`decode` are its reference: a receiver can be checked against them.

Why UDP: a report that arrives late is worth nothing, so nothing is resent on loss; the newest
report wins (each carries the full state and a sequence number), and the state is sent again
every :data:`KEEPALIVE` seconds while it does not change, so a lost packet is healed within that
and the receiver can tell a controller that is still there from one that is gone.

The socket is connected to the receiver's address, so only datagrams from it are read: the
receiver answers from the port it listens on.
"""

from __future__ import annotations

import asyncio
import secrets
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from stadiacast.gamepad import STICK_MAX, STICK_MIN, TRIGGER_MAX, Button, GamepadState

MAGIC = b"SS"
VERSION = 1
#: Packet types. STATE and RELEASE go to the receiver; HELLO and RUMBLE come from it.
STATE, RELEASE, HELLO, RUMBLE = 1, 2, 3, 4
#: magic, version, type, slot, flags (0), session, sequence
HEADER = struct.Struct("<2sBBBBII")
#: buttons (the Stadia bits of :class:`~stadiacast.gamepad.Button`), lx, ly, rx, ry, l2, r2
STATE_BODY = struct.Struct("<IhhhhBB")
#: left (large) motor, right (small) motor, milliseconds it lasts (0: :data:`RUMBLE_DEFAULT_MS`)
RUMBLE_BODY = struct.Struct("<HHH")
#: How many controllers may feed the Shield at once: a slot is the receiver's pad number.
SLOTS = 4
#: Seconds between two sends of a state that did not change.
KEEPALIVE = 0.1
#: A RELEASE is sent this many times, a keepalive apart: it is the one packet whose loss the
#: receiver would notice late (only by its timeout).
RELEASE_REPEATS = 3
#: Seconds a receiver counts as there after its last HELLO (it sends one a second).
PEER_FRESH = 3.0
#: Seconds between two tries to open the socket when it could not be (no route yet at boot).
REOPEN = 5.0
#: How long a RUMBLE that gives no time lasts. A rumble always ends by itself: one that held until
#: the next packet would run on for ever if the receiver died in between. A receiver that wants a
#: longer one sends it again before it ends.
RUMBLE_DEFAULT_MS = 1000

_KNOWN_BUTTONS = sum(int(button) for button in Button)


def parse_sink_url(url: str) -> tuple[str, int]:
    """``udp://HOST:PORT``: the receiver's host and port."""
    parts = urlsplit(url)
    if parts.scheme != "udp" or not parts.hostname or parts.path not in ("", "/") or parts.query or parts.fragment:
        raise ValueError(f"{url!r}: give the Shield's receiver as udp://HOST:PORT")
    try:
        port = parts.port
    except ValueError:
        port = None
    if not port:
        raise ValueError(f"{url!r}: the port is a number from 1 to 65535")
    return parts.hostname, port


@dataclass(frozen=True)
class Packet:
    """One packet, either way."""

    type: int
    slot: int
    session: int
    seq: int
    state: GamepadState | None = None  # STATE
    rumble: tuple[int, int, int] | None = None  # RUMBLE: left, right, ms


def encode(packet: Packet) -> bytes:
    """The bytes of a packet. A state's values are clamped to their fields, and its buttons to
    the Stadia bits that exist."""
    head = HEADER.pack(MAGIC, VERSION, packet.type, packet.slot, 0, packet.session, packet.seq)
    if packet.type == STATE:
        s = packet.state or GamepadState()

        def stick(v: int) -> int:  # the game session's fields are wider than 16 bits
            return max(STICK_MIN, min(STICK_MAX, v))

        def trigger(v: int) -> int:
            return max(0, min(TRIGGER_MAX, v))

        body = STATE_BODY.pack(
            s.buttons & _KNOWN_BUTTONS, stick(s.lx), stick(s.ly), stick(s.rx), stick(s.ry), trigger(s.l2), trigger(s.r2)
        )
        return head + body
    if packet.type == RUMBLE:
        return head + RUMBLE_BODY.pack(*(packet.rumble or (0, 0, 0)))
    return head


def decode(data: bytes) -> Packet:
    """A packet from its bytes. Raises ValueError for anything that is not a version 1 packet of a
    known type and length; bytes after the body are allowed (a later minor version may add some)."""
    if len(data) < HEADER.size:
        raise ValueError(f"{len(data)} bytes: shorter than the {HEADER.size}-byte header")
    magic, version, kind, slot, _flags, session, seq = HEADER.unpack_from(data)
    if magic != MAGIC:
        raise ValueError(f"magic {magic!r}, not {MAGIC!r}")
    if version != VERSION:
        raise ValueError(f"version {version}, not {VERSION}")
    if kind == STATE:
        if len(data) < HEADER.size + STATE_BODY.size:
            raise ValueError("a STATE shorter than its body")
        buttons, lx, ly, rx, ry, l2, r2 = STATE_BODY.unpack_from(data, HEADER.size)
        state = GamepadState(buttons=buttons, lx=lx, ly=ly, rx=rx, ry=ry, l2=l2, r2=r2)
        return Packet(kind, slot, session, seq, state=state)
    if kind == RUMBLE:
        if len(data) < HEADER.size + RUMBLE_BODY.size:
            raise ValueError("a RUMBLE shorter than its body")
        return Packet(kind, slot, session, seq, rumble=RUMBLE_BODY.unpack_from(data, HEADER.size))
    if kind in (RELEASE, HELLO):
        return Packet(kind, slot, session, seq)
    raise ValueError(f"unknown packet type {kind}")


@dataclass
class _Feed:
    """One controller on the sink: its slot and session there, and what was sent last."""

    slot: int
    session: int
    seq: int = 0
    state: GamepadState = field(default_factory=GamepadState)
    sent_at: float = 0.0


class _Protocol(asyncio.DatagramProtocol):
    def __init__(self, sink: UdpShieldSink) -> None:
        self.sink = sink

    def datagram_received(self, data: bytes, _addr: tuple[str, int]) -> None:
        self.sink._received(data)

    def error_received(self, exc: Exception) -> None:
        self.sink._error(exc)  # an ICMP unreachable: no receiver listens yet


class UdpShieldSink:
    """The sink the lobby feeds (:class:`~stadiacast.lobby.ShieldSink`), over UDP to ``host:port``."""

    def __init__(
        self,
        host: str,
        port: int,
        log: Callable[..., Any],
        *,
        keepalive: float = KEEPALIVE,
        clock: Callable[[], float] = time.monotonic,
        session: Callable[[], int] = lambda: secrets.randbits(32),
    ) -> None:
        self.host, self.port = host, port
        self.log = log
        self.keepalive = keepalive
        self._clock = clock
        self._new_session = session
        #: The Shield's rumble for a controller: ``(label, left, right, ms)``; the lobby.
        self.on_rumble: Callable[[str, int, int, int], None] | None = None
        self._feeds: dict[str, _Feed] = {}  # label -> its feed
        self._releasing: list[tuple[_Feed, int]] = []  # released feeds, and how many RELEASEs are still to go
        self._transport: asyncio.DatagramTransport | None = None
        self._task: asyncio.Task[None] | None = None
        self._peer_at: float | None = None
        self.sent = 0
        self.received = 0
        self.dropped = 0  # datagrams from the receiver that were not packets, or for no feed
        self.error: str | None = None

    @property
    def url(self) -> str:
        return f"udp://{self.host}:{self.port}"

    # ---- the receiver's side (start, stop, status) ------------------------------------------
    async def start(self) -> None:
        """Open the socket and send from now. A socket that cannot be opened (no route to the
        Shield yet at boot) does not stop the receiver: it is tried again every :data:`REOPEN`
        seconds, and what the lobby sends meanwhile is dropped."""
        await self._open()
        self._task = asyncio.get_running_loop().create_task(self._run())
        self.log("shield_sink_start", target=self.url, open=self._transport is not None)

    async def _open(self) -> None:
        try:
            transport, _ = await asyncio.get_running_loop().create_datagram_endpoint(
                lambda: _Protocol(self), remote_addr=(self.host, self.port)
            )
        except OSError as e:
            self._error(e)
            return
        self._transport = transport

    async def _run(self) -> None:
        while self._transport is None:
            await asyncio.sleep(REOPEN)
            await self._open()
        while True:
            await asyncio.sleep(self.keepalive)
            self._tick()

    async def stop(self) -> None:
        """Release every controller (the Shield's pads go), then close."""
        for label in list(self._feeds):
            self.release(label)
        for feed, _ in self._releasing:
            self._send(Packet(RELEASE, feed.slot, feed.session, self._next(feed)))
        self._releasing.clear()
        if self._task is not None:
            self._task.cancel()
            self._task = None
        if self._transport is not None:
            self._transport.close()
            self._transport = None

    def status(self) -> dict[str, Any]:
        """What ``/_status`` shows under ``lobby.shield_sink``."""
        heard = None if self._peer_at is None else round(self._clock() - self._peer_at, 1)
        return {
            "target": self.url,
            "pads": {label: feed.slot for label, feed in self._feeds.items()},
            "receiver_heard_s_ago": heard,
            "receiver": heard is not None and heard <= PEER_FRESH,
            "sent": self.sent,
            "received": self.received,
            "dropped": self.dropped,
            "error": self.error,
        }

    # ---- the lobby's side ---------------------------------------------------------------------
    def open(self, label: str) -> None:
        if label in self._feeds:
            return
        taken = {feed.slot for feed in self._feeds.values()}
        slot = next((n for n in range(SLOTS) if n not in taken), None)
        if slot is None:
            self.log("shield_sink_full", controller=label, slots=SLOTS)
            return
        feed = self._feeds[label] = _Feed(slot, self._new_session())
        self.log("shield_sink_open", controller=label, slot=slot, session=f"{feed.session:08x}")
        self._send_state(feed, GamepadState())  # the receiver makes its pad now, at rest

    def feed(self, label: str, state: GamepadState) -> None:
        feed = self._feeds.get(label)
        if feed is not None and state != feed.state:
            self._send_state(feed, state)

    def release(self, label: str) -> None:
        feed = self._feeds.pop(label, None)
        if feed is None:
            return
        self._send(Packet(RELEASE, feed.slot, feed.session, self._next(feed)))
        if RELEASE_REPEATS > 1:
            self._releasing.append((feed, RELEASE_REPEATS - 1))
        self.log("shield_sink_release", controller=label, slot=feed.slot)

    # ---- sending ----------------------------------------------------------------------------
    @staticmethod
    def _next(feed: _Feed) -> int:
        feed.seq = (feed.seq + 1) & 0xFFFFFFFF
        return feed.seq

    def _send_state(self, feed: _Feed, state: GamepadState) -> None:
        feed.state, feed.sent_at = state, self._clock()
        self._send(Packet(STATE, feed.slot, feed.session, self._next(feed), state=state))

    def _send(self, packet: Packet) -> None:
        if self._transport is None:
            return  # not started, or stopped: nobody to send to
        self._transport.sendto(encode(packet))
        self.sent += 1

    def _tick(self) -> None:
        """The state of every controller whose state did not change for a keepalive, and the
        RELEASEs still to repeat."""
        now = self._clock()
        for feed in self._feeds.values():
            if now - feed.sent_at >= self.keepalive:
                self._send_state(feed, feed.state)
        releasing, self._releasing = self._releasing, []
        for feed, left in releasing:
            self._send(Packet(RELEASE, feed.slot, feed.session, self._next(feed)))
            if left > 1:
                self._releasing.append((feed, left - 1))

    # ---- receiving --------------------------------------------------------------------------
    def _received(self, data: bytes) -> None:
        self.received += 1
        try:
            packet = decode(data)
        except ValueError as e:
            self.dropped += 1
            self.log("shield_sink_unreadable", _quiet=True, error=str(e), size=len(data))
            return
        if packet.type == HELLO:
            if self._peer_at is None or self._clock() - self._peer_at > PEER_FRESH:
                self.log("shield_sink_receiver", heard=True)
            self._peer_at = self._clock()
            self.error = None
            return
        if packet.type != RUMBLE or packet.rumble is None:
            self.dropped += 1
            return
        label = next(
            (lb for lb, f in self._feeds.items() if f.slot == packet.slot and f.session == packet.session), None
        )
        if label is None:  # for a pad that is gone, or one of an earlier session in the slot
            self.dropped += 1
            return
        left, right, ms = packet.rumble
        if self.on_rumble is not None:
            self.on_rumble(label, left, right, ms or RUMBLE_DEFAULT_MS)

    def _error(self, exc: Exception) -> None:
        text = f"{type(exc).__name__}: {exc}"
        if text != self.error:
            self.log("shield_sink_error", _quiet=True, error=text)
        self.error = text


__all__ = [
    "HEADER",
    "HELLO",
    "KEEPALIVE",
    "MAGIC",
    "RELEASE",
    "RUMBLE",
    "RUMBLE_BODY",
    "RUMBLE_DEFAULT_MS",
    "SLOTS",
    "STATE",
    "STATE_BODY",
    "VERSION",
    "Packet",
    "UdpShieldSink",
    "decode",
    "encode",
    "parse_sink_url",
]
