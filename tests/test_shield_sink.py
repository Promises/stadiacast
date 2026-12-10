"""stadiacast.shield_sink: the wire format of docs/shield-sink.md, and the UDP sink against a
receiver played by a plain socket on loopback."""

from __future__ import annotations

import asyncio
import itertools
import socket
import struct
from typing import Any

import pytest

from stadiacast.gamepad import Button, GamepadState
from stadiacast.shield_sink import (
    HEADER,
    HELLO,
    MAGIC,
    RELEASE,
    RUMBLE,
    RUMBLE_DEFAULT_MS,
    SLOTS,
    STATE,
    STATE_BODY,
    VERSION,
    Packet,
    UdpShieldSink,
    decode,
    encode,
    parse_sink_url,
)
from tests.test_lobby import run


# ---- the wire format ----------------------------------------------------------------------
def test_the_layout_is_the_documented_one() -> None:
    assert (MAGIC, VERSION) == (b"SS", 1)
    assert (STATE, RELEASE, HELLO, RUMBLE) == (1, 2, 3, 4)
    assert (HEADER.size, STATE_BODY.size) == (14, 14)
    state = GamepadState(buttons=int(Button.A | Button.DPAD_UP), lx=-32768, ly=32767, rx=1, ry=-2, l2=3, r2=255)
    data = encode(Packet(STATE, 2, 0xDEADBEEF, 7, state=state))
    assert len(data) == 28
    assert data[:4] == b"SS\x01\x01" and data[4:6] == b"\x02\x00"  # magic, version, type; slot, flags
    assert struct.unpack_from("<II", data, 6) == (0xDEADBEEF, 7)
    assert struct.unpack_from("<IhhhhBB", data, 14) == (0x1001, -32768, 32767, 1, -2, 3, 255)
    assert decode(data) == Packet(STATE, 2, 0xDEADBEEF, 7, state=state)


def test_a_state_is_clamped_to_its_fields_and_to_the_buttons_there_are() -> None:
    wide = GamepadState(buttons=int(Button.STADIA) | 1 << 30, lx=40000, ly=-40000, l2=300, r2=-1)
    back = decode(encode(Packet(STATE, 0, 1, 1, state=wide))).state
    assert back == GamepadState(buttons=int(Button.STADIA), lx=32767, ly=-32768, l2=255, r2=0)


def test_rumble_release_and_hello_round_trip() -> None:
    for packet in (
        Packet(RUMBLE, 1, 5, 9, rumble=(65535, 0, 250)),
        Packet(RELEASE, 3, 5, 10),
        Packet(HELLO, 0, 0, 0),
    ):
        assert decode(encode(packet)) == packet
    assert len(encode(Packet(RUMBLE, 1, 5, 9, rumble=(1, 2, 3)))) == 20
    assert len(encode(Packet(HELLO, 0, 0, 0))) == 14


def test_what_is_not_a_packet() -> None:
    good = encode(Packet(STATE, 0, 1, 1, state=GamepadState()))
    assert decode(good + b"later fields") == decode(good)  # a later minor version may append
    for bad in (
        good[:13],
        b"XX" + good[2:],
        good[:2] + b"\x02" + good[3:],  # version 2
        good[:3] + b"\x09" + good[4:],  # no such type
        good[:20],  # a STATE without all of its body
        encode(Packet(RUMBLE, 0, 1, 1, rumble=(1, 1, 1)))[:16],
    ):
        with pytest.raises(ValueError):
            decode(bad)


def test_the_sink_url() -> None:
    assert parse_sink_url("udp://192.168.3.218:47900") == ("192.168.3.218", 47900)
    assert parse_sink_url("udp://shield.lan:1/") == ("shield.lan", 1)
    for bad in ("tcp://h:1", "udp://h", "udp://:1", "udp://h:0", "udp://h:99999", "udp://h:1/x", "h:1"):
        with pytest.raises(ValueError):
            parse_sink_url(bad)


# ---- the sink, with a receiver on loopback ------------------------------------------------
class Receiver:
    """The Shield's side: a UDP socket that reads what the sink sends and answers from its port."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.bind(("127.0.0.1", 0))
        self.sock.setblocking(False)
        self.port = self.sock.getsockname()[1]
        self.peer: Any = None

    async def recv(self, timeout: float = 2.0) -> Packet:
        loop = asyncio.get_running_loop()
        data, self.peer = await asyncio.wait_for(loop.sock_recvfrom(self.sock, 256), timeout)
        return decode(data)

    async def drain(self, wait: float = 0.05) -> list[Packet]:
        await asyncio.sleep(wait)
        got = []
        while True:
            try:
                data, self.peer = self.sock.recvfrom(256)
            except BlockingIOError:
                return got
            got.append(decode(data))

    def send(self, data: bytes) -> None:
        self.sock.sendto(data, self.peer)


def make_sink(rx: Receiver, **kw: Any) -> tuple[UdpShieldSink, list[tuple[str, dict[str, Any]]]]:
    records: list[tuple[str, dict[str, Any]]] = []
    sessions = itertools.count(0x100)
    kw.setdefault("keepalive", 10.0)  # no keepalives unless a test asks for them
    sink = UdpShieldSink(
        "127.0.0.1", rx.port, lambda event, **f: records.append((event, f)), session=lambda: next(sessions), **kw
    )
    return sink, records


def test_open_feed_and_release() -> None:
    async def body() -> None:
        rx = Receiver()
        sink, records = make_sink(rx)
        sink.open("c0")  # not started: nothing to send to, and no harm
        sink.release("c0")
        await sink.start()
        try:
            sink.open("c0")
            first = await rx.recv()
            assert (first.type, first.slot, first.session, first.seq) == (STATE, 0, 0x101, 1)
            assert first.state == GamepadState()  # the pad is made at rest
            sink.open("c0")  # already open: nothing
            sink.feed("c0", GamepadState(buttons=int(Button.B), lx=100))
            sink.feed("c0", GamepadState(buttons=int(Button.B), lx=100))  # the same again: not news
            sink.feed("c9", GamepadState(buttons=1))  # not on the sink
            got = await rx.drain()
            assert [(p.seq, p.state) for p in got] == [(2, GamepadState(buttons=int(Button.B), lx=100))]
            sink.release("c0")
            assert (await rx.recv()).type == RELEASE
            assert sink.status()["pads"] == {}
            assert [r[0] for r in records].count("shield_sink_open") == 2
        finally:
            await sink.stop()
            rx.sock.close()

    run(body)


def test_the_state_is_sent_again_while_it_does_not_change_and_a_release_three_times() -> None:
    async def body() -> None:
        rx = Receiver()
        sink, _ = make_sink(rx, keepalive=0.02)
        await sink.start()
        try:
            sink.open("c0")
            sink.feed("c0", GamepadState(buttons=int(Button.X)))
            got = await rx.drain(0.15)
            assert len(got) >= 4 and all(p.type == STATE for p in got)
            assert all(p.state == GamepadState(buttons=int(Button.X)) for p in got[1:])
            assert [p.seq for p in got] == sorted({p.seq for p in got})  # rising, none twice
            sink.release("c0")
            got = await rx.drain(0.15)
            assert [p.type for p in got] == [RELEASE] * 3  # and no more states
            assert len({p.seq for p in got}) == 3
        finally:
            await sink.stop()
            rx.sock.close()

    run(body)


def test_slots_are_handed_out_from_the_lowest_and_a_new_session_each_time() -> None:
    async def body() -> None:
        rx = Receiver()
        sink, records = make_sink(rx)
        await sink.start()
        try:
            for n in range(SLOTS + 1):
                sink.open(f"c{n}")
            assert sink.status()["pads"] == {"c0": 0, "c1": 1, "c2": 2, "c3": 3}
            assert records[-1] == ("shield_sink_full", {"controller": "c4", "slots": SLOTS})
            sink.release("c1")
            sink.open("c5")
            assert sink.status()["pads"]["c5"] == 1
            got = await rx.drain()
            assert [(p.type, p.slot, p.session) for p in got if p.slot == 1] == [
                (STATE, 1, 0x101),
                (RELEASE, 1, 0x101),
                (STATE, 1, 0x104),  # the slot's new pad has a session of its own (c4 got none)
            ]
        finally:
            await sink.stop()
            rx.sock.close()

    run(body)


def test_hello_and_rumble_from_the_receiver() -> None:
    async def body() -> None:
        rx = Receiver()
        sink, records = make_sink(rx)
        rumbles: list[tuple[str, int, int, int]] = []
        sink.on_rumble = lambda *a: rumbles.append(a)
        await sink.start()
        try:
            assert sink.status()["receiver"] is False and sink.status()["receiver_heard_s_ago"] is None
            sink.open("c0")
            opened = await rx.recv()
            rx.send(encode(Packet(HELLO, 0, 0, 0)))
            rx.send(encode(Packet(RUMBLE, 0, opened.session, 1, rumble=(40000, 20000, 300))))
            rx.send(encode(Packet(RUMBLE, 0, opened.session, 2, rumble=(1, 2, 0))))  # no time: the default
            rx.send(encode(Packet(RUMBLE, 0, opened.session + 1, 3, rumble=(9, 9, 9))))  # another session
            rx.send(encode(Packet(RUMBLE, 3, opened.session, 4, rumble=(9, 9, 9))))  # another slot
            rx.send(b"not a packet")
            rx.send(encode(Packet(STATE, 0, 0, 0, state=GamepadState())))  # not one a receiver sends
            await asyncio.sleep(0.05)
            assert rumbles == [("c0", 40000, 20000, 300), ("c0", 1, 2, RUMBLE_DEFAULT_MS)]
            status = sink.status()
            assert status["receiver"] is True and (status["received"], status["dropped"]) == (7, 4)
            assert [r for r in records if r[0] == "shield_sink_receiver"]
        finally:
            await sink.stop()
            rx.sock.close()

    run(body)


def test_stop_releases_every_pad() -> None:
    async def body() -> None:
        rx = Receiver()
        sink, _ = make_sink(rx)
        await sink.start()
        sink.open("c0")
        sink.open("c1")
        await sink.stop()
        got = await rx.drain()
        released = [(p.slot, p.type) for p in got if p.type == RELEASE]
        assert sorted(set(released)) == [(0, RELEASE), (1, RELEASE)] and len(released) >= 2
        sink.feed("c0", GamepadState(buttons=1))  # stopped: nothing, and no error
        rx.sock.close()

    run(body)


def test_a_socket_that_cannot_be_opened_is_tried_again_and_does_not_stop_the_start(monkeypatch) -> None:
    monkeypatch.setattr("stadiacast.shield_sink.REOPEN", 0.02)

    async def body() -> None:
        rx = Receiver()
        sink, _ = make_sink(rx)
        loop = asyncio.get_running_loop()
        real = loop.create_datagram_endpoint
        tries = 0

        async def flaky(*args: Any, **kw: Any) -> Any:
            nonlocal tries
            tries += 1
            if tries < 3:
                raise OSError(101, "Network is unreachable")
            return await real(*args, **kw)

        monkeypatch.setattr(loop, "create_datagram_endpoint", flaky)
        await sink.start()  # the first try fails: the start goes on
        sink.open("c0")  # nothing to send it with yet: dropped
        assert "unreachable" in (sink.status()["error"] or "")
        for _ in range(100):
            if sink._transport is not None:
                break
            await asyncio.sleep(0.01)
        assert tries == 3
        sink.feed("c0", GamepadState(buttons=int(Button.A)))
        assert (await rx.recv()).state == GamepadState(buttons=int(Button.A))
        await sink.stop()
        rx.sock.close()

    run(body)


def test_a_receiver_that_is_not_there_is_noted_and_not_fatal() -> None:
    async def body() -> None:
        rx = Receiver()
        rx.sock.close()  # nobody listens on the port: loopback answers with ICMP unreachable
        sink, _ = make_sink(rx)
        await sink.start()
        try:
            sink.open("c0")
            sink.feed("c0", GamepadState(buttons=1))
            sink.feed("c0", GamepadState(buttons=2))
            await asyncio.sleep(0.05)
            assert sink.status()["sent"] >= 2  # it goes on sending
        finally:
            await sink.stop()

    run(body)
