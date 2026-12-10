"""stadiacast.lobby's Shield mode: the Up + Y hold in and out, the controller's input to the sink,
following the Shield's stream into a seat and back (never in a seat and on the sink at once), the
idle timeout, the commands, the Shield's rumble; the flags; and the receiver wiring it together."""

from __future__ import annotations

import asyncio
import socket
from typing import Any

import pytest

from stadiacast import receiver
from stadiacast.cli import parse_args
from stadiacast.gamepad import Button, GamepadState
from stadiacast.lobby import (
    ACCEPTED,
    LEFT_PULSE,
    QUIT_COMBO,
    SHIELD_COMBO,
    SHIELD_ON,
    Lobby,
    in_use,
    sink_buttons,
)
from stadiacast.mqtt import LobbyBridge, MqttBridge, MqttSettings
from stadiacast.shield_sink import STATE, decode
from stadiacast.shield_stream import DEFAULT_SEATS, DEFAULT_STREAMS
from tests.helpers import make_receiver, wait_for
from tests.test_lobby import SERIAL0, FakeLobbyBroker, Harness, run
from tests.test_mqtt import FakeBroker
from tests.test_virtual_gamepad import _with_fake_pads

SETTINGS = MqttSettings(host="broker.lan", node="steambox")
UP_Y = SHIELD_COMBO
LEAVE = int(Button.ASSISTANT | Button.CAPTURE)
HOLD = 0.05  # the Up + Y hold in these tests, in place of 1.5 s


def ev(event: str, seat: str, via: str) -> dict[str, Any]:
    """A lobby event about c0."""
    return {"v": 1, "event": event, "controller": "c0", "name": "c0", "seat": seat, "via": via}


class FakeSink:
    """The sink as the lobby drives it. ``log`` is shared with the gate's calls, so the order of the
    two (never in a seat and on the sink at once) can be checked."""

    def __init__(self, log: list[tuple[Any, ...]]) -> None:
        self.log = log
        self.on_rumble: Any = None

    def open(self, label: str) -> None:
        self.log.append(("open", label))

    def feed(self, label: str, state: GamepadState) -> None:
        self.log.append(("feed", label, state))

    def release(self, label: str) -> None:
        self.log.append(("release", label))


class SharedGate:
    def __init__(self, log: list[tuple[Any, ...]]) -> None:
        self.log = log

    def admit(self, label: str, seat: str) -> None:
        self.log.append(("admit", label, seat))

    def dismiss(self, label: str) -> None:
        self.log.append(("dismiss", label))


class ShieldHarness(Harness):
    """A lobby with a sink, seats seat0 and seat2 online, and c0 waiting."""

    def __init__(self, *, sink: bool = True, **kw: Any) -> None:
        kw.setdefault("shield_hold", HOLD)
        kw.setdefault("leave_hold", HOLD)
        kw.setdefault("quit_hold", HOLD)
        super().__init__(**kw)
        self.calls: list[tuple[Any, ...]] = []
        self.lobby.gate = SharedGate(self.calls)  # type: ignore[assignment]
        if sink:
            self.lobby.sink = FakeSink(self.calls)
        for seat in ("seat0", "seat2"):
            self.lobby.seat_presence(seat, {"v": 1, "seat": seat, "online": True})
        self.lobby.arrive("c0")

    async def hold(self, label: str, buttons: int) -> None:
        """Hold ``buttons`` until the hold has fired, then let go of them."""
        self.send(label, buttons)
        await asyncio.sleep(HOLD * 2)
        self.send(label, 0)

    async def to_shield(self, label: str = "c0") -> None:
        await self.hold(label, UP_Y)
        assert self.lobby.payload()["pads"][0]["seat"] in ("shield", "seat0", "seat2")

    def state(self, label: str = "c0") -> tuple[str, str | None, bool]:
        pad = next(p for p in self.pads() if p["controller"] == label)
        return pad["state"], pad["seat"], pad.get("shield", False)

    def report(self, label: str, **fields: int) -> bool:
        return self.lobby.on_input(label, GamepadState(**fields))

    def fed(self) -> list[GamepadState]:
        return [c[2] for c in self.calls if c[0] == "feed"]

    def moves(self) -> list[tuple[Any, ...]]:
        """The calls that put the controller somewhere: everything but the feeds."""
        return [c for c in self.calls if c[0] != "feed"]


def pattern_steps(pattern: tuple[tuple[int, int, int, int], ...]) -> list[tuple[int, int, int]]:
    return [(left, right, on) for left, right, on, _ in pattern]


def never_both(calls: list[tuple[Any, ...]]) -> None:
    """Walk the calls: the controller is never admitted to a seat while the sink has it, nor
    opened on the sink while it has a pad in a seat."""
    on_sink = in_seat = False
    for call in calls:
        kind = call[0]
        if kind == "open":
            assert not in_seat, calls
            on_sink = True
        elif kind == "release":
            on_sink = False
        elif kind == "admit":
            assert not on_sink, calls
            in_seat = True
        elif kind == "dismiss":
            in_seat = False


# ---- pure ---------------------------------------------------------------------------------
def test_a_combo_held_whole_is_not_held_on_the_sink_and_what_counts_as_in_use() -> None:
    up, y, a = int(Button.DPAD_UP), int(Button.Y), int(Button.A)
    assert sink_buttons(up | a) == up | a
    assert sink_buttons(up | y | a) == a  # Up + Y whole: neither is held on the Shield
    assert sink_buttons(LEAVE | a) == a
    assert sink_buttons(int(Button.ASSISTANT) | y) == int(Button.ASSISTANT) | y  # halves of two combos
    assert sink_buttons(1 << 24) == 0  # a bit no button has
    assert not in_use(GamepadState(lx=3000, ry=-8000, l2=20))  # rest noise, a resting finger
    assert in_use(GamepadState(lx=-9000)) and in_use(GamepadState(r2=40))
    assert SHIELD_ON == ((24000, 65535, 90, 160), (24000, 65535, 90, 0))  # two ticks, as strong as the code tick


# ---- in and out ---------------------------------------------------------------------------
def test_holding_up_and_y_puts_a_waiting_controller_on_the_sink() -> None:
    async def body() -> None:
        h = ShieldHarness()
        game = h.games["c0"]
        assert "seat0" in h.lobby.codes
        h.send("c0", int(Button.DPAD_UP))
        h.send("c0", UP_Y)  # Up, then Y: both held
        await asyncio.sleep(HOLD / 2)
        assert h.state() == ("waiting", None, False)  # not yet
        await asyncio.sleep(HOLD)
        assert h.state() == ("joined", "shield", True)
        assert h.events[-1] == ev("joined", "shield", "combo")
        assert h.moves() == [("open", "c0")]
        assert h.lobby.codes == {} and not h.lobby.admitted("c0")  # nobody waits; no pad here
        await asyncio.sleep(0.3)
        assert game.rumbles[-2:] == pattern_steps(SHIELD_ON)  # the double tick, after the code ticks

        # still held: the hold that put it on the sink does not go on to take it off
        h.send("c0", UP_Y)
        await asyncio.sleep(HOLD * 2)
        assert h.state() == ("joined", "shield", True)
        assert h.send("c0", 0) is False  # its input goes to no pad here

    run(body)


def test_the_same_hold_or_the_leave_combo_end_shield_mode() -> None:
    async def body() -> None:
        h = ShieldHarness()
        game = h.games["c0"]
        await h.to_shield()
        game.rumbles.clear()
        await h.hold("c0", UP_Y)
        assert h.state() == ("waiting", None, False)
        assert h.events[-1] == ev("left", "shield", "combo")
        assert h.moves() == [("open", "c0"), ("release", "c0")]
        assert "seat0" in h.lobby.codes  # it waits: codes again
        await asyncio.sleep(0.05)
        assert game.rumbles == pattern_steps(LEFT_PULSE)  # one pulse

        await h.to_shield()
        await h.hold("c0", LEAVE)
        assert h.state() == ("waiting", None, False) and h.events[-1]["via"] == "combo"
        assert h.moves()[-1] == ("release", "c0")

    run(body)


def test_without_a_sink_the_hold_is_refused_with_one_pulse() -> None:
    async def body() -> None:
        h = ShieldHarness(sink=False)
        await h.hold("c0", UP_Y)
        assert h.state() == ("waiting", None, False)
        assert h.logged("lobby_shield_unavailable") and not h.events
        await asyncio.sleep(0.05)
        assert h.games["c0"].rumbles[-1] == pattern_steps(LEFT_PULSE)[0]

    run(body)


def test_up_and_y_mean_nothing_to_a_joined_controller() -> None:
    async def body() -> None:
        h = ShieldHarness()
        h.enter("c0", "seat0")
        assert h.send("c0", UP_Y) is True  # a game's buttons
        await asyncio.sleep(HOLD * 2)
        assert h.state() == ("joined", "seat0", False)

    run(body)


# ---- the sink -----------------------------------------------------------------------------
def test_every_report_goes_to_the_sink_whole_but_for_the_combos() -> None:
    async def body() -> None:
        h = ShieldHarness()
        await h.to_shield()
        a, up, y = int(Button.A), int(Button.DPAD_UP), int(Button.Y)
        assert h.report("c0", buttons=a, lx=-20000, ry=1234, l2=200) is False
        assert h.fed()[-1] == GamepadState(buttons=a, lx=-20000, ry=1234, l2=200)  # sticks and triggers as they are
        h.report("c0", buttons=a, lx=-20000, ry=1234, l2=200)  # the same again: the sink decides what is news
        assert len(h.fed()) == 3  # the release of Up + Y after the hold, and these two
        h.report("c0", buttons=up | y | a, r2=9)
        assert h.fed()[-1] == GamepadState(buttons=a, r2=9)  # Up + Y whole: let go on the Shield

    run(body)


def test_buttons_held_when_it_goes_on_the_sink_are_not_pressed_there_until_let_go() -> None:
    async def body() -> None:
        h = ShieldHarness()
        b = int(Button.B)
        h.send("c0", UP_Y | b)  # B held with the combo
        await asyncio.sleep(HOLD * 2)
        h.send("c0", b)  # Up + Y let go, B still held
        assert h.fed()[-1].buttons == 0
        h.send("c0", 0)
        h.send("c0", b)  # pressed anew: now it is
        assert h.fed()[-1].buttons == b

    run(body)


def test_the_shields_rumble_reaches_the_motors_only_while_it_is_on_the_sink() -> None:
    async def body() -> None:
        h = ShieldHarness()
        game = h.games["c0"]
        h.lobby.shield_rumble("c0", 1000, 2000, 300)  # waiting: nothing of it is on the Shield
        await h.to_shield()
        await asyncio.sleep(0.3)  # the double tick is over
        game.rumbles.clear()
        h.lobby.shield_rumble("c0", 1000, 2000, 300)
        assert game.rumbles == [(1000, 2000, 300)]
        h.lobby.shield_rumble("c9", 1, 1, 1)  # no such controller
        h.lobby.shield_stream("seat0")  # it joins the seat: the seat's game rumbles it from now
        h.lobby.shield_rumble("c0", 5, 5, 100)
        await asyncio.sleep(0.01)
        assert (5, 5, 100) not in game.rumbles

    run(body)


# ---- following the Shield's stream ----------------------------------------------------------
def test_a_controller_on_the_sink_follows_the_shields_stream_into_its_seat_and_back() -> None:
    async def body() -> None:
        h = ShieldHarness()
        game = h.games["c0"]
        await h.to_shield()
        h.lobby.shield_stream("seat0")
        assert h.state() == ("joined", "seat0", True) and h.lobby.admitted("c0")
        assert h.moves() == [("open", "c0"), ("release", "c0"), ("admit", "c0", "seat0")]  # off the sink first
        assert h.events[-1] == ev("joined", "seat0", "shield")
        fed = len(h.fed())
        assert h.send("c0", int(Button.A)) is True  # an ordinary pad now
        assert len(h.fed()) == fed  # and nothing of it goes to the sink
        await asyncio.sleep(0.4)
        assert game.rumbles[-2:] == pattern_steps(ACCEPTED)

        game.rumbles.clear()
        h.lobby.shield_stream(None)  # the stream ended (the watch waited out its grace)
        assert h.state() == ("joined", "shield", True) and not h.lobby.admitted("c0")
        assert h.moves()[-2:] == [("dismiss", "c0"), ("open", "c0")]  # its pad here goes first
        assert h.events[-1] == ev("left", "seat0", "shield")
        h.send("c0", 0)
        h.send("c0", int(Button.B))
        assert h.fed()[-1].buttons == int(Button.B)
        await asyncio.sleep(0.4)
        assert game.rumbles == pattern_steps(SHIELD_ON)  # on the sink again: the double tick
        never_both(h.calls)

    run(body)


def test_a_controller_that_goes_into_shield_mode_during_a_stream_joins_it_without_the_sink() -> None:
    async def body() -> None:
        h = ShieldHarness()
        h.lobby.shield_stream("seat2")
        await h.hold("c0", UP_Y)
        assert h.state() == ("joined", "seat2", True)
        assert [e["seat"] for e in h.events] == ["shield", "seat2"]
        assert h.moves() == [("admit", "c0", "seat2")]  # never opened on the sink

        h.lobby.shield_stream("seat0")  # the Shield streams from the other seat now: straight there
        assert h.state() == ("joined", "seat0", True)
        assert h.moves() == [("admit", "c0", "seat2"), ("dismiss", "c0"), ("admit", "c0", "seat0")]
        never_both(h.calls)

    run(body)


def test_a_stream_from_a_seat_that_is_not_online_waits_for_it_on_the_sink() -> None:
    async def body() -> None:
        h = ShieldHarness()
        h.lobby.seat_presence("seat2", {"online": False})
        await h.to_shield()
        h.lobby.shield_stream("seat2")
        assert h.state() == ("joined", "shield", True)
        h.lobby.shield_stream("seat1")  # a seat the lobby does not know: nothing
        h.lobby.shield_stream("seat2")
        h.lobby.seat_presence("seat2", {"online": True})
        assert h.state() == ("joined", "seat2", True)
        never_both(h.calls)

    run(body)


def test_the_leave_combo_during_a_stream_ends_shield_mode() -> None:
    async def body() -> None:
        h = ShieldHarness()
        await h.to_shield()
        h.lobby.shield_stream("seat0")
        await h.hold("c0", LEAVE)
        assert h.state() == ("waiting", None, False)  # not back to the sink, though it still streams
        assert h.events[-1] == ev("left", "seat0", "combo")
        assert h.moves()[-1] == ("dismiss", "c0")
        h.lobby.shield_stream(None)
        h.lobby.shield_stream("seat0")
        assert h.state() == ("waiting", None, False)  # it follows nothing any more

    run(body)


def test_a_seat_that_goes_away_under_the_stream_puts_its_follower_back_on_the_sink() -> None:
    async def body() -> None:
        h = ShieldHarness(seat_grace=0.05)
        await h.to_shield()
        h.lobby.shield_stream("seat0")
        h.lobby.seat_presence("seat0", {"online": False})
        assert h.state() == ("joined", "seat0", True)  # not at once: the seat's grace
        await asyncio.sleep(0.1)
        assert h.state() == ("joined", "shield", True) and h.events[-1]["via"] == "seat_offline"
        assert h.moves()[-1] == ("open", "c0")
        h.lobby.seat_presence("seat0", {"online": True})  # Steam is back, the Shield still streams
        assert h.state() == ("joined", "seat0", True)
        never_both(h.calls)

    run(body)


def test_a_follower_whose_seat_went_away_after_the_stream_moved_on_goes_to_the_new_seat() -> None:
    """Not reachable through shield_stream (a move is followed at once), but whatever puts a
    follower out of its seat while the stream is on another online seat sends it there directly."""

    async def body() -> None:
        h = ShieldHarness(seat_grace=0.05)
        await h.to_shield()
        h.lobby.shield_stream("seat0")
        h.lobby.seat_presence("seat0", {"online": False})
        h.lobby._stream = "seat2"
        await asyncio.sleep(0.1)
        assert h.state() == ("joined", "seat2", True)
        assert h.moves() == [
            ("open", "c0"),
            ("release", "c0"),
            ("admit", "c0", "seat0"),
            ("dismiss", "c0"),
            ("admit", "c0", "seat2"),  # not by the sink
        ]

    run(body)


def test_a_controller_on_the_sink_unused_for_the_idle_time_waits_again() -> None:
    async def body() -> None:
        h = ShieldHarness(shield_idle=0.1)
        await h.to_shield()
        for _ in range(3):  # presses keep it on the sink
            await asyncio.sleep(0.06)
            h.send("c0", int(Button.A))
            h.send("c0", 0)
        for _ in range(3):  # and so does a stick held over
            await asyncio.sleep(0.06)
            h.report("c0", lx=30000)
        assert h.state() == ("joined", "shield", True)
        h.report("c0", lx=2000)  # let go: rest noise from here
        await asyncio.sleep(0.15)
        assert h.state() == ("waiting", None, False)
        assert h.events[-1] == ev("left", "shield", "idle")
        assert h.moves()[-1] == ("release", "c0")

    run(body)


def test_no_idle_timeout_while_the_shield_streams() -> None:
    async def body() -> None:
        h = ShieldHarness(shield_idle=0.1)
        h.lobby.seat_presence("seat2", {"online": False})
        await h.to_shield()
        h.lobby.shield_stream("seat2")  # from a seat that is not online: on the sink, and not idle
        await asyncio.sleep(0.25)
        assert h.state() == ("joined", "shield", True)
        h.lobby.seat_presence("seat2", {"online": True})  # in a game however long it plays
        await asyncio.sleep(0.25)
        assert h.state() == ("joined", "seat2", True)
        h.lobby.shield_stream(None)  # back on the sink: the clock starts
        assert h.state() == ("joined", "shield", True)
        await asyncio.sleep(0.15)
        assert h.state() == ("waiting", None, False)

    run(body)


def test_commands_take_a_controller_out_of_shield_mode_but_do_not_join_one() -> None:
    async def body() -> None:
        h = ShieldHarness()
        await h.to_shield()
        assert h.lobby.command({"controller": "c0", "action": "join", "seat": "seat0"}) is False
        assert h.logged("lobby_command_refused")[-1]["reason"] == "the controller is in Shield mode: leave first"
        assert h.lobby.command({"controller": SERIAL0, "action": "leave"}) is True
        assert h.state() == ("waiting", None, False) and h.events[-1] == ev("left", "shield", "command")
        assert h.moves()[-1] == ("release", "c0")

        h.send("c0", 0)
        await h.to_shield()
        h.lobby.shield_stream("seat0")
        assert h.lobby.command({"controller": "c0", "action": "leave"}) is True  # out of the seat and of Shield mode
        assert h.state() == ("waiting", None, False)
        never_both(h.calls)

    run(body)


def test_a_controller_on_the_sink_that_goes_away_is_released() -> None:
    async def body() -> None:
        h = ShieldHarness()
        await h.to_shield()
        h.lobby.depart("c0")
        assert h.moves()[-1] == ("release", "c0")
        assert h.events[-1] == ev("left", "shield", "disconnect")
        assert h.pads() == []

    run(body)


def test_the_state_payload_shows_shield_mode() -> None:
    async def body() -> None:
        h = ShieldHarness(names={SERIAL0: "Henning"})
        h.lobby.arrive("c1")
        await h.to_shield()
        pads = h.lobby.payload()["pads"]
        assert pads[0] == {
            "controller": "c0",
            "serial": SERIAL0,
            "name": "Henning",
            "state": "joined",
            "seat": "shield",
            "shield": True,
        }
        assert pads[1]["state"] == "waiting" and "shield" not in pads[1]
        assert set(h.lobby.payload()["codes"]) == {"seat0", "seat2"}  # c1 still waits
        h.lobby.shield_stream("seat0")
        assert h.lobby.payload()["pads"][0] == {**pads[0], "seat": "seat0"}
        assert h.lobby.status()["shield"] == {"sink": True, "stream": "seat0"}

    run(body)


def test_assistant_and_y_held_in_the_followed_seat_ends_the_shields_stream() -> None:
    async def body() -> None:
        h = ShieldHarness()
        quits: list[int] = []
        h.lobby.on_shield_quit = lambda: quits.append(1)
        await h.to_shield()
        await h.hold("c0", QUIT_COMBO)  # on the sink: Assistant + Y are only the Shield's buttons
        assert quits == []
        h.lobby.shield_stream("seat0")
        assert h.state() == ("joined", "seat0", True)
        await h.hold("c0", QUIT_COMBO)
        assert quits == [1]
        assert h.state() == ("joined", "seat0", True)  # it stays until the stream really ends
        h.lobby.shield_stream(None)
        assert h.state() == ("joined", "shield", True)  # then back on the sink, as for any end

    run(body)


def test_assistant_and_y_are_a_games_buttons_for_other_joined_controllers() -> None:
    async def body() -> None:
        h = ShieldHarness()
        quits: list[int] = []
        h.lobby.on_shield_quit = lambda: quits.append(1)
        h.lobby.join("c0", "seat0", "code")  # an ordinary joined controller, while the Shield streams there
        h.lobby.shield_stream("seat0")
        await h.hold("c0", QUIT_COMBO)
        assert quits == [] and h.state() == ("joined", "seat0", False)

    run(body)


def test_without_a_quit_command_the_hold_is_refused_with_one_pulse() -> None:
    async def body() -> None:
        h = ShieldHarness()
        game = h.games["c0"]
        await h.to_shield()
        h.lobby.shield_stream("seat2")
        await asyncio.sleep(0.4)
        game.rumbles.clear()
        await h.hold("c0", QUIT_COMBO)
        await asyncio.sleep(0.5)
        assert game.rumbles == pattern_steps(LEFT_PULSE)
        assert h.state() == ("joined", "seat2", True)

    run(body)


# ---- the flags ----------------------------------------------------------------------------
def test_the_shield_flags() -> None:
    base = ["--mqtt", "mqtt://192.168.3.233", "--gamepad", "uhid", "--lobby"]
    cfg = parse_args([*base, "--shield-sink", "udp://192.168.3.218:47900"])
    assert cfg.shield_sink == "udp://192.168.3.218:47900" and cfg.shield_ip == "192.168.3.218"
    assert cfg.shield_streams == DEFAULT_STREAMS == "/run/steambox-seats/streams.json"
    assert cfg.shield_seats == DEFAULT_SEATS == {"seat1": "seat0", "seat2": "seat2"}
    cfg = parse_args(
        [
            *base,
            *("--shield-sink", "udp://shield.lan:47900", "--shield-ip", "10.0.0.5"),
            *("--shield-streams", "/tmp/s.json", "--shield-seat", "a=seat0", "--shield-seat", "b = seat2"),
        ]
    )
    assert (cfg.shield_ip, cfg.shield_streams, cfg.shield_seats) == (
        "10.0.0.5",
        "/tmp/s.json",
        {"a": "seat0", "b": "seat2"},
    )
    cfg = parse_args(
        [*base, "--shield-sink", "udp://192.168.3.218:47900", "--shield-quit-cmd", "adb shell 'input keyevent 4'"]
    )
    assert cfg.shield_quit_cmd == "adb shell 'input keyevent 4'"
    plain = parse_args(base)
    assert plain.shield_sink == "" and plain.shield_ip == "" and plain.shield_quit_cmd == ""
    for argv in (
        [*base[:-1], "--shield-sink", "udp://10.0.0.5:1"],  # no --lobby
        [*base, "--shield-ip", "10.0.0.5"],  # no --shield-sink
        [*base, "--shield-streams", "/tmp/x"],
        [*base, "--shield-sink", "tcp://10.0.0.5:1"],
        [*base, "--shield-sink", "udp://10.0.0.5"],  # no port
        [*base, "--shield-sink", "udp://shield.lan:1"],  # a name, and no --shield-ip
        [*base, "--shield-sink", "udp://10.0.0.5:1", "--shield-seat", "seat1"],
        [*base, "--shield-quit-cmd", "true"],  # no --shield-sink
        [*base, "--shield-sink", "udp://10.0.0.5:1", "--shield-quit-cmd", "adb 'unclosed"],
    ):
        with pytest.raises(SystemExit):
            parse_args(argv)


# ---- with the receiver --------------------------------------------------------------------
def test_the_receiver_wires_the_sink_and_the_stream_watch_to_the_lobby(tmp_path, monkeypatch) -> None:
    """--shield-sink: the sink starts with the receiver and gets the lobby's controllers, the watch
    reads the streams file, /_status shows both, and the stop releases the Shield's pads."""
    monkeypatch.setattr(receiver, "WATCH_INTERVAL", 0.05)
    shield = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    shield.bind(("127.0.0.1", 0))
    shield.setblocking(False)
    port = shield.getsockname()[1]
    streams = tmp_path / "streams.json"

    async def body() -> None:
        rx = _with_fake_pads(
            make_receiver(
                tmp_path,
                gamepad="uhid",
                mqtt="mqtt://broker.lan",
                lobby=True,
                shield_sink=f"udp://127.0.0.1:{port}",
                shield_streams=str(streams),
            )
        )
        rx.mqtt = MqttBridge(SETTINGS, rx.log, client_factory=FakeBroker().client)
        rx.lobby = Lobby(rx.log, rx)
        rx.lobby_mqtt = LobbyBridge(SETTINGS, rx.log, rx.lobby, client_factory=FakeLobbyBroker().client)
        await rx.start()
        try:
            assert rx.shield_sink is not None and rx.shield_stream is not None
            assert rx.lobby.sink is rx.shield_sink and rx.shield_sink.on_rumble == rx.lobby.shield_rumble
            assert rx.shield_stream.shield_ip == "127.0.0.1"  # the sink's host
            rx.lobby.arrive("c0")
            rx.lobby.shield("c0", "combo")
            loop = asyncio.get_running_loop()
            first = decode(await asyncio.wait_for(loop.sock_recv(shield, 64), 2))
            assert (first.type, first.slot, first.seq) == (STATE, 0, 1)
            status = rx.status()["lobby"]
            assert status["shield_sink"]["pads"] == {"c0": 0}
            assert status["shield_stream"]["path"] == str(streams) and status["shield_stream"]["seen"] == "unknown"
        finally:
            await rx.stop()
        await wait_for(lambda: rx.shield_sink is not None and rx.shield_sink.status()["pads"] == {})

    try:
        run(body)
    finally:
        shield.close()
