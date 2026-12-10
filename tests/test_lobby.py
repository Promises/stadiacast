"""stadiacast.lobby: the pad lobby's state machine, its codes, the leave combo, the seats' grace,
the commands and the rumble patterns; the lobby's MQTT connection against a fake broker; and the
whole of it with the receiver, a fake controller and fake pads on loopback."""

from __future__ import annotations

import asyncio
import json
import random
import types
from collections.abc import Callable
from typing import Any

import pytest

from stadiacast import mqtt, receiver, virtual_gamepad
from stadiacast.cli import parse_args
from stadiacast.config import Config
from stadiacast.controller import ControllerSnapshot
from stadiacast.errors import SetupError
from stadiacast.gamepad import Button, GamepadState
from stadiacast.lobby import (
    ACCEPTED,
    CODE_BUTTONS,
    LEFT_PULSE,
    OFFLINE_STATE,
    SYMBOLS,
    TICK,
    CodeRing,
    Lobby,
    generate_codes,
    local_iso,
)
from stadiacast.mqtt import LobbyBridge, MqttBridge, MqttSettings, lobby_client_id
from stadiacast.uhid_gamepad import pad_phys
from stadiacast.virtual_gamepad import VirtualGamepads
from tests.helpers import connect_firmware_flow, make_receiver, single, wait_for
from tests.test_mqtt import FakeBroker
from tests.test_uhid_gamepad import _FakeUhidPad
from tests.test_virtual_gamepad import _FakePad, _with_fake_pads

SETTINGS = MqttSettings(host="broker.lan", node="steambox")
SERIAL0, SERIAL1 = "99090YCAC58XFK", "99090YCAC55NX2"
#: Symbol -> its button bit, for entering a code.
BUTTON_OF = {symbol: bit for bit, symbol in CODE_BUTTONS.items()}


# ---- fakes ------------------------------------------------------------------------------
class FakeGame:
    """A controller's game session as the lobby drives it: the rumble it was asked for."""

    def __init__(self) -> None:
        self.rumbles: list[tuple[int, int, float | None]] = []
        self.connected = True

    def set_rumble(self, left: int, right: int, ms: float | None = None, _framing: str | None = None) -> int | None:
        self.rumbles.append((left, right, ms))
        return len(self.rumbles) if self.connected else None


class FakeRx:
    def __init__(self) -> None:
        self.controllers: dict[str, Any] = {}
        self.watchers: list[Callable[[str, ControllerSnapshot], None]] = []

    def add(self, label: str, serial: str | None) -> FakeGame:
        game = FakeGame()
        self.controllers[label] = types.SimpleNamespace(serial=serial, game=game)
        return game

    def watch_controllers(self, watcher: Callable[[str, ControllerSnapshot], None]) -> Callable[[], None]:
        self.watchers.append(watcher)
        return lambda: self.watchers.remove(watcher)


class FakeGate:
    def __init__(self) -> None:
        self.calls: list[tuple[str, str, str | None]] = []

    def admit(self, label: str, seat: str) -> None:
        self.calls.append(("admit", label, seat))

    def dismiss(self, label: str) -> None:
        self.calls.append(("dismiss", label, None))


class Harness:
    """A lobby with fake controllers, pads, a clock, and what it said."""

    def __init__(self, **kw: Any) -> None:
        self.now = 1000.0
        self.rx = FakeRx()
        self.games = {"c0": self.rx.add("c0", SERIAL0), "c1": self.rx.add("c1", SERIAL1)}
        self.records: list[tuple[str, dict[str, Any]]] = []
        self.events: list[dict[str, Any]] = []
        self.changes = 0
        self.lobby = Lobby(
            lambda event, **fields: self.records.append((event, fields)),
            self.rx,  # type: ignore[arg-type]
            clock=lambda: self.now,
            choice=random.Random(7).choice,
            **kw,
        )
        self.gate = FakeGate()
        self.lobby.gate = self.gate
        self.lobby.on_event = self.events.append
        self.lobby.on_change = self._changed

    def _changed(self) -> None:
        self.changes += 1

    def logged(self, event: str) -> list[dict[str, Any]]:
        return [fields for name, fields in self.records if name == event]

    def send(self, label: str, buttons: int = 0) -> bool:
        return self.lobby.on_input(label, GamepadState(buttons=buttons))

    def tap(self, label: str, *symbols: str) -> None:
        for symbol in symbols:
            self.send(label, BUTTON_OF[symbol])
            self.send(label, 0)

    def enter(self, label: str, seat: str) -> None:
        self.tap(label, *self.lobby.codes[seat])

    def pads(self) -> list[dict[str, Any]]:
        pads: list[dict[str, Any]] = self.lobby.payload()["pads"]
        return pads


def run(coro_fn: Callable[[], Any]) -> None:
    asyncio.run(coro_fn())


# ---- codes ------------------------------------------------------------------------------
def test_the_ring_counts_the_last_four_presses_of_the_last_five_seconds() -> None:
    ring = CodeRing()
    assert ring.press("up", 0.0) == ("up",)
    for i, symbol in enumerate(("down", "a", "b", "x"), start=1):
        ring.press(symbol, float(i))
    assert ring.symbols(4.0) == ("down", "a", "b", "x")  # the oldest went: four at most
    assert ring.symbols(6.0) == ("down", "a", "b", "x")  # five seconds old still counts
    assert ring.symbols(6.01) == ("a", "b", "x")
    assert ring.press("y", 9.5) == ("y",)  # a, b, x are all older than 5 s now
    ring.clear()
    assert ring.symbols(9.5) == ()


def test_codes_are_four_code_buttons_distinct_between_seats_and_never_the_previous_one() -> None:
    codes = generate_codes(["seat1", "seat0", "seat2"], choice=random.Random(1).choice)
    assert list(codes) == ["seat0", "seat1", "seat2"]
    assert all(len(code) == 4 and set(code) <= set(SYMBOLS) for code in codes.values())
    assert len(set(codes.values())) == 3
    assert set(SYMBOLS) == {"up", "down", "left", "right", "a", "b", "x", "y"}

    # a choice that keeps giving the same code: the other seat's code and the seat's previous
    # code are passed over until something else comes
    script = iter(["up"] * 4 + ["up"] * 4 + ["a"] * 4 + ["down"] * 4)

    def scripted(_symbols: object) -> str:
        return next(script)

    again = generate_codes(["seat0", "seat1"], {"seat1": ("a",) * 4}, scripted)
    assert again == {"seat0": ("up",) * 4, "seat1": ("down",) * 4}
    script = iter(["x"] * 4 + ["y"] * 4)
    assert generate_codes(["seat2"], None, scripted, taken=[("x",) * 4]) == {"seat2": ("y",) * 4}


# ---- the state machine --------------------------------------------------------------------
def test_a_controller_waits_until_a_seats_code_is_entered_on_it() -> None:
    async def body() -> None:
        h = Harness()
        h.lobby.seat_presence("seat0", {"v": 1, "seat": "seat0", "online": True, "name": "TV"})
        assert h.lobby.payload()["codes"] == {}  # nobody waits: no code is shown
        h.lobby.arrive("c0")
        assert h.pads() == [{"controller": "c0", "serial": SERIAL0, "name": "c0", "state": "waiting", "seat": None}]
        code = h.lobby.codes["seat0"]
        assert h.lobby.payload()["codes"] == {"seat0": list(code)}
        assert not h.lobby.admitted("c0") and not h.gate.calls

        assert h.send("c0", BUTTON_OF[code[0]]) is False  # a waiting controller's input goes nowhere else
        h.send("c0", 0)
        h.tap("c0", *code[1:])
        assert h.lobby.admitted("c0") and h.lobby.seat_of("c0") == "seat0"
        assert h.gate.calls == [("admit", "c0", "seat0")]
        assert h.events == [
            {"v": 1, "event": "joined", "controller": "c0", "name": "c0", "seat": "seat0", "via": "code"}
        ]
        assert h.pads()[0]["state"] == "joined" and h.pads()[0]["seat"] == "seat0"
        assert h.lobby.payload()["codes"] == {}  # nobody waits any more
        assert h.send("c0", int(Button.A)) is True  # a joined controller's input goes to its pad

    run(body)


def test_only_press_edges_count_and_wrong_presses_fall_out_of_the_ring() -> None:
    async def body() -> None:
        h = Harness()
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        code = h.lobby.codes["seat0"]
        first = BUTTON_OF[code[0]]
        for _ in range(4):  # one press held over four reports (a stick moving): one symbol
            h.send("c0", first)
        h.send("c0", 0)
        h.tap("c0", *code[1:3])
        assert not h.lobby.admitted("c0")  # three symbols entered
        h.send("c0", int(Button.L1 | Button.MENU))  # not code buttons: no symbol
        h.send("c0", 0)
        h.tap("c0", code[3])
        assert h.lobby.admitted("c0")

        h2 = Harness()
        h2.lobby.seat_presence("seat0", {"online": True})
        h2.lobby.arrive("c1")
        code = h2.lobby.codes["seat0"]
        wrong = next(s for s in SYMBOLS if s != code[0])
        h2.tap("c1", wrong, wrong, *code)  # wrong presses before it: the last four are the code
        assert h2.lobby.admitted("c1")

    run(body)


def test_presses_older_than_five_seconds_do_not_count() -> None:
    async def body() -> None:
        h = Harness()
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        code = h.lobby.codes["seat0"]
        h.tap("c0", *code[:3])
        h.now += 5.5
        h.tap("c0", code[3])
        assert not h.lobby.admitted("c0")
        h.tap("c0", *code)  # entered within the window
        assert h.lobby.admitted("c0")

    run(body)


def test_codes_are_new_when_a_controller_starts_waiting_and_when_one_joins() -> None:
    async def body() -> None:
        h = Harness()
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.seat_presence("seat1", {"online": True})
        h.lobby.arrive("c0")
        first = dict(h.lobby.codes)
        assert set(first) == {"seat0", "seat1"} and first["seat0"] != first["seat1"]
        h.tap("c0", *first["seat1"][:2])  # half of seat1's code
        h.lobby.arrive("c1")  # another starts waiting: new codes, and the half entered is forgotten
        second = dict(h.lobby.codes)
        assert all(second[seat] != first[seat] for seat in first)
        h.tap("c0", *first["seat1"][2:])
        assert not h.lobby.admitted("c0")  # the old code is spent
        h.enter("c1", "seat1")  # the code of the other seat joins that seat
        assert h.lobby.seat_of("c1") == "seat1"
        third = dict(h.lobby.codes)
        assert all(third[seat] != second[seat] for seat in second)  # a join spends the code
        h.tap("c0", *second["seat0"])
        assert not h.lobby.admitted("c0")  # the code before the join opens nothing

        h.enter("c0", "seat0")
        assert h.lobby.codes == {}  # nobody waits

    run(body)


def test_a_seat_that_comes_or_goes_while_a_controller_waits_changes_only_its_own_code() -> None:
    async def body() -> None:
        h = Harness()
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        code0 = h.lobby.codes["seat0"]
        h.lobby.seat_presence("seat1", {"online": True, "name": "Desk"})
        assert h.lobby.codes["seat0"] == code0 and h.lobby.codes["seat1"] != code0
        h.lobby.seat_presence("seat1", {"online": False})
        assert h.lobby.codes == {"seat0": code0}
        h.lobby.seat_presence("seat0", None)  # its presence was cleared: offline
        assert h.lobby.codes == {}
        assert h.lobby.command({"controller": "c0", "action": "join", "seat": "seat0"}) is False

    run(body)


def test_holding_assistant_and_capture_for_two_seconds_leaves_the_seat() -> None:
    async def body() -> None:
        h = Harness(leave_hold=0.1)
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        h.enter("c0", "seat0")
        combo = int(Button.ASSISTANT | Button.CAPTURE)

        h.send("c0", int(Button.ASSISTANT))  # one of the two: nothing
        await asyncio.sleep(0.15)
        h.send("c0", combo)
        await asyncio.sleep(0.05)
        h.send("c0", int(Button.CAPTURE))  # let go too early
        await asyncio.sleep(0.15)
        assert h.lobby.admitted("c0")

        h.send("c0", combo)
        h.send("c0", combo | int(Button.A))  # other buttons with it do not matter
        await asyncio.sleep(0.15)
        assert not h.lobby.admitted("c0")
        assert h.gate.calls[-1] == ("dismiss", "c0", None)
        assert h.events[-1] == {
            "v": 1,
            "event": "left",
            "controller": "c0",
            "name": "c0",
            "seat": "seat0",
            "via": "combo",
        }
        assert h.pads()[0]["state"] == "waiting" and "seat0" in h.lobby.codes
        assert h.send("c0", combo) is False  # still held, and waiting: nothing goes to a pad

    run(body)


def test_a_joined_controller_tapping_assistant_and_capture_dismisses_the_waiting_prompts() -> None:
    async def body() -> None:
        h = Harness(leave_hold=0.3)
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        h.enter("c0", "seat0")
        combo = int(Button.ASSISTANT | Button.CAPTURE)

        h.send("c0", combo)  # nobody waits: a tap says nothing
        h.send("c0", 0)
        assert not [e for e in h.events if e["event"] == "dismissed"]

        h.lobby.arrive("c1")  # c1 waits now
        h.send("c0", combo)
        await asyncio.sleep(0.05)
        h.send("c0", 0)  # a tap
        assert h.events[-1] == {
            "v": 1,
            "event": "dismissed",
            "controller": "c0",
            "name": "c0",
            "seat": "seat0",
            "via": "tap",
        }
        assert h.lobby.admitted("c0") and h.pads()[1]["state"] == "waiting"  # nothing else changes
        await asyncio.sleep(0.35)
        assert h.lobby.admitted("c0")  # the tap's hold timer was cancelled

        h.send("c0", combo)  # and a hold still leaves, without a dismissed on the way
        await asyncio.sleep(0.35)
        assert not h.lobby.admitted("c0") and h.events[-1]["event"] == "left"
        h.send("c0", 0)
        assert h.events[-1]["event"] == "left"

    run(body)


def test_a_seat_offline_for_its_grace_sends_its_controllers_back_to_waiting() -> None:
    async def body() -> None:
        h = Harness(seat_grace=0.1)
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        h.enter("c0", "seat0")

        h.lobby.seat_presence("seat0", {"online": False})  # Steam restarts
        await asyncio.sleep(0.05)
        h.lobby.seat_presence("seat0", {"online": True})  # and is back within the grace
        await asyncio.sleep(0.1)
        assert h.lobby.admitted("c0") and h.logged("lobby_seat_back")

        h.lobby.seat_presence("seat0", None)  # its presence is gone altogether
        assert h.lobby.admitted("c0")  # not at once
        assert h.lobby.status()["seats"]["seat0"] == {"online": False, "name": None, "grace": True}
        await asyncio.sleep(0.15)
        assert not h.lobby.admitted("c0")
        assert h.events[-1]["event"] == "left" and h.events[-1]["via"] == "seat_offline"
        assert h.gate.calls[-1] == ("dismiss", "c0", None)
        assert h.lobby.codes == {}  # it waits, and no seat is online

    run(body)


def test_a_controller_that_goes_away_leaves_the_lobby_and_comes_back_waiting() -> None:
    async def body() -> None:
        h = Harness()
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        h.lobby.arrive("c1")
        h.enter("c0", "seat0")
        h.lobby.depart("c0")  # rebooted: the caller (the pads) closed its pad
        assert h.events[-1] == {
            "v": 1,
            "event": "left",
            "controller": "c0",
            "name": "c0",
            "seat": "seat0",
            "via": "disconnect",
        }
        assert [p["controller"] for p in h.pads()] == ["c1"]
        h.lobby.depart("c1")  # a waiting controller that goes says nothing
        assert len(h.events) == 2 and h.pads() == [] and h.lobby.codes == {}

        h.lobby.arrive("c0")
        assert h.pads()[0]["state"] == "waiting"  # back after a reboot: it waits again

    run(body)


def test_a_controller_that_falls_silent_is_dropped_by_the_watch() -> None:
    async def body() -> None:
        h = Harness()
        h.lobby.start(h.rx)  # type: ignore[arg-type]
        (watch,) = h.rx.watchers
        h.lobby.seat_presence("seat0", {"online": True})
        snap = ControllerSnapshot("c0", SERIAL0, True, 80, "battery", False, None, None, None, 0.0)
        watch("new", snap)
        assert h.pads()[0]["state"] == "waiting"
        h.enter("c0", "seat0")
        watch("disconnected", snap)
        assert h.gate.calls[-1] == ("dismiss", "c0", None) and h.pads() == []
        assert h.events[-1]["via"] == "disconnect"
        watch("connected", snap)
        assert h.pads()[0]["state"] == "waiting"
        h.lobby.close()
        assert h.rx.watchers == []

    run(body)


def test_commands_join_and_leave_by_label_or_serial_and_refuse_the_rest() -> None:
    async def body() -> None:
        h = Harness()
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.seat_presence("seat1", {"online": False})
        h.lobby.arrive("c0")
        refused = [
            {"controller": "c0", "action": "join", "seat": "seat1"},  # offline
            {"controller": "c0", "action": "join", "seat": "seat9"},  # unknown
            {"controller": "c0", "action": "join"},  # no seat
            {"controller": "c7", "action": "join", "seat": "seat0"},  # no such controller
            {"controller": "c0", "action": "leave"},  # it has not joined
            {"controller": "c0", "action": "dance"},
            ["c0", "join"],
            "join",
        ]
        for cmd in refused:
            assert h.lobby.command(cmd) is False
        assert len(h.logged("lobby_command_refused")) == len(refused) and not h.events
        assert h.logged("lobby_command_refused")[0]["reason"] == "the seat is offline or unknown"

        assert h.lobby.command({"controller": SERIAL0, "action": "join", "seat": "seat0"}) is True
        assert h.events[-1]["via"] == "command" and h.events[-1]["event"] == "joined"
        assert h.gate.calls == [("admit", "c0", "seat0")]
        assert h.lobby.command({"controller": "c0", "action": "join", "seat": "seat0"}) is False  # joined already
        assert h.lobby.command({"controller": "c0", "action": "leave"}) is True
        assert h.events[-1] == {
            "v": 1,
            "event": "left",
            "controller": "c0",
            "name": "c0",
            "seat": "seat0",
            "via": "command",
        }
        assert h.gate.calls[-1] == ("dismiss", "c0", None)

    run(body)


def test_the_state_payload_and_the_friendly_names() -> None:
    async def body() -> None:
        h = Harness(names={SERIAL1: "Henning"})
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        h.lobby.arrive("c1")
        h.enter("c1", "seat0")
        payload = h.lobby.payload(epoch=1_796_726_400.0)
        assert payload == {
            "v": 1,
            "online": True,
            "pads": [
                {"controller": "c0", "serial": SERIAL0, "name": "c0", "state": "waiting", "seat": None},
                {"controller": "c1", "serial": SERIAL1, "name": "Henning", "state": "joined", "seat": "seat0"},
            ],
            "codes": {"seat0": list(h.lobby.codes["seat0"])},
            "ts": local_iso(1_796_726_400.0),
        }
        assert h.events[-1]["name"] == "Henning"
        assert len(payload["ts"]) == 25 and payload["ts"][10] == "T" and payload["ts"][19] in "+-"
        assert OFFLINE_STATE == {"v": 1, "pads": [], "codes": {}, "ts": None, "online": False}

    run(body)


# ---- rumble -------------------------------------------------------------------------------
def test_each_code_press_ticks_a_join_pulses_twice_and_a_leave_once() -> None:
    async def body() -> None:
        h = Harness(leave_hold=0.05)
        game = h.games["c0"]
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        code = h.lobby.codes["seat0"]
        h.tap("c0", code[0])
        h.send("c0", int(Button.MENU))  # not a code button: no tick
        h.send("c0", 0)
        await asyncio.sleep(0.01)
        tick = TICK[0]
        assert game.rumbles == [(tick[0], tick[1], tick[2])] == [(24000, 65535, 90)]  # crisp, mostly small motor

        game.rumbles.clear()
        h.tap("c0", *code[1:])  # the last press joins: its tick is replaced by the accepted pattern
        await asyncio.sleep(0.4)
        assert game.rumbles[-2:] == [(65535, 65535, 120), (65535, 65535, 120)]
        assert [step[:3] for step in ACCEPTED] == [(65535, 65535, 120)] * 2 and ACCEPTED[0][3] == 80

        game.rumbles.clear()
        h.send("c0", int(Button.ASSISTANT | Button.CAPTURE))
        await asyncio.sleep(0.1)
        assert not h.lobby.admitted("c0")
        await asyncio.sleep(0.01)
        assert game.rumbles == [(65535, 0, 400)] and LEFT_PULSE == ((65535, 0, 400, 0),)  # long, large motor

    run(body)


def test_a_pattern_is_not_blocking_and_a_games_rumble_ends_it() -> None:
    async def body() -> None:
        h = Harness()
        game = h.games["c0"]
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        h.enter("c0", "seat0")  # returns at once; the pattern plays on the loop
        await asyncio.sleep(0.01)
        assert game.rumbles == [(65535, 65535, 120)]  # its first pulse
        assert h.lobby.game_rumble("c0", 0, 0) is False  # a game's stop does not cut it short
        assert h.lobby.game_rumble("c0", 100, 0) is True  # a game's own rumble ends it
        await asyncio.sleep(0.3)
        assert game.rumbles == [(65535, 65535, 120)]  # no second pulse
        assert h.lobby.game_rumble("c0", 0, 0) is True  # nothing plays: the game's stop goes through

        # a controller that goes away ends its pattern too
        h.lobby.command({"controller": "c0", "action": "leave"})
        await asyncio.sleep(0.01)
        h.enter("c0", "seat0")
        await asyncio.sleep(0.01)
        h.lobby.depart("c0")
        await asyncio.sleep(0.3)
        assert game.rumbles[-2:] == [(65535, 0, 400), (65535, 65535, 120)]  # the left pulse, one join pulse

    run(body)


def test_a_pattern_before_the_game_session_is_up_is_logged_and_dropped() -> None:
    async def body() -> None:
        h = Harness()
        h.games["c0"].connected = False
        del h.rx.controllers["c1"]
        h.lobby.seat_presence("seat0", {"online": True})
        h.lobby.arrive("c0")
        h.lobby.arrive("c1")  # no session at all: nothing to rumble
        h.tap("c0", "up")
        h.tap("c1", "up")
        await asyncio.sleep(0.01)
        assert len(h.logged("lobby_rumble_unsent")) == 1

    run(body)


# ---- the lobby's MQTT connection ----------------------------------------------------------
class FakeLobbyBroker:
    """A broker for the lobby's client: the subscriptions, what was published, and messages to hand in."""

    def __init__(self) -> None:
        self.subscriptions: list[str] = []
        self.published: list[tuple[str, str, bool]] = []
        self.retained: dict[str, str] = {}
        self.clients: list[FakeLobbyClient] = []

    def client(self, settings: MqttSettings) -> FakeLobbyClient:
        client = FakeLobbyClient(self, settings)
        self.clients.append(client)
        return client

    def json(self, topic: str) -> Any:
        return json.loads(self.retained[topic])

    def events(self) -> list[dict[str, Any]]:
        return [json.loads(p) for t, p, _ in self.published if t == "stadiacast/lobby/event"]

    def send(self, topic: str, payload: Any, retain: bool = False) -> None:
        raw = payload if isinstance(payload, bytes) else json.dumps(payload).encode()
        self.clients[-1].inbox.put_nowait(types.SimpleNamespace(topic=topic, payload=raw, retain=retain))


class FakeLobbyClient:
    def __init__(self, broker: FakeLobbyBroker, settings: MqttSettings) -> None:
        self.broker = broker
        self.settings = settings
        self.inbox: asyncio.Queue[Any] = asyncio.Queue()

    async def __aenter__(self) -> FakeLobbyClient:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        return None

    async def subscribe(self, topic: str, qos: int = 0) -> None:
        assert qos == 1
        self.broker.subscriptions.append(topic)

    async def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = False) -> None:
        assert qos == 1
        self.broker.published.append((topic, payload, retain))
        if retain:
            self.broker.retained[topic] = payload

    @property
    def messages(self) -> Any:
        async def stream() -> Any:
            while True:
                yield await self.inbox.get()

        return stream()


def test_the_lobby_connection_listens_publishes_and_says_offline_when_it_stops() -> None:
    async def body() -> None:
        h = Harness()
        broker = FakeLobbyBroker()
        records: list[tuple[str, dict[str, Any]]] = []
        bridge = LobbyBridge(
            SETTINGS, lambda event, **f: records.append((event, f)), h.lobby, client_factory=broker.client
        )
        bridge.start()
        await wait_for(lambda: "stadiacast/lobby" in broker.retained)
        assert broker.subscriptions == ["steambox/seat/+", "stadiacast/lobby/set"]
        assert broker.json("stadiacast/lobby")["pads"] == [] and broker.json("stadiacast/lobby")["online"] is True

        h.lobby.arrive("c0")
        broker.send("steambox/seat/seat0", {"v": 1, "seat": "seat0", "online": True, "name": "TV"}, retain=True)
        await wait_for(lambda: broker.json("stadiacast/lobby")["codes"].get("seat0"))
        state = broker.json("stadiacast/lobby")
        assert state["pads"][0]["state"] == "waiting" and state["codes"]["seat0"] == list(h.lobby.codes["seat0"])

        broker.send("stadiacast/lobby/set", {"controller": "c0", "action": "join", "seat": "seat0"}, retain=True)
        broker.send("stadiacast/lobby/set", b"{not json")
        await asyncio.sleep(0.05)
        assert not h.lobby.admitted("c0")  # a retained command is not carried out
        assert [r[1]["reason"] for r in records if r[0] == "lobby_command_refused"] == ["a retained command"]
        assert h.logged("lobby_command_refused")[0]["reason"] == "not a JSON object"

        broker.send("stadiacast/lobby/set", {"controller": SERIAL0, "action": "join", "seat": "seat0"})
        await wait_for(lambda: broker.events())
        assert broker.events() == [
            {"v": 1, "event": "joined", "controller": "c0", "name": "c0", "seat": "seat0", "via": "command"}
        ]
        assert not [p for t, p, retain in broker.published if t == "stadiacast/lobby/event" and retain]
        await wait_for(lambda: broker.json("stadiacast/lobby")["pads"][0]["state"] == "joined")
        assert broker.json("stadiacast/lobby")["codes"] == {}

        broker.send("steambox/seat/seat0", b"")  # the seat's presence was cleared
        await wait_for(lambda: h.lobby.status()["seats"]["seat0"]["online"] is False)
        broker.send("steambox/seat/seat1", b"[1, 2]")
        await asyncio.sleep(0.05)
        assert [r for r in records if r[0] == "lobby_seat_unreadable"]
        assert bridge.state()["connected"] is True and bridge.state()["received"] == 6

        await bridge.stop()
        assert broker.json("stadiacast/lobby") == OFFLINE_STATE
        assert records[-1][0] == "lobby_mqtt_offline"

    run(body)


def test_a_lost_connection_is_tried_again_and_the_state_published_anew(monkeypatch) -> None:
    monkeypatch.setattr(mqtt, "RETRY_FIRST", 0.02)

    async def body() -> None:
        h = Harness()
        broker = FakeLobbyBroker()
        bridge = LobbyBridge(SETTINGS, lambda *_a, **_k: None, h.lobby, client_factory=broker.client)
        bridge.start()
        await wait_for(lambda: broker.clients and "stadiacast/lobby" in broker.retained)
        broker.clients[-1].inbox.put_nowait(None)  # the stream breaks: a message that is not one
        await wait_for(lambda: len(broker.clients) == 2 and bridge.connected)
        await wait_for(lambda: [t for t, _, _ in broker.published].count("stadiacast/lobby") == 2)
        assert bridge.state()["error"] is None
        await bridge.stop()

    run(body)


def test_the_lobby_client_has_its_own_id_and_its_last_will_clears_the_state(monkeypatch) -> None:
    aiomqtt = pytest.importorskip("aiomqtt")
    made: list[dict[str, Any]] = []
    monkeypatch.setattr(aiomqtt, "Client", lambda *args, **kw: made.append({"args": args, **kw}))
    mqtt._aiomqtt_client_factory(lobby=True)(SETTINGS)
    mqtt._aiomqtt_client_factory()(SETTINGS)
    lobby, plain = made
    assert lobby["identifier"] == lobby_client_id(SETTINGS) == "stadiacast-steambox-lobby"
    assert (lobby["will"].topic, lobby["will"].retain, lobby["will"].qos) == ("stadiacast/lobby", True, 1)
    assert json.loads(lobby["will"].payload) == OFFLINE_STATE
    assert plain["identifier"] == "stadiacast-steambox" and plain["will"].topic == "stadiacast/receiver/steambox/status"


# ---- a seat's physical path (--seat-phys) -------------------------------------------------
def _seated_uhid_pads(monkeypatch, seat_phys: dict[str, str]) -> tuple[Harness, VirtualGamepads]:
    """A lobby whose gate is the real ``--gamepad uhid`` pads, with the kernel's pad faked: what a
    pad is made with is what a seat's join asked for."""
    monkeypatch.setattr(virtual_gamepad, "check_uhid_available", lambda: None)
    monkeypatch.setattr(virtual_gamepad, "UhidPad", _FakeUhidPad)
    _FakeUhidPad.created.clear()
    h = Harness()
    for ctl in h.rx.controllers.values():  # what the pads read of a controller as well
        ctl.device_id = None
        ctl.session = {"display": {"battery_percent": None, "charge_state": None}}
    h.rx.live_changed = lambda: None  # type: ignore[attr-defined]
    cfg = Config(cert="", key="", gamepad="uhid", lobby=True, seat_phys=seat_phys)
    pads = VirtualGamepads.create(cfg, lambda *_a, **_k: None, h.rx)  # type: ignore[arg-type]
    pads.lobby, h.lobby.gate = h.lobby, pads
    for seat in ("seat0", "seat2"):
        h.lobby.seat_presence(seat, {"v": 1, "seat": seat, "online": True})
    return h, pads


def _live_pads() -> list[_FakeUhidPad]:
    return [pad for pad in _FakeUhidPad.created if not pad.closed]


def test_a_pad_that_joins_a_seat_with_a_prefix_gets_that_seats_physical_path(monkeypatch) -> None:
    """seat2's pad is ``seat2/stadiacast/PID/LABEL``; one that leaves and joins seat0 gets a new pad
    with the plain path, and back on seat2 the prefix again: the pad is made anew at every join."""

    async def body() -> None:
        h, pads = _seated_uhid_pads(monkeypatch, {"seat2": "seat2"})
        h.send("c0")
        h.enter("c0", "seat2")
        await wait_for(lambda: len(_FakeUhidPad.created) == 1)
        first = _FakeUhidPad.created[0]
        assert first.phys == pad_phys("c0", "seat2") and pads.status()["c0"]["seat"] == "seat2"

        assert h.lobby.command({"controller": "c0", "action": "leave"})
        assert first.closed
        h.enter("c0", "seat0")
        await wait_for(lambda: len(_FakeUhidPad.created) == 2)
        assert _FakeUhidPad.created[1].phys == pad_phys("c0")  # seat 1's pads are as they were

        assert h.lobby.command({"controller": "c0", "action": "leave"})
        assert h.lobby.command({"controller": "c0", "action": "join", "seat": "seat2"})
        await wait_for(lambda: len(_FakeUhidPad.created) == 3)
        assert [pad.phys for pad in _live_pads()] == [pad_phys("c0", "seat2")]
        h.lobby.close()
        pads.close()
        await pads.wait_closed()

    run(body)


def test_a_seat_change_while_the_pad_is_made_gets_the_new_seats_path(monkeypatch) -> None:
    """Joined to seat2, left and joined to seat0 before the pad was made: whatever the pad being
    made was given, the one that stays is seat0's."""

    async def body() -> None:
        h, pads = _seated_uhid_pads(monkeypatch, {"seat2": "seat2"})
        h.send("c0")
        h.enter("c0", "seat2")  # the pad is asked for, and made in a worker thread later
        assert h.lobby.command({"controller": "c0", "action": "leave"})
        h.enter("c0", "seat0")
        await wait_for(lambda: _live_pads() and pads.status().get("c0"))
        await asyncio.sleep(0.05)
        assert [pad.phys for pad in _live_pads()] == [pad_phys("c0")]
        assert pads.status()["c0"]["seat"] == "seat0"
        h.lobby.close()
        pads.close()
        await pads.wait_closed()

    run(body)


def test_without_seat_phys_every_seats_pad_keeps_the_plain_path(monkeypatch) -> None:
    async def body() -> None:
        h, pads = _seated_uhid_pads(monkeypatch, {})
        h.send("c0")
        h.send("c1")
        h.enter("c0", "seat2")
        h.enter("c1", "seat0")
        await wait_for(lambda: len(_live_pads()) == 2)
        assert sorted(pad.phys for pad in _live_pads()) == [pad_phys("c0"), pad_phys("c1")]
        h.lobby.close()
        pads.close()
        await pads.wait_closed()

    run(body)


# ---- the flags ----------------------------------------------------------------------------
def test_the_lobby_flags() -> None:
    base = ["--mqtt", "mqtt://192.168.3.233", "--gamepad", "uhid"]
    cfg = parse_args([*base, "--lobby", "--controller-name", f"{SERIAL0}=Henning", "--controller-name", "X1 = Guest"])
    assert cfg.lobby is True and cfg.controller_names == {SERIAL0: "Henning", "X1": "Guest"}
    plain = parse_args(base)
    assert plain.lobby is False and plain.controller_names == {}
    for argv in (
        ["--lobby", "--gamepad", "uhid"],  # no --mqtt
        ["--lobby", "--mqtt", "mqtt://broker"],  # no --gamepad
        [*base, "--controller-name", f"{SERIAL0}=Henning"],  # no --lobby
        [*base, "--lobby", "--controller-name", "Henning"],
        [*base, "--lobby", "--controller-name", "=Henning"],
    ):
        with pytest.raises(SystemExit):
            parse_args(argv)


def test_the_seat_phys_flags() -> None:
    base = ["--mqtt", "mqtt://192.168.3.233", "--gamepad", "uhid", "--lobby"]
    assert parse_args(base).seat_phys == {}  # none given: every pad keeps stadiacast/PID/LABEL
    cfg = parse_args([*base, "--seat-phys", "seat2=seat2", "--seat-phys", " seat3 = box/seat3 "])
    assert cfg.seat_phys == {"seat2": "seat2", "seat3": "box/seat3"}
    dualsense = ["--mqtt", "mqtt://broker", "--gamepad", "dualsense", "--lobby", "--seat-phys", "seat2=seat2"]
    assert parse_args(dualsense).seat_phys == {"seat2": "seat2"}
    for argv in (
        ["--mqtt", "mqtt://broker", "--gamepad", "uhid", "--seat-phys", "seat2=seat2"],  # no --lobby
        ["--mqtt", "mqtt://broker", "--gamepad", "uinput", "--lobby", "--seat-phys", "seat2=seat2"],  # not uhid
        [*base, "--seat-phys", "seat2"],
        [*base, "--seat-phys", "=seat2"],
        [*base, "--seat-phys", "seat2="],
        [*base, "--seat-phys", "seat2=/seat2"],
        [*base, "--seat-phys", "seat2=seat2/"],
        [*base, "--seat-phys", "seat2=seat 2"],
        [*base, "--seat-phys", "seat2=" + "s" * 33],  # the path would not fit the kernel's 63 bytes
    ):
        with pytest.raises(SystemExit):
            parse_args(argv)


def test_a_receiver_built_with_the_lobby_and_without_its_needs_says_so(tmp_path) -> None:
    rx = make_receiver(tmp_path, lobby=True, gamepad="off", mqtt="mqtt://broker")

    async def body() -> None:
        with pytest.raises(SetupError, match="--lobby needs"):
            await rx.start()

    run(body)
    assert Config(cert="", key="").lobby is False


# ---- with the receiver and a fake controller ----------------------------------------------
def test_a_controller_gets_its_pad_only_after_its_code_and_feels_every_step(tmp_path, monkeypatch) -> None:
    """READY: no pad, the controller waits. The code's presses tick on its motors through the game
    session (which runs without a pad), the last one joins: the pad is made and the next input
    reaches it. Assistant + Capture held: the pad goes and the controller waits again."""
    monkeypatch.setattr(receiver, "WATCH_INTERVAL", 0.05)
    broker = FakeLobbyBroker()

    async def body() -> None:
        rx = _with_fake_pads(
            make_receiver(
                tmp_path,
                gamepad="uhid",
                mqtt="mqtt://broker.lan",
                lobby=True,
                start_game="auto",
                start_game_delay=0.05,
                display_rpc_delay=0.05,
                display_rpc_interval=0.1,
            )
        )
        rx.mqtt = MqttBridge(SETTINGS, rx.log, client_factory=FakeBroker().client)
        rx.lobby = Lobby(rx.log, rx, leave_hold=0.1)
        rx.lobby_mqtt = LobbyBridge(SETTINGS, rx.log, rx.lobby, client_factory=broker.client)
        await rx.start()
        # The controller's game session reads RTP-in-0x66, the receiver's framing until it has
        # seen the controller's own: no game-session input is needed for the lobby's rumble.
        fc = await connect_firmware_flow(rx, game_mode=True, game_framing="rtp")
        motors: list[tuple[int, int]] = []
        fc.on_motors = lambda left, right, _why: motors.append((left, right))
        try:
            await asyncio.wait_for(fc.display_ready.wait(), 5)
            await fc.keepalive()
            await wait_for(lambda: single(rx).session["game"]["state"] == "game-started", 8)
            await wait_for(lambda: broker.clients and rx.lobby.payload()["pads"])
            broker.send("steambox/seat/seat0", {"v": 1, "seat": "seat0", "online": True, "name": "TV"})
            await wait_for(lambda: broker.json("stadiacast/lobby")["codes"].get("seat0"))
            assert broker.json("stadiacast/lobby")["pads"][0]["state"] == "waiting"
            assert _FakePad.created == [] and rx.status()["gamepads"] == {}  # READY, and no pad

            code = rx.lobby.codes["seat0"]
            fc.send_input_rpc(buttons=BUTTON_OF[code[0]])
            await wait_for(lambda: motors and motors[0] == (24000, 65535))  # the tick, with no pad there
            await wait_for(lambda: motors[-1] == (0, 0))  # and its end
            fc.send_input_rpc(buttons=0)
            for symbol in code[1:]:
                await asyncio.sleep(0.03)
                fc.send_input_rpc(buttons=BUTTON_OF[symbol])
                await asyncio.sleep(0.03)
                fc.send_input_rpc(buttons=0)
            await wait_for(lambda: _FakePad.created)
            pad = _FakePad.created[0]
            assert broker.events()[-1]["event"] == "joined" and broker.events()[-1]["via"] == "code"
            await wait_for(lambda: (65535, 65535) in motors)
            assert rx.status()["gamepads"]["c0"]["seat"] == "seat0"
            assert rx.status()["lobby"]["pads"][0]["state"] == "joined"
            assert all(x["wButtons"] == 0 for x in pad.applied)  # no press that was a code reached it

            fc.send_input_rpc(buttons=int(Button.A))
            await wait_for(lambda: pad.applied and pad.applied[-1]["wButtons"] == int(Button.A))

            fc.send_input_rpc(buttons=int(Button.ASSISTANT | Button.CAPTURE))
            await wait_for(lambda: pad.closed)
            await wait_for(lambda: (65535, 0) in motors)
            assert broker.events()[-1]["via"] == "combo"
            await wait_for(lambda: broker.json("stadiacast/lobby")["pads"][0]["state"] == "waiting")
            assert broker.json("stadiacast/lobby")["codes"]["seat0"] != list(code)

            # the game session's input enters a code just as well: it is where input comes from in a game
            fc.send_input_rpc(buttons=0)
            for symbol in rx.lobby.codes["seat0"]:
                await asyncio.sleep(0.03)
                fc.send_game_input(buttons=BUTTON_OF[symbol])
                await asyncio.sleep(0.03)
                fc.send_game_input(buttons=0)
            await wait_for(lambda: len(_FakePad.created) == 2)
            assert [e["event"] for e in broker.events()] == ["joined", "left", "joined"]
        finally:
            fc.close()
            await rx.stop()
        assert broker.json("stadiacast/lobby") == OFFLINE_STATE

    run(body)
