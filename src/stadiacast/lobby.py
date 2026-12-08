"""The pad lobby (``--lobby``): a controller gets its virtual pad only once it has joined a seat.

A controller whose link is READY is *waiting*: it has no virtual pad, and its input goes nowhere
but here. Every seat that is online (a Steam session that says so over MQTT) has a code of four
presses of the d-pad and the face buttons, which the seat shows on its screen; entering a seat's
code on a waiting controller *joins* it to that seat, and only then is its virtual pad made.
Holding Assistant and Capture together for :data:`LEAVE_HOLD` seconds takes a joined controller
back to waiting, as does a command or its seat staying offline for :data:`SEAT_GRACE` seconds.
The controller feels each step on its own motors, through the game session (the path a game's
rumble takes), which ``--gamepad`` starts at READY whether or not a pad exists.

:class:`Lobby` is the state machine. It is fed by :class:`~stadiacast.virtual_gamepad.VirtualGamepads`
(a controller is READY, sends input, goes away), by :meth:`Receiver.watch_controllers` (a
controller fell silent) and by :class:`~stadiacast.mqtt.LobbyBridge` (seat presence, commands),
which also publishes what it says. The contract with the seats is ``PROTOCOL.md`` of the
steambox-seats project, version :data:`PROTOCOL_VERSION`; the payloads here are its shapes.
"""

from __future__ import annotations

import asyncio
import datetime
import secrets
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

from stadiacast.gamepad import Button, GamepadState

if TYPE_CHECKING:
    from stadiacast.controller import ControllerSnapshot
    from stadiacast.receiver import Receiver

PROTOCOL_VERSION = 1

#: The buttons a code is made of, and the symbol each one is in a code.
CODE_BUTTONS: dict[int, str] = {
    int(Button.DPAD_UP): "up",
    int(Button.DPAD_DOWN): "down",
    int(Button.DPAD_LEFT): "left",
    int(Button.DPAD_RIGHT): "right",
    int(Button.A): "a",
    int(Button.B): "b",
    int(Button.X): "x",
    int(Button.Y): "y",
}
SYMBOLS: tuple[str, ...] = tuple(CODE_BUTTONS.values())
CODE_LENGTH = 4
#: Seconds a press counts towards a code: the whole code is entered within this time.
CODE_WINDOW = 5.0
#: What a joined controller holds to leave its seat, and for how long (seconds). Not the Stadia
#: button: held, it powers the controller off.
LEAVE_COMBO = int(Button.ASSISTANT | Button.CAPTURE)
LEAVE_HOLD = 2.0
#: Assistant + Capture let go within this many seconds is a tap: a joined controller that taps
#: them hides the prompts of the controllers waiting at that moment on its seat's screen (the
#: ``dismissed`` event); held for :data:`LEAVE_HOLD` they take it out of its seat.
DISMISS_TAP_MAX = 0.6
#: Seconds a seat may be offline before its controllers go back to waiting: Steam and its plugin
#: restart in less.
SEAT_GRACE = 30.0

WAITING, JOINED = "waiting", "joined"
#: Why a controller joined or left, as the events say it.
VIAS = ("code", "combo", "command", "seat_offline", "disconnect")

#: A rumble pattern: steps of (left motor, right motor, milliseconds on, milliseconds off after).
#: The left motor is the large one and the right the small one, as XInput has them.
Pattern = tuple[tuple[int, int, int, int], ...]
# A code button registered: short and crisp, mostly the small motor. 40 ms at half strength on the
# small motor alone could not be felt on a real pad over Wi-Fi.
TICK: Pattern = ((24000, 65535, 90, 0),)
ACCEPTED: Pattern = ((65535, 65535, 120, 80), (65535, 65535, 120, 0))  # joined: two short strong pulses
LEFT_PULSE: Pattern = ((65535, 0, 400, 0),)  # left: one long pulse, large motor


class PadGate(Protocol):
    """What the lobby opens and closes: the virtual pads (:class:`VirtualGamepads`)."""

    def admit(self, label: str, seat: str) -> None: ...

    def dismiss(self, label: str) -> None: ...


class CodeRing:
    """The latest presses of the code buttons of one controller, oldest first: at most
    :data:`CODE_LENGTH` of them, and none older than ``window`` seconds."""

    def __init__(self, window: float = CODE_WINDOW, size: int = CODE_LENGTH) -> None:
        self.window = window
        self._presses: deque[tuple[str, float]] = deque(maxlen=size)

    def press(self, symbol: str, now: float) -> tuple[str, ...]:
        """Note a press, and return the presses that count now."""
        self._presses.append((symbol, now))
        return self.symbols(now)

    def symbols(self, now: float) -> tuple[str, ...]:
        while self._presses and now - self._presses[0][1] > self.window:
            self._presses.popleft()
        return tuple(symbol for symbol, _ in self._presses)

    def clear(self) -> None:
        self._presses.clear()


def generate_codes(
    seats: Iterable[str],
    previous: Mapping[str, Sequence[str]] | None = None,
    choice: Callable[[Sequence[str]], str] = secrets.choice,
    taken: Iterable[Sequence[str]] = (),
) -> dict[str, tuple[str, ...]]:
    """A code for each seat: no two the same, none of the ``taken`` ones (other seats' codes that
    stay), and none the same as that seat's ``previous`` one, so a code that was seen cannot be
    entered again once it is replaced."""
    previous = previous or {}
    used = {tuple(code) for code in taken}
    codes: dict[str, tuple[str, ...]] = {}
    for seat in sorted(seats):
        while True:
            code = tuple(choice(SYMBOLS) for _ in range(CODE_LENGTH))
            if code not in used and code != tuple(previous.get(seat, ())):
                break
        codes[seat] = code
        used.add(code)
    return codes


def local_iso(epoch: float | None = None) -> str:
    """Wall time with the local offset, to the second: ``2026-12-08T11:00:00+01:00``."""
    now = time.time() if epoch is None else epoch
    return datetime.datetime.fromtimestamp(now).astimezone().isoformat(timespec="seconds")


#: The retained lobby state while the receiver is not there: its last will and its goodbye.
OFFLINE_STATE: dict[str, Any] = {"v": PROTOCOL_VERSION, "pads": [], "codes": {}, "ts": None, "online": False}


@dataclass
class LobbyPad:
    """One controller in the lobby."""

    label: str
    ring: CodeRing
    state: str = WAITING
    seat: str | None = None
    buttons: int = 0  # the buttons held in its latest report, for the press edges
    leave_timer: asyncio.TimerHandle | None = None  # Assistant + Capture are held: when that is long enough
    combo_since: float | None = None  # when Assistant + Capture were both pressed, while they are
    feedback: asyncio.Task[None] | None = None  # the rumble pattern that plays


@dataclass
class SeatPresence:
    """One seat as its presence topic last said."""

    online: bool
    name: str | None = None
    grace: asyncio.TimerHandle | None = None  # offline with controllers joined: when they go back to waiting


class Lobby:
    """Which controllers have joined which seat, and the codes that join them."""

    def __init__(
        self,
        log: Callable[..., Any],
        rx: Receiver,
        *,
        names: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
        choice: Callable[[Sequence[str]], str] = secrets.choice,
        code_window: float = CODE_WINDOW,
        leave_hold: float = LEAVE_HOLD,
        seat_grace: float = SEAT_GRACE,
    ) -> None:
        self.log = log
        self.rx = rx
        self.names = dict(names or {})  # serial -> a friendly name (--controller-name)
        self.gate: PadGate | None = None  # the virtual pads, which the receiver hands in
        #: Called with nothing when the state changed, and with an event when one happened: the
        #: MQTT bridge, which publishes them.
        self.on_change: Callable[[], None] | None = None
        self.on_event: Callable[[dict[str, Any]], None] | None = None
        self._clock = clock
        self._choice = choice
        self.code_window = code_window
        self.leave_hold = leave_hold
        self.seat_grace = seat_grace
        self._pads: dict[str, LobbyPad] = {}  # label -> the controller, in the order they came
        self._seats: dict[str, SeatPresence] = {}
        self.codes: dict[str, tuple[str, ...]] = {}
        self._shown: dict[str, tuple[str, ...]] = {}  # per seat, the last code it had: never the next one
        self._unwatch: Callable[[], None] | None = None
        self._closed = False

    # ---- the receiver's side ------------------------------------------------------------
    def start(self, receiver: Receiver) -> None:
        """Follow the controllers, for those that fall silent without closing their link."""
        self._unwatch = receiver.watch_controllers(self._on_controller)

    def close(self) -> None:
        if self._unwatch is not None:
            self._unwatch()
            self._unwatch = None
        self._closed = True
        for pad in self._pads.values():
            self._quiet(pad)
        for seat in self._seats.values():
            if seat.grace is not None:
                seat.grace.cancel()
                seat.grace = None

    def _on_controller(self, event: str, snap: ControllerSnapshot) -> None:
        if event in ("disconnected", "gone"):
            pad = self._pads.get(snap.label)
            if pad is not None:
                if pad.state == JOINED and self.gate is not None:
                    self.gate.dismiss(snap.label)
                self.depart(snap.label)
        elif event == "connected" or (event == "new" and snap.connected):
            self.arrive(snap.label)

    def arrive(self, label: str) -> None:
        """A controller is there (READY, or sending input): it waits, unless it is known already."""
        if self._closed or not label or label in self._pads:
            return
        self._pads[label] = LobbyPad(label, CodeRing(self.code_window))
        self.log("lobby_waiting", controller=label, name=self.name_of(label))
        self._new_codes()
        self._changed()

    def depart(self, label: str) -> None:
        """A controller went away (rebooted, stopped, fell silent): it leaves the lobby, and its
        seat if it had one. Its virtual pad is the caller's to close."""
        pad = self._pads.pop(label, None)
        if pad is None:
            return
        self._quiet(pad)
        if pad.state == JOINED:
            self._event("left", label, pad.seat, "disconnect")
        self.log("lobby_gone", controller=label, state=pad.state, seat=pad.seat)
        if not self._waiting():
            self._set_codes({})
        self._changed()

    def admitted(self, label: str) -> bool:
        """Whether the controller has joined a seat, and so has a virtual pad."""
        pad = self._pads.get(label)
        return pad is not None and pad.state == JOINED

    def seat_of(self, label: str) -> str | None:
        pad = self._pads.get(label)
        return pad.seat if pad is not None else None

    def on_input(self, label: str, state: GamepadState) -> bool:
        """One input report of the controller. Returns whether it goes on to the virtual pad: only
        a joined controller's does. A waiting controller's presses are the code it enters."""
        if self._closed:
            return False
        self.arrive(label)
        pad = self._pads[label]
        pressed = state.buttons & ~pad.buttons
        pad.buttons = state.buttons
        if pad.state == JOINED:
            self._follow_combo(pad, state.buttons)
            return True
        now = self._clock()
        for bit in (bit for bit in CODE_BUTTONS if pressed & bit):
            self._play(pad, TICK)
            entered = pad.ring.press(CODE_BUTTONS[bit], now)
            seat = next((seat for seat, code in self.codes.items() if code == entered), None)
            if seat is not None:
                self.join(label, seat, "code")
                break
        return False

    def game_rumble(self, label: str, left: int, right: int) -> bool:
        """A game's rumble for the controller: whether it goes on to the motors. A game that starts
        to rumble ends a pattern of the lobby; a game's stop does not cut a pattern short."""
        pad = self._pads.get(label)
        if pad is None or pad.feedback is None or pad.feedback.done():
            return True
        if left or right:
            pad.feedback.cancel()
            pad.feedback = None
            return True
        return False

    # ---- joining and leaving ------------------------------------------------------------
    def join(self, label: str, seat: str, via: str) -> None:
        pad = self._pads[label]
        pad.state, pad.seat = JOINED, seat
        pad.ring.clear()
        pad.combo_since = None
        self.log("lobby_joined", controller=label, name=self.name_of(label), seat=seat, via=via)
        self._play(pad, ACCEPTED)
        self._event("joined", label, seat, via)
        self._new_codes()  # the code that was entered is spent
        if self.gate is not None:
            self.gate.admit(label, seat)
        self._changed()

    def leave(self, label: str, via: str) -> None:
        pad = self._pads[label]
        seat = pad.seat
        self._cancel_leave(pad)
        pad.state, pad.seat = WAITING, None
        pad.ring.clear()
        if self.gate is not None:
            self.gate.dismiss(label)
        self.log("lobby_left", controller=label, name=self.name_of(label), seat=seat, via=via)
        self._play(pad, LEFT_PULSE)
        self._event("left", label, seat, via)
        self._new_codes()  # it waits again
        self._changed()

    def _follow_combo(self, pad: LobbyPad, buttons: int) -> None:
        held = buttons & LEAVE_COMBO == LEAVE_COMBO
        if held and pad.leave_timer is None and pad.combo_since is None:
            pad.combo_since = self._clock()
            pad.leave_timer = asyncio.get_running_loop().call_later(self.leave_hold, self._combo_held, pad)
        elif not held:
            tapped = (
                pad.leave_timer is not None
                and pad.combo_since is not None
                and self._clock() - pad.combo_since <= DISMISS_TAP_MAX
            )
            pad.combo_since = None
            self._cancel_leave(pad)
            if tapped:
                self._dismiss(pad)

    def _dismiss(self, pad: LobbyPad) -> None:
        """A joined controller tapped Assistant + Capture: its seat's screen hides the prompts of
        the controllers that wait now. It is the screen's business; nothing changes in the lobby."""
        if pad.state != JOINED or not self._waiting():
            return
        self.log("lobby_dismissed", controller=pad.label, name=self.name_of(pad.label), seat=pad.seat)
        self._play(pad, TICK)
        self._event("dismissed", pad.label, pad.seat, "tap")

    def _combo_held(self, pad: LobbyPad) -> None:
        pad.leave_timer = None
        pad.combo_since = None
        if self._pads.get(pad.label) is pad and pad.state == JOINED:
            self.leave(pad.label, "combo")

    @staticmethod
    def _cancel_leave(pad: LobbyPad) -> None:
        if pad.leave_timer is not None:
            pad.leave_timer.cancel()
            pad.leave_timer = None

    # ---- the seats ----------------------------------------------------------------------
    def seat_presence(self, seat_id: str, payload: Mapping[str, Any] | None) -> None:
        """A seat's presence topic: its payload, or None when it was cleared (no presence at all,
        which counts as offline)."""
        if self._closed or not seat_id:
            return
        online = bool(payload and payload.get("online") is True)
        name = payload.get("name") if payload else None
        seat = self._seats.get(seat_id)
        was_online = seat is not None and seat.online
        if seat is None:
            seat = self._seats[seat_id] = SeatPresence(online)
        seat.online = online
        seat.name = name if isinstance(name, str) else None
        if online:
            if seat.grace is not None:
                seat.grace.cancel()
                seat.grace = None
                self.log("lobby_seat_back", seat=seat_id)
        elif seat.grace is None and any(p.seat == seat_id for p in self._pads.values()):
            seat.grace = asyncio.get_running_loop().call_later(self.seat_grace, self._seat_gone, seat_id)
        if online == was_online:
            return
        self.log("lobby_seat", seat=seat_id, online=online, name=seat.name)
        if self._waiting():
            if online:  # a code for the seat that came; the others stay as they are shown
                fresh = generate_codes([seat_id], self._shown, self._choice, taken=self.codes.values())
                self._set_codes({**self.codes, **fresh})
            else:
                self._set_codes({s: c for s, c in self.codes.items() if s != seat_id})
        self._changed()

    def _seat_gone(self, seat_id: str) -> None:
        seat = self._seats.get(seat_id)
        if seat is None:
            return
        seat.grace = None
        if seat.online:
            return
        for label in [p.label for p in self._pads.values() if p.seat == seat_id and p.state == JOINED]:
            self.leave(label, "seat_offline")

    def online_seats(self) -> list[str]:
        return sorted(seat for seat, presence in self._seats.items() if presence.online)

    # ---- commands -----------------------------------------------------------------------
    def command(self, cmd: Any) -> bool:
        """``{"controller": LABEL_OR_SERIAL, "action": "join", "seat": SEAT}`` or ``{..., "action":
        "leave"}``. Returns whether it was carried out; why not is logged."""
        if not isinstance(cmd, dict):
            return self._refuse(cmd, "not a JSON object")
        action, seat = cmd.get("action"), cmd.get("seat")
        label = self._find(cmd.get("controller"))
        if action not in ("join", "leave"):
            return self._refuse(cmd, "action is join or leave")
        if label is None:
            return self._refuse(cmd, "no such controller in the lobby")
        pad = self._pads[label]
        if action == "leave":
            if pad.state != JOINED:
                return self._refuse(cmd, "the controller has not joined a seat")
            self.leave(label, "command")
            return True
        if not isinstance(seat, str) or seat not in self.online_seats():
            return self._refuse(cmd, "the seat is offline or unknown")
        if pad.state == JOINED:
            return self._refuse(cmd, f"the controller has joined {pad.seat}: leave first")
        self.join(label, seat, "command")
        return True

    def _find(self, key: Any) -> str | None:
        if not isinstance(key, str) or not key:
            return None
        if key in self._pads:
            return key
        return next((label for label in self._pads if self._serial(label) == key), None)

    def _refuse(self, cmd: Any, why: str) -> bool:
        self.log("lobby_command_refused", command=cmd, reason=why)
        return False

    # ---- what is published ----------------------------------------------------------------
    def _serial(self, label: str) -> str | None:
        ctl = self.rx.controllers.get(label)
        return ctl.serial if ctl is not None else None

    def name_of(self, label: str) -> str:
        serial = self._serial(label)
        return self.names.get(serial, label) if serial else label

    def payload(self, epoch: float | None = None) -> dict[str, Any]:
        """The retained ``PREFIX/lobby`` state."""
        return {
            "v": PROTOCOL_VERSION,
            "online": True,
            "pads": [
                {
                    "controller": label,
                    "serial": self._serial(label),
                    "name": self.name_of(label),
                    "state": pad.state,
                    "seat": pad.seat,
                }
                for label, pad in self._pads.items()
            ],
            "codes": {seat: list(code) for seat, code in sorted(self.codes.items())},
            "ts": local_iso(epoch),
        }

    def _event(self, event: str, label: str, seat: str | None, via: str) -> None:
        if self.on_event is not None:
            self.on_event(
                {
                    "v": PROTOCOL_VERSION,
                    "event": event,
                    "controller": label,
                    "name": self.name_of(label),
                    "seat": seat,
                    "via": via,
                }
            )

    def _changed(self) -> None:
        if self.on_change is not None:
            self.on_change()

    def _waiting(self) -> bool:
        return any(pad.state == WAITING for pad in self._pads.values())

    def _new_codes(self) -> None:
        """New codes for the online seats while a controller waits, none otherwise. A code that
        was being entered is forgotten: it no longer opens anything."""
        if not self._waiting():
            self._set_codes({})
            return
        self._set_codes(generate_codes(self.online_seats(), self._shown, self._choice))
        for pad in self._pads.values():
            pad.ring.clear()

    def _set_codes(self, codes: dict[str, tuple[str, ...]]) -> None:
        self._shown.update(codes)
        self.codes = codes

    # ---- rumble ---------------------------------------------------------------------------
    def _play(self, pad: LobbyPad, pattern: Pattern) -> None:
        """Play a pattern on the controller's motors, in place of the one that plays."""
        if pad.feedback is not None:
            pad.feedback.cancel()
        pad.feedback = asyncio.get_running_loop().create_task(self._run_pattern(pad.label, pattern))

    async def _run_pattern(self, label: str, pattern: Pattern) -> None:
        # Each step is a timed rumble: the game session ends it with 0/0 itself, and a step that
        # follows (or a game's own rumble) replaces it.
        for left, right, on_ms, off_ms in pattern:
            self._motors(label, left, right, on_ms)
            await asyncio.sleep((on_ms + off_ms) / 1000)

    def _motors(self, label: str, left: int, right: int, ms: int) -> None:
        ctl = self.rx.controllers.get(label)
        if ctl is None:
            return
        try:
            seq = ctl.game.set_rumble(left, right, ms)
        except (RuntimeError, ValueError) as e:
            self.log("lobby_rumble_failed", _quiet=True, controller=label, error=str(e))
            return
        if seq is None:  # the game session is not connected yet: StartGame runs a second after READY
            self.log("lobby_rumble_unsent", _quiet=True, controller=label)

    @staticmethod
    def _quiet(pad: LobbyPad) -> None:
        Lobby._cancel_leave(pad)
        if pad.feedback is not None:
            pad.feedback.cancel()
            pad.feedback = None

    def status(self) -> dict[str, Any]:
        """What ``/_status`` shows under ``lobby``."""
        return {
            "pads": self.payload()["pads"],
            "codes": {seat: list(code) for seat, code in self.codes.items()},
            "seats": {
                seat: {"online": s.online, "name": s.name, "grace": s.grace is not None}
                for seat, s in sorted(self._seats.items())
            },
        }


__all__ = [
    "ACCEPTED",
    "CODE_BUTTONS",
    "CODE_LENGTH",
    "CODE_WINDOW",
    "JOINED",
    "LEAVE_COMBO",
    "LEAVE_HOLD",
    "LEFT_PULSE",
    "OFFLINE_STATE",
    "PROTOCOL_VERSION",
    "SEAT_GRACE",
    "SYMBOLS",
    "TICK",
    "VIAS",
    "WAITING",
    "CodeRing",
    "Lobby",
    "LobbyPad",
    "PadGate",
    "generate_codes",
    "local_iso",
]
