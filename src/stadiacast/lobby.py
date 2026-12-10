"""The pad lobby (``--lobby``): a controller gets its virtual pad only once it has joined a seat.

A controller whose link is READY is *waiting*: it has no virtual pad, and its input goes nowhere
but here. Every seat that is online (a Steam session that says so over MQTT) has a code of four
presses of the d-pad and the face buttons, which the seat shows on its screen; entering a seat's
code on a waiting controller *joins* it to that seat, and only then is its virtual pad made.
Holding Assistant and Capture together for :data:`LEAVE_HOLD` seconds takes a joined controller
back to waiting, as does a command or its seat staying offline for :data:`SEAT_GRACE` seconds.
The controller feels each step on its own motors, through the game session (the path a game's
rumble takes), which ``--gamepad`` starts at READY whether or not a pad exists.

*Shield mode* (``--shield-sink``) makes a waiting controller the pad of a streaming box, the Steam
box's NVIDIA Shield: holding d-pad Up and Y for :data:`SHIELD_HOLD` seconds turns it on. While the
Shield streams from a seat (Moonlight; :mod:`stadiacast.shield_stream` reads where), the
controller is joined to that seat as an ordinary pad: the shortest way for its input into the
game. While it does not, the controller has no virtual pad here and its whole input goes to the
Shield instead, through a :class:`ShieldSink` (:mod:`stadiacast.shield_sink`), for the Shield's
own menus and apps; the Shield's rumble comes back the same way. It is never in a seat and the
sink at once. The same hold, the leave combo, or :data:`SHIELD_IDLE` seconds unused while nothing
streams end Shield mode, back to waiting.

:class:`Lobby` is the state machine. It is fed by :class:`~stadiacast.virtual_gamepad.VirtualGamepads`
(a controller is READY, sends input, goes away), by :meth:`Receiver.watch_controllers` (a
controller fell silent), by :class:`~stadiacast.mqtt.LobbyBridge` (seat presence, commands), which
also publishes what it says, and in Shield mode by the stream watch and the sink. The contract
with the seats is ``PROTOCOL.md`` of the steambox-seats project, version :data:`PROTOCOL_VERSION`;
the payloads here are its shapes.
"""

from __future__ import annotations

import asyncio
import datetime
import secrets
import time
from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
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
#: What a waiting controller holds to go into Shield mode, and one in Shield mode to leave it, and
#: for how long (seconds). Codes are entered a press at a time, so two code buttons held together
#: for this long are not a code; and neither is the Stadia button (it powers off).
SHIELD_COMBO = int(Button.DPAD_UP | Button.Y)
SHIELD_HOLD = 1.5
#: Seconds a controller on the sink may go unused while the Shield does not stream before it is a
#: plain waiting controller again: one left on the sofa should not drive the Shield the next day.
SHIELD_IDLE = 30 * 60.0
#: What counts as using it, besides a button: a stick pushed past this, a trigger pulled past
#: this. Below, a stick's rest noise would keep a forgotten controller in Shield mode for ever.
SHIELD_ACTIVE_STICK = 8192
SHIELD_ACTIVE_TRIGGER = 32
#: The seat the lobby state names for a controller on the sink: it shows as joined there, which
#: every reader of the state already knows means "not waiting", and no seat is called so.
SHIELD_SEAT = "shield"
#: A controller that followed the Shield's stream into a seat holds Assistant + Y this long to end
#: that stream (``--shield-quit-cmd``): it plays in the seat directly, so Moonlight on the Shield
#: never sees its buttons and its own quit combo cannot reach it.
QUIT_COMBO = int(Button.ASSISTANT | Button.Y)
QUIT_HOLD = 1.5

WAITING, JOINED, SHIELD = "waiting", "joined", "shield"
#: Why a controller joined or left, as the events say it: ``shield`` is the Shield's stream
#: starting or ending, ``idle`` a controller on the sink that was not used for :data:`SHIELD_IDLE`.
VIAS = ("code", "combo", "command", "seat_offline", "disconnect", "shield", "idle")

#: A rumble pattern: steps of (left motor, right motor, milliseconds on, milliseconds off after).
#: The left motor is the large one and the right the small one, as XInput has them.
Pattern = tuple[tuple[int, int, int, int], ...]
# A code button registered: short and crisp, mostly the small motor. 40 ms at half strength on the
# small motor alone could not be felt on a real pad over Wi-Fi.
TICK: Pattern = ((24000, 65535, 90, 0),)
ACCEPTED: Pattern = ((65535, 65535, 120, 80), (65535, 65535, 120, 0))  # joined: two short strong pulses
LEFT_PULSE: Pattern = ((65535, 0, 400, 0),)  # left: one long pulse, large motor
# Shield mode on (and on the sink again after a stream): two ticks with a gap the hand can tell
# apart, as strong as the code tick; softer than the joined pulses, so the two do not feel the same.
SHIELD_ON: Pattern = ((24000, 65535, 90, 160), (24000, 65535, 90, 0))

_KNOWN_BUTTONS = sum(int(button) for button in Button)


def sink_buttons(buttons: int) -> int:
    """The buttons the sink is told are held: all of them, but none of a combo that is held whole.

    A combo's buttons mean something on their own on the Shield (d-pad Up moves its cursor, and
    Android repeats it while held), so once the combo is complete they count as let go: holding
    Up + Y to leave Shield mode does not scroll the Shield's menu for a second and a half. The
    price: a game on the Shield never sees Up and Y (or Assistant and Capture) down together.
    """
    buttons &= _KNOWN_BUTTONS
    for combo in (SHIELD_COMBO, LEAVE_COMBO):
        if buttons & combo == combo:
            buttons &= ~combo
    return buttons


def in_use(state: GamepadState) -> bool:
    """Whether the report shows the controller in someone's hands beyond its buttons: a stick
    pushed or a trigger pulled (:data:`SHIELD_ACTIVE_STICK`, :data:`SHIELD_ACTIVE_TRIGGER`)."""
    sticks = (state.lx, state.ly, state.rx, state.ry)
    return any(abs(v) > SHIELD_ACTIVE_STICK for v in sticks) or max(state.l2, state.r2) > SHIELD_ACTIVE_TRIGGER


class PadGate(Protocol):
    """What the lobby opens and closes: the virtual pads (:class:`VirtualGamepads`)."""

    def admit(self, label: str, seat: str) -> None: ...

    def dismiss(self, label: str) -> None: ...


class ShieldSink(Protocol):
    """Where a controller's input goes in Shield mode while the Shield does not stream: a receiver
    on the Shield (:class:`~stadiacast.shield_sink.UdpShieldSink`). It calls ``on_rumble`` with the
    Shield's rumble for a controller: ``(label, left, right, ms)``."""

    on_rumble: Callable[[str, int, int, int], None] | None

    def open(self, label: str) -> None:
        """The controller feeds the Shield from now: its pad there is made."""

    def feed(self, label: str, state: GamepadState) -> None:
        """One input report of the controller, every one of them."""

    def release(self, label: str) -> None:
        """The controller feeds the Shield no more (it joined a seat, left Shield mode, went
        away): its pad there goes."""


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
class Hold:
    """A combo that does something once it is held long enough: the leave combo, the Shield combo.

    A hold that fired is *spent* until its buttons are let go, so the hand that is still on them
    does not count as the next state's hold: Up + Y held into Shield mode does not go on to end it.
    """

    combo: int
    seconds: float
    since: float | None = None  # when the whole combo was down, while it is
    timer: asyncio.TimerHandle | None = None  # when it has been held long enough
    spent: bool = False

    def cancel(self, buttons: int) -> None:
        """Forget a hold under way; one whose buttons are still down is spent until they are let go."""
        if self.timer is not None:
            self.timer.cancel()
        self.timer, self.since = None, None
        self.spent = buttons & self.combo == self.combo


@dataclass
class LobbyPad:
    """One controller in the lobby."""

    label: str
    ring: CodeRing
    leave: Hold  # Assistant + Capture
    shield_hold: Hold  # d-pad Up + Y
    quit: Hold  # Assistant + Y: end the Shield's stream
    state: str = WAITING
    seat: str | None = None
    #: In Shield mode: on the sink (state SHIELD), or joined to the seat the Shield streams from.
    shield: bool = False
    buttons: int = 0  # the buttons held in its latest report, for the press edges
    on_sink: bool = False  # the sink has it (opened, not released): never while it is joined
    sink_ignore: int = 0  # on the sink: buttons that were down when it went there, until let go
    idle: asyncio.TimerHandle | None = None  # on the sink: when it may have gone unused for SHIELD_IDLE
    used_at: float = 0.0  # on the sink: the loop's time it was last used (a button, a stick, a trigger)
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
        shield_hold: float = SHIELD_HOLD,
        shield_idle: float = SHIELD_IDLE,
        quit_hold: float = QUIT_HOLD,
    ) -> None:
        self.log = log
        self.rx = rx
        self.names = dict(names or {})  # serial -> a friendly name (--controller-name)
        self.gate: PadGate | None = None  # the virtual pads, which the receiver hands in
        #: Called with nothing when the state changed, and with an event when one happened: the
        #: MQTT bridge, which publishes them.
        self.on_change: Callable[[], None] | None = None
        self.on_event: Callable[[dict[str, Any]], None] | None = None
        #: Shield mode's sink, which the receiver hands in with ``--shield-sink``; None: no Shield mode.
        self.sink: ShieldSink | None = None
        #: ``--shield-quit-cmd``: ends the Shield's stream (the receiver runs the command); None: the
        #: Assistant + Y hold is refused with the left pulse.
        self.on_shield_quit: Callable[[], None] | None = None
        self._clock = clock
        self._choice = choice
        self.code_window = code_window
        self.leave_hold = leave_hold
        self.seat_grace = seat_grace
        self.shield_hold = shield_hold
        self.shield_idle = shield_idle
        self.quit_hold = quit_hold
        self._pads: dict[str, LobbyPad] = {}  # label -> the controller, in the order they came
        self._seats: dict[str, SeatPresence] = {}
        self._stream: str | None = None  # the lobby seat the Shield streams from (shield_stream)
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
        self._pads[label] = LobbyPad(
            label,
            CodeRing(self.code_window),
            leave=Hold(LEAVE_COMBO, self.leave_hold),
            shield_hold=Hold(SHIELD_COMBO, self.shield_hold),
            quit=Hold(QUIT_COMBO, self.quit_hold),
        )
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
        self._end_sink(pad)  # the Shield's pad goes with it
        if pad.state == JOINED:
            self._event("left", label, pad.seat, "disconnect")
        elif pad.state == SHIELD:
            self._event("left", label, SHIELD_SEAT, "disconnect")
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
        a joined controller's does. A waiting controller's presses are the code it enters; one on
        the sink sends the whole report to the Shield."""
        if self._closed:
            return False
        self.arrive(label)
        pad = self._pads[label]
        pressed = state.buttons & ~pad.buttons
        changed = state.buttons != pad.buttons
        pad.buttons = state.buttons
        self._follow_holds(pad, state.buttons)
        if pad.state == JOINED:
            return True
        if pad.state == SHIELD:
            if changed or in_use(state):
                pad.used_at = asyncio.get_running_loop().time()  # its idle timer looks at this when it fires
            pad.sink_ignore &= state.buttons
            if pad.on_sink and self.sink is not None:
                self.sink.feed(label, replace(state, buttons=sink_buttons(state.buttons) & ~pad.sink_ignore))
            return False
        now = self._clock()
        for bit in (bit for bit in CODE_BUTTONS if pressed & bit):
            self._play(pad, TICK)
            entered = pad.ring.press(CODE_BUTTONS[bit], now)
            seat = next((seat for seat, code in self.codes.items() if code == entered), None)
            if seat is not None:
                self.join(label, seat, "code")
                break
        return False

    def shield_rumble(self, label: str, left: int, right: int, ms: int) -> None:
        """The Shield's rumble for a controller on the sink: to its motors, as a game's would go.
        A controller that is not on the sink (any more) has nothing on the Shield to rumble for."""
        pad = self._pads.get(label)
        if pad is None or pad.state != SHIELD or not self.game_rumble(label, left, right):
            return
        self._motors(label, left, right, ms)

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
        """The controller joins ``seat``: from waiting, or (``via`` shield) from the sink, following
        the Shield's stream there, which keeps it in Shield mode."""
        pad = self._pads[label]
        self._end_sink(pad)  # off the sink before it is a pad here: never both at once
        pad.state, pad.seat = JOINED, seat
        pad.ring.clear()
        self._reset_holds(pad)
        self.log("lobby_joined", controller=label, name=self.name_of(label), seat=seat, via=via)
        self._play(pad, ACCEPTED)
        self._event("joined", label, seat, via)
        self._new_codes()  # the code that was entered is spent
        if self.gate is not None:
            self.gate.admit(label, seat)
        self._changed()

    def leave(self, label: str, via: str) -> None:
        """The controller leaves its seat. One that followed the Shield there goes back to the
        sink when the stream ended (``via`` shield) or its seat went away; the leave combo or a
        command ends Shield mode too, and it waits."""
        pad = self._pads[label]
        seat = pad.seat
        to_sink = pad.shield and via in ("shield", "seat_offline")
        pad.state, pad.seat, pad.shield = (SHIELD if to_sink else WAITING), None, to_sink
        pad.ring.clear()
        self._reset_holds(pad)
        if self.gate is not None:
            self.gate.dismiss(label)  # its pad here goes before the sink hears of it
        self.log("lobby_left", controller=label, name=self.name_of(label), seat=seat, via=via, shield=to_sink)
        self._event("left", label, seat, via)
        target = self._stream_target() if to_sink else None
        if to_sink and target is None:
            self._start_sink(pad)
            self._play(pad, SHIELD_ON)
        elif not to_sink:
            self._play(pad, LEFT_PULSE)
        self._new_codes()  # it waits again
        self._changed()
        if target is not None:  # the stream moved on to another seat: straight there, not by the sink
            self.join(label, target, "shield")

    # ---- Shield mode ----------------------------------------------------------------------
    def shield(self, label: str, via: str) -> None:
        """A waiting controller goes into Shield mode: onto the sink, or straight into the seat the
        Shield streams from if it does. Refused, with the left pulse, without a sink
        (``--shield-sink``): a controller whose input goes nowhere would only seem broken."""
        pad = self._pads[label]
        if self.sink is None:
            self.log("lobby_shield_unavailable", controller=label, name=self.name_of(label))
            self._play(pad, LEFT_PULSE)
            return
        pad.state, pad.seat, pad.shield = SHIELD, None, True
        pad.ring.clear()
        self._reset_holds(pad)
        self.log("lobby_shield", controller=label, name=self.name_of(label), via=via, stream=self._stream)
        self._play(pad, SHIELD_ON)
        self._event("joined", label, SHIELD_SEAT, via)
        if self._stream_target() is None:  # a stream on: straight into its seat, never by the sink
            self._start_sink(pad)
        self._new_codes()  # one waits less
        self._follow_shield()
        self._changed()

    def unshield(self, label: str, via: str) -> None:
        """A controller on the sink is a plain waiting controller again."""
        pad = self._pads[label]
        self._end_sink(pad)
        pad.state, pad.seat, pad.shield = WAITING, None, False
        pad.ring.clear()
        self._reset_holds(pad)
        self.log("lobby_unshield", controller=label, name=self.name_of(label), via=via)
        self._play(pad, LEFT_PULSE)
        self._event("left", label, SHIELD_SEAT, via)
        self._new_codes()  # it waits again
        self._changed()

    def shield_stream(self, seat: str | None) -> None:
        """The lobby seat the Shield streams from now, or None: from
        :class:`~stadiacast.shield_stream.ShieldStreamWatch`, which already waited out a short gap
        in a stream (a reconnect) before it says None."""
        if self._closed or seat == self._stream:
            return
        self.log("lobby_shield_stream", seat=seat, was=self._stream)
        self._stream = seat
        self._follow_shield()

    def _follow_shield(self) -> None:
        """Put the controllers in Shield mode where the Shield streams: joined to its seat while it
        streams from one that is online, on the sink otherwise. A seat that goes offline under a
        stream is left to the seat's grace, as for any joined controller."""
        target = self._stream_target()
        for pad in [pad for pad in self._pads.values() if pad.shield]:
            if pad.state == JOINED and pad.seat != self._stream:
                self.leave(pad.label, "shield")  # the stream ended, or moved to the other seat
            if pad.state == SHIELD and target is not None:
                self.join(pad.label, target, "shield")

    def _stream_target(self) -> str | None:
        """The seat the Shield streams from, if a controller can join it now (it is online)."""
        return self._stream if self._stream is not None and self._stream in self.online_seats() else None

    def _start_sink(self, pad: LobbyPad) -> None:
        """The controller feeds the sink from now; the buttons it holds already are not pressed there."""
        pad.sink_ignore = pad.buttons
        if self.sink is not None and not pad.on_sink:
            self.sink.open(pad.label)
            pad.on_sink = True
        self._arm_idle(pad)

    def _end_sink(self, pad: LobbyPad) -> None:
        if self.sink is not None and pad.on_sink:
            self.sink.release(pad.label)
        pad.on_sink = False
        pad.sink_ignore = 0
        if pad.idle is not None:
            pad.idle.cancel()
            pad.idle = None

    def _arm_idle(self, pad: LobbyPad, delay: float | None = None) -> None:
        """One timer per controller on the sink, set again when it fires early, rather than one per
        report: a stick held over to one side sends dozens of reports a second."""
        loop = asyncio.get_running_loop()
        if pad.idle is not None:
            pad.idle.cancel()
        if delay is None:
            pad.used_at, delay = loop.time(), self.shield_idle
        pad.idle = loop.call_later(delay, self._idle, pad)

    def _idle(self, pad: LobbyPad) -> None:
        pad.idle = None
        if self._pads.get(pad.label) is not pad or pad.state != SHIELD:
            return
        if self._stream is not None:  # the Shield streams (from a seat that is not online): not idle
            self._arm_idle(pad)
            return
        unused = asyncio.get_running_loop().time() - pad.used_at
        if unused < self.shield_idle:
            self._arm_idle(pad, self.shield_idle - unused)
            return
        self.unshield(pad.label, "idle")

    # ---- the hold combos ------------------------------------------------------------------
    def _follow_holds(self, pad: LobbyPad, buttons: int) -> None:
        """The combos are followed in every state; what a hold does is decided when it fires."""
        held_for = self._follow_hold(pad, pad.leave, buttons, self._combo_held)
        if held_for is not None and held_for <= DISMISS_TAP_MAX:
            self._dismiss(pad)
        self._follow_hold(pad, pad.shield_hold, buttons, self._shield_held)
        self._follow_hold(pad, pad.quit, buttons, self._quit_held)

    def _follow_hold(self, pad: LobbyPad, hold: Hold, buttons: int, fire: Callable[[LobbyPad], None]) -> float | None:
        """Start or end a hold. Returns, for a combo let go before it fired, how long it was held."""
        if buttons & hold.combo == hold.combo:
            if hold.since is None and not hold.spent:
                hold.since = self._clock()
                hold.timer = asyncio.get_running_loop().call_later(hold.seconds, self._hold_fired, pad, hold, fire)
            return None
        held_for = self._clock() - hold.since if hold.timer is not None and hold.since is not None else None
        hold.cancel(buttons)
        return held_for

    def _hold_fired(self, pad: LobbyPad, hold: Hold, fire: Callable[[LobbyPad], None]) -> None:
        hold.timer, hold.since, hold.spent = None, None, True
        if self._pads.get(pad.label) is pad:
            fire(pad)

    @staticmethod
    def _reset_holds(pad: LobbyPad) -> None:
        """The state changed: a hold under way is not one in the new state."""
        pad.leave.cancel(pad.buttons)
        pad.shield_hold.cancel(pad.buttons)
        pad.quit.cancel(pad.buttons)

    def _shield_held(self, pad: LobbyPad) -> None:
        """Up + Y held: a waiting controller goes into Shield mode, one on the sink leaves it. A
        joined one (one that followed the Shield's stream included) plays: there the two are a
        game's buttons."""
        if pad.state == WAITING:
            self.shield(pad.label, "combo")
        elif pad.state == SHIELD:
            self.unshield(pad.label, "combo")

    def _quit_held(self, pad: LobbyPad) -> None:
        """Assistant + Y held by a controller that followed the Shield's stream into its seat: the
        Shield is asked to end the stream, as its remote's Back would; when it has ended, the
        controller goes back to the sink as for any end of the stream. Anywhere else the two are a
        game's buttons and nothing happens."""
        if pad.state != JOINED or not pad.shield or self._stream is None or pad.seat != self._stream:
            return
        if self.on_shield_quit is None:
            self.log("lobby_shield_quit_unavailable", controller=pad.label, name=self.name_of(pad.label))
            self._play(pad, LEFT_PULSE)
            return
        self.log("lobby_shield_quit", controller=pad.label, name=self.name_of(pad.label), seat=pad.seat)
        self._play(pad, TICK)
        self.on_shield_quit()

    def _dismiss(self, pad: LobbyPad) -> None:
        """A joined controller tapped Assistant + Capture: its seat's screen hides the prompts of
        the controllers that wait now. It is the screen's business; nothing changes in the lobby."""
        if pad.state != JOINED or not self._waiting():
            return
        self.log("lobby_dismissed", controller=pad.label, name=self.name_of(pad.label), seat=pad.seat)
        self._play(pad, TICK)
        self._event("dismissed", pad.label, pad.seat, "tap")

    def _combo_held(self, pad: LobbyPad) -> None:
        """Assistant + Capture held: a joined controller leaves its seat (and Shield mode, if it
        followed the Shield there), one on the sink leaves Shield mode."""
        if pad.state == JOINED:
            self.leave(pad.label, "combo")
        elif pad.state == SHIELD:
            self.unshield(pad.label, "combo")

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
        if online and seat_id == self._stream:
            self._follow_shield()  # the Shield streams from it: its controllers join now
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
        "leave"}``. Returns whether it was carried out; why not is logged. ``leave`` takes a
        controller out of Shield mode as well (it waits); ``join`` refuses one in Shield mode."""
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
            if pad.state == SHIELD:
                self.unshield(label, "command")
                return True
            if pad.state != JOINED:
                return self._refuse(cmd, "the controller has not joined a seat")
            self.leave(label, "command")
            return True
        if not isinstance(seat, str) or seat not in self.online_seats():
            return self._refuse(cmd, "the seat is offline or unknown")
        if pad.state == JOINED:
            return self._refuse(cmd, f"the controller has joined {pad.seat}: leave first")
        if pad.state == SHIELD:
            return self._refuse(cmd, "the controller is in Shield mode: leave first")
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
        """The retained ``PREFIX/lobby`` state. A controller on the sink is ``joined`` to the seat
        ``shield``: the seats' readers know two states and only look for their own seat, so it is
        "not waiting" to them, as it should be; ``"shield": true`` marks every controller in Shield
        mode, one that followed the Shield's stream into a seat too."""
        return {
            "v": PROTOCOL_VERSION,
            "online": True,
            "pads": [self._pad_payload(label, pad) for label, pad in self._pads.items()],
            "codes": {seat: list(code) for seat, code in sorted(self.codes.items())},
            "ts": local_iso(epoch),
        }

    def _pad_payload(self, label: str, pad: LobbyPad) -> dict[str, Any]:
        on_sink = pad.state == SHIELD
        entry: dict[str, Any] = {
            "controller": label,
            "serial": self._serial(label),
            "name": self.name_of(label),
            "state": JOINED if on_sink else pad.state,
            "seat": SHIELD_SEAT if on_sink else pad.seat,
        }
        if pad.shield:
            entry["shield"] = True
        return entry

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
        for hold in (pad.leave, pad.shield_hold, pad.quit):
            hold.cancel(0)
        if pad.idle is not None:
            pad.idle.cancel()
            pad.idle = None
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
            "shield": {
                "sink": self.sink is not None,
                "stream": self._stream,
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
    "QUIT_COMBO",
    "SEAT_GRACE",
    "SHIELD",
    "SHIELD_ACTIVE_STICK",
    "SHIELD_ACTIVE_TRIGGER",
    "SHIELD_COMBO",
    "SHIELD_HOLD",
    "SHIELD_IDLE",
    "SHIELD_ON",
    "SHIELD_SEAT",
    "SYMBOLS",
    "TICK",
    "VIAS",
    "WAITING",
    "CodeRing",
    "Hold",
    "Lobby",
    "LobbyPad",
    "PadGate",
    "ShieldSink",
    "generate_codes",
    "in_use",
    "local_iso",
    "sink_buttons",
]
