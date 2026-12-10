# The Shield sink (version 1)

How Stadiacast sends a controller in **Shield mode** to a receiver on another box (an NVIDIA
Shield, rooted, which makes a gamepad of it with uinput), and how that receiver sends rumble back.
This document is the contract for writing such a receiver; `src/stadiacast/shield_sink.py`
(`encode`, `decode`) is its reference implementation.

## When a controller is on the sink

`--shield-sink udp://HOST:PORT` (with `--lobby`) turns Shield mode on. A *waiting* controller held
on **d-pad Up + Y** for 1.5 s goes into Shield mode, and the same hold, the lobby's leave combo
(Assistant + Capture, 2 s), a `leave` command or 30 minutes unused (no button, no stick past a
quarter, no trigger past an eighth) while nothing streams take it out again.

In Shield mode a controller is in one of two places, never both:

- **On the sink**, while the Shield does not stream from a seat: Stadiacast makes no virtual pad
  for it, and sends its whole input state here. The receiver makes a pad of it on the Shield.
- **In a seat**, while the Shield streams from one (Moonlight; the seat router's
  `/run/steambox-seats/streams.json` says so, `--shield-streams`, `--shield-ip`, `--shield-seat`):
  the controller is joined to that seat as an ordinary local pad, the shortest way into the game.
  Before that, the sink sends `RELEASE` for it, and the receiver removes its pad. When the stream
  ends (after a 10 s grace, so a Moonlight reconnect does not bounce it), the pad in the seat goes
  first, then the controller is on the sink again with a new session.

## Transport

UDP. Stadiacast sends from one socket to `HOST:PORT` and reads only datagrams from that address:
**the receiver answers from the port it listens on**. One datagram is one packet. Nothing is
resent on loss and nothing is acknowledged; the newest state wins.

## Packets

All integers little-endian. Every packet starts with the 14-byte header:

| offset | size | field | |
|---|---|---|---|
| 0 | 2 | magic | `"SS"` (0x53 0x53) |
| 2 | 1 | version | 1 |
| 3 | 1 | type | 1 `STATE`, 2 `RELEASE` (Stadiacast to receiver); 3 `HELLO`, 4 `RUMBLE` (receiver to Stadiacast) |
| 4 | 1 | slot | the controller's pad number on the receiver, 0-3 |
| 5 | 1 | flags | 0; a receiver ignores it |
| 6 | 4 | session | u32, chosen at random by Stadiacast each time a controller goes on the sink |
| 10 | 4 | seq | u32, per session: 1 for the first packet, +1 for each packet Stadiacast sends (wraps) |

A receiver drops a packet whose magic or version it does not know, and a type it does not know.
Bytes after a packet's body are allowed (a later minor revision may add fields there): ignore them.

### `STATE` (1): Stadiacast to the receiver, 28 bytes

The header, then:

| offset | size | field | |
|---|---|---|---|
| 14 | 4 | buttons | u32, the bits below |
| 18 | 2 | lx | i16, left stick, -32768 (left) .. 32767 (right) |
| 20 | 2 | ly | i16, left stick, -32768 (down) .. 32767 (**up**) |
| 22 | 2 | rx | i16, right stick |
| 24 | 2 | ry | i16, right stick, positive is up |
| 26 | 1 | l2 | u8, left trigger, 0 .. 255 |
| 27 | 1 | r2 | u8, right trigger |

The sticks are positive-up, as XInput has them; an evdev pad wants positive-down, so a uinput
receiver writes `ABS_Y = -1 - ly` (`~ly`), as Stadiacast's own uinput pad does. The values are the
controller's own, with no deadzone applied.

Buttons, one bit each (stadiacast's `Button`):

| bit | button | | bit | button |
|---|---|---|---|---|
| 0 | d-pad up | | 9 | R1 |
| 1 | d-pad down | | 10 | Assistant |
| 2 | d-pad left | | 11 | Capture |
| 3 | d-pad right | | 12 | A |
| 4 | Menu (≡, START) | | 13 | B |
| 5 | Options (⋯, BACK/SELECT) | | 14 | X |
| 6 | L3 | | 15 | Y |
| 7 | R3 | | 16 | Stadia (the logo button; HOME/MODE) |
| 8 | L1 | | 17-31 | 0 |

Two pairs are never set together: when **d-pad Up + Y** or **Assistant + Capture** are both held,
both bits read as let go, because holding them is how the controller leaves Shield mode (it must
not scroll the Shield's menu or open something while it does). Buttons that were already held
when the controller went on the sink read as let go until they are released.

When it is sent: at once when the controller goes on the sink (a neutral state: make the pad now),
on every input report that differs from the last state sent, and again every **100 ms** while the
state does not change. So a lost packet is made good within 100 ms, and silence means the
controller is gone.

### `RELEASE` (2): Stadiacast to the receiver, 14 bytes

The header only. The controller left the sink (it joined the seat the Shield streams from, left
Shield mode, or switched off; or Stadiacast stops): remove the pad of that slot and session. It is
sent three times, 100 ms apart, with rising `seq`.

### `HELLO` (3): the receiver to Stadiacast, 14 bytes

The header only; slot, session and seq are 0. Send one every second. Stadiacast shows the receiver
as there (`/_status`, `lobby.shield_sink.receiver`) while it heard one in the last 3 s. It does
not change what Stadiacast sends.

### `RUMBLE` (4): the receiver to Stadiacast, 20 bytes

The header (with the **slot and session of the pad** the rumble is for; seq is the receiver's own
and not checked), then:

| offset | size | field | |
|---|---|---|---|
| 14 | 2 | left | u16, the large motor, 0 .. 65535 |
| 16 | 2 | right | u16, the small motor |
| 18 | 2 | ms | u16, how long it lasts; 0 means 1000 ms |

Levels of 0 and 0 stop the motors. A rumble always ends by itself, so one that should last longer
is sent again before it ends (as a uinput force-feedback effect's replay length gives it). A
rumble for a slot or session that is not on the sink (any more) is dropped.

## What a receiver does

- Per slot, keep the session and the highest `seq` seen. A `STATE` with a new session is a new
  pad: remove the slot's old one, if any, and make a new one. Within a session, drop a packet
  whose `seq` is not newer than the last (compare as `(seq - last) mod 2^32 < 2^31`).
- Apply a `STATE` as the pad's whole state: every button, axis and trigger at once, then sync.
- Remove a slot's pad on `RELEASE` of its session, or when no packet came for it for **1 s**.
- Send `HELLO` every second, and the pad's force feedback as `RUMBLE`.
- Never answer from another port than the one Stadiacast sends to.

## Changes

Version 1 is the first. A change that a version 1 receiver would misread gets a new version
number; Stadiacast then sends only the new version.
