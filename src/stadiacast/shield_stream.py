"""Where the Shield streams from, for Shield mode (``--shield-sink``): the seat router's
``streams.json``, read every :data:`POLL` seconds.

While the Shield streams a seat over Moonlight, a controller in Shield mode joins that seat as an
ordinary pad (:meth:`Lobby.shield_stream <stadiacast.lobby.Lobby.shield_stream>`): its input then
goes straight into the game, rather than to the Shield and back through Moonlight.

The file is the Steam box's seat router's (steambox-seats ``seat2/router``): ``{"seat1": client
IP or null, "seat2": ..., "updated": unix time}``, rewritten every second, so one older than
:data:`STALE` seconds says nothing (the router is down). The router's seats have names of their
own; ``--shield-seat ROUTER=LOBBY`` maps them to the lobby's (:data:`DEFAULT_SEATS`).

A stream that ends is waited out for :data:`GRACE` seconds before the controllers leave its seat,
and so is a file that says nothing: Moonlight reconnecting, or the router restarting, does not
take them out of the game and put them back. A stream that starts, or moves to another seat, is
followed at once.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Mapping
from typing import Any

#: Where the seat router writes who streams from which seat.
DEFAULT_STREAMS = "/run/steambox-seats/streams.json"
#: The router's seats by the lobby's names: the router's seat1 (the TV, RX 5700 XT) is the lobby's seat0.
DEFAULT_SEATS: dict[str, str] = {"seat1": "seat0", "seat2": "seat2"}
STALE = 5.0
GRACE = 10.0
POLL = 1.0


class Unknown:
    """The type of :data:`UNKNOWN`."""

    def __repr__(self) -> str:
        return "UNKNOWN"


#: What :func:`stream_seat` says when the file says nothing.
UNKNOWN = Unknown()


def stream_seat(text: str, shield_ip: str, seats: Mapping[str, str], now: float) -> str | Unknown | None:
    """The lobby seat the Shield streams from per the file's ``text``, None when it streams from
    none, or :data:`UNKNOWN` when the file is stale, from the future, or not what the router writes."""
    try:
        data = json.loads(text)
        updated = data["updated"]
        streaming = {seat: data[seat] for seat in seats}
    except (ValueError, TypeError, KeyError):
        return UNKNOWN
    if isinstance(updated, bool) or not isinstance(updated, (int, float)) or abs(now - updated) > STALE:
        return UNKNOWN
    if any(ip is not None and not isinstance(ip, str) for ip in streaming.values()):
        return UNKNOWN
    return next((seats[seat] for seat, ip in streaming.items() if ip == shield_ip), None)


class StreamFollow:
    """The seat to follow: a seat the Shield streams from, at once; None once it has not, or once
    nothing was known, for ``grace`` seconds on end."""

    def __init__(self, grace: float = GRACE) -> None:
        self.grace = grace
        self.seat: str | None = None
        self._gone_since: float | None = None

    def update(self, seen: str | Unknown | None, now: float) -> str | None:
        if isinstance(seen, str):
            self.seat, self._gone_since = seen, None
        elif self.seat is not None:
            if self._gone_since is None:
                self._gone_since = now
            if now - self._gone_since >= self.grace:
                self.seat, self._gone_since = None, None
        return self.seat


class ShieldStreamWatch:
    """Reads the file every ``poll`` seconds and tells ``on_seat`` when the seat to follow changes."""

    def __init__(
        self,
        path: str,
        shield_ip: str,
        on_seat: Callable[[str | None], None],
        log: Callable[..., Any],
        *,
        seats: Mapping[str, str] | None = None,
        poll: float = POLL,
        grace: float = GRACE,
        clock: Callable[[], float] = time.monotonic,
        wall: Callable[[], float] = time.time,
    ) -> None:
        self.path, self.shield_ip = path, shield_ip
        self.seats = dict(DEFAULT_SEATS if seats is None else seats)
        self.on_seat = on_seat
        self.log = log
        self.poll = poll
        self._follow = StreamFollow(grace)
        self._clock, self._wall = clock, wall
        self._seen: str | Unknown | None = UNKNOWN  # not read yet
        self._task: asyncio.Task[None] | None = None

    def start(self) -> None:
        self._task = asyncio.get_running_loop().create_task(self._run())
        self.log("shield_stream_watch", path=self.path, shield=self.shield_ip, seats=self.seats)

    def stop(self) -> None:
        if self._task is not None:
            self._task.cancel()
            self._task = None

    def status(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "shield": self.shield_ip,
            "seen": "unknown" if self._seen is UNKNOWN else self._seen,
            "following": self._follow.seat,
        }

    async def _run(self) -> None:
        while True:
            self.check()
            await asyncio.sleep(self.poll)

    def check(self) -> None:
        """One look at the file (the file is on tmpfs and small: read in the loop, not a thread)."""
        try:
            with open(self.path, encoding="utf-8") as fh:
                seen = stream_seat(fh.read(), self.shield_ip, self.seats, self._wall())
        except OSError:
            seen = UNKNOWN
        if (seen is UNKNOWN) != (self._seen is UNKNOWN):
            self.log("shield_stream_known", known=seen is not UNKNOWN, path=self.path)
        self._seen = seen
        before = self._follow.seat
        after = self._follow.update(seen, self._clock())
        if after != before:
            self.on_seat(after)


__all__ = [
    "DEFAULT_SEATS",
    "DEFAULT_STREAMS",
    "GRACE",
    "STALE",
    "UNKNOWN",
    "ShieldStreamWatch",
    "StreamFollow",
    "Unknown",
    "stream_seat",
]
