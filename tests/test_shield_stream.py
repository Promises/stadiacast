"""stadiacast.shield_stream: reading the seat router's streams file, and when Shield mode follows
a stream into its seat and out again (start, end, a reconnect within the grace, a stale file)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from stadiacast.shield_stream import (
    DEFAULT_SEATS,
    GRACE,
    STALE,
    UNKNOWN,
    ShieldStreamWatch,
    StreamFollow,
    stream_seat,
)

SHIELD, XPS = "192.168.3.218", "192.168.3.107"
NOW = 1_800_000_000.0


def streams(seat1: Any = None, seat2: Any = None, updated: Any = NOW) -> str:
    return json.dumps({"seat1": seat1, "seat2": seat2, "updated": updated, "to_seat2": []})


# ---- the file -----------------------------------------------------------------------------
def test_the_routers_seat_by_the_lobbys_name() -> None:
    assert stream_seat(streams(seat1=SHIELD), SHIELD, DEFAULT_SEATS, NOW) == "seat0"
    assert stream_seat(streams(seat2=SHIELD), SHIELD, DEFAULT_SEATS, NOW) == "seat2"
    assert stream_seat(streams(seat1=XPS), SHIELD, DEFAULT_SEATS, NOW) is None  # someone else streams
    assert stream_seat(streams(), SHIELD, DEFAULT_SEATS, NOW + STALE) is None  # five seconds old still counts
    assert stream_seat(streams(seat2=SHIELD), SHIELD, {"seat2": "tv"}, NOW) == "tv"  # --shield-seat


def test_a_stale_future_or_broken_file_says_nothing() -> None:
    assert stream_seat(streams(seat1=SHIELD), SHIELD, DEFAULT_SEATS, NOW + STALE + 1) is UNKNOWN  # router down
    assert stream_seat(streams(updated=NOW + 60), SHIELD, DEFAULT_SEATS, NOW) is UNKNOWN
    assert stream_seat(streams(updated=True), SHIELD, DEFAULT_SEATS, NOW) is UNKNOWN
    assert stream_seat(streams(seat1=5), SHIELD, DEFAULT_SEATS, NOW) is UNKNOWN
    for broken in ("", "{", "[]", json.dumps({"seat1": None, "updated": NOW})):  # seat2 missing
        assert stream_seat(broken, SHIELD, DEFAULT_SEATS, NOW) is UNKNOWN


# ---- following ----------------------------------------------------------------------------
def test_a_stream_is_followed_at_once_and_left_after_the_grace() -> None:
    f = StreamFollow(grace=10)
    assert f.update(None, 0) is None
    assert f.update("seat0", 1) == "seat0"  # it starts
    assert f.update(None, 2) == "seat0"  # it ended: wait
    assert f.update(None, 11.9) == "seat0"
    assert f.update(None, 12) is None  # ten seconds without it
    assert f.update("seat2", 13) == "seat2"
    assert f.update("seat0", 14) == "seat0"  # moved: at once
    assert GRACE == 10.0


def test_a_reconnect_within_the_grace_does_not_bounce() -> None:
    f = StreamFollow(grace=10)
    f.update("seat0", 0)
    assert f.update(None, 1) == "seat0"
    assert f.update("seat0", 9) == "seat0"  # Moonlight is back
    assert f.update(None, 10) == "seat0"  # a new gap: the grace starts again
    assert f.update(None, 19) == "seat0"
    assert f.update(None, 20) is None


def test_a_file_that_says_nothing_is_waited_out_too() -> None:
    f = StreamFollow(grace=10)
    f.update("seat0", 0)
    assert f.update(UNKNOWN, 1) == "seat0"  # the router restarts
    assert f.update("seat0", 3) == "seat0"
    assert f.update(UNKNOWN, 4) == "seat0"
    assert f.update(UNKNOWN, 14) is None  # it stays gone
    assert f.update(UNKNOWN, 30) is None


# ---- the watch ----------------------------------------------------------------------------
class Clock:
    def __init__(self) -> None:
        self.mono, self.wall = 0.0, NOW

    def tick(self, seconds: float) -> None:
        self.mono += seconds
        self.wall += seconds


def test_the_watch_tells_the_lobby_only_when_the_seat_to_follow_changes(tmp_path: Path) -> None:
    path = tmp_path / "streams.json"
    clock = Clock()
    seats: list[str | None] = []
    records: list[tuple[str, dict[str, Any]]] = []
    watch = ShieldStreamWatch(
        str(path),
        SHIELD,
        seats.append,
        lambda event, **f: records.append((event, f)),
        grace=10,
        clock=lambda: clock.mono,
        wall=lambda: clock.wall,
    )

    def write(**kw: Any) -> None:
        path.write_text(streams(updated=clock.wall, **kw))

    watch.check()  # no file yet: nothing streams as far as anyone knows
    assert seats == [] and watch.status()["seen"] == "unknown"
    write(seat1=SHIELD)
    watch.check()
    watch.check()
    assert seats == ["seat0"] and watch.status() == {
        "path": str(path),
        "shield": SHIELD,
        "seen": "seat0",
        "following": "seat0",
    }
    assert records[-1] == ("shield_stream_known", {"known": True, "path": str(path)})
    clock.tick(1)
    write()  # the stream ended
    watch.check()
    clock.tick(5)
    write(seat1=SHIELD)  # and is back within the grace
    watch.check()
    assert seats == ["seat0"]
    clock.tick(1)
    write()
    watch.check()
    clock.tick(10)
    write()
    watch.check()
    assert seats == ["seat0", None]
    write(seat2=SHIELD)
    watch.check()
    clock.tick(STALE + 1)  # the router stopped writing: stale
    watch.check()
    assert watch.status()["seen"] == "unknown" and seats[-1] == "seat2"
    clock.tick(10)
    watch.check()
    assert seats == ["seat0", None, "seat2", None]
