"""stadiacast.mqtt: the payloads, Home Assistant's discovery, and the bridge against a broker that
is a fake, with the receiver and a fake controller on loopback. No broker is needed."""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from typing import Any

import pytest

from stadiacast import mqtt, receiver
from stadiacast.cli import parse_args
from stadiacast.config import Config
from stadiacast.controller import ControllerSnapshot
from stadiacast.errors import SetupError
from stadiacast.mqtt import (
    MqttBridge,
    MqttSettings,
    discovery_messages,
    parse_broker_url,
    receiver_discovery,
    state_payload,
)
from stadiacast.receiver import snapshot_events
from tests.helpers import connect_firmware_flow, make_receiver, single, wait_for

SETTINGS = MqttSettings(host="broker.lan", node="steambox")
SNAP = ControllerSnapshot(
    label="c1",
    serial="99090YCAC55NX2",
    connected=True,
    battery_percent=76,
    charge_state="charging",
    headset=False,
    firmware="316382",
    hardware="gotham_pvt_3",
    ip="192.0.2.20",
    last_seen=1_800_000_000.0,
)


class FakeBroker:
    """What the bridge's client sees of a broker: connections, and the retained messages."""

    def __init__(self, refuse: int = 0) -> None:
        self.refuse = refuse  # so many connections fail first, as a broker that is not there yet
        self.connects = 0
        self.disconnects = 0
        self.messages: list[tuple[str, str]] = []
        self.retained: dict[str, str] = {}

    def client(self, settings: MqttSettings) -> FakeClient:
        return FakeClient(self, settings)

    def json(self, topic: str) -> Any:
        return json.loads(self.retained[topic])


class FakeClient:
    def __init__(self, broker: FakeBroker, settings: MqttSettings) -> None:
        self.broker = broker
        self.settings = settings

    async def __aenter__(self) -> FakeClient:
        self.broker.connects += 1
        if self.broker.refuse:
            self.broker.refuse -= 1
            raise OSError("[Errno 111] Connection refused")
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.broker.disconnects += 1

    async def publish(self, topic: str, payload: str, qos: int = 0, retain: bool = False) -> None:
        assert qos == 1 and retain
        self.broker.messages.append((topic, payload))
        self.broker.retained[topic] = payload


@pytest.mark.parametrize(
    ("url", "want"),
    [
        ("mqtt://192.168.3.233", ("192.168.3.233", 1883, False)),
        ("mqtt://broker.lan:1884/", ("broker.lan", 1884, False)),
        ("mqtts://broker.lan", ("broker.lan", 8883, True)),
    ],
)
def test_the_broker_is_a_url(url, want) -> None:
    assert parse_broker_url(url) == want


@pytest.mark.parametrize(
    "url", ["192.168.3.233", "http://broker", "mqtt://", "mqtt://u:secret@broker", "mqtt://broker:99999", "mqtt://b/x"]
)
def test_a_broker_url_that_is_not_one_is_refused(url) -> None:
    with pytest.raises(ValueError):
        parse_broker_url(url)


def test_the_flags_reach_the_config_and_a_password_is_never_one(tmp_path) -> None:
    secret = tmp_path / "pw"
    secret.write_text("s3cret\n")
    flags = ["--mqtt", "mqtt://192.168.3.233", "--mqtt-username", "ha", "--mqtt-password-file", str(secret)]
    cfg = parse_args([*flags, "--mqtt-discovery-prefix", "off"])
    assert (cfg.mqtt, cfg.mqtt_username, cfg.mqtt_prefix, cfg.mqtt_discovery_prefix) == (
        "mqtt://192.168.3.233",
        "ha",
        "stadiacast",
        "",
    )
    settings = MqttSettings.from_config(cfg)
    assert settings.password == "s3cret" and settings.discovery_prefix is None
    assert "s3cret" not in repr(settings)
    assert parse_args([]).mqtt == ""
    for argv in (["--mqtt", "mqtt://u:pw@broker"], ["--mqtt-username", "ha"], ["--mqtt", "broker"]):
        with pytest.raises(SystemExit):
            parse_args(argv)


def test_a_password_file_that_cannot_be_read_is_said_at_the_start(tmp_path) -> None:
    cfg = Config(cert="", key="", mqtt="mqtt://broker", mqtt_password_file=str(tmp_path / "missing"))
    with pytest.raises(SetupError, match="--mqtt-password-file"):
        MqttSettings.from_config(cfg)


def test_the_state_says_how_the_controller_is() -> None:
    assert state_payload(SNAP, now=1_800_000_090.0) == {
        "serial": "99090YCAC55NX2",
        "controller": "c1",
        "connected": True,
        "battery_percent": 76,
        "charging": True,
        "charge_state": "charging",
        "headset": False,
        "firmware": "316382",
        "last_seen": "2027-01-15T08:01:30+00:00",  # connected: heard from just now
    }
    gone = state_payload(replace(SNAP, connected=False, charge_state=None, battery_percent=None), now=1_800_000_090.0)
    assert gone["last_seen"] == "2027-01-15T08:00:00+00:00"
    assert (gone["charging"], gone["battery_percent"]) == (None, None)


def test_home_assistant_makes_a_device_of_each_controller() -> None:
    messages = dict(discovery_messages(SETTINGS, SNAP))
    assert sorted(messages) == [
        "homeassistant/binary_sensor/stadiacast_99090YCAC55NX2/charging/config",
        "homeassistant/binary_sensor/stadiacast_99090YCAC55NX2/connected/config",
        "homeassistant/sensor/stadiacast_99090YCAC55NX2/battery/config",
    ]
    battery = messages["homeassistant/sensor/stadiacast_99090YCAC55NX2/battery/config"]
    charging = messages["homeassistant/binary_sensor/stadiacast_99090YCAC55NX2/charging/config"]
    connected = messages["homeassistant/binary_sensor/stadiacast_99090YCAC55NX2/connected/config"]
    assert (battery["device_class"], battery["unit_of_measurement"]) == ("battery", "%")
    assert charging["device_class"] == "battery_charging" and connected["device_class"] == "connectivity"
    assert [c["unique_id"] for c in (battery, charging, connected)] == [
        "stadiacast_99090YCAC55NX2_battery",
        "stadiacast_99090YCAC55NX2_charging",
        "stadiacast_99090YCAC55NX2_connected",
    ]
    assert {c["state_topic"] for c in messages.values()} == {"stadiacast/controller/99090YCAC55NX2/state"}
    device = battery["device"]
    assert device["identifiers"] == ["99090YCAC55NX2"] and device["name"] == "Stadia Controller 5NX2"
    assert (device["manufacturer"], device["model"], device["sw_version"]) == ("Google", "Stadia Controller", "316382")
    assert device["via_device"] == "stadiacast_steambox"
    # battery and charging are unknown while the controller is away; whether it is connected is not
    status = {"topic": "stadiacast/receiver/steambox/status"}
    away = {"topic": "stadiacast/controller/99090YCAC55NX2/availability"}
    assert battery["availability"] == charging["availability"] == [status, away]
    assert battery["availability_mode"] == "all" and connected["availability"] == [status]

    topic, online = receiver_discovery(SETTINGS)
    assert topic == "homeassistant/binary_sensor/stadiacast_steambox/online/config"
    assert online["state_topic"] == "stadiacast/receiver/steambox/status"
    assert online["device"]["identifiers"] == ["stadiacast_steambox"]


def test_what_changed_between_two_snapshots() -> None:
    assert snapshot_events(None, SNAP) == ["new"]
    assert snapshot_events(SNAP, SNAP) == []
    assert snapshot_events(SNAP, replace(SNAP, last_seen=0.0)) == []  # being heard from is no news
    after = replace(SNAP, connected=False, battery_percent=75, charge_state="battery", headset=True, ip="192.0.2.9")
    assert snapshot_events(SNAP, after) == ["disconnected", "battery", "power", "headset", "changed"]


def test_a_watcher_that_fails_is_logged_and_the_controllers_go_on(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(receiver, "WATCH_INTERVAL", 0.05)

    async def run() -> None:
        rx = make_receiver(tmp_path)
        await rx.start()
        seen: list[tuple[str, str | None]] = []

        def broken(_event: str, _snap: ControllerSnapshot) -> None:
            raise RuntimeError("watcher bug")

        rx.watch_controllers(broken)
        unwatch = rx.watch_controllers(lambda event, snap: seen.append((event, snap.charge_state)))
        fc = await connect_firmware_flow(rx)
        try:
            await asyncio.wait_for(fc.display_ready.wait(), 5)
            await fc.keepalive()
            await wait_for(lambda: ("connected", "battery") in seen)
            assert seen[0][0] == "new" and rx.log.counts["watcher_failed"] >= 2
            fc.send_power_state(2)
            await wait_for(lambda: ("power", "charging") in seen)
            unwatch()
            fc.send_power_state(1)
            await wait_for(lambda: single(rx).status()["charging"] is False)
            await asyncio.sleep(0.15)
            assert seen[-1] == ("power", "charging")  # nothing after the watch ended
        finally:
            fc.close()
            await rx.stop()

    asyncio.run(run())


def test_the_bridge_publishes_a_controller_and_says_offline_when_the_receiver_stops(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(receiver, "WATCH_INTERVAL", 0.05)
    broker = FakeBroker()
    state = "stadiacast/controller/fake-device/state"
    availability = "stadiacast/controller/fake-device/availability"

    async def run() -> None:
        rx = make_receiver(tmp_path, mqtt="mqtt://broker.lan")
        rx.mqtt = MqttBridge(SETTINGS, rx.log, client_factory=broker.client)
        await rx.start()
        fc = await connect_firmware_flow(rx)
        try:
            await asyncio.wait_for(fc.display_ready.wait(), 5)
            await fc.keepalive()
            await wait_for(lambda: state in broker.retained and broker.json(state)["connected"])
            assert broker.retained["stadiacast/receiver/steambox/status"] == "online"
            assert broker.retained[availability] == "online"
            published = broker.json(state)
            assert (published["battery_percent"], published["charging"], published["charge_state"]) == (
                80,
                False,
                "battery",
            )
            # the receiver's config, and the controller's three: again once its firmware was known
            battery = "homeassistant/sensor/stadiacast_fake-device/battery/config"
            assert json.loads(broker.retained[battery])["device"]["sw_version"] == "282115"
            discovery = [t for t, _ in broker.messages if t.startswith("homeassistant/")]
            assert len(discovery) in (4, 7) and len(set(discovery)) == 4
            assert rx.status()["mqtt"]["connected"] is True

            fc.send_power_state(2)
            await wait_for(lambda: broker.json(state)["charging"] is True)
            fc.send_battery(0.81)
            await wait_for(lambda: broker.json(state)["battery_percent"] == 81)
        finally:
            fc.close()
            await rx.stop()
        assert broker.retained["stadiacast/receiver/steambox/status"] == "offline"
        assert broker.retained[availability] == "offline"
        assert broker.json(state)["connected"] is False and broker.json(state)["battery_percent"] == 81
        assert broker.disconnects == 1
        assert rx.log.counts["mqtt_offline"] == 1

    asyncio.run(run())


def test_a_broker_that_is_not_there_is_tried_again_and_the_controller_does_not_wait(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(receiver, "WATCH_INTERVAL", 0.05)
    monkeypatch.setattr(mqtt, "RETRY_FIRST", 0.05)
    broker = FakeBroker(refuse=2)

    async def run() -> None:
        rx = make_receiver(tmp_path, mqtt="mqtt://broker.lan")
        rx.mqtt = MqttBridge(SETTINGS, rx.log, client_factory=broker.client)
        await rx.start()
        fc = await connect_firmware_flow(rx)
        try:
            await asyncio.wait_for(fc.display_ready.wait(), 5)
            await fc.keepalive()
            await wait_for(lambda: single(rx).connected)  # while the broker still refuses
            await wait_for(lambda: "stadiacast/controller/fake-device/state" in broker.retained)
            assert broker.connects == 3 and rx.log.counts["mqtt_unavailable"] == 2
            unavailable = next(r for r in rx.log.records if r["event"] == "mqtt_unavailable")
            assert "Connection refused" in unavailable["error"] and unavailable["retry_s"] == 0.05
        finally:
            fc.close()
            await rx.stop()

    asyncio.run(run())


def test_a_controller_whose_serial_is_not_known_yet_waits_for_it() -> None:
    async def run() -> None:
        from stadiacast.log import EventLog

        bridge = MqttBridge(SETTINGS, EventLog(None, echo=False), client_factory=FakeBroker().client)
        bridge.on_controller("new", replace(SNAP, serial=None))
        assert bridge.state()["controllers"] == []
        bridge.on_controller("changed", SNAP)
        assert bridge.state()["controllers"] == ["99090YCAC55NX2"]

    asyncio.run(run())
