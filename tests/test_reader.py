"""깨진 메시지, 읽지 못한 온도, 프로그램의 재시작이 경보를 막지 않는지 확인한다."""

import json
from types import SimpleNamespace

import pytest

import broker
from baseline import STUCK_S
from reader import SensorReader
from safety import SafetyNet, load_baselines, save_baselines

CALM = {"node": "A1", "zone": "A", "ts": 0, "temp": 24, "hum": 40, "smoke_raw": 640, "gas_raw": 800, "flame": 0}
SMOKY = {"temp": 40, "smoke_raw": 2500}


def read(reader, **changes):
    return reader.read("sensors/A/A1", json.dumps({**CALM, **changes}))


@pytest.mark.parametrize("bad", [
    {"ts": float("nan")}, {"ts": float("inf")}, {"ts": None}, {"smoke_raw": None}, {"smoke_raw": 99999}, {"temp": "24"},
    {"flame": True}, {"gas_raw": -1}, {"zone": "B"}, {"node": "A2"},
])
def test_broken_message_is_rejected(bad):
    with pytest.raises(ValueError):
        read(SensorReader(), **bad)


@pytest.mark.parametrize("topic, payload", [("sensors/A/A1", "[]"), ("sensors/A/A1", "{"), ("sensors/Z/Z1", json.dumps({**CALM, "zone": "Z", "node": "Z1"}))])
def test_not_a_sensor_message(topic, payload):
    with pytest.raises(ValueError):
        SensorReader().read(topic, payload)


@pytest.mark.parametrize("unreadable", [{"temp": None}, {"temp": None, "hum": None}])
def test_smoke_alarm_works_without_temperature(unreadable):
    reader, net = SensorReader(), SafetyNet()
    for t in range(300):
        lost = unreadable if t >= 100 else {}
        net.update(read(reader, ts=t, **{**(SMOKY if t >= 250 else {"smoke_raw": 640 + t % 3, "gas_raw": 800 + t % 3}), **lost}), now=t)
        if t == 100 + STUCK_S + 5:
            assert net.zone_unusual("A") == {"temp": "fault"}  # 온도 센서가 고장이라고 알려 준다
            assert net.zone_alarm("A") == []
    assert net.zone_alarm("A") == ["fire"]


def test_one_bad_message_does_not_stop_receiving(monkeypatch):
    """처리하지 못한 오류가 메시지를 받는 일을 멈추지 않는다."""
    fake = SimpleNamespace(will_set=lambda *a, **k: None, connect=lambda *a: None, loop_start=lambda: None)
    monkeypatch.setattr(broker.mqtt, "Client", lambda version: fake)

    def broken(client, userdata, message):
        raise IndexError("빈 이름")

    client = broker.connect(topic="x", on_message=broken)
    client.on_message(client, None, SimpleNamespace(topic="status/"))


def test_restart_during_fire_still_alarms(tmp_path):
    """불이 난 도중에 안전망이 다시 켜져도, 저장한 기준선으로 바로 알아챈다."""
    path = tmp_path / "baselines.json"
    net = SafetyNet(load_baselines(path))
    for t in range(100):
        net.update({**CALM, "ts": t, "smoke_raw": 640 + t % 3, "gas_raw": 800 + t % 3}, now=t)  # 정상 센서는 늘 조금씩 흔들린다
    save_baselines(path, net.good_baselines())
    for t in range(100, 200):
        net.update({**CALM, "ts": t, **SMOKY}, now=t)
    save_baselines(path, net.good_baselines())  # 불이 난 동안의 값은 기준선으로 저장하지 않는다

    again, forgetful = SafetyNet(load_baselines(path)), SafetyNet()
    for t in range(200, 400):
        again.update({**CALM, "ts": t, **SMOKY}, now=t)
        forgetful.update({**CALM, "ts": t, **SMOKY}, now=t)
        if t >= 203:
            assert again.zone_alarm("A") == ["fire"]
    assert forgetful.zone_alarm("A") == []  # 기준선이 없으면 연기 찬 공기를 평소로 여긴다


@pytest.mark.parametrize("text", ["", "[]", '{"A1": "x"}', '{"A1": [1, 2]}', '{"A1": [1, 2, 3, 4, NaN]}'])
def test_broken_baseline_file_is_ignored(tmp_path, text):
    path = tmp_path / "baselines.json"
    path.write_text(text)
    assert load_baselines(path) == {}
