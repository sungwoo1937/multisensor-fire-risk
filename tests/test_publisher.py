"""브로커 없이, 보낼 메시지의 형식과 순서를 확인한다."""

import json

from publisher import publish_run
from simulator import make_run


class FakeClient:
    """보낸 메시지를 모아 두기만 하는 가짜 MQTT 클라이언트."""

    def __init__(self):
        self.sent = []

    def publish(self, topic, payload):
        self.sent.append((topic, json.loads(payload)))


def publish_fire():
    run = make_run("live", "fire", zone="B", seed=1, before=5, stimulus=5, recovery=5)
    run["event_zone"] = run["zone"] == "B"
    client = FakeClient()
    publish_run(client, run, speed=10000)
    return run, client.sent


def test_message_follows_team_format():
    _, sent = publish_fire()
    topic, message = sent[1]
    assert topic == "sensors/B/B1"
    # CLAUDE.md 6번의 약속과 같은 필드만 보낸다. 정답(label)은 보내지 않는다.
    assert list(message) == ["node", "zone", "ts", "temp", "hum", "smoke_raw", "gas_raw", "flame"]
    assert isinstance(message["smoke_raw"], int)


def test_every_row_is_sent_in_time_order():
    run, sent = publish_fire()
    assert len(sent) == len(run)
    ts = [message["ts"] for _, message in sent]
    assert ts == sorted(ts)
    assert round(ts[-1] - ts[0]) == run["ts"].max() - run["ts"].min()
    assert [m["smoke_raw"] for _, m in sent] == run["smoke_raw"].tolist()
