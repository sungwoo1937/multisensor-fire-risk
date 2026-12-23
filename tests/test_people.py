"""대피하는 사람과, 저장된 회차를 다시 판단하는 기능을 확인한다."""

import json
import time
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from building import Event, Truth, make_building_run
from features import FEATURES, make_windows
from floor_plan import ZONES
from inference import NodeMonitor
from people import Crowd, dose_per_second, make_guidance, simulate_people, summarize
from publisher import Signs, people_message, publish_run
from replay import replay

SECONDS = 600


def calm_truth():
    shape = (SECONDS, len(ZONES))
    return Truth(np.zeros((*shape, 5)), np.zeros(shape, bool), np.zeros(shape, bool), [Event("fire", "A", 0, 1)])


def alarm_at(t, zones="A"):
    messages = [[] for _ in range(SECONDS)]
    messages[t] = [(f"alarm/{zone}", {"alarm": True, "kinds": ["fire"]}) for zone in zones]
    return messages


def test_nobody_moves_without_alarm_and_everyone_leaves_with_it():
    assert summarize(simulate_people(calm_truth(), make_guidance([[]] * SECONDS), 1), 0)["out"] == 0
    result = summarize(simulate_people(calm_truth(), make_guidance(alarm_at(50, "B")), 1), 50)
    assert result["out"] == result["people"] and min(result["seconds"]) > 0
    assert result["down"] == result["harmed"] == 0


def test_dose_grows_with_heat_and_gas():
    assert dose_per_second(0, 0) == 0
    assert dose_per_second(0, 35000) * 60 == pytest.approx(1)  # 35,000ppm을 1분 마시면 1
    assert dose_per_second(300, 0) > dose_per_second(100, 0) > dose_per_second(50, 0) > 0


def test_thick_smoke_slows_people():
    smoky = calm_truth()
    smoky.air[:, :, 1] = 4
    guidance = make_guidance(alarm_at(0, "B"))
    slow, fast = (np.median(summarize(simulate_people(truth, guidance, 1, slower=0), 0)["seconds"])
                  for truth in (smoky, calm_truth()))
    assert slow > fast


def test_replay_gives_same_answer_as_live():
    run, _ = make_building_run("test", [Event("fire", "B", 100, 300, growth="fast")], seconds=300, seed=1)
    leak, _ = make_building_run("leak", [Event("gas_leak", "A", 100, 100)], seconds=200, seed=1)
    windows = pd.concat([make_windows(run, step=5), make_windows(leak, step=5)])
    model = RandomForestClassifier(n_estimators=5, random_state=0).fit(windows[FEATURES], windows["label"])
    replayed = [message for now in replay(run, model) for topic, message in now if topic == "risk/B"]

    monitor = NodeMonitor(model)
    live = [result for row in run[run["zone"] == "B"].to_dict("records") if (result := monitor.update(row))]
    assert replayed == live and any(message["ai_alarm"] for message in live)


def route_message(zone, ts, **changes):
    message = {"zone": zone, "ts": ts, "route": [zone, "exit1"], "advice": "go", "evacuate": True, **changes}
    return SimpleNamespace(payload=json.dumps(message))


def test_people_read_live_signs_but_not_old_ones():
    signs = Signs()
    signs.on_message(None, None, route_message("A", time.time() - 60))
    assert not signs.evacuate  # 지난 실행에서 남은 안내
    signs.on_message(None, None, route_message("H", time.time(), route=None, advice="stay"))
    assert signs.evacuate and signs.routes["H"] is None and signs.advice["H"] == "stay"


def test_people_message_shows_where_everyone_is():
    signs, crowd = Signs(), Crowd(calm_truth(), seed=1, slower=0)
    first = json.loads(people_message(crowd, 0, speed=10))
    assert {person["state"] for person in first["people"]} == {"before"}
    signs.evacuate = True
    states = set()
    for t in range(200):
        crowd.step(t, signs.routes, signs.advice, signs.evacuate)
        message = json.loads(people_message(crowd, t, speed=10))
        states |= {person["state"] for person in message["people"]}
        assert all(0 <= person["ratio"] <= 1 for person in message["people"])
    assert states == {"moving", "out"} and {person["state"] for person in message["people"]} == {"out"}


def test_people_who_follow_wait_when_told_to_stay():
    signs, crowd = Signs(), Crowd(calm_truth(), seed=1, slower=0)
    signs.evacuate, signs.advice = True, {zone: "stay" for zone in ZONES}
    for t in range(200):
        crowd.step(t, signs.routes, signs.advice, signs.evacuate)
    assert all(person.state == ("stay" if person.follows else "out") for person in crowd.people)


def test_people_move_once_every_second_even_if_messages_are_missing():
    run = pd.DataFrame([{"node": "A1", "zone": "A", "ts": 100.0 + t, "temp": 20, "hum": 40, "smoke_raw": 1, "gas_raw": 1,
                         "flame": 0, "label": "normal"} for t in (0, 1, 4)])
    seconds = []
    publish_run(SimpleNamespace(publish=lambda *args: None), run, speed=1000, on_second=seconds.append)
    assert seconds == [0, 1, 2, 3, 4]
