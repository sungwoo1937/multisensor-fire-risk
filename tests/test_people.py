"""대피하는 사람과, 저장된 회차를 다시 판단하는 기능을 확인한다."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from building import Event, Truth, make_building_run
from features import FEATURES, make_windows
from floor_plan import ZONES
from inference import NodeMonitor
from people import dose_per_second, make_guidance, simulate_people, summarize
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
