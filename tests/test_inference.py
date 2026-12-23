"""실시간으로 한 줄씩 판단한 답이 파일로 한꺼번에 계산한 답과 같은지 확인한다."""

import pytest
from sklearn.ensemble import RandomForestClassifier

from alarm import HOLD_S, hold_alarm
import baseline
from baseline import LiveRule
from dataset import make_hard_runs
from features import FEATURES, make_windows
from inference import ALARM_RISK, NodeMonitor, ask_trees
from simulator import make_run


@pytest.fixture(scope="module")
def model():
    """테스트용 작은 모델. 저장된 모델 파일이 없어도 테스트할 수 있다."""
    windows = make_windows(make_hard_runs(first_seed=1, runs_per_situation=1), step=5)
    windows = windows[~windows["recovery"]]
    small = RandomForestClassifier(n_estimators=5, random_state=0)
    return small.fit(windows[FEATURES], windows["label"])


@pytest.fixture(scope="module")
def fire_run():
    return make_run("live", "fire", zone="A", seed=20000)


def feed(model, rows):
    """한 노드의 값을 하나씩 넣고, 시각별 답을 모은다."""
    monitor = NodeMonitor(model)
    results = {row["ts"]: monitor.update(row) for row in rows}
    return {ts: result for ts, result in results.items() if result is not None}


def test_same_answer_as_file(model, fire_run, monkeypatch):
    monkeypatch.setattr(baseline, "ADAPT_S", float("inf"))  # 파일로 계산할 때는 기준선이 고정되어 있다
    results = feed(model, fire_run[fire_run["node"] == "A1"].to_dict("records"))

    windows = make_windows(fire_run)
    windows = windows[windows["node"] == "A1"].reset_index(drop=True)
    answer = model.predict(windows[FEATURES])
    held = hold_alarm(windows, windows["ts"].notna() & (answer == "fire"), HOLD_S)
    live = LiveRule()
    rule_at = {row["ts"]: live.update(row) for row in fire_run[fire_run["node"] == "A1"].to_dict("records")}
    rule_at = {ts: bool(result and result["fire"]) for ts, result in rule_at.items()}

    assert list(results) == windows["ts"].tolist()
    assert [r["label"] for r in results.values()] == answer.tolist()
    assert [r["ai_alarm"] for r in results.values()] == held.tolist()
    assert [r["rule_alarm"] for r in results.values()] == [rule_at[ts] for ts in results]
    assert held.any() and any(rule_at.values())  # 두 경보가 실제로 울리는 회차로 비교했는지


def test_ask_trees_gives_same_chances_as_model(model, fire_run):
    windows = make_windows(fire_run, step=20)
    expected = model.predict_proba(windows[FEATURES])
    for row, chances in zip(windows.to_dict("records"), expected):
        assert ask_trees(model, row) == pytest.approx(chances)


def test_alarm_raises_risk(model, fire_run):
    results = feed(model, fire_run[fire_run["node"] == "A1"].to_dict("records")).values()
    for result in results:
        assert 0 <= result["risk"] <= 100
        if result["rule_alarm"] or result["ai_alarm"]:
            assert result["risk"] >= ALARM_RISK


def test_late_or_repeated_message_is_ignored(model, fire_run):
    rows = fire_run[fire_run["node"] == "A1"].to_dict("records")[:100]
    monitor = NodeMonitor(model)
    for row in rows:
        monitor.update(row)
    before = len(monitor.recent)
    assert monitor.update(rows[-1]) is None
    assert monitor.update(rows[-5]) is None
    assert len(monitor.recent) == before


def test_restarted_sensor_keeps_old_baseline_until_measured_again(model, fire_run):
    rows = fire_run[fire_run["node"] == "A1"].to_dict("records")[:200]
    monitor = NodeMonitor(model)
    for row in rows:
        monitor.update(row)
    before = monitor.rule.baseline.copy()
    assert monitor.update(rows[0]) is None  # 30초를 다시 모으기 전에는 AI가 답하지 않는다
    assert len(monitor.recent) == 1 and not monitor.rule.calibrated
    assert monitor.rule.baseline.tolist() == before.tolist()


def test_rule_alarm_continues_when_ai_fails(fire_run):
    class BrokenModel:
        def predict_proba(self, windows):
            raise RuntimeError("모델 고장")

    results = feed(BrokenModel(), fire_run[fire_run["node"] == "A1"].to_dict("records"))
    # 규칙이 울려야 하는 시각을 LiveRule로 따로 구한다.
    live = LiveRule()
    alarms = {row["ts"]: live.update(row) for row in fire_run[fire_run["node"] == "A1"].to_dict("records")}
    alarm_ts = [ts for ts, alarm in alarms.items() if alarm and any(alarm.values())]
    # 규칙이 울리는 때에만 메시지가 나가고, 위험도는 90 이상이다. 그 밖에는 "안전"이라고 하지 않는다.
    assert list(results) == alarm_ts and alarm_ts
    assert all(r["label"] == "unknown" and r["risk"] >= ALARM_RISK for r in results.values())
