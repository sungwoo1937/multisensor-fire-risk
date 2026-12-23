"""평소 데이터만 배운 모델로 "평소와 다르다"를 찾고, 도움이 되는지 시험한다.

분류 모델은 배운 상황 7개 중에서만 답을 고른다. 배운 적 없는 상황도 알아챌 수 있는지 비교한다.

    분류 모델    : 랜덤 포레스트가 normal이 아니라고 답한다
    범위 규칙    : 센서의 30초 평균이 평소에 본 범위를 벗어난다
    이상 탐지    : Isolation Forest의 이상 점수가 기준을 넘는다 (특징 18개를 볼 때와 평균 4개만 볼 때)

먼저 train_varied.py로 분류 모델을 만들어야 한다.
"""

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import IsolationForest

from alarm import HOLD_S, hold_alarm
from features import FEATURES, SENSORS, make_windows
from simulator import RISE, STUDY_NODES, UNSEEN_RISE, make_run
from train import STEP_S
from train_varied import VARIED_MODEL_PATH, make_varied_runs

# 다른 실험의 회차와 겹치지 않는 시드
CHOOSE_SEED = 7500  # 기준을 고를 때
TEST_SEED = 15000  # 시험할 때. 14000번대는 평균 4개 모델을 더하기 전에 썼다

# 분류 모델은 낮은 값을 자른 특징을 보고(features.py의 LOWEST_RISE), 나머지는 자르지 않은 특징을 본다.
MODEL_FEATURES = [f"model_{name}" for name in FEATURES]

MEANS = [f"{name}_mean" for name in SENSORS]
MARGINS = np.arange(1, 5.01, 0.05)  # 범위 규칙: 평소에 본 가장 큰 변화의 몇 배까지 허용할지
DETECTORS = {"이상 탐지(18개)": FEATURES, "이상 탐지(평균 4개)": MEANS}  # 이름: 모델이 볼 특징
METHODS = ["분류 모델", "범위 규칙", *DETECTORS]


def make_test_windows(situations, first_seed, runs, noise_scale):
    """상황마다 runs개의 새 회차를 만들어 매초 윈도우로 자른다."""
    zones = [node[0] for node in STUDY_NODES]

    def one(situation, i, seed):
        run = make_run(f"{situation}_{i + 1:03d}", situation, zone=zones[i % len(zones)],
                       seed=seed, noise_scale=noise_scale)
        if situation != "normal":  # 사건 회차는 사건이 일어난 구역만 본다
            run = run[run["zone"] == zones[i % len(zones)]]
        windows = make_windows(run, cut_low=False).assign(situation=situation)
        windows[MODEL_FEATURES] = make_windows(run)[FEATURES].to_numpy()
        return windows

    jobs = [(situation, i) for situation in situations for i in range(runs)]
    tables = Parallel(n_jobs=4)(delayed(one)(s, i, first_seed + n) for n, (s, i) in enumerate(jobs))
    return pd.concat(tables, ignore_index=True)


def ask_classifier(model, windows):
    return model.predict(windows[MODEL_FEATURES].set_axis(FEATURES, axis=1))


def train_detector(windows, features):
    """평소 윈도우만으로 Isolation Forest를 학습한다. 다른 상황은 하나도 보여 주지 않는다."""
    model = IsolationForest(n_estimators=100, random_state=0, n_jobs=4)
    return model.fit(windows[features])


def normal_windows():
    """분류 모델이 배운 것과 같은 회차에서 평소인 부분만 고른다."""
    tables = Parallel(n_jobs=4)(delayed(make_windows)(run, STEP_S, cut_low=False) for run in make_varied_runs())
    windows = pd.concat(tables, ignore_index=True)
    return windows[(windows["label"] == "normal") & ~windows["recovery"]]


def alarm_runs(windows, alarm):
    """15초 이어진 경보가 한 번이라도 울린 회차 수."""
    held = hold_alarm(windows, pd.Series(alarm, index=windows.index), HOLD_S)
    return windows[held]["run_id"].nunique()


def choose_limit(windows, values, limits):
    """평소 회차에서 한 번도 울리지 않는 가장 낮은 기준을 고른다."""
    for limit in limits:
        if alarm_runs(windows, values > limit) == 0:
            return limit
    raise ValueError("평소에 울리지 않는 기준이 없습니다.")


class Methods:
    """비교할 방법들을 준비하고, 윈도우마다 이상하다고 보는지 답한다."""

    def __init__(self, classifier, normal, choose):
        self.classifier = classifier
        self.detectors = {name: train_detector(normal, features) for name, features in DETECTORS.items()}
        self.usual = normal[MEANS].abs().max()  # 평소에 본 가장 큰 변화
        # 기준은 모두 같은 회차에서 같은 방식으로 고른다.
        self.margin = choose_limit(choose, self.range_score(choose), MARGINS)
        self.limits = {}
        for name in DETECTORS:
            scores = self.anomaly_score(choose, name)
            self.limits[name] = choose_limit(choose, scores, np.quantile(scores, np.linspace(0.9, 1, 201)))

    def range_score(self, windows):
        """가장 많이 벗어난 센서가 평소에 본 변화의 몇 배인지."""
        return (windows[MEANS].abs() / self.usual).max(axis=1).to_numpy()

    def anomaly_score(self, windows, name):
        """0~1 사이의 이상 점수. 클수록 평소와 다르다."""
        return -self.detectors[name].score_samples(windows[DETECTORS[name]])

    def answers(self, windows):
        return {"분류 모델": ask_classifier(self.classifier, windows) != "normal",
                "범위 규칙": self.range_score(windows) > self.margin,
                **{name: self.anomaly_score(windows, name) > self.limits[name] for name in DETECTORS}}


def event_result(windows, alarm):
    """사건이 이어지는 동안 알아챈 회차 수와 평균 지연."""
    held = hold_alarm(windows, pd.Series(alarm, index=windows.index), HOLD_S)
    event = windows["label"] != "normal"
    start = windows[event].groupby("run_id")["ts"].min()
    first = windows[event & held].groupby("run_id")["ts"].min().reindex(start.index)
    delay = first - start
    text = f"{delay.notna().sum()}/{len(delay)}"
    return text + (f" ({delay.mean():.0f}초)" if delay.notna().any() else "")


def main():
    pd.set_option("display.unicode.east_asian_width", True)
    classifier = joblib.load(VARIED_MODEL_PATH)
    normal = normal_windows()
    choose = make_test_windows(["normal"], CHOOSE_SEED, runs=30, noise_scale=5)
    methods = Methods(classifier, normal, choose)
    print(f"평소 윈도우 {len(normal)}개로 학습. "
          f"고른 기준: 범위 {methods.margin:.2f}배, "
          + ", ".join(f"{name} {limit:.3f}" for name, limit in methods.limits.items()))
    print("범위 규칙이 허용하는 변화:", (methods.usual * methods.margin).round(1).to_dict())

    print(f"\n평소에 잘못 울린 회차 (30회차 중, {HOLD_S}초 유지)")
    rows = {}
    for n, noise in enumerate([1, 5, 8]):
        windows = make_test_windows(["normal"], TEST_SEED + 100 * n, runs=30, noise_scale=noise)
        rows[f"노이즈 {noise}배"] = {name: alarm_runs(windows, answer)
                                  for name, answer in methods.answers(windows).items()}
    print(pd.DataFrame(rows).T[METHODS].to_string())

    for n, noise in enumerate([1, 5]):
        print(f"\n사건 중에 알아챈 회차와 평균 지연 (노이즈 {noise}배)")
        rows = {}
        for k, group in enumerate([UNSEEN_RISE, [name for name in RISE if name != "normal"]]):
            windows = make_test_windows(group, TEST_SEED + 300 + 200 * n + 100 * k, runs=10, noise_scale=noise)
            answers = methods.answers(windows)
            for situation in group:
                part = windows["situation"] == situation
                rows[situation] = {name: event_result(windows[part], answer[part.to_numpy()])
                                   for name, answer in answers.items()}
                if situation in UNSEEN_RISE:
                    event = windows[part & (windows["label"] != "normal")]
                    share = pd.Series(ask_classifier(classifier, event)).value_counts(normalize=True).head(2)
                    rows[situation]["분류 모델이 부른 이름"] = ", ".join(f"{k} {v:.0%}" for k, v in share.items())
        print(pd.DataFrame(rows).T.fillna("").to_string())


if __name__ == "__main__":
    main()
