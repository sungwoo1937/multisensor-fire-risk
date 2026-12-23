"""1D-CNN과 랜덤 포레스트를 같은 회차, 같은 경보 조건으로 비교한다.

결과를 보기 전에 정한 기준: 1D-CNN 세 개가 모두 아래를 만족할 때만 실시간 추론의 모델을 바꾼다.
  1. 위험한 상황을 랜덤 포레스트보다 많이 놓치지 않는다.
  2. 화재의 첫 경보(중앙값)가 3초 넘게 늦지 않다.
  3. 안전한 상황에서 잘못 울린 회차가 더 적다.
"""

import argparse
import time

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from building import FAULTS, START_TS, ZONES, make_building_run, make_events
from cnn import CNN_MODEL_PATH, load_cnns, make_sequence
from evaluate_building import FIRES, SAFE, first_alarms, judge_alarms, test_calm
from features import SENSORS, WINDOW_S, window_features
from inference import ask_trees
from replay import collect_views, replay
from train_building import BUILDING_MODEL_PATH

TEST_SEED = 41000  # 학습, 설정 고르기, 이전 시험에 쓰지 않은 회차


def count_answers(run, messages):
    """매초 AI의 답을 정답과 비교해 화재의 (맞힘, 잘못 울림, 놓침)을 센다."""
    truth = {(int(ts) - START_TS, zone): label for ts, zone, label in zip(run["ts"], run["zone"], run["label"])}
    hit = wrong = missed = 0
    for t, now in enumerate(messages):
        for topic, message in now:
            kind, zone = topic.split("/")
            if kind != "risk" or (t, zone) not in truth:
                continue
            answer, real = message["label"] == "fire", truth[t, zone] == "fire"
            hit += answer and real
            wrong += answer and not real
            missed += real and not answer
    return hit, wrong, missed


def test_run(situation, zone, seed, models):
    events = make_events(situation, zone, np.random.default_rng(seed), fault=FAULTS[seed % len(FAULTS)])
    run, truth = make_building_run("test", events, seed=seed)
    views = collect_views(run)
    rows = []
    for name, model in models.items():
        messages = replay(run, model, ai_works=model is not None, views=views)
        first = first_alarms(messages)
        hit, wrong, missed = count_answers(run, messages)
        delay, early = judge_alarms(first, run, truth, situation) if situation not in SAFE else (None, bool(first))
        rows.append({"situation": situation, "model": name, "delay": delay, "wrong_alarm": early, "hit": hit, "wrong": wrong, "missed": missed})
    return rows


def measure_time(ask, repeat=300):
    """윈도우 하나를 판단하는 데 걸리는 시간(ms)의 중앙값."""
    rng = np.random.default_rng(0)
    t = np.arange(WINDOW_S, dtype=float)
    values = np.column_stack([rng.normal(0, 1, (WINDOW_S, len(SENSORS))), np.zeros(WINDOW_S)])
    seconds = []
    for _ in range(repeat):
        begin = time.perf_counter()
        ask(t, values)
        seconds.append(time.perf_counter() - begin)
    return 1000 * np.median(seconds)


def main():
    pd.set_option("display.unicode.east_asian_width", True)
    parser = argparse.ArgumentParser(description="1D-CNN과 랜덤 포레스트를 비교한다.")
    parser.add_argument("--first-seed", type=int, default=TEST_SEED)
    parser.add_argument("--fires", type=int, default=40)
    parser.add_argument("--others", type=int, default=12, help="안전한 상황과 가스 누출마다의 회차 수")
    parser.add_argument("--cooking", type=int, default=40, help="요리 연기 회차 수. 가장 자주 잘못 울리므로 더 많이 본다")
    parser.add_argument("--calm", type=int, default=3, help="아무 일도 없는 두 시간짜리 회차 수")
    args = parser.parse_args()
    forest = joblib.load(BUILDING_MODEL_PATH)
    forest.n_jobs = 1
    models = {"규칙만": None, "랜덤 포레스트": forest}
    models.update({f"1D-CNN {i + 1}": model for i, model in enumerate(load_cnns())})

    jobs = [FIRES[i % len(FIRES)] for i in range(args.fires)] + ["gas_leak"] * args.others
    jobs += [name for name in SAFE for _ in range(args.cooking if name == "cooking_smoke" else args.others)]
    results = Parallel(n_jobs=6)(delayed(test_run)(situation, ZONES[(i * 7 + i // 10) % len(ZONES)], args.first_seed + i, models)
                                 for i, situation in enumerate(jobs))
    rows = pd.DataFrame([row for group in results for row in group])
    rows["situation"] = pd.Categorical(rows["situation"], list(dict.fromkeys(jobs)))
    rows["model"] = pd.Categorical(rows["model"], list(models))

    danger = rows[~rows["situation"].isin(SAFE)].copy()
    danger["situation"] = danger["situation"].cat.remove_unused_categories()
    delay = danger.groupby(["situation", "model"], observed=True)["delay"]
    print("위험한 상황: 올바른 첫 경보까지(초). 규칙 경보도 함께 켠 결과")
    print(pd.DataFrame({"회차": delay.size(), "놓침": delay.size() - delay.count(), "중앙값": delay.median(),
                        "최대": delay.max(), "그 전에 잘못 울림": danger.groupby(["situation", "model"], observed=True)["wrong_alarm"].sum()}).to_string())

    safe = rows[rows["situation"].isin(SAFE)].copy()
    safe["situation"] = safe["situation"].cat.remove_unused_categories()
    table = safe.groupby(["situation", "model"], observed=True)["wrong_alarm"].sum().unstack()
    table["회차"] = safe.groupby("situation", observed=True).size() // len(models)
    table.loc["합계"] = table.sum()
    print("\n안전한 상황: 한 번이라도 울린 회차 수")
    print(table.to_string())

    counts = rows.groupby("model", observed=True)[["hit", "wrong", "missed"]].sum()
    print("\n매초의 답으로 구한 화재 F1")
    print((2 * counts["hit"] / (2 * counts["hit"] + counts["wrong"] + counts["missed"])).drop("규칙만").round(3).to_string())

    ai = [(name, model) for name, model in models.items() if model is not None]
    calm = Parallel(n_jobs=6)(delayed(test_calm)(args.first_seed + 500 + i, model) for _, model in ai for i in range(args.calm))
    print(f"\n평소 두 시간 × {args.calm}회차에서 경보가 울린 구역 수")
    for i, (name, _) in enumerate(ai):
        print(f"{name}: {sum(alarms for alarms, _ in calm[i * args.calm:(i + 1) * args.calm])}")

    cnn = models["1D-CNN 1"]
    print(f"\n판단 한 번: 랜덤 포레스트 {measure_time(lambda t, v: ask_trees(forest, window_features(t, v[:, :-1], v[:, -1]))):.2f}ms, "
          f"1D-CNN {measure_time(lambda t, v: cnn.predict_proba(make_sequence(t, v)[None])):.2f}ms")
    print(f"모델 파일: 랜덤 포레스트 {BUILDING_MODEL_PATH.stat().st_size / 1e6:.1f}MB, "
          f"1D-CNN(하나) {CNN_MODEL_PATH.stat().st_size / 3e3:.0f}KB")


if __name__ == "__main__":
    main()
