"""연기와 가스 센서의 감도가 달라져도 경보가 제대로 울리는지 시험한다.

MQ 계열 센서는 같은 제품이라도 반응하는 정도가 저마다 다르고, 오래 쓰면 달라진다.
모델을 바꾸는 기준(결과를 보기 전에 정함): 감도 0.5~2배 전체에서 놓친 위험과 잘못 울린 회차가 모두 지금보다 많지 않고
둘 중 하나는 적으며, 감도 1배에서 잘못 울린 회차가 1보다 많이 늘지 않고 첫 경보(중앙값)가 3초보다 많이 늦어지지 않을 것.
"""

import argparse

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from baseline import CALIBRATION_S
from building import FAULTS, ZONES, make_building_run, make_events
from evaluate_building import judge_alarms
from replay import collect_views, replay
from simulator import ADC_MAX
from train_building import BUILDING_MODEL_PATH

GAINS = [0.5, 0.7, 1, 1.4, 2]
DANGERS = ["fire", "fire", "smolder", "gas_leak"]
SAFES = ["cooking_smoke", "alcohol", "gas_heater", "steam", "heat", "normal"]


def change_gain(run, gains):
    """노드마다 연기와 가스가 평소보다 변한 양에 감도를 곱한다. gains: 노드 -> (연기 감도, 가스 감도)"""
    run = run.copy()
    early = run[run["ts"] < run["ts"].min() + CALIBRATION_S]
    for i, name in enumerate(["smoke_raw", "gas_raw"]):
        usual = run["node"].map(early.groupby("node")[name].mean())
        gain = run["node"].map({node: pair[i] for node, pair in gains.items()})
        run[name] = (usual + (run[name] - usual) * gain).round().clip(0, ADC_MAX).astype(int)
    return run


def first_alarm(messages, use_rule, use_ai):
    """구역마다 처음 경보가 울린 시각"""
    first = {}
    for t, now in enumerate(messages):
        for topic, message in now:
            kind, zone = topic.split("/")
            if (use_rule and message.get("alarm")) or (use_ai and message.get("ai_alarm")):
                first.setdefault(zone, t)
    return first


def test_run(situation, zone, seed, models):
    events = make_events(situation, zone, np.random.default_rng(seed), fault=FAULTS[seed % len(FAULTS)])
    original, truth = make_building_run("test", events, seed=seed)
    rows = []
    for gain in GAINS:
        run = change_gain(original, {node: (gain, gain) for node in original["node"].unique()})
        views = collect_views(run)  # 모델과 상관없는 계산이라 한 번만 한다
        for i, (name, model) in enumerate(models.items()):
            messages = replay(run, model, views=views)
            for method, options in [("규칙만", (True, False))] * (i == 0) + [(f"규칙 + {name}", (True, True))]:
                first = first_alarm(messages, *options)
                row = {"감도": gain, "방식": method, "상황": situation}
                if situation in SAFES:
                    row["잘못 울림"] = bool(first)
                else:
                    delay, _ = judge_alarms(first, run, truth, situation)
                    row["놓침"], row["첫 경보"] = delay is None, np.inf if delay is None else delay
                rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description="센서 감도가 다를 때의 경보를 시험한다.")
    parser.add_argument("--first-seed", type=int, default=42000)
    parser.add_argument("--runs", type=int, default=4, help="상황마다 회차 수")
    parser.add_argument("--model", nargs="*", default=[], help="함께 비교할 모델 파일")
    args = parser.parse_args()
    models = {"AI": joblib.load(BUILDING_MODEL_PATH), **{f"AI({path.split('/')[-1]})": joblib.load(path) for path in args.model}}
    for model in models.values():
        model.set_params(n_jobs=1)

    situations = (DANGERS + SAFES) * args.runs
    jobs = [(situation, ZONES[(i * 7 + i // 10) % len(ZONES)], args.first_seed + i) for i, situation in enumerate(situations)]
    results = Parallel(n_jobs=6)(delayed(test_run)(*job, models) for job in jobs)
    table = pd.DataFrame([row for rows in results for row in rows])
    print(f"위험한 회차 {len(DANGERS) * args.runs}개, 안전한 회차 {len(SAFES) * args.runs}개 (감도마다)")
    summary = table.groupby(["감도", "방식"], sort=False).agg(**{
        "놓침": ("놓침", "sum"), "첫 경보 중앙값(초)": ("첫 경보", "median"), "잘못 울림": ("잘못 울림", "sum")})
    print(summary.to_string())
    print("\n잘못 울린 상황")
    wrong = table[table["잘못 울림"] == True]  # noqa: E712 (빈칸이 섞여 있음)
    print(wrong.groupby(["방식", "상황", "감도"]).size().unstack(fill_value=0).to_string())
    print("\n놓친 상황")
    print(table[table["놓침"] == True].groupby(["방식", "상황", "감도"]).size().unstack(fill_value=0).to_string())  # noqa: E712


if __name__ == "__main__":
    main()
