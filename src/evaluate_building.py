"""건물 시뮬레이터의 새 회차로 감지, 오경보, 대피 결과를 함께 시험한다.

실시간 프로그램과 같은 코드로 판단한다. 규칙만 켠 경우와 AI를 함께 켠 경우를 같은 회차로 비교한다.
"""

import argparse

import joblib
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from building import FAULTS, LIVE_SITUATIONS, SMOKE, START_TS, ZONES, make_building_run, make_events
from guide import Guide
from people import make_guidance, simulate_people, summarize
from replay import replay
from route import find_route
from train_building import BUILDING_MODEL_PATH

TEST_SEED = 40000  # 학습이나 설정 고르기에 쓰지 않은 회차
FIRES = ["fire", "fire", "fire", "fire_cooking", "smolder"]
SAFE = [name for name in LIVE_SITUATIONS if name not in ("fire", "fire_cooking", "smolder", "gas_leak")]


class FixedSigns(Guide):
    """바뀌지 않는 유도등: 불이 어디에서 나든 늘 가장 가까운 출구를 가리킨다."""

    def update(self, now):
        _, blocked = super().update(now)
        self.advice = {zone: "go" for zone in ZONES}
        return {zone: find_route(zone, {})[1] for zone in ZONES}, blocked


def first_alarms(messages):
    """구역마다 처음 경보가 울린 시각. 종류(fire, gas)와 상관없이 센다."""
    first = {}
    for t, now in enumerate(messages):
        for topic, message in now:
            kind, zone = topic.split("/")
            rings = message.get("alarm") if kind == "alarm" else message.get("ai_alarm")
            if rings:
                first.setdefault(zone, t)
    return first


def judge_alarms(first, run, truth, situation):
    """(위험 시작부터 올바른 첫 경보까지 걸린 초, 그 전에 다른 곳에서 잘못 울렸는지)를 구한다.

    올바른 경보는 불이나 누출이 시작된 뒤 그 구역에서 울렸거나, 이미 불이나 짙은 연기로 위험한 구역에서 울린 것이다.
    이렇게 나누지 않으면 요리 연기에 잘못 울린 것이 화재를 빨리 찾은 것으로 계산된다.
    """
    kind = "gas_leak" if situation == "gas_leak" else "smolder" if situation == "smolder" else "fire"
    event = next(event for event in truth.events if event.kind == kind)
    right = [t for zone, t in first.items()
             if t >= event.start and (zone == event.zone or truth.hazard[min(t, len(truth.hazard) - 1), ZONES.index(zone)])]
    found = min(right, default=np.inf)
    if situation == "gas_leak":
        start = int(run.loc[run["label"] == "gas_leak", "ts"].min() - START_TS)
    else:
        start = int(np.argmax(truth.hazard.any(axis=1)))
    return (found - start if right else None), min(first.values(), default=np.inf) < found


def test_run(situation, zone, seed, model):
    """회차 하나를 규칙만, 규칙 + AI로 판단하고 사람을 대피시킨다."""
    fault = FAULTS[seed % len(FAULTS)]
    events = make_events(situation, zone, np.random.default_rng(seed), fault=fault)
    run, truth = make_building_run("test", events, seed=seed)
    start = int(np.argmax(truth.hazard.any(axis=1)))  # 화재가 있는 회차에서만 쓴다

    row = {"situation": situation, "burned": int(truth.burning.any(axis=0).sum()), "smoke": truth.air[:, :, SMOKE].max()}
    people = []
    for name, ai_works in [("규칙만", False), ("규칙 + AI", True)]:
        messages = replay(run, model, ai_works)
        first = first_alarms(messages)
        if situation in SAFE:
            row[name] = 0 if first else None  # 울렸는지만 센다
        else:
            row[name], row[f"{name} 먼저"] = judge_alarms(first, run, truth, situation)
        if situation not in FIRES:
            continue
        for signs, guide in [("고정 유도등", FixedSigns()), ("바뀌는 안내", Guide())]:
            guidance = make_guidance(messages, guide)
            for slower in (1, 4):
                result = summarize(simulate_people(truth, guidance, seed, slower), start)
                people.append({"감지": name, "안내": signs, "대피 시작": "보통" if slower == 1 else "4배 늦게", **result})
    return row, people


def test_calm(seed, model):
    """아무 일도 없는 두 시간. 경보가 울리거나 "확인 필요"가 뜬 구역 수를 센다."""
    run, _ = make_building_run("calm", [], seconds=7200, seed=seed)
    messages = replay(run, model)
    checks = {topic for now in messages for topic, message in now if message.get("unusual")}
    return len(first_alarms(messages)), len(checks)


def main():
    pd.set_option("display.unicode.east_asian_width", True)
    parser = argparse.ArgumentParser(description="건물 시뮬레이터로 최종 시험을 한다.")
    parser.add_argument("--first-seed", type=int, default=TEST_SEED)
    parser.add_argument("--fires", type=int, default=40, help="화재 회차 수")
    parser.add_argument("--others", type=int, default=8, help="다른 상황마다의 회차 수")
    parser.add_argument("--calm", type=int, default=6, help="아무 일도 없는 두 시간짜리 회차 수")
    args = parser.parse_args()
    model = joblib.load(BUILDING_MODEL_PATH)
    model.n_jobs = 1

    jobs = [FIRES[i % len(FIRES)] for i in range(args.fires)] + ["gas_leak"] * args.others
    jobs += [name for name in SAFE for _ in range(args.others)]
    results = Parallel(n_jobs=6)(delayed(test_run)(situation, ZONES[(i * 7 + i // 10) % len(ZONES)], args.first_seed + i, model)
                                 for i, situation in enumerate(jobs))
    rows = pd.DataFrame([row for row, _ in results])

    print("위험한 상황: 위험이 시작된 뒤 건물에서 올바른 첫 경보가 울릴 때까지(초)")
    danger = rows[~rows["situation"].isin(SAFE)]
    for name in ("규칙만", "규칙 + AI"):
        delay = danger.groupby("situation")[name]
        print(f"\n[{name}]")
        print(pd.DataFrame({"회차": delay.size(), "놓침": delay.size() - delay.count(), "중앙값": delay.median(),
                            "최대": delay.max(), "그 전에 잘못 울림": danger.groupby("situation")[f"{name} 먼저"].sum()}).to_string())

    print("\n안전한 상황: 한 번이라도 울린 회차 수")
    safe = rows[rows["situation"].isin(SAFE)].groupby("situation")[["규칙만", "규칙 + AI"]]
    print(safe.count().assign(회차=safe.size()).to_string())
    fires = rows[rows["situation"].isin(FIRES)]
    print(f"\n화재 {len(fires)}회차 중 다른 구역으로 번진 회차 {(fires['burned'] > 1).sum()}, 가장 많이 번진 구역 수 {fires['burned'].max()}")

    calm = Parallel(n_jobs=6)(delayed(test_calm)(args.first_seed + 500 + i, model) for i in range(args.calm))
    print(f"\n평소 두 시간 × {len(calm)}회차: 경보가 울린 구역 {sum(a for a, _ in calm)}곳, "
          f"확인 필요가 뜬 구역 {sum(b for _, b in calm)}곳 (모두 {len(calm) * len(ZONES)}곳 중)")

    print("\n대피한 사람")
    people = pd.DataFrame([one for _, group in results for one in group])
    groups = people.groupby(["대피 시작", "감지", "안내"], sort=False)
    table = groups[["people", "out", "entered", "in_fire", "harmed", "down"]].sum()
    table.columns = ["사람", "나간 사람", "불·짙은 연기로 들어감", "그중 불타는 구역", "위험한 노출", "쓰러짐"]
    table["나간 시간 중앙값(초)"] = groups["seconds"].apply(lambda lists: np.median([s for one in lists for s in one])).round()
    table["95%(초)"] = groups["seconds"].apply(lambda lists: np.percentile([s for one in lists for s in one], 95)).round()
    print(table.to_string())


if __name__ == "__main__":
    main()
