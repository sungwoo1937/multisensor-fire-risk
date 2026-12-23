"""비교에 쓰는 어려운 조건과 성적 계산을 확인한다."""

import pandas as pd

from compare import score
from dataset import make_hard_runs
from simulator import make_run


def test_noise_scale_makes_values_shake_more():
    quiet = make_run("normal_001", "normal", seed=1, missing_rate=0)
    noisy = make_run("normal_001", "normal", seed=1, missing_rate=0, noise_scale=5)
    for name in ["temp", "smoke_raw", "gas_raw"]:
        # 같은 노드의 1초 전 값과 비교한다. 노드가 4개라 4행 앞이 1초 전이다.
        assert noisy[name].diff(4).std() > 3 * quiet[name].diff(4).std()


def test_slow_fire_only_changes_fire():
    data = make_hard_runs(first_seed=1, runs_per_situation=1, fire_seconds=480)
    seconds = data[data["label"] != "normal"].groupby("situation")["ts"].agg(lambda ts: ts.max() - ts.min())
    assert 470 < seconds["fire"] < 480
    assert 230 < seconds["heat"] < 240


def test_score():
    # 화재 4초 중 뒤의 2초만 맞히고, 조리 연기 회차에서 한 번 잘못 울린다.
    windows = pd.DataFrame({
        "run_id": ["fire_001"] * 5 + ["cooking_smoke_001"] * 2 + ["normal_001"],
        "situation": ["fire"] * 5 + ["cooking_smoke"] * 2 + ["normal"],
        "ts": [0, 1, 2, 3, 4, 0, 1, 0],
        "label": ["fire"] * 4 + ["normal"] + ["cooking_smoke"] * 2 + ["normal"],
        "recovery": [False] * 4 + [True] + [False] * 3,
        "ai": [False, False, True, True, True, True, False, False],
    })
    windows = pd.concat([windows, pd.DataFrame({
        "run_id": [f"{s}_001" for s in ["steam", "alcohol", "heat", "gas_leak"]],
        "situation": ["steam", "alcohol", "heat", "gas_leak"], "ts": 0,
        "label": "normal", "recovery": False, "ai": False})], ignore_index=True)
    result = score(windows, "ai")
    assert result["화재 F1"] == round(2 * 2 / (2 * 2 + 1 + 2), 3)  # 맞음 2, 잘못 울림 1, 놓침 2
    assert result["오경보 회차"] == 1
    assert result["평균 지연(초)"] == 2
    assert result["평소에 울림"] == 0
    assert result["위험 오답(초/회차)"] == 0.2  # 1초 / 4회차 = 0.25를 반올림한 값
