"""가스 규칙이 얼마나 빨리 울리고, 안전한 상황에서 잘못 울리지 않는지 잰다."""

import pandas as pd
from joblib import Parallel, delayed

from baseline import LiveRule
from dataset import make_hard_runs
from evaluate import FALSE_ALARMS, count_alarm_runs

TEST_SEED = 13000  # 다른 용도의 회차와 겹치지 않게 한다
NOISE_SCALES = [1, 5, 8]


def live_gas_alarm(data):
    """실시간과 똑같이 한 줄씩 넣어, 행마다 가스 경보가 울리는지 구한다."""
    alarm = pd.Series(False, index=data.index)
    for _, rows in data.groupby(["run_id", "node"]):
        rule = LiveRule()
        results = [rule.update(row) for row in rows.to_dict("records")]
        alarm[rows.index] = [bool(result and result["gas"]) for result in results]
    return alarm


def measure(noise_scale):
    data = make_hard_runs(TEST_SEED, noise_scale=noise_scale)
    alarm = live_gas_alarm(data)
    counts = count_alarm_runs(data, alarm)

    leak = data["label"] == "gas_leak"
    start = data[leak].groupby("run_id")["ts"].min()
    delay = data[leak & alarm].groupby("run_id")["ts"].min().reindex(start.index) - start
    return {"안전한 상황에서 울림(/40)": counts[FALSE_ALARMS].sum(), "평소에 울림(/10)": counts["normal"],
            "놓친 누출(/10)": delay.isna().sum(), "평균 지연(초)": round(delay.mean(), 1), "최대 지연(초)": delay.max()}


def main():
    pd.set_option("display.unicode.east_asian_width", True)
    rows = Parallel(n_jobs=3)(delayed(measure)(scale) for scale in NOISE_SCALES)
    print(pd.DataFrame(rows, index=[f"노이즈 {scale}배" for scale in NOISE_SCALES]).to_string())


if __name__ == "__main__":
    main()
