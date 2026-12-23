"""경보가 이어진 시간을 제대로 세는지 확인한다."""

import pandas as pd

from alarm import hold_alarm


def table(ts, run_id="fire_001", node="A1"):
    return pd.DataFrame({"run_id": run_id, "node": node, "ts": ts})


def test_short_alarm_is_ignored():
    alarm = pd.Series([False, True, True, False, True, True, True, True])
    held = hold_alarm(table(range(8)), alarm, 3)
    # 2초짜리는 무시하고, 4초짜리는 세 번째 초부터 울린다.
    assert held.tolist() == [False] * 6 + [True, True]


def test_one_second_changes_nothing():
    alarm = pd.Series([True, False, True, True])
    assert hold_alarm(table(range(4)), alarm, 1).tolist() == alarm.tolist()


def test_time_is_used_when_rows_are_missing():
    # 2, 3초의 행이 빠져도 0초에 꺼져 있었으므로 4초에는 4초가 지난 것이다.
    alarm = pd.Series([False, True, True])
    assert hold_alarm(table([0, 1, 4]), alarm, 3).tolist() == [False, False, True]


def test_nodes_are_counted_separately():
    windows = pd.concat([table([0, 1], node="A1"), table([2, 3], node="B1")], ignore_index=True)
    alarm = pd.Series([True] * 4)
    assert not hold_alarm(windows, alarm, 3).any()
