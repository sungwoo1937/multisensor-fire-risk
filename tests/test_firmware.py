"""STM32에 넣을 C 코드(firmware/)를 이 컴퓨터에서 컴파일해, Python 규칙과 답이 같은지 확인한다."""

import ctypes
import math
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from baseline import LiveRule
from building import make_building_run, make_events

FIRMWARE = Path(__file__).resolve().parent.parent / "firmware"
pytestmark = pytest.mark.skipif(not shutil.which("cc"), reason="C 컴파일러가 없음")


class Reading(ctypes.Structure):
    _fields_ = [("value", ctypes.c_float * 4), ("flame", ctypes.c_bool)]


class Alarm(ctypes.Structure):
    _fields_ = [("ready", ctypes.c_bool), ("fire", ctypes.c_bool), ("gas", ctypes.c_bool)]


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    path = tmp_path_factory.mktemp("firmware") / "fire_rule.so"
    subprocess.run(["cc", "-std=c99", "-Wall", "-Wextra", "-Werror", "-O2", "-shared", "-fPIC",
                    str(FIRMWARE / "fire_rule.c"), "-o", str(path)], check=True)
    library = ctypes.CDLL(str(path))
    library.fire_rule_update.restype = Alarm
    library.fire_rule_update.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(Reading)]
    library.fire_rule_init.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_uint32]
    return library


class Board:
    """C 규칙이 들어 있는 보드 하나."""

    def __init__(self, library, saved=None, warmup_ms=0):
        self.library, self.memory = library, ctypes.create_string_buffer(2048)
        library.fire_rule_init(self.memory, (ctypes.c_float * 4)(*saved[:4]) if saved is not None else None, warmup_ms)

    def update(self, ms, temp=24, hum=40, smoke=640, gas=800, flame=0):
        reading = Reading((ctypes.c_float * 4)(temp, hum, smoke, gas), bool(flame))
        alarm = self.library.fire_rule_update(self.memory, ms % 2 ** 32, ctypes.byref(reading))
        return {"fire": alarm.fire, "gas": alarm.gas} if alarm.ready else ({"fire": True} if alarm.fire else None)


@pytest.mark.parametrize("situation", ["normal", "fire", "smolder", "gas_leak", "alcohol", "cooking_smoke", "gas_heater"])
@pytest.mark.parametrize("use_saved", [False, True])
def test_same_answer_as_python(library, situation, use_saved):
    run, _ = make_building_run("test", make_events(situation, "B", np.random.default_rng(5)), seed=5)
    compared = 0
    for _, rows in run.groupby("node"):
        first = rows.iloc[0]
        saved = [first[name] for name in LiveRule.COLUMNS] if use_saved else None
        rule = LiveRule(saved)
        board = Board(library, saved)
        for row in rows.to_dict("records"):
            if row["temp"] >= 57:  # 보드에만 있는 온도 규칙이 울리는 구간은 비교하지 않는다
                break
            ms = round((row["ts"] - first["ts"]) * 1000) + 2 ** 32 - 200_000  # 도중에 시각이 0으로 돌아간다
            answer = board.update(ms, row["temp"], row["hum"], row["smoke_raw"], row["gas_raw"], row["flame"])
            assert answer == rule.update(row), (row["node"], row["ts"] - first["ts"])
            compared += 1
    assert compared > 1000


def test_board_reset_during_fire_still_alarms(library):
    """불이 난 도중에 보드가 다시 켜져도 저장한 기준선으로 바로 알아챈다. 저장한 값이 없으면 알지 못한다."""
    smoky = dict(temp=33, smoke=2300, gas=1500)
    with_saved, without = Board(library, [24, 40, 640, 800]), Board(library)
    answers = [(with_saved.update(t * 1000, **smoky), without.update(t * 1000, **smoky)) for t in range(300)]
    assert all(saved["fire"] for saved, _ in answers[3:])
    assert not any(other and other["fire"] for _, other in answers)


def test_cold_sensor_does_not_alarm_but_heat_does(library):
    """전원을 막 켠 연기 센서의 높은 값에는 울리지 않지만, 뜨거우면 그때도 울린다."""
    board = Board(library, [24, 40, 640, 800], warmup_ms=180_000)
    assert all(board.update(t * 1000, smoke=3000, gas=3000) is None for t in range(100))
    answers = [board.update(t * 1000, temp=60, smoke=3000, gas=3000) for t in range(100, 110)]
    assert answers[-1] == {"fire": True}


def test_unreadable_temperature_does_not_stop_smoke_alarm(library):
    board = Board(library)
    for t in range(100):
        board.update(t * 1000, temp=math.nan if t % 3 else 24, hum=math.nan if t % 3 else 40)
    assert not board.update(100_000, temp=math.nan, hum=math.nan)["fire"]
    answers = [board.update(t * 1000, temp=math.nan, hum=math.nan, smoke=2000) for t in range(101, 110)]
    assert answers[-1]["fire"]


def test_late_first_temperature_is_not_a_rise(library):
    board = Board(library)
    for t in range(100):
        board.update(t * 1000, temp=math.nan, hum=math.nan)
    answers = [board.update(t * 1000, temp=24, smoke=1250) for t in range(100, 120)]
    assert not any(answer["fire"] for answer in answers)
