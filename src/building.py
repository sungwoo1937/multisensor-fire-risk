"""건물 전체를 흉내 내는 시뮬레이터. 실시간 데모와 최종 시험, 최종 모델의 학습에 쓴다.

simulator.py는 센서값의 모양을 직접 정한다. 여기서는 원인(불, 요리, 가스 누출)을 정하면 센서값이 따라 나온다.

    원인 → 구역의 공기(열, 연기, 가스, 수증기) → 문과 통로로 퍼짐 → 센서의 반응 → 통신

구역 하나를 잘 섞인 공기 한 덩어리로 본다. 한 구역 안의 위치 차이는 계산하지 않는다.
숫자 옆의 [자료]는 공개 자료에 있는 값이고, [가정]은 그럴듯하게 정한 값이라 실제 측정이 필요하다.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from floor_plan import DOORS, EDGES, EXITS, ROOMS, ZONES
from simulator import ADC_MAX, BASELINE, START_TS

NODES = [f"{zone}1" for zone in ZONES]
N = len(ZONES)
# 공기의 상태: 오른 온도(℃), 연기 농도(1/m), 가스(ppm), 수증기(g/m³), 불이 이미 쓴 산소(그만큼 낸 열, kJ/m³)
HEAT, SMOKE, GAS, WATER, USED = range(5)

# --- 건물 ---
VOLUME = 54.0  # 구역의 부피(m³). 5m × 4m × 2.7m [가정]
HEAT_CAPACITY = 1.2 * 1.0 * VOLUME  # 구역의 공기를 1℃ 올리는 데 드는 열(kJ)
WALL_LOSS = 1.8  # 1℃ 차이마다 벽이 가져가는 열(kW) [가정]
VENTILATION = 0.0006  # 환기로 1초에 바뀌는 공기의 비율(한 시간에 두 번쯤) [가정]
OPEN_FLOW = 0.10  # 열린 통로로 오가는 공기(m³/s) [가정]
HOT_FLOW = 1.1  # 뜨거운 공기는 더 세게 밀려 나간다. 300℃ 차이에서 더해지는 양(m³/s) [가정]
CLOSED_DOOR = 0.03  # 닫힌 문은 열린 문의 이만큼만 새어 나간다 [가정]

# --- 불 ---
# 불의 세기(kW) = 성장 계수 × 시간². slow, medium, fast 등급의 계수(kW/s²) [자료: NFPA의 t² 화재]
GROWTH = {"slow": 0.0029, "medium": 0.0117, "fast": 0.0469}
PEAK_KW = (1500, 4000)  # 문 하나로 들어오는 공기로 탈 수 있는 세기 [가정]
FUEL_MJ = {"room": 6000, "hall": 1500}  # 탈 것의 양. 다 타면 꺼진다 [가정]
BURN_KJ_PER_G = 18.0  # 1g이 탈 때 나오는 열(kJ) [가정: 나무와 플라스틱의 중간]
AIR_KJ = 1100.0  # 공기 1m³로 낼 수 있는 열(kJ). 산소가 15%쯤으로 줄면 불꽃이 꺼진다 [자료: 산소 1kg당 약 13MJ]
SPREAD_FROM_C = 150  # 구역의 평균이 이만큼 오르면 천장 쪽은 두 배쯤 뜨거워서 옆 구역으로 옮겨붙을 수 있다 [가정]
SPREAD_S_PER_M = 25  # 옮겨붙을 수 있을 때 통로 1m를 옮겨 가는 평균 시간(초) [가정]
HAZARD_SMOKE = 0.1  # 연기가 이보다 짙으면(1/m) 불이 없는 구역도 화재 위험으로 본다. 연기 감지기가 울리는 농도쯤 [가정]

# --- 센서 ---
TEMP_MAX = 80.0  # DHT22가 잴 수 있는 가장 높은 온도 [자료]
BURNOUT_C = 85.0  # 센서 보드가 이보다 뜨거워지면 고장 나서 값을 보내지 못한다 [가정]
SMOKE_HALF, GAS_HALF = 0.04, 60.0  # 센서 저항이 뚜렷하게 바뀌기 시작하는 농도 [가정]
GAS_POWER = 0.6  # MQ 계열 센서의 저항은 농도의 거듭제곱으로 줄어든다. 그 지수 [가정]

LIVE_SITUATIONS = {
    "normal": "평소", "fire": "화재(번질 수 있음)", "fire_cooking": "조리실에서 요리하는 동안 다른 곳에서 화재",
    "smolder": "불꽃 없이 오래 타는 불", "gas_leak": "가스 누출", "cooking_smoke": "요리 연기", "steam": "스팀",
    "alcohol": "소독용 알코올", "heat": "드라이기", "cold_air": "겨울에 창문을 엶", "gas_heater": "가스 난로",
    "sensor_fault": "가스 센서 고장",
}
FAULTS = ["low", "high", "stuck", "dead"]  # 센서 고장의 종류


@dataclass
class Event:
    """한 구역에서 일어나는 일 하나."""
    kind: str
    zone: str
    start: float  # 시작 시각(초)
    seconds: float  # 이어지는 시간(초). 불은 꺼지기 시작할 때까지의 시간
    strength: float = 1.0
    growth: str = "medium"  # 불의 성장 등급
    smolder_s: float = 0.0  # 불꽃이 생기기 전에 연기만 나는 시간
    fault: str = "low"


@dataclass
class Truth:
    """센서가 아니라 실제로 일어난 일. 채점할 때와 사람을 움직일 때만 쓰고, AI에는 알려 주지 않는다."""
    air: np.ndarray  # (초, 구역, 5) 공기의 상태
    burning: np.ndarray  # (초, 구역) 불꽃이 있는지
    hazard: np.ndarray  # (초, 구역) 불이나 짙은 연기 때문에 위험한지
    events: list = field(default_factory=list)


# 불이 아닌 일이 1초에 공기에 더하는 양 (열 kW, 연기 1/m, 가스 ppm, 수증기 g). 모두 [가정]
SOURCES = {
    "cooking_smoke": (2.0, 0.0015, 0.15, 0.4),
    "steam": (1.0, 0, 0, 1.0),
    "gas_leak": (0, 0, 5.0, 0),
    "alcohol": (0, 0, 0.6, 0),
    "heat": (1.8, 0, 0, 0),
    "gas_heater": (4.0, 0, 0.5, 0.35),
    "cold_air": (-7.0, 0, 0, -0.5),
}
# 센서 바로 옆에서 일어나서 센서만 더 크게 느끼는 양 (℃, 1/m, ppm, g/m³). 모두 [가정]
NEARBY = {
    "cooking_smoke": (2.0, 0.10, 5, 1.0),
    "steam": (1.0, 0.01, 0, 7.0),
    "alcohol": (0, 0, 350, 0),
    "heat": (14.0, 0, 0, 0),
    "gas_heater": (6.0, 0, 15, 1.0),
    "cold_air": (-4.0, 0, 0, -0.5),
}


def saturation(temp):
    """그 온도의 공기가 담을 수 있는 수증기(g/m³). Magnus 식 [자료]"""
    return 216.7 * 6.112 * np.exp(17.62 * temp / (243.12 + temp)) / (273.15 + temp)


class Fire:
    """구역 하나에서 타는 불."""

    def __init__(self, zone, start, growth, smolder_s, out_at, strength, rng):
        self.start, self.growth, self.smolder_s, self.out_at = start, growth, smolder_s, out_at
        self.peak = rng.uniform(*PEAK_KW)
        self.fuel_kj = 1000 * FUEL_MJ["room" if zone in ROOMS else "hall"]
        self.strength = strength
        self.soot = rng.uniform(0.02, 0.08)  # 1g이 탈 때 나오는 그을음(g). 나무는 적고 플라스틱은 많다 [가정]
        self.kw = 0.0

    def step(self, t, used):
        """1초 동안 공기에 더하는 (열 kW, 연기 1/m, 가스 ppm, 수증기 g, 쓴 산소 kJ)를 돌려준다.

        used는 이 구역에서 이미 쓴 산소다. 닫힌 방에서는 산소가 모자라 불이 약해진다.
        """
        age = t - self.start
        if age < 0:
            return np.zeros(5)
        flaming = age >= self.smolder_s
        if t >= self.out_at or self.fuel_kj <= 0:
            self.kw *= np.exp(-1 / 30)  # 물을 뿌리거나 다 타면 30초마다 약 37%로 줄어든다 [가정]
        elif flaming:
            self.kw = min(GROWTH[self.growth] * self.strength * (age - self.smolder_s) ** 2, self.peak)
            self.kw *= np.clip(3 * (1 - used / AIR_KJ), 0, 1)
        smoldering = 0.0 if flaming else 0.15 * self.strength * min(age / 60, 1)  # 불꽃 없이 타는 양(g/s) [가정]
        self.fuel_kj -= self.kw

        burned = self.kw / BURN_KJ_PER_G + smoldering  # 1초에 타는 양(g)
        soot = self.kw / BURN_KJ_PER_G * self.soot + smoldering * 0.10
        co = self.kw / BURN_KJ_PER_G * 0.04 + smoldering * 0.15  # 불꽃 없이 탈 때 일산화탄소가 더 많다 [가정]
        steam = 20.0 if t >= self.out_at and self.kw > 20 else 0.0  # 물을 뿌리면 수증기가 생긴다 [가정]
        heat = 0.7 * self.kw + smoldering * 5
        return np.array([heat, soot * 8.7 / VOLUME, co / VOLUME * 873, 0.5 * burned + steam, self.kw])


def make_doors(seconds, rng):
    """문마다 매초 열려 있는지를 정한다. 사람들이 가끔 드나들며 여닫는다."""
    doors = {}
    for door in DOORS:
        state = rng.random() < 0.5
        opened = np.empty(seconds, dtype=bool)
        t = 0
        while t < seconds:
            stay = int(rng.exponential(300)) + 5  # 평균 5분마다 바뀐다 [가정]
            opened[t:t + stay] = state
            state, t = not state, t + stay
        doors[door] = opened
    return doors


def slow_wave(seconds, rng, size, period):
    """천천히 오르내리는 변화. 시작할 때를 0으로 맞춘다."""
    phase = rng.uniform(0, 2 * np.pi)
    t = np.arange(seconds)
    return size * (np.sin(2 * np.pi * t / period + phase) - np.sin(phase))


def wander(seconds, rng, size, memory_s):
    """제멋대로 떠다니지만 멀리 가지는 않는 변화."""
    step = np.exp(-1 / memory_s)
    push = rng.normal(0, size * np.sqrt(1 - step ** 2), seconds)
    value = np.empty(seconds)
    now = 0.0
    for t in range(seconds):
        now = now * step + push[t]
        value[t] = now
    return value


def simulate_air(events, seconds, rng):
    """공기의 상태를 1초씩 계산한다. (원인별 공기, 불꽃, 불의 세기)를 돌려준다.

    원인마다 따로 계산해 더하면, 나중에 "이 연기가 어디에서 온 것인지" 알 수 있다.
    """
    index = {zone: i for i, zone in enumerate(ZONES)}
    corridors = [(index[a], index[b], distance, DOORS.index((a, b)) if (a, b) in DOORS else None)
                 for (a, b), distance in EDGES.items() if a not in EXITS and b not in EXITS]
    doors = list(make_doors(seconds, rng).values())
    draft = rng.uniform(-0.05, 0.05, len(corridors))  # 냉난방 때문에 한쪽으로 흐르는 공기(m³/s) [가정]
    loss = np.array([WALL_LOSS / HEAT_CAPACITY, 0, 0, 0, 0]) + VENTILATION

    fires = {}  # (원인 번호, 구역 번호) -> Fire
    for k, event in enumerate(events):
        if event.kind in ("fire", "smolder"):
            fires[k, index[event.zone]] = Fire(event.zone, event.start, event.growth, event.smolder_s,
                                               event.start + event.seconds, event.strength, rng)

    air = np.zeros((len(events), N, 5))
    history = np.zeros((seconds, len(events), N, 5), dtype=np.float32)
    kw = np.zeros((seconds, N), dtype=np.float32)
    for t in range(seconds):
        total_heat = air[:, :, HEAT].sum(axis=0)
        change = -air * loss

        # 통로로 오가는 공기. 더운 구역에서는 더 세게 밀려 나간다.
        for c, (i, j, distance, door) in enumerate(corridors):
            opening = 1.0 if door is None or doors[door][t] else CLOSED_DOOR
            flow = opening * (OPEN_FLOW + HOT_FLOW * np.sqrt(min(abs(total_heat[i] - total_heat[j]) / 300, 1)))
            moved = (flow + opening * max(draft[c], 0)) * air[:, i] - (flow + opening * max(-draft[c], 0)) * air[:, j]
            change[:, i] -= moved / VOLUME
            change[:, j] += moved / VOLUME

            # 충분히 뜨거운 구역의 불은 옆 구역으로 옮겨붙는다. 언제 붙을지는 확률로 정한다.
            for k, event in enumerate(events):
                for here, there in ((i, j), (j, i)):
                    fire = fires.get((k, here))
                    if fire is None or fire.kw < 100 or (k, there) in fires:
                        continue
                    if total_heat[here] < SPREAD_FROM_C:
                        continue
                    easy = 1.0 if ZONES[there] in ROOMS else 0.5
                    if rng.random() < opening * easy / (SPREAD_S_PER_M * distance):
                        delay = rng.uniform(0, 60)  # 소방대는 구역을 하나씩 끈다
                        fires[k, there] = Fire(ZONES[there], t, event.growth, 0, fire.out_at + delay, 1.0, rng)

        for (k, i), fire in fires.items():
            source = fire.step(t, air[:, i, USED].sum())
            change[k, i] += source / [HEAT_CAPACITY, 1, 1, VOLUME, VOLUME]
            kw[t, i] += fire.kw
        for k, event in enumerate(events):
            if event.kind in SOURCES and event.start <= t < event.start + event.seconds:
                source = np.array(SOURCES[event.kind]) * event.strength
                change[k, index[event.zone], :USED] += source / [HEAT_CAPACITY, 1, 1, VOLUME]

        air = air + change
        history[t] = air
    return history, kw


def make_labels(events, history, kw):
    """매초 구역마다 정답을 붙인다. 불이 없어도 화재 연기가 짙으면 fire다."""
    seconds = len(kw)
    t = np.arange(seconds)
    label = np.full((seconds, N), "normal", dtype=object)
    hazard = np.zeros((seconds, N), dtype=bool)
    for k, event in enumerate(events):
        here = ZONES.index(event.zone)
        if event.kind in ("fire", "smolder"):
            continue
        active = (t >= event.start) & (t < event.start + event.seconds)
        label[active, here] = event.kind
        if event.kind == "gas_leak":  # 새는 동안뿐 아니라 가스가 남아 있는 동안과 퍼진 구역도 위험하다
            label[history[:, k, :, GAS] > 100] = "gas_leak"
        if event.kind == "cooking_smoke":  # 요리가 끝난 뒤 남은 연기와 옆 구역으로 퍼진 연기도 요리 연기다
            label[history[:, k, :, SMOKE] > 0.03] = "cooking_smoke"
    for k, event in enumerate(events):  # 불이 가장 중요하므로 마지막에 덮어쓴다
        if event.kind in ("fire", "smolder"):
            hazard |= history[:, k, :, SMOKE] > HAZARD_SMOKE
    hazard |= kw > 5
    label[hazard] = "fire"
    return label, hazard


def follow(values, start, rise_s, fall_s):
    """센서는 공기의 변화를 늦게 따라간다. 오를 때와 내려갈 때의 속도가 다를 수 있다."""
    result = np.empty_like(values)
    now = np.array(start, dtype=float)
    up, down = 1 - np.exp(-1 / rise_s), 1 - np.exp(-1 / fall_s)
    for t, value in enumerate(values):
        now = now + (value - now) * np.where(value > now, up, down)
        result[t] = now
    return result


def make_near(events, seconds):
    """센서 바로 옆에서 일어나는 일이 센서에 더하는 양."""
    near = np.zeros((seconds, N, 4))
    t = np.arange(seconds)
    for event in events:
        if event.kind in NEARBY:
            active = ((t >= event.start) & (t < event.start + event.seconds)).astype(float)
            shape = follow(active[:, None], [0], 12, 15)[:, 0]
            near[:, ZONES.index(event.zone)] += shape[:, None] * np.array(NEARBY[event.kind]) * event.strength
    return near


def read_sensors(events, air, kw, seconds, rng, noise_scale):
    """공기의 상태를 센서값으로 바꾼다."""
    base = {name: np.array([BASELINE[node][name] for node in NODES]) for name in BASELINE[NODES[0]]}
    felt = air[:, :, :USED] + make_near(events, seconds)

    # 하루 주기와 냉난방 때문에 평소에도 온도와 습도가 변한다. [가정]
    day, cycle = rng.uniform(1, 3), rng.uniform(0.2, 0.6)
    outside = slow_wave(seconds, rng, day, 86400) + slow_wave(seconds, rng, cycle, rng.uniform(900, 2400))
    temp = base["temp"] + felt[:, :, HEAT] + outside[:, None] * rng.uniform(0.7, 1.3, N)
    vapor = base["hum"] / 100 * saturation(base["temp"]) + felt[:, :, WATER]
    vapor = vapor + slow_wave(seconds, rng, rng.uniform(0.2, 0.8), 43200)[:, None]
    # 뜨거운 공기는 수증기를 더 담을 수 있어서, 불이 나면 상대습도는 내려간다.
    hum = (100 * vapor / saturation(np.clip(temp, -20, 150))).clip(0, 100)

    temp = follow(temp, temp[0], rng.uniform(8, 20), rng.uniform(8, 20))
    hum = follow(hum, hum[0], rng.uniform(5, 12), rng.uniform(5, 12))

    # MQ 계열 센서: 농도가 늘면 저항이 줄고 전압이 오른다. 온도와 습도에도 조금 반응한다.
    warm = -0.006 * np.clip(temp - base["temp"], -30, 60) - 0.003 * (hum - base["hum"])
    amounts = {"smoke_raw": felt[:, :, SMOKE] / SMOKE_HALF + felt[:, :, GAS] / 1500,
               "gas_raw": felt[:, :, GAS] / GAS_HALF + felt[:, :, SMOKE] / 1.0}
    values = {"temp": temp, "hum": hum}
    for name, amount in amounts.items():
        amount = follow(amount.clip(0), np.zeros(N), rng.uniform(5, 15), rng.uniform(20, 50))
        drift = np.stack([wander(seconds, rng, 0.02, 3600) for _ in NODES], axis=1)
        resistance = (1 + amount) ** -GAS_POWER * np.exp(warm + drift - drift[0])
        values[name] = (ADC_MAX + 1) / (1 + ((ADC_MAX + 1) / base[name] - 1) * resistance)

    noise = {"temp": 0.1, "hum": 0.3, "smoke_raw": 6, "gas_raw": 6}
    for name, size in noise.items():
        values[name] = values[name] + rng.normal(0, size * noise_scale, (seconds, N))
    values["temp"] = values["temp"].clip(-40, TEMP_MAX)
    values["hum"] = values["hum"].clip(0, 100)
    for name in ("temp", "hum"):  # DHT22는 2초에 한 번만 새 값을 잰다 [자료]
        values[name] = np.repeat(values[name][::2], 2, axis=0)[:seconds]

    # 불꽃 센서: 센서에서 불이 보여야 하고, 짙은 연기에 가려지며, 깜빡인다. 햇빛에 잠깐 속기도 한다. [가정]
    visible = rng.random(N) < 0.8
    seen = (kw > 20) & visible & (rng.random((seconds, N)) < 0.9 * np.exp(-air[:, :, SMOKE] / 6))
    flash = np.zeros((seconds, N), dtype=bool)
    for i in range(N):
        for start in np.flatnonzero(rng.random(seconds) < 1 / 7200):
            flash[start:start + rng.integers(1, 6), i] = True
    values["flame"] = seen | flash
    return values, temp


def break_sensors(events, values, seconds):
    """고장 난 센서의 값을 바꾼다. 보내지 못하는 부분(dead)을 돌려준다."""
    dead = np.zeros((seconds, N), dtype=bool)
    for event in events:
        if event.kind != "sensor_fault":
            continue
        i = ZONES.index(event.zone)
        a, b = int(event.start), int(min(event.start + event.seconds, seconds))
        gas = values["gas_raw"]
        if event.fault == "low":  # 전선이 빠짐
            gas[a:b, i] = np.maximum(gas[a:b, i] - 700, 0)
        elif event.fault == "high":  # 단락
            gas[a:b, i] = ADC_MAX - 5
        elif event.fault == "stuck":  # 같은 값만 되풀이
            gas[a:b, i] = gas[a, i]
        else:
            dead[a:b, i] = True
    return dead


def lost_messages(seconds, rng, missing_rate):
    """통신 때문에 도착하지 않는 메시지. 가끔 하나씩, 드물게 몇 초에서 몇십 초씩 이어서 빠진다."""
    lost = rng.random((seconds, N)) < missing_rate
    for i in range(N):
        for start in np.flatnonzero(rng.random(seconds) < 1 / 3600):  # 노드마다 한 시간에 한 번쯤 [가정]
            lost[start:start + rng.integers(3, 25), i] = True
    return lost


def make_building_run(run_id, events, seconds=900, seed=0, noise_scale=1, missing_rate=0.01):
    """건물 전체의 한 회차를 만든다. (센서 메시지 표, Truth)를 돌려준다. seed가 같으면 결과도 같다."""
    rng = np.random.default_rng(seed)
    history, kw = simulate_air(events, seconds, rng)
    air = history.sum(axis=1).astype(float)
    label, hazard = make_labels(events, history, kw)
    values, true_temp = read_sensors(events, air, kw, seconds, rng, noise_scale)

    silent = break_sensors(events, values, seconds) | lost_messages(seconds, rng, missing_rate)
    silent |= np.cumsum(true_temp > BURNOUT_C, axis=0) > 0  # 타 버린 센서는 다시 살아나지 않는다

    # 시간순으로, 같은 시각에는 A1부터 J1까지 한 줄씩 늘어놓는다.
    run = pd.DataFrame({
        "run_id": run_id,
        "node": np.tile(NODES, seconds),
        "zone": np.tile(ZONES, seconds),
        "ts": START_TS + np.repeat(np.arange(seconds), N),
        "temp": values["temp"].ravel().round(1),
        "hum": values["hum"].ravel().round(1),
        "smoke_raw": values["smoke_raw"].ravel().round().clip(0, ADC_MAX).astype(int),
        "gas_raw": values["gas_raw"].ravel().round().clip(0, ADC_MAX).astype(int),
        "flame": values["flame"].ravel().astype(int),
        "label": label.ravel(),
    })
    truth = Truth(air=air, burning=kw > 5, hazard=hazard, events=events)
    return run[~silent.ravel()].reset_index(drop=True), truth


def make_events(situation, zone, rng, start=120, fault=None):
    """상황 이름을 사건 목록으로 바꾼다. 세기, 속도, 길이는 회차마다 다르다."""
    if situation == "normal":
        return []
    if situation == "fire_cooking":
        cook = make_events("cooking_smoke", "I", rng, start=max(start - 60, 0))
        return cook + make_events("fire", zone, rng, start)
    if situation in ("fire", "smolder"):
        growth = rng.choice(list(GROWTH), p=[0.35, 0.45, 0.20])
        smolder_s = rng.uniform(180, 400) if situation == "smolder" else rng.choice([0, rng.uniform(20, 120)])
        # 열에 셋은 초기에 소화기로 끄고, 나머지는 소방대가 올 때까지 탄다. [가정]
        put_out = smolder_s + (rng.uniform(60, 120) if rng.random() < 0.3 else rng.uniform(360, 600))
        return [Event(situation, zone, start, put_out, rng.uniform(0.7, 1.3), growth, smolder_s)]
    lengths = {"alcohol": (10, 60), "gas_leak": (240, 600), "heat": (120, 420), "cold_air": (120, 420)}
    seconds = rng.uniform(*lengths.get(situation, (180, 600)))
    return [Event(situation, zone, start, seconds, rng.uniform(0.6, 1.4), fault=fault or str(rng.choice(FAULTS)))]
