"""대피하는 사람들을 흉내 낸다. 안내가 정말 도움이 되는지 확인할 때와 데모 화면에 쓴다.

사람마다 대피를 시작하는 시간, 걷는 속도, 안내를 따르는지가 다르다. 짙은 연기 속에서는 느려지고,
뜨거운 공기와 일산화탄소를 마신 양이 쌓인다. [자료]와 [가정]의 뜻은 building.py와 같다.
"""

from dataclasses import dataclass

import numpy as np

from building import GAS, HEAT, SMOKE
from floor_plan import EXITS, ZONES
from guide import Guide
from route import GRAPH, find_route

PER_ZONE = (2, 8)  # 구역마다 있는 사람 수 [가정]
DELAY_MEDIAN_S, DELAY_SPREAD = 45, 0.6  # 경보를 듣고 움직이기까지. 로그정규 모양은 [자료], 숫자는 [가정]
WALK_M_S = (0.8, 1.5)  # 걷는 속도 [가정]
FOLLOW = 0.8  # 안내를 따르는 사람의 비율. 나머지는 늘 다니던 가까운 출구로 간다 [가정]
SEE_SMOKE = 0.3  # 연기가 이만큼 짙으면(1/m) 경보가 없어도 스스로 알아챈다 [가정]
TURN_BACK_SMOKE = 3.0  # 안내를 따르지 않는 사람도 이보다 짙은 연기나 불 앞에서는 돌아선다 [가정]
THICK_SMOKE = 1.0  # 이보다 짙으면(1/m) 몇 m 앞만 보인다. 이런 곳이나 불이 난 구역에 들어간 사람을 센다 [가정]
DOOR_PER_S = 1.0  # 문 하나를 1초에 지나는 사람 수 [가정]
HARM = 0.1  # 쓰러지는 양을 1로 볼 때, 이만큼 넘게 마시면 "위험한 노출"로 센다 [가정]

CO_SOURCES = ("fire", "smolder", "gas_heater")  # 공기 속 가스를 일산화탄소로 볼 일. 알코올이나 새어 나온 가스는 아니다
INDEX = {zone: i for i, zone in enumerate(ZONES)}


@dataclass
class Person:
    place: str
    speed: float
    delay: float
    follows: bool
    going: str = None  # 걸어가는 중인 다음 장소
    left_m: float = 0.0  # 다음 장소까지 남은 거리
    dose: float = 0.0  # 쌓인 노출. 1이 되면 스스로 움직이지 못한다 [자료: ISO 13571]
    noticed: float = None  # 위험을 알게 된 시각
    started: bool = False  # 대피를 시작했는지
    stays: bool = False  # 갈 길이 없거나 안내에 따라 기다리는 중인지
    out_at: float = None
    entered_danger: bool = False  # 다른 구역에서 불이나 짙은 연기 속으로 들어갔는지
    in_fire: bool = False  # 그중 불타는 구역으로 들어갔는지

    @property
    def down(self):
        return self.dose >= 1

    @property
    def state(self):
        """화면에 보여 줄 상태."""
        if self.out_at is not None:
            return "out"
        if self.down:
            return "down"
        if not self.started:
            return "before"
        return "stay" if self.stays else "moving"


def dose_per_second(temp_rise, co_ppm):
    """1초 동안 쌓이는 노출. 일산화탄소는 35,000ppm·분, 뜨거운 공기는 온도에 따른 시간으로 1이 된다 [자료: ISO 13571]"""
    heat_minutes = 4.1e8 * max(20 + temp_rise, 1) ** -3.61
    hot = 1 / heat_minutes if temp_rise > 20 else 0
    return (co_ppm / 35000 + hot) / 60


def make_guidance(messages, guide=None):
    """메시지를 안내 프로그램에 넣어 매초의 (구역별 길, 구역별 할 일, 대피 방송)을 만든다."""
    guide = guide or Guide()
    result = []
    for t, now in enumerate(messages):
        for topic, message in now:
            guide.on_message(topic, message, t)
        routes, _ = guide.update(t)
        result.append((routes, dict(guide.advice), guide.evacuate))
    return result


def make_people(rng):
    return [Person(zone, rng.uniform(*WALK_M_S), rng.lognormal(np.log(DELAY_MEDIAN_S), DELAY_SPREAD), rng.random() < FOLLOW)
            for zone in ZONES for _ in range(rng.integers(*PER_ZONE, endpoint=True))]


def choose_next(person, routes, advice, dangerous):
    """다음에 갈 곳을 고른다. 기다려야 하면 None이다."""
    if person.follows:
        if advice[person.place] == "stay":
            return None
        route = routes[person.place]
    else:
        ahead = {zone for zone in dangerous if zone != person.place}
        route = find_route(person.place, {}, ahead)[1]
    return route[1] if route else None


class Crowd:
    """건물 안의 사람들. step을 부를 때마다 1초씩 움직인다. 시험과 데모가 함께 쓴다."""

    def __init__(self, truth, seed, slower=1):
        self.truth = truth
        self.rng = np.random.default_rng(seed)
        self.people = make_people(self.rng)
        for person in self.people:
            person.delay *= slower
        self.has_co = any(event.kind in CO_SOURCES for event in truth.events)

    def step(self, t, routes, advice, evacuate):
        """t초의 공기와 안내(구역별 길, 구역별 할 일, 대피 방송)를 보고 모두 1초 움직인다."""
        air, burning = self.truth.air[t], self.truth.burning[t]
        dangerous = {zone for zone, i in INDEX.items() if air[i, SMOKE] > TURN_BACK_SMOKE or burning[i]}
        passed = {}  # 통로 -> 이번 1초에 들어간 사람 수
        for person in self.people:
            if person.out_at is not None:
                continue
            i = INDEX[person.place]
            person.dose += dose_per_second(air[i, HEAT], air[i, GAS] if self.has_co else 0)
            if person.down:
                continue

            sees = air[i, SMOKE] > SEE_SMOKE or burning[i]
            if person.noticed is None and (evacuate or sees):
                person.noticed = t
                if sees:  # 눈앞의 불이나 연기를 보면 훨씬 빨리 움직인다
                    person.delay = min(person.delay, self.rng.uniform(5, 25))
            elif sees:
                person.delay = min(person.delay, 25)
            if person.noticed is None or t - person.noticed < person.delay:
                continue

            person.started = True
            if person.going is None:
                there = choose_next(person, routes, advice, dangerous)
                person.stays = there is None
                gate = (person.place, there)
                if there is None or passed.get(gate, 0) >= DOOR_PER_S:
                    continue  # 기다리거나, 문 앞에 줄을 선다
                passed[gate] = passed.get(gate, 0) + 1
                person.going, person.left_m = there, GRAPH[person.place][there]

            # 연기가 짙을수록 느려진다. 느려진다는 것은 [자료], 정도는 [가정]
            person.left_m -= person.speed * max(0.25, 1 - 0.15 * air[i, SMOKE])
            if person.left_m <= 0:
                if person.going in EXITS:
                    person.out_at = t
                else:
                    person.place = person.going
                    j = INDEX[person.place]
                    person.entered_danger |= bool(air[j, SMOKE] > THICK_SMOKE or burning[j])
                    person.in_fire |= bool(burning[j])
                person.going = None


def simulate_people(truth, guidance, seed, slower=1):
    """회차가 끝날 때까지 1초씩 움직인 뒤 사람 목록을 돌려준다.

    slower가 4면 모두 네 배 늦게 움직이기 시작한다(자고 있거나 경보를 믿지 않는 경우).
    """
    crowd = Crowd(truth, seed, slower)
    for t, (routes, advice, evacuate) in enumerate(guidance):
        crowd.step(t, routes, advice, evacuate)
    return crowd.people


def summarize(people, start):
    """한 회차의 결과를 숫자로 요약한다. start는 위험이 시작된 시각이다."""
    out = [person.out_at - start for person in people if person.out_at is not None]
    return {"people": len(people), "out": len(out),
            "down": sum(person.down for person in people),
            "entered": sum(person.entered_danger for person in people),
            "in_fire": sum(person.in_fire for person in people),
            "harmed": sum(person.dose >= HARM for person in people),
            "seconds": out}
