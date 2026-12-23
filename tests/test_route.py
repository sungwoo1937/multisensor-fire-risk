"""경로 찾기와 경로 유지를 확인한다."""

import itertools
import math
import random

from route import EXITS, GRAPH, KEEP_S, ZONES, RouteKeeper, find_route, route_cost


def all_routes(start):
    """같은 곳을 두 번 지나지 않는 모든 길을 하나씩 나열한다."""
    others = [zone for zone in ZONES if zone != start]
    for count in range(len(others) + 1):
        for middle in itertools.permutations(others, count):
            for end in EXITS:
                route = [start, *middle, end]
                if all(b in GRAPH[a] for a, b in zip(route, route[1:])):
                    yield route


def test_same_cost_as_checking_every_route():
    rng = random.Random(0)
    for _ in range(300):
        risks = {zone: rng.randint(0, 100) for zone in ZONES}
        blocked = [zone for zone in ZONES if rng.random() < 0.25]
        for start in ZONES:
            cost, route = find_route(start, risks, blocked)
            best = min(route_cost(r, risks, blocked) for r in all_routes(start))
            assert cost == best or math.isclose(cost, best)
            assert (route is None) == (best == math.inf)
            if route:
                assert math.isclose(route_cost(route, risks, blocked), best)


def test_fire_in_a_changes_direction():
    assert find_route("B", {})[1] == ["B", "A", "exit1"]
    assert find_route("B", {"A": 95}, ["A"])[1] == ["B", "D", "exit2"]
    # 불이 난 구역 안에 있는 사람도 나갈 수 있어야 한다.
    assert find_route("A", {"A": 95}, ["A"])[1] == ["A", "exit1"]
    assert find_route("B", {}, ["A", "D"]) == (math.inf, None)


def test_short_change_does_not_move_route():
    keeper = RouteKeeper("B")
    first = keeper.update({}, [], now=0)
    for now in range(1, 40):  # 위험도가 3초 올랐다가 3초 내려가기를 되풀이한다
        assert keeper.update({"A": 80 if now % 6 < 3 else 0}, [], now) == first


def test_lasting_change_moves_route():
    keeper = RouteKeeper("B")
    first = keeper.update({}, [], now=0)
    assert keeper.update({"A": 80}, [], now=1) == first
    assert keeper.update({"A": 80}, [], now=KEEP_S) == first
    assert keeper.update({"A": 80}, [], now=1 + KEEP_S) == ["B", "D", "exit2"]


def test_blocked_route_moves_at_once():
    keeper = RouteKeeper("B")
    keeper.update({}, [], now=0)
    assert keeper.update({}, ["A"], now=0.1) == ["B", "D", "exit2"]
    assert keeper.update({}, ["A", "D"], now=0.2) is None
    assert keeper.update({}, ["D"], now=0.3) == ["B", "A", "exit1"]
