"""경로 찾기와 경로 유지를 확인한다."""

import math
import random

from floor_plan import EDGES, EXITS, POSITIONS, ZONES
from route import GRAPH, KEEP_S, RouteKeeper, find_route, route_cost
from simulator import BASELINE


def all_routes(route):
    """같은 곳을 두 번 지나지 않고 출구까지 가는 모든 길을 하나씩 나열한다."""
    if route[-1] in EXITS:
        yield route
        return
    for there in GRAPH[route[-1]]:
        if there not in route:
            yield from all_routes(route + [there])


def test_floor_plan_is_complete():
    assert set(ZONES) == {node[0] for node in BASELINE}  # 구역마다 센서가 있다
    assert set(GRAPH) == set(POSITIONS) == set(ZONES) | set(EXITS)
    for zone in ZONES:
        assert find_route(zone, {})[1] is not None
    for a, b in EDGES:  # 화면에서 통로가 가로나 세로로 곧게 그려진다
        assert (POSITIONS[a][0] == POSITIONS[b][0]) != (POSITIONS[a][1] == POSITIONS[b][1])


def test_same_cost_as_checking_every_route():
    rng = random.Random(0)
    routes = {start: list(all_routes([start])) for start in ZONES}
    for _ in range(300):
        risks = {zone: rng.randint(0, 100) for zone in ZONES}
        blocked = [zone for zone in ZONES if rng.random() < 0.25]
        for start in ZONES:
            cost, route = find_route(start, risks, blocked)
            best = min(route_cost(r, risks, blocked) for r in routes[start])
            assert cost == best or math.isclose(cost, best)
            assert (route is None) == (best == math.inf)
            if route:
                assert math.isclose(route_cost(route, risks, blocked), best)


def test_fire_in_a_changes_direction():
    assert find_route("B", {})[1] == ["B", "A", "exit1"]
    assert find_route("B", {"A": 95}, ["A"])[1] == ["B", "C", "D", "exit2"]
    # 불이 난 구역 안에 있는 사람도 나갈 수 있어야 한다.
    assert find_route("A", {"A": 95}, ["A"])[1] == ["A", "exit1"]
    assert find_route("B", {}, ["A", "D"])[1] == ["B", "C", "G", "J", "exit3"]
    assert find_route("B", {}, ["A", "D", "J"]) == (math.inf, None)


def test_dead_end_room_has_no_way_out_when_its_door_is_blocked():
    assert find_route("H", {})[1] == ["H", "D", "exit2"]
    assert find_route("H", {}, ["D"]) == (math.inf, None)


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
    assert keeper.update({"A": 80}, [], now=1 + KEEP_S) == ["B", "C", "D", "exit2"]


def test_blocked_route_moves_at_once():
    keeper = RouteKeeper("B")
    keeper.update({}, [], now=0)
    assert keeper.update({}, ["A"], now=0.1) == ["B", "C", "D", "exit2"]
    assert keeper.update({}, ["A", "D", "J"], now=0.2) is None
    assert keeper.update({}, ["D", "J"], now=0.3) == ["B", "A", "exit1"]
