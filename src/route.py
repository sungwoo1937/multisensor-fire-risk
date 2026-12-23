"""구역 지도에서 위험한 곳을 피해 출구까지 가는 길을 찾는다.

    exit1 ── A ── B
             │    │
             C ── D ── exit2

혼자 실행하면 몇 가지 상황에서 경로가 어떻게 달라지는지 보여 준다.
"""

import heapq
import math

# 이어진 두 곳과 거리(m). 실제 평면도가 정해지면 여기만 바꾸면 된다.
EDGES = {
    ("A", "exit1"): 3,
    ("A", "B"): 4,
    ("A", "C"): 5,
    ("B", "D"): 6,
    ("C", "D"): 4,
    ("D", "exit2"): 3,
}
EXITS = ["exit1", "exit2"]
ZONES = sorted({place for edge in EDGES for place in edge} - set(EXITS))

RISK_WEIGHT = 3  # 위험도가 100이면 그 구역으로 가는 거리를 4배(1 + 3)로 여긴다
KEEP_S = 5  # 더 나은 길이 이만큼(초) 이어질 때만 안내를 바꾼다
BETTER = 0.8  # 비용이 지금 길의 80% 이하일 때만 더 나은 길로 본다


def make_graph():
    """EDGES를 {구역: {이웃: 거리}} 모양으로 바꾼다. 통로는 양쪽으로 다닐 수 있다."""
    graph = {}
    for (a, b), distance in EDGES.items():
        graph.setdefault(a, {})[b] = distance
        graph.setdefault(b, {})[a] = distance
    return graph


GRAPH = make_graph()


def step_cost(here, there, risks, blocked):
    """옆 구역으로 한 칸 가는 비용. 들어갈 구역의 위험도만 본다.

    지금 있는 구역의 위험도를 넣지 않는 것은, 어차피 그곳에서 나와야 하기 때문이다.
    """
    if there in blocked:
        return math.inf
    return GRAPH[here][there] * (1 + RISK_WEIGHT * risks.get(there, 0) / 100)


def route_cost(route, risks, blocked):
    """이미 정해진 길의 비용을 더한다."""
    return sum(step_cost(here, there, risks, blocked) for here, there in zip(route, route[1:]))


def find_route(start, risks, blocked=()):
    """Dijkstra로 가장 비용이 적은 출구까지의 길을 찾는다. (비용, 길)을 돌려주고, 길이 없으면 길은 None이다."""
    waiting = [(0, [start])]  # 아직 확인하지 않은 (비용, 길). 비용이 적은 것부터 꺼낸다
    done = set()
    while waiting:
        cost, route = heapq.heappop(waiting)
        here = route[-1]
        if here in done:  # 더 적은 비용으로 이미 와 본 곳
            continue
        if here in EXITS:
            return cost, route
        done.add(here)
        for there in GRAPH[here]:
            next_cost = cost + step_cost(here, there, risks, blocked)
            if there not in done and next_cost < math.inf:
                heapq.heappush(waiting, (next_cost, route + [there]))
    return math.inf, None


class RouteKeeper:
    """구역 하나의 안내 경로를 기억하고, 꼭 필요할 때만 바꾼다(히스테리시스)."""

    def __init__(self, start):
        self.start = start
        self.route = None
        self.better_since = None  # 더 나은 길이 보이기 시작한 시각

    def update(self, risks, blocked, now):
        """지금 안내할 길을 돌려준다. 갈 수 있는 길이 없으면 None이다."""
        best_cost, best = find_route(self.start, risks, blocked)
        cost = route_cost(self.route, risks, blocked) if self.route else math.inf

        if cost == math.inf:  # 길이 막혔으면 기다리지 않고 바꾼다
            self.route = best
            self.better_since = None
        elif best != self.route and best_cost <= BETTER * cost:
            if self.better_since is None:
                self.better_since = now
            if now - self.better_since >= KEEP_S:
                self.route = best
                self.better_since = None
        else:
            self.better_since = None
        return self.route


def show(route):
    return " → ".join(route) if route else "갈 수 있는 길이 없음"


def main():
    situations = {
        "평소": ({}, []),
        "B의 위험도 60": ({"B": 60}, []),
        "A의 위험도 60": ({"A": 60}, []),
        "A에서 화재 경보": ({"A": 95}, ["A"]),
        "A와 D에서 화재 경보": ({"A": 95, "D": 95}, ["A", "D"]),
    }
    for name, (risks, blocked) in situations.items():
        print(f"\n[{name}]")
        for zone in ZONES:
            cost, route = find_route(zone, risks, blocked)
            print(f"  {zone}: {show(route)}" + (f"  (비용 {cost:.1f})" if route else ""))


if __name__ == "__main__":
    main()
