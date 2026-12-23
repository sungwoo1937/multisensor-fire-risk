"""위험도와 경보를 MQTT로 받아 구역별 대피 경로를 정하고 route/<zone>으로 보낸다.

inference.py(위험도)와 safety.py(규칙 경보, 센서 상태)를 함께 켜 두어야 한다.
"""

import argparse
import json
import time

from broker import close, connect
from floor_plan import ZONES
from route import RouteKeeper, show

NAME = "guide"  # status/guide로 상태를 알린다
BLOCK_RISK = 90  # 위험도가 이 이상으로
BLOCK_HOLD_S = 5  # 이만큼(초) 이어지면 경보가 없어도 막는다
CLEAR_S = 60  # 위험이 사라져도 이만큼은 계속 막아 둔다
MIN_CONFIDENCE = 0.5  # AI의 확신도가 이보다 낮으면 경로를 정할 때 쓰지 않는다
LOST_RISK = 50  # 센서가 끊긴 구역은 안전한지 모르므로 위험도를 적어도 이만큼으로 본다


class ZoneState:
    """구역 하나의 위험 상태. 메시지가 끊기면 마지막 상태를 그대로 유지한다."""

    def __init__(self):
        self.risk = 0
        self.alarms = {}  # 알려 준 쪽("inference", "safety") -> 경보가 울리는지
        self.lost_nodes = set()  # 값이 끊긴 센서
        self.high_since = None  # 위험도가 BLOCK_RISK 이상이 된 시각
        self.last_danger = None  # 마지막으로 막아야 했던 시각

    def on_risk(self, message, now):
        alarm = message["rule_alarm"] or message["gas_alarm"] or message["ai_alarm"]
        self.alarms["inference"] = alarm
        if not alarm and message["confidence"] < MIN_CONFIDENCE:
            return  # 확신이 없는 답으로는 길을 바꾸지 않는다
        self.risk = message["risk"]
        if self.risk < BLOCK_RISK:
            self.high_since = None
        elif self.high_since is None:
            self.high_since = now

    def on_status(self, node, state):
        if state == "offline":
            self.lost_nodes.add(node)
        else:
            self.lost_nodes.discard(node)

    def cost_risk(self):
        """길의 비용을 계산할 때 쓸 위험도."""
        return max(self.risk, LOST_RISK) if self.lost_nodes else self.risk

    def blocked(self, now):
        """지나갈 수 없는 구역인지 판단한다."""
        high = self.high_since is not None and now - self.high_since >= BLOCK_HOLD_S
        if high or any(self.alarms.values()):
            self.last_danger = now
        return self.last_danger is not None and now - self.last_danger < CLEAR_S


class Guide:
    """모든 구역의 상태를 모아 구역별 대피 경로를 정한다."""

    def __init__(self):
        self.zones = {zone: ZoneState() for zone in ZONES}
        self.keepers = {zone: RouteKeeper(zone) for zone in ZONES}

    def on_message(self, topic, message, now):
        """메시지 하나를 받아 구역의 상태를 고친다."""
        kind, name = topic.split("/")
        zone = message["node"][0] if kind == "status" and name[-1].isdigit() else name  # "A1" → "A"
        state = self.zones.get(zone)
        if state is None:  # 지도에 없는 구역이나, status/inference 같은 프로그램의 상태
            return
        if kind == "risk":
            state.on_risk(message, now)
        elif kind == "alarm":
            state.alarms["safety"] = message["alarm"]
        elif kind == "status":
            state.on_status(name, message["state"])

    def update(self, now):
        """(구역별 경로, 막힌 구역)을 돌려준다."""
        blocked = [zone for zone, state in self.zones.items() if state.blocked(now)]
        risks = {zone: state.cost_risk() for zone, state in self.zones.items()}
        routes = {zone: keeper.update(risks, blocked, now) for zone, keeper in self.keepers.items()}
        return routes, blocked


def send_route(client, zone, route):
    message = {"zone": zone, "ts": round(time.time(), 1), "route": route,
               "next": route[1] if route else None}  # next: LED가 가리킬 다음 장소
    client.publish(f"route/{zone}", json.dumps(message), retain=True)


def main():
    parser = argparse.ArgumentParser(description="구역별 대피 경로를 정해 보낸다.")
    parser.add_argument("--speed", type=float, default=1, help="publisher.py의 --speed와 같은 값을 준다")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    args = parser.parse_args()
    guide = Guide()
    started = time.monotonic()

    def clock():
        """시작한 뒤 지난 시간(초). 센서값을 10배 빠르게 보내면 이 시계도 10배 빠르게 간다."""
        return (time.monotonic() - started) * args.speed

    def on_message(client, userdata, mqtt_message):
        try:
            message = json.loads(mqtt_message.payload)
            # 접속할 때 받는 옛 경보가 지난 실행의 것이면 버린다. 안전망은 경보를 매초 다시 보낸다.
            if mqtt_message.topic.startswith("alarm/") and time.time() - message["ts"] > 5:
                return
            guide.on_message(mqtt_message.topic, message, clock())
        except (ValueError, KeyError, TypeError) as error:
            print(f"형식이 잘못된 메시지를 건너뜁니다: {mqtt_message.topic} ({error!r})", flush=True)

    client = connect(args.host, args.port, topic=["risk/+", "alarm/+", "status/+"], on_message=on_message, name=NAME)
    print("대피 경로를 안내합니다. 멈추려면 Ctrl + C", flush=True)
    shown_routes, shown_blocked, sent_at = {}, [], 0
    try:
        while True:
            routes, blocked = guide.update(clock())
            if blocked != shown_blocked:
                print(f"{clock():4.0f}초  막힌 구역: {', '.join(blocked) or '없음'}", flush=True)
            for zone, route in routes.items():
                if shown_routes.get(zone) != route or zone not in shown_routes:
                    print(f"{clock():4.0f}초  {zone}에서: {show(route)}", flush=True)

            # 바뀌면 바로 보내고, 바뀌지 않아도 매초 다시 보낸다.
            if routes != shown_routes or time.monotonic() - sent_at >= 1:
                for zone, route in routes.items():
                    send_route(client, zone, route)
                sent_at = time.monotonic()
            shown_routes, shown_blocked = routes, blocked
            time.sleep(0.1)
    except KeyboardInterrupt:
        print("\n안내를 멈췄습니다.")
    finally:
        close(client, NAME)


if __name__ == "__main__":
    main()
