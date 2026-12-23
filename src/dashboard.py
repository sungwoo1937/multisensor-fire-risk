"""MQTT 메시지를 모아 웹 화면에 보여 주는 서버. 켠 뒤 http://127.0.0.1:8000 을 연다.

화면(web/)은 0.5초마다 /state를 읽어 다시 그린다. 구역의 상태는 여기서 정하고 화면은 그리기만 한다.
"""

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from broker import close, connect
from floor_plan import EDGES, EXITS, POSITIONS, ZONE_NAMES, ZONES

NAME = "dashboard"
WEB_DIR = Path(__file__).resolve().parent.parent / "web"
# 이 목록에 있는 파일만 내보낸다.
PAGES = {
    "/": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}

STALE_S = 5  # 이만큼(실제 시간) 새 메시지가 없으면 지금의 값으로 보지 않는다
CAUTION_RISK = 30  # 위험도가 이 이상이면 주의
DANGER_RISK = 90  # 위험도가 이 이상이거나 경보가 울리면 위험
PROGRAMS = ["inference", "safety", "guide"]


def need_rescue(message, evacuate):
    """구조하러 가야 하는 사람 수를 구역별로 센다.

    쓰러졌거나, 대피 중에 나가지 못하고 기다리는 사람이다. 재생이 끝났을 때 아직 안에 있는 사람도 모두 센다.
    """
    counts = {}
    for person in message["people"]:
        inside = person["state"] != "out" if message["done"] else person["state"] == "stay"
        if person["state"] == "down" or (evacuate and inside):
            counts[person["place"]] = counts.get(person["place"], 0) + 1
    return counts


class Board:
    """마지막으로 받은 메시지들을 기억하고, 화면에 보여 줄 상태를 만든다."""

    def __init__(self):
        self.risks = {}  # 구역 -> (메시지, 도착한 때)
        self.alarms = {}  # 구역 -> 안전망이 알린 경보 종류
        self.unusual = {}  # 구역 -> (평소와 다른 센서, 도착한 때)
        self.routes = {}  # 구역 -> (메시지, 도착한 때)
        self.states = {}  # 노드나 프로그램 -> "online" 또는 "offline"
        self.people = ({}, None)  # 데모에서 움직이는 사람들 (메시지, 도착한 때)

    def on_message(self, topic, message, now, retained=False):
        """메시지를 기억한다. retained는 접속할 때 브로커가 보내 준 옛 메시지라는 뜻이다."""
        kind, name = topic.split("/")
        # 지난 실행에서 남은 경보와 경로는 버린다. 둘 다 매초 다시 오므로 놓치지 않는다.
        if retained and kind in ("alarm", "route") and time.time() - message["ts"] > STALE_S:
            return
        if kind == "risk":
            self.risks[name] = (message, now)
        elif kind == "alarm":
            self.alarms[name] = message["kinds"]
            self.unusual[name] = (message.get("unusual", {}), now)
        elif kind == "route":
            self.routes[name] = (message, now)
        elif kind == "status":
            self.states[name] = message["state"]
        elif topic == "demo/people":
            self.people = (message, now)

    def zone_view(self, zone, now):
        """구역 하나를 화면에 어떻게 보여 줄지 정한다."""
        risk, seen = self.risks.get(zone, ({}, None))
        fresh = seen is not None and now - seen <= STALE_S

        # 추론 서비스가 멈춰도 마지막으로 울리던 경보는 지우지 않는다.
        alarms = [name for key, name in [("rule_alarm", "화재 규칙"), ("gas_alarm", "가스 규칙"), ("ai_alarm", "AI")]
                  if risk.get(key)]
        for kind, name in [("fire", "화재 규칙"), ("gas", "가스 규칙")]:
            if kind in self.alarms.get(zone, []) and name not in alarms:
                alarms.append(name)

        unusual, unusual_seen = self.unusual.get(zone, ({}, None))
        if unusual_seen is None or now - unusual_seen > STALE_S:
            unusual = {}

        lost = any(state == "offline" for node, state in self.states.items()
                   if node[0] == zone and node[1:].isdigit())
        if alarms or (fresh and risk["risk"] >= DANGER_RISK):
            level = "danger"
        elif not fresh or lost:
            level = "unknown"  # 값이 없는 것을 안전하다고 보여 주지 않는다
        elif risk["risk"] >= CAUTION_RISK:
            level = "caution"
        elif unusual:
            level = "check"  # AI와 규칙은 위험하지 않다고 하지만 센서값이 평소와 다르다
        else:
            level = "safe"

        route, route_seen = self.routes.get(zone, ({}, None))
        route_fresh = route_seen is not None and now - route_seen <= STALE_S
        blocked = route_fresh and route.get("blocked", False)
        if blocked and level in ("safe", "check"):
            level = "caution"  # 경보는 멈췄지만 사람이 확인할 때까지 지나가면 안 된다
        return {"level": level, "alarms": alarms, "unusual": unusual, "sensor_lost": lost,
                "risk": risk["risk"] if fresh else None,
                "label": risk["label"] if fresh else None,
                "route_known": route_fresh, "blocked": blocked, "evacuate": route_fresh and route.get("evacuate", False),
                "advice": route.get("advice", "go") if route_fresh else None,
                "route": route["route"] if route_fresh else None}

    def evacuating(self, now):
        """건물 전체에 대피하라고 알려야 하는지."""
        return any(message.get("evacuate") and now - seen <= STALE_S for message, seen in self.routes.values())

    def people_view(self, now):
        """데모의 사람들. 재생이 끝난 뒤에는 마지막 모습을 남겨 두고, 도중에 끊기면 지운다."""
        message, seen = self.people
        if seen is None or not (message["done"] or now - seen <= STALE_S):
            return None
        return {**message, "rescue": need_rescue(message, self.evacuating(now))}

    def view(self, now):
        return {"zones": {zone: self.zone_view(zone, now) for zone in ZONES},
                "programs": {name: self.states.get(name, "offline") for name in PROGRAMS},
                "evacuate": self.evacuating(now), "people": self.people_view(now),
                "edges": [list(edge) for edge in EDGES],
                "names": {**EXITS, **ZONE_NAMES}, "exits": list(EXITS), "positions": POSITIONS}


def make_handler(board, on_reset=lambda: None):
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/state":
                body, kind = json.dumps(board.view(time.monotonic())).encode(), "application/json"
            elif self.path in PAGES:
                name, kind = PAGES[self.path]
                body = (WEB_DIR / name).read_bytes()
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", f"{kind}; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            # 다른 웹사이트가 몰래 누르지 못하도록, 우리 화면만 붙일 수 있는 머리말과 주소를 확인한다.
            host = self.headers.get("Host", "").split(":")[0]
            if self.path != "/reset" or self.headers.get("X-Reset") != "1" or host not in ("127.0.0.1", "localhost"):
                self.send_error(403)
                return
            on_reset()
            self.send_response(204)
            self.end_headers()

        def log_message(self, *args):
            pass  # 0.5초마다 오는 요청을 화면에 찍지 않는다

    return Handler


def main():
    parser = argparse.ArgumentParser(description="대시보드 서버를 켠다.")
    parser.add_argument("--host", default="localhost", help="MQTT 브로커 주소")
    parser.add_argument("--port", type=int, default=1883, help="MQTT 브로커 포트")
    parser.add_argument("--web-port", type=int, default=8000)
    args = parser.parse_args()
    board = Board()

    def on_message(client, userdata, mqtt_message):
        try:
            board.on_message(mqtt_message.topic, json.loads(mqtt_message.payload),
                             time.monotonic(), mqtt_message.retain)
        except (ValueError, KeyError, TypeError) as error:
            print(f"형식이 잘못된 메시지를 건너뜁니다: {mqtt_message.topic} ({error!r})", flush=True)

    def on_reset():
        client.publish("control/reset", json.dumps({"ts": round(time.time(), 1)}), qos=1)

    try:
        # 127.0.0.1: 이 컴퓨터에서만 볼 수 있다.
        server = ThreadingHTTPServer(("127.0.0.1", args.web_port), make_handler(board, on_reset))
    except OSError as error:
        raise SystemExit(f"{args.web_port}번 포트를 쓸 수 없습니다. --web-port로 바꿔 보세요. ({error})")
    client = connect(args.host, args.port, topic=["risk/+", "alarm/+", "status/+", "route/+", "demo/people"],
                     on_message=on_message, name=NAME)
    print(f"대시보드: http://127.0.0.1:{args.web_port}  멈추려면 Ctrl + C", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n대시보드를 멈췄습니다.")
    finally:
        server.server_close()
        close(client, NAME)


if __name__ == "__main__":
    main()
