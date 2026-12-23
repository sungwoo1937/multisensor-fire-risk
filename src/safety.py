"""AI와 상관없이 따로 동작하는 안전망. 추론 서비스가 멈춰도 계속 돌아간다.

- 규칙 경보(화재, 가스 누출)를 판단해 alarm/<zone>으로 보낸다.
- 센서값이 평소 범위를 벗어나면 같은 메시지의 unusual에 적는다. 경보가 아니라 확인하라는 뜻이다.
- 센서값이 오래 오지 않으면 status/<node>로 알린다.
AI 모델을 쓰지 않으므로 모델 파일이 없거나 망가져도 켤 수 있다.
"""

import argparse
import json
import time

from baseline import LiveRule, RangeWatch
from broker import close, connect, send_status

NAME = "safety"  # status/safety로 상태를 알린다
SILENT_S = 10  # 값이 이만큼(초) 오지 않으면 센서가 끊긴 것으로 본다. 다시 오면 곧바로 연결된 것으로 바꾼다


class SafetyNet:
    """모든 노드의 규칙 경보와 연결 상태를 지켜본다."""

    def __init__(self):
        self.rules = {}  # 노드 -> LiveRule
        self.watches = {}  # 노드 -> RangeWatch
        self.unusual = {}  # 노드 -> 평소와 다른 센서. 예: {"gas_raw": "low"}
        self.zones = {}  # 노드 -> 구역
        self.alarms = {}  # 노드 -> LiveRule의 판단. 예: {"fire": True, "gas": False}
        self.last_seen = {}  # 노드 -> 마지막 값이 도착한 때
        self.offline = set()

    def update(self, message, now):
        """새 값을 받고 (다시 연결됐는지, 구역 경보가 바뀌었는지)를 돌려준다."""
        node, zone = message["node"], message["zone"]
        rule = self.rules.setdefault(node, LiveRule())
        before, previous_t = self.zone_alarm(zone), rule.t
        alarm = rule.update(message)

        if rule.t < previous_t:  # 센서가 다시 시작돼 기준선을 다시 잰다
            self.watches.pop(node, None)
        if rule.t != previous_t:  # 늦거나 중복된 메시지는 세지 않는다
            watch = self.watches.setdefault(node, RangeWatch())
            self.unusual[node] = watch.update(rule.t, message, rule.baseline)

        first_time = node not in self.last_seen
        self.zones[node] = zone
        self.last_seen[node] = now
        connected = first_time or node in self.offline
        self.offline.discard(node)

        # 센서가 끊기거나 기준선을 다시 재는 동안에는 판단이 없으므로, 울리던 경보를 그대로 둔다.
        if alarm is not None:
            self.alarms[node] = alarm
        return connected, self.zone_alarm(zone) != before

    def zone_alarm(self, zone):
        """구역에서 울리는 경보의 종류를 돌려준다. 예: ["fire", "gas"]. 없으면 빈 목록이다."""
        kinds = {kind for node, alarm in list(self.alarms.items()) if self.zones[node] == zone
                 for kind, on in alarm.items() if on}
        return sorted(kinds)

    def zone_unusual(self, zone):
        """구역에서 평소와 다른 센서와 방향을 돌려준다."""
        return {name: direction for node, unusual in list(self.unusual.items()) if self.zones[node] == zone
                for name, direction in unusual.items()}

    def judged_zones(self):
        """기준선을 다 재서 경보를 판단할 수 있는 구역들."""
        return sorted({self.zones[node] for node in list(self.alarms)})

    def find_silent(self, now):
        """새로 끊긴 노드의 목록을 돌려준다."""
        silent = [node for node, seen in list(self.last_seen.items())
                  if now - seen >= SILENT_S and node not in self.offline]
        self.offline.update(silent)
        return silent


def send_alarm(client, zone, kinds, unusual):
    message = json.dumps({"zone": zone, "ts": round(time.time(), 1), "alarm": bool(kinds), "kinds": kinds,
                          "unusual": unusual})
    client.publish(f"alarm/{zone}", message, retain=True)


def main():
    parser = argparse.ArgumentParser(description="AI 없이 규칙 경보와 센서 끊김을 지켜본다.")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--speed", type=float, default=1, help="publisher.py의 --speed와 같은 값을 준다")
    args = parser.parse_args()
    net = SafetyNet()

    def clock():
        """센서값을 10배 빠르게 보내면 이 시계도 10배 빠르게 간다."""
        return time.monotonic() * args.speed

    def on_message(client, userdata, mqtt_message):
        try:
            message = json.loads(mqtt_message.payload)
            connected, changed = net.update(message, clock())
        except (ValueError, KeyError, TypeError) as error:
            print(f"형식이 잘못된 메시지를 건너뜁니다: {mqtt_message.topic} ({error!r})", flush=True)
            return
        node, zone = message["node"], message["zone"]
        if connected:
            send_status(client, node, "online")
            print(f"{node}: 연결됨", flush=True)
        if changed:
            kinds = net.zone_alarm(zone)
            send_alarm(client, zone, kinds, net.zone_unusual(zone))
            names = [{"fire": "화재", "gas": "가스 누출"}[kind] for kind in kinds]
            print(f"{net.rules[node].t:4.0f}초  구역 {zone}: 규칙 경보 {', '.join(names) or '꺼짐'}", flush=True)

    client = connect(args.host, args.port, topic="sensors/+/+", on_message=on_message, name=NAME)
    print("규칙 경보와 센서 연결을 지켜봅니다. 멈추려면 Ctrl + C", flush=True)
    try:
        while True:
            time.sleep(1)
            # 바뀌지 않아도 매초 다시 보낸다. 브로커가 다시 시작되거나 늦게 접속한 쪽도 경보를 알 수 있다.
            for zone in net.judged_zones():
                send_alarm(client, zone, net.zone_alarm(zone), net.zone_unusual(zone))
            for node in net.find_silent(clock()):
                send_status(client, node, "offline")
                print(f"{node}: {SILENT_S}초 동안 값이 없음. 센서를 확인하세요.", flush=True)
    except KeyboardInterrupt:
        print("\n안전망을 멈췄습니다.")
    finally:
        close(client, NAME)


if __name__ == "__main__":
    main()
