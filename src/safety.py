"""AI와 상관없이 따로 동작하는 안전망. 추론 서비스가 멈춰도 계속 돌아간다.

- 규칙 경보(화재, 가스 누출)를 판단해 alarm/<zone>으로 보낸다.
- 센서값이 평소 범위를 벗어나면 같은 메시지의 unusual에 적는다. 경보가 아니라 확인하라는 뜻이다.
- 센서값이 오래 오지 않으면 status/<node>로 알린다.
AI 모델을 쓰지 않으므로 모델 파일이 없거나 망가져도 켤 수 있다.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from baseline import LiveRule, RangeWatch
from broker import close, connect, send_status
from reader import SensorReader

NAME = "safety"  # status/safety로 상태를 알린다
SILENT_S = 10  # 값이 이만큼(초) 오지 않으면 센서가 끊긴 것으로 본다. 다시 오면 곧바로 연결된 것으로 바꾼다
BASELINES_PATH = Path(__file__).resolve().parent.parent / "models" / "baselines.json"
SAVE_EVERY_S = 60  # 기준선을 파일에 저장하는 간격(초)


def load_baselines(path):
    """저장해 둔 기준선을 읽는다. 파일이 없거나 깨졌으면 빈 사전이다. 그러면 처음처럼 60초 동안 새로 잰다."""
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        baselines = {node: np.array(values, dtype=float) for node, values in saved.items()}
    except (OSError, ValueError, TypeError, AttributeError):
        return {}
    size = len(LiveRule.COLUMNS)
    return {node: values for node, values in baselines.items() if values.shape == (size,) and np.isfinite(values).all()}


def save_baselines(path, baselines):
    """다른 파일에 다 쓴 뒤 이름을 바꾼다. 쓰는 도중에 전원이 꺼져도 예전 파일이 남는다."""
    path = Path(path)
    path.parent.mkdir(exist_ok=True)
    unfinished = path.with_suffix(".tmp")
    with open(unfinished, "w", encoding="utf-8") as file:
        json.dump({node: [round(float(value), 2) for value in values] for node, values in baselines.items()}, file)
        file.flush()
        os.fsync(file.fileno())
    os.replace(unfinished, path)


class SafetyNet:
    """모든 노드의 규칙 경보와 연결 상태를 지켜본다."""

    def __init__(self, baselines=None):
        self.saved = dict(baselines or {})  # 노드 -> 전에 재 둔 기준선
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
        rule = self.rules.setdefault(node, LiveRule(self.saved.get(node)))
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

    def good_baselines(self):
        """저장할 기준선. 경보가 울리거나 평소와 다른 노드는 전에 저장한 값을 그대로 둔다."""
        for node, rule in list(self.rules.items()):
            calm = not any(self.alarms.get(node, {}).values()) and not self.unusual.get(node)
            if rule.calibrated and calm and node not in self.offline:
                self.saved[node] = rule.baseline.copy()
        return self.saved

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
    parser.add_argument("--baselines", default=str(BASELINES_PATH), help="기준선을 저장할 파일. 빈 값이면 저장하지 않는다")
    args = parser.parse_args()
    net = SafetyNet(load_baselines(args.baselines) if args.baselines else None)
    reader = SensorReader()

    def clock():
        """센서값을 10배 빠르게 보내면 이 시계도 10배 빠르게 간다."""
        return time.monotonic() * args.speed

    def on_message(client, userdata, mqtt_message):
        try:
            message = reader.read(mqtt_message.topic, mqtt_message.payload)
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
    saved_at = time.monotonic()
    try:
        while True:
            time.sleep(1)
            if args.baselines and time.monotonic() - saved_at >= SAVE_EVERY_S:
                saved_at = time.monotonic()
                try:
                    save_baselines(args.baselines, net.good_baselines())
                except OSError as error:  # 저장하지 못해도 경보는 계속해야 한다
                    print(f"기준선을 저장하지 못했습니다. ({error})", flush=True)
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
