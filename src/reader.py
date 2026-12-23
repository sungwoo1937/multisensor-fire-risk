"""센서 메시지를 확인해서, 믿을 수 있는 것만 규칙과 AI에 넘긴다. safety.py와 inference.py가 함께 쓴다.

메시지 하나가 깨졌다고 그 구역의 경보가 멈추면 안 된다.
온도 센서(DHT22)는 가끔 읽기에 실패하므로, 온도와 습도가 null이면 마지막 값을 대신 써서 연기는 계속 판단한다.
"""

import json
import math

from floor_plan import ZONES

# 센서가 낼 수 있는 값의 범위. 벗어나면 통신 중에 깨졌거나 센서가 아닌 곳에서 온 값이다.
LIMITS = {"temp": (-40, 125), "hum": (0, 100), "smoke_raw": (0, 4095), "gas_raw": (0, 4095), "flame": (0, 1)}
DHT = {"temp": 24.0, "hum": 40.0}  # 한 번도 읽지 못했을 때 대신 쓰는 평범한 값


def is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class SensorReader:
    """MQTT 메시지를 확인하고, 읽지 못한 온도와 습도를 채운다."""

    def __init__(self):
        self.last = {}  # (노드, 센서) -> (마지막으로 읽은 시각, 값)

    def read(self, topic, payload):
        """확인한 메시지를 돌려준다. 믿을 수 없으면 ValueError를 낸다.

        dht_lost_s: 온도나 습도를 읽지 못한 채로 지난 시간(초)
        """
        raw = json.loads(payload)
        if not isinstance(raw, dict):
            raise ValueError("메시지가 사전 모양이 아님")
        _, zone, node = topic.split("/")
        if raw.get("zone") != zone or raw.get("node") != node:
            raise ValueError("토픽과 메시지의 구역이나 노드가 다름")
        if zone not in ZONES or not node.startswith(zone) or not node[len(zone):].isdigit():
            raise ValueError("평면도에 없는 구역이나 노드")
        ts = raw.get("ts")
        if not is_number(ts):
            raise ValueError("시각이 숫자가 아님")

        message = {"node": node, "zone": zone, "ts": ts}
        for name, (low, high) in LIMITS.items():
            value = raw.get(name)
            if value is None and name in DHT:
                continue
            if not is_number(value) or not low <= value <= high:
                raise ValueError(f"{name} 값이 이상함")
            message[name] = value

        lost_s = 0
        for name, usual in DHT.items():
            if name in message:
                self.last[node, name] = (ts, message[name])
            else:
                since, message[name] = self.last.setdefault((node, name), (ts, usual))
                lost_s = max(lost_s, ts - since)
        message["dht_lost_s"] = lost_s
        return message
