"""센서값을 MQTT로 받아 1초마다 판단하고, 구역별 위험도를 risk/<zone>으로 보낸다.

먼저 train_varied.py로 모델을 만들어야 한다.
"""

import argparse
import json
import time
from collections import deque

import joblib
import numpy as np
import pandas as pd

from alarm import HOLD_S
from baseline import CALIBRATION_S, THRESHOLDS
from broker import connect
from features import FEATURES, SENSORS, WINDOW_S, window_features
from train_varied import VARIED_MODEL_PATH

COLUMNS = SENSORS + ["flame"]
DANGER = ["fire", "gas_leak"]  # 대피가 필요한 상황
ALARM_RISK = 90  # 경보가 울리면 위험도를 적어도 이만큼으로 올린다
MIN_ROWS = 10  # 윈도우에 값이 이보다 적으면 AI가 판단하지 않는다


class NodeMonitor:
    """노드 하나의 최근 값을 기억하면서, 새 값이 올 때마다 상황을 판단한다."""

    def __init__(self, model):
        self.model = model
        self.reset()

    def reset(self):
        """기준선부터 다시 잰다."""
        self.first_ts = None
        self.last_t = -1
        self.calibration = []  # 기준선을 재는 동안 모은 값
        self.baseline = None
        self.recent = deque()  # 최근 30초의 (시각, 값)
        self.last_not_fire = None  # AI가 마지막으로 화재가 아니라고 답한 시각

    def update(self, message):
        """센서 메시지 하나를 받아 판단한 결과를 돌려준다. 아직 판단할 수 없으면 None이다."""
        if self.first_ts is None:
            self.first_ts = message["ts"]
        t = round(message["ts"] - self.first_ts, 3)  # 첫 메시지 뒤로 지난 시간

        if t < self.last_t - WINDOW_S:  # 시각이 크게 뒤로 갔다면 센서가 다시 시작된 것이다
            self.reset()
            return self.update(message)
        if t <= self.last_t:  # 늦게 도착했거나 중복된 메시지는 버린다
            return None
        self.last_t = t

        values = np.array([message[name] for name in COLUMNS], dtype=float)
        self.recent.append((t, values))
        while self.recent[0][0] <= t - WINDOW_S:
            self.recent.popleft()

        if t < CALIBRATION_S:
            self.calibration.append(values)
            return None
        if self.baseline is None:
            if len(self.calibration) < MIN_ROWS:  # 값이 너무 적으면 기준선을 믿을 수 없다
                self.reset()
                return self.update(message)
            self.baseline = np.mean(self.calibration, axis=0)

        return self.judge(t, values)

    def judge(self, t, values):
        """규칙과 AI의 판단을 합쳐 위험도를 구한다."""
        rise = dict(zip(COLUMNS, values - self.baseline))
        rule_alarm = sum(rise[name] >= limit for name, limit in THRESHOLDS.items()) >= 2

        label, confidence, risk, ai_alarm = "unknown", 0.0, 0.0, False
        if len(self.recent) >= MIN_ROWS:
            label, confidence, risk = self.ask_model()
            if self.last_not_fire is None:
                self.last_not_fire = t - 1
            if label != "fire":
                self.last_not_fire = t
            ai_alarm = t - self.last_not_fire >= HOLD_S
        elif not rule_alarm:
            return None  # AI도 규칙도 말할 것이 없으면 "안전"이라고 하지 않고 아무것도 보내지 않는다

        if rule_alarm or ai_alarm:
            risk = max(risk, ALARM_RISK)
        return {"risk": round(risk), "label": label, "confidence": round(confidence, 2),
                "rule_alarm": bool(rule_alarm), "ai_alarm": bool(ai_alarm)}

    def ask_model(self):
        """최근 30초의 특징을 모델에 넣어 (상황, 확신도, 위험도)를 구한다."""
        ts = np.array([t for t, _ in self.recent])
        window = np.array([values for _, values in self.recent])
        rise = window[:, :len(SENSORS)] - self.baseline[:len(SENSORS)]
        features = window_features(ts, rise, flame=window[:, -1])

        chances = self.model.predict_proba(pd.DataFrame([features])[FEATURES])[0]
        chances = dict(zip(self.model.classes_, chances))
        label = max(chances, key=chances.get)
        return label, chances[label], 100 * sum(chances[name] for name in DANGER)


def main():
    parser = argparse.ArgumentParser(description="센서값을 받아 구역별 위험도를 보낸다.")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    args = parser.parse_args()

    if not VARIED_MODEL_PATH.exists():
        raise SystemExit("모델이 없습니다. 먼저 python src/train_varied.py를 실행하세요.")
    model = joblib.load(VARIED_MODEL_PATH)
    model.n_jobs = 1

    monitors = {}  # 노드 이름 -> NodeMonitor
    shown = {}  # 구역 -> 마지막으로 화면에 보여 준 상태

    def on_message(client, userdata, mqtt_message):
        try:
            message = json.loads(mqtt_message.payload)
            monitor = monitors.setdefault(message["node"], NodeMonitor(model))
            result = monitor.update(message)
        except (ValueError, KeyError, TypeError) as error:
            print(f"형식이 잘못된 메시지를 건너뜁니다: {mqtt_message.topic} ({error!r})", flush=True)
            return
        if result is None:
            return

        zone = message["zone"]
        client.publish(f"risk/{zone}", json.dumps({"zone": zone, "ts": message["ts"], **result}))

        # 답이나 경보가 바뀔 때만 화면에 보여 준다.
        state = (result["label"], result["rule_alarm"], result["ai_alarm"])
        if shown.get(zone) != state:
            shown[zone] = state
            alarms = [name for name, on in [("규칙", state[1]), ("AI", state[2])] if on]
            print(f"{monitor.last_t:4.0f}초  구역 {zone}: {result['label']:<13} 위험도 {result['risk']:3d}"
                  f"  확신도 {result['confidence']:.2f}  경보: {', '.join(alarms) or '없음'}", flush=True)

    client = connect(args.host, args.port, topic="sensors/+/+", on_message=on_message)
    print(f"센서값을 기다립니다. 노드마다 처음 {CALIBRATION_S}초는 기준선을 잽니다. 멈추려면 Ctrl + C", flush=True)
    try:
        while True:  # 메시지는 뒤에서 처리되므로 여기서는 기다리기만 한다
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n추론을 멈췄습니다.")
    finally:
        client.disconnect()
        client.loop_stop()


if __name__ == "__main__":
    main()
