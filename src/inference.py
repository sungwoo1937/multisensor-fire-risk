"""센서값을 MQTT로 받아 1초마다 판단하고, 구역별 위험도를 risk/<zone>으로 보낸다.

먼저 train_building.py로 모델을 만들어야 한다.
"""

import argparse
import json
import time
from collections import deque

import joblib
import numpy as np

from alarm import HOLD_S
from baseline import CALIBRATION_S, LiveRule
from broker import close, connect
from evaluate import DANGER
from features import FEATURES, MIN_ROWS, SENSORS, WINDOW_S, window_features
from reader import SensorReader
from safety import BASELINES_PATH, load_baselines
from train_building import BUILDING_MODEL_PATH

COLUMNS = SENSORS + ["flame"]
NAME = "inference"  # status/inference로 상태를 알린다
GAS_ANSWER_S = 60  # AI가 가스 누출이라고 이만큼(초) 계속 답하면 경보. 알코올은 이보다 빨리 끝난다
CLEARING = {"smoke_slope": -0.3, "temp_mean": 3}  # 연기가 1초에 이보다 빨리 줄고 덥지 않으면 연기가 빠지는 중
ALARM_RISK = 90  # 경보가 울리면 위험도를 적어도 이만큼으로 올린다


def ask_trees(model, features):
    """모델의 모든 결정 나무에 묻고 답을 평균 낸다.

    model.predict_proba와 답이 같다. 한 줄씩 판단할 때는 나무마다 붙는 준비 작업을 건너뛰어 훨씬 빠르다.
    """
    row = np.array([[features[name] for name in FEATURES]], dtype=np.float32)
    return np.mean([tree.predict_proba(row, check_input=False)[0] for tree in model.estimators_], axis=0)


class NodeMonitor:
    """노드 하나의 최근 값을 기억하면서, 새 값이 올 때마다 상황을 판단한다."""

    def __init__(self, model, baseline=None):
        self.model = model
        self.rule = LiveRule(baseline)
        self.reset()

    def reset(self):
        self.recent = deque()  # 최근 30초의 (시각, 값)
        self.last_not_fire = None  # AI가 마지막으로 화재가 아니라고 답한 시각
        self.last_not_gas = None  # AI가 마지막으로 가스 누출이 아니라고 답한 시각
        self.fire_on = False  # AI의 화재 경보가 울리는 중인지
        self.clearing = False  # 연기가 빠지는 중인지
        self.ai_error = None  # AI가 판단에 실패했다면 그 이유

    def update(self, message):
        """센서 메시지 하나를 받아 판단한 결과를 돌려준다. 아직 판단할 수 없으면 None이다."""
        previous_t = self.rule.t
        rule = self.rule.update(message)
        t = self.rule.t
        if t == previous_t:  # 규칙 쪽에서 버린 메시지
            return None
        if t < previous_t:  # 센서가 다시 시작됐다
            self.reset()

        self.recent.append((t, np.array([message[name] for name in COLUMNS], dtype=float)))
        while self.recent[0][0] <= t - WINDOW_S:
            self.recent.popleft()

        if rule is None:  # 기준선을 재는 중
            return None
        return self.judge(t, rule["fire"], rule["gas"])

    def judge(self, t, rule_alarm, gas_alarm):
        """규칙과 AI의 판단을 합쳐 위험도를 구한다. AI가 실패하면 규칙만으로 판단한다."""
        label, confidence, risk, ai_alarm = "unknown", 0.0, 0.0, False
        self.ai_error = None
        if len(self.recent) >= MIN_ROWS:
            try:
                label, confidence, risk = self.ask_model()
            except Exception as error:  # AI가 어떤 이유로 실패해도 규칙 경보는 계속되어야 한다
                self.ai_error = repr(error)
        if label == "unknown":
            self.last_not_fire = self.last_not_gas = t  # AI의 답이 없는 시간은 넣지 않는다
            if not (rule_alarm or gas_alarm):
                return None  # AI도 규칙도 말할 것이 없으면 "안전"이라고 하지 않고 아무것도 보내지 않는다
        else:
            if self.last_not_fire is None:
                self.last_not_fire = self.last_not_gas = t - 1
            # 새로 난 불은 연기가 늘면서 시작한다. 연기가 빠지는 중이면 새 화재 경보를 시작하지 않는다.
            if label != "fire" or (self.clearing and not self.fire_on):
                self.last_not_fire = t
            if label != "gas_leak":
                self.last_not_gas = t
            self.fire_on = t - self.last_not_fire >= HOLD_S
            ai_alarm = self.fire_on or t - self.last_not_gas >= GAS_ANSWER_S

        if rule_alarm or gas_alarm or ai_alarm:
            risk = max(risk, ALARM_RISK)
        return {"risk": round(risk), "label": label, "confidence": round(confidence, 2),
                "rule_alarm": rule_alarm, "gas_alarm": gas_alarm, "ai_alarm": bool(ai_alarm)}

    def ask(self, features):
        """특징을 모델에 넣어 상황별 확률을 구한다."""
        return ask_trees(self.model, features)

    def look(self):
        """최근 30초의 특징을 구하고, 연기가 빠지는 중인지 본다."""
        ts = np.array([t for t, _ in self.recent])
        window = np.array([values for _, values in self.recent])
        rise = window[:, :len(SENSORS)] - self.rule.baseline[:len(SENSORS)]
        self.window = ts, np.column_stack([rise, window[:, -1]])  # 특징 대신 값 자체를 보는 모델(cnn.py)이 쓴다
        features = window_features(ts, rise, flame=window[:, -1])
        self.clearing = (features["smoke_raw_slope"] < CLEARING["smoke_slope"]
                         and features["temp_mean"] < CLEARING["temp_mean"] and not features["flame_max"])
        return features

    def ask_model(self):
        """최근 30초의 특징을 모델에 넣어 (상황, 확신도, 위험도)를 구한다."""
        chances = dict(zip(self.model.classes_, self.ask(self.look())))
        label = max(chances, key=chances.get)
        return label, chances[label], 100 * sum(chances[name] for name in DANGER)


def main():
    parser = argparse.ArgumentParser(description="센서값을 받아 구역별 위험도를 보낸다.")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    parser.add_argument("--baselines", default=str(BASELINES_PATH), help="safety.py가 기준선을 저장한 파일. 빈 값이면 쓰지 않는다")
    args = parser.parse_args()

    if not BUILDING_MODEL_PATH.exists():
        raise SystemExit("모델이 없습니다. 먼저 python src/train_building.py를 실행하세요.")
    model = joblib.load(BUILDING_MODEL_PATH)

    baselines = load_baselines(args.baselines) if args.baselines else {}
    reader = SensorReader()
    monitors = {}  # 노드 이름 -> NodeMonitor
    shown = {}  # 구역 -> 마지막으로 화면에 보여 준 상태
    ai_errors = {}  # 노드 -> 마지막 AI 오류

    def on_message(client, userdata, mqtt_message):
        try:
            message = reader.read(mqtt_message.topic, mqtt_message.payload)
            node = message["node"]
            monitor = monitors.setdefault(node, NodeMonitor(model, baselines.get(node)))
            result = monitor.update(message)
        except (ValueError, KeyError, TypeError) as error:
            print(f"형식이 잘못된 메시지를 건너뜁니다: {mqtt_message.topic} ({error!r})", flush=True)
            return
        if monitor.ai_error != ai_errors.get(message["node"]):
            ai_errors[message["node"]] = monitor.ai_error
            print(f"{message['node']}: " + (f"AI가 실패해 규칙만 씁니다. {monitor.ai_error}" if monitor.ai_error
                                             else "AI가 다시 판단합니다."), flush=True)
        if result is None:
            return

        zone = message["zone"]
        client.publish(f"risk/{zone}", json.dumps({"zone": zone, "ts": message["ts"], **result}))

        # 답이나 경보가 바뀔 때만 화면에 보여 준다.
        state = (result["label"], result["rule_alarm"], result["gas_alarm"], result["ai_alarm"])
        if shown.get(zone) != state:
            shown[zone] = state
            alarms = [name for name, on in [("화재 규칙", state[1]), ("가스 규칙", state[2]), ("AI", state[3])] if on]
            print(f"{monitor.rule.t:4.0f}초  구역 {zone}: {result['label']:<13} 위험도 {result['risk']:3d}"
                  f"  확신도 {result['confidence']:.2f}  경보: {', '.join(alarms) or '없음'}", flush=True)

    client = connect(args.host, args.port, topic="sensors/+/+", on_message=on_message, name=NAME)
    print(f"센서값을 기다립니다. 노드마다 처음 {CALIBRATION_S}초는 기준선을 잽니다. 멈추려면 Ctrl + C", flush=True)
    try:
        while True:  # 메시지는 뒤에서 처리되므로 여기서는 기다리기만 한다
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n추론을 멈췄습니다.")
    finally:
        close(client, NAME)


if __name__ == "__main__":
    main()
