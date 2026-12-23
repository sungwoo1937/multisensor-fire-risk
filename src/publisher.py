"""가상 센서값을 1초마다 MQTT로 보낸다. 실제 센서 보드(STM32)의 역할을 흉내 낸다.

예: python src/publisher.py --situation fire --zone B --speed 10
"""

import argparse
import json
import time

import paho.mqtt.client as mqtt

from simulator import BASELINE, RISE, SENSORS, make_run

FIELDS = ["node", "zone", "ts"] + SENSORS + ["flame"]


def make_message(row, ts):
    """표의 한 행을 (토픽, JSON 메시지)로 바꾼다.

    실제 센서는 정답을 모르므로 run_id와 label은 보내지 않는다.
    """
    message = {name: row[name] for name in FIELDS}
    message["ts"] = ts
    return f"sensors/{row['zone']}/{row['node']}", json.dumps(message)


def publish_run(client, run, speed=1):
    """회차 하나를 시간에 맞춰 보낸다. speed가 10이면 10배 빠르게 보낸다."""
    first_ts = run["ts"].min()
    now_ts = round(time.time(), 1)  # 메시지에는 지금 시각부터 1초씩 늘어나는 시각을 넣는다
    started = time.monotonic()
    situation = None

    for row in run.to_dict("records"):
        t = row["ts"] - first_ts
        wait = started + t / speed - time.monotonic()
        if wait > 0:
            time.sleep(wait)

        client.publish(*make_message(row, now_ts + t))

        # 사건 구역의 상황이 바뀔 때마다 알려 준다.
        if row["event_zone"] and row["label"] != situation:
            situation = row["label"]
            print(f"{t:4.0f}초  구역 {row['zone']}: {situation}", flush=True)


def connect(host, port):
    """브로커에 연결한다."""
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    try:
        client.connect(host, port)
    except OSError as error:
        raise SystemExit(f"MQTT 브로커({host}:{port})에 연결할 수 없습니다. "
                         f"브로커가 켜져 있는지 확인하세요. ({error})")
    client.loop_start()  # 메시지를 주고받는 일을 뒤에서 계속 처리한다
    return client


def main():
    parser = argparse.ArgumentParser(description="가상 센서값을 MQTT로 보낸다.")
    parser.add_argument("--situation", choices=list(RISE), default="fire", help="상황")
    parser.add_argument("--zone", choices=[node[0] for node in BASELINE], default="A", help="사건이 일어나는 구역")
    parser.add_argument("--speed", type=float, default=1, help="몇 배 빠르게 보낼지")
    parser.add_argument("--seed", type=int, default=20000, help="무작위 값의 시작 번호")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    args = parser.parse_args()

    run = make_run("live", args.situation, zone=args.zone, seed=args.seed)
    run["event_zone"] = run["zone"] == args.zone

    client = connect(args.host, args.port)
    print(f"구역 {args.zone}에서 {args.situation} 상황을 {args.speed:g}배 속도로 보냅니다. 멈추려면 Ctrl + C")
    try:
        publish_run(client, run, args.speed)
        print(f"메시지 {len(run)}개를 보냈습니다.")
    except KeyboardInterrupt:
        print("\n보내기를 멈췄습니다.")
    finally:
        client.disconnect()
        client.loop_stop()


if __name__ == "__main__":
    main()
