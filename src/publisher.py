"""가상 센서값을 1초마다 MQTT로 보낸다. 실제 센서 보드(STM32)의 역할을 흉내 낸다.

--people을 주면 건물 안의 사람들도 움직인다. 사람들은 guide.py가 보낸 안내를 보고 대피한다.

예: python src/publisher.py --situation fire --zone B --speed 10
"""

import argparse
import json
import time

import numpy as np

from broker import close, connect
from building import LIVE_SITUATIONS, FAULTS, ZONES, make_building_run, make_events
from people import Crowd
from route import GRAPH, find_route
from simulator import SENSORS

FIELDS = ["node", "zone", "ts"] + SENSORS + ["flame"]


def make_message(row, ts):
    """표의 한 행을 (토픽, JSON 메시지)로 바꾼다.

    실제 센서는 정답을 모르므로 run_id와 label은 보내지 않는다.
    """
    message = {name: row[name] for name in FIELDS}
    message["ts"] = ts
    return f"sensors/{row['zone']}/{row['node']}", json.dumps(message)


class Signs:
    """건물 안의 사람들이 보는 안내. route/<zone> 메시지를 받아 기억한다."""

    def __init__(self):
        # 안내가 아직 없으면 늘 다니던 가장 가까운 출구로 간다.
        self.routes = {zone: find_route(zone, {})[1] for zone in ZONES}
        self.advice = {zone: "go" for zone in ZONES}
        self.evacuate = False

    def on_message(self, client, userdata, mqtt_message):
        message = json.loads(mqtt_message.payload)
        if time.time() - message["ts"] > 5:  # 브로커에 남아 있던 지난 실행의 안내
            return
        self.routes[message["zone"]] = message["route"]
        self.advice[message["zone"]] = message["advice"]
        self.evacuate = message["evacuate"]


def people_message(crowd, t, speed, done=False):
    """화면에 그릴 사람들의 위치. 데모에만 있는 값이고, 실제 시스템은 사람의 위치를 알지 못한다."""
    people = []
    for person in crowd.people:
        ratio = 1 - person.left_m / GRAPH[person.place][person.going] if person.going else 0
        people.append({"place": person.place, "going": person.going, "ratio": round(max(ratio, 0), 2), "state": person.state})
    return json.dumps({"ts": round(time.time(), 1), "t": int(t), "speed": speed, "done": done, "people": people,
                       "entered": sum(person.entered_danger for person in crowd.people)})


def publish_run(client, run, speed=1, on_second=None):
    """회차 하나를 시간에 맞춰 보낸다. speed가 10이면 10배 빠르게 보낸다. 1초마다 on_second(지난 초)를 부른다."""
    first_ts = run["ts"].min()
    now_ts = round(time.time(), 1)  # 메시지에는 지금 시각부터 1초씩 늘어나는 시각을 넣는다
    started = time.monotonic()
    situations = {}  # 구역 -> 지금 상황
    second = -1

    for row in run.to_dict("records"):
        t = row["ts"] - first_ts
        wait = started + t / speed - time.monotonic()
        if wait > 0:
            time.sleep(wait)

        while on_second and second < int(t):
            second += 1
            on_second(second)
        client.publish(*make_message(row, now_ts + t))

        # 구역의 상황이 바뀔 때마다 알려 준다.
        if row["label"] != situations.get(row["zone"], "normal"):
            situations[row["zone"]] = row["label"]
            print(f"{t:4.0f}초  구역 {row['zone']}: {row['label']}", flush=True)


def main():
    parser = argparse.ArgumentParser(description="가상 센서값을 MQTT로 보낸다.")
    parser.add_argument("--situation", choices=LIVE_SITUATIONS, default="fire", help="상황")
    parser.add_argument("--zone", choices=ZONES, default="A", help="사건이 시작되는 구역")
    parser.add_argument("--speed", type=float, default=1, help="몇 배 빠르게 보낼지")
    parser.add_argument("--seed", type=int, default=20008, help="무작위 값의 시작 번호. 바꾸면 세기, 속도, 문의 상태가 달라진다")
    parser.add_argument("--fault", choices=FAULTS, default="low", help="sensor_fault에서 고장의 종류")
    parser.add_argument("--minutes", type=float, default=15, help="재생할 길이(분)")
    parser.add_argument("--people", action="store_true", help="대피하는 사람들도 움직인다")
    parser.add_argument("--cut-at", type=float, help="이 시각(초)부터 사건 구역의 센서가 끊긴 것처럼 보내지 않는다")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=1883)
    args = parser.parse_args()

    events = make_events(args.situation, args.zone, np.random.default_rng(args.seed), fault=args.fault)
    run, truth = make_building_run("live", events, seconds=int(args.minutes * 60), seed=args.seed)

    if args.cut_at is not None:
        t = run["ts"] - run["ts"].min()
        run = run[~((run["zone"] == args.zone) & (t >= args.cut_at))]

    signs = Signs()
    crowd = Crowd(truth, args.seed) if args.people else None

    def move_people(t):
        crowd.step(t, signs.routes, signs.advice, signs.evacuate)
        client.publish("demo/people", people_message(crowd, t, args.speed))

    client = connect(args.host, args.port, topic="route/+" if args.people else None, on_message=signs.on_message)
    print(f"구역 {args.zone}에서 {args.situation} 상황을 {args.speed:g}배 속도로 보냅니다. 멈추려면 Ctrl + C")
    try:
        publish_run(client, run, args.speed, on_second=move_people if args.people else None)
        if args.people:
            client.publish("demo/people", people_message(crowd, args.minutes * 60, args.speed, done=True), qos=1).wait_for_publish(2)
            left = sum(person.state != "out" for person in crowd.people)
            print(f"사람 {len(crowd.people)}명 중 {len(crowd.people) - left}명이 건물 밖으로 나갔습니다.")
        print(f"메시지 {len(run)}개를 보냈습니다.")
    except KeyboardInterrupt:
        print("\n보내기를 멈췄습니다.")
    finally:
        close(client)


if __name__ == "__main__":
    main()
