"""필요한 프로그램을 모두 켜고 시나리오 하나를 처음부터 끝까지 재생한다.

MQTT 브로커는 먼저 켜 두어야 한다(README 참고).
예: python src/demo.py --situation fire --zone A
"""

import argparse
import json
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

from broker import connect
from building import FAULTS, LIVE_SITUATIONS
from floor_plan import ZONES

SRC = Path(__file__).resolve().parent
READY_TIMEOUT_S = 30


def start(name, *options):
    """src 안의 프로그램 하나를 따로 켠다."""
    # start_new_session: Ctrl + C가 여기에만 전달되게 해서, 끄는 순서를 이 프로그램이 정한다.
    return subprocess.Popen([sys.executable, str(SRC / f"{name}.py"), *options],
                            stdout=subprocess.DEVNULL, start_new_session=True)


def wait_until_ready(online, programs):
    """모든 프로그램이 online이라고 알릴 때까지 기다린다."""
    deadline = time.monotonic() + READY_TIMEOUT_S
    while not online.issuperset(programs):
        stopped = [name for name, process in programs.items() if process.poll() is not None]
        if stopped or time.monotonic() > deadline:
            missing = stopped or sorted(set(programs) - online)
            raise SystemExit(f"켜지지 않은 프로그램: {', '.join(missing)}. 위의 안내를 확인하세요.")
        time.sleep(0.2)


def main():
    parser = argparse.ArgumentParser(description="화재 데모를 재생한다.")
    parser.add_argument("--situation", choices=LIVE_SITUATIONS, default="fire")
    parser.add_argument("--zone", choices=ZONES, default="A")
    parser.add_argument("--speed", type=float, default=10, help="몇 배 빠르게 재생할지 (10 이하 추천)")
    parser.add_argument("--seed", type=int, default=20008, help="바꾸면 불의 세기와 속도, 문의 상태가 달라진다")
    parser.add_argument("--fault", choices=FAULTS, default="low", help="sensor_fault에서 고장의 종류")
    parser.add_argument("--no-browser", action="store_true", help="브라우저를 자동으로 열지 않는다")
    args = parser.parse_args()

    # 터미널을 닫거나 다른 프로그램이 끌 때(SIGTERM)도 Ctrl + C와 똑같이 정리한다.
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    signal.signal(signal.SIGINT, signal.default_int_handler)

    started = time.time()
    online = set()

    def on_message(client, userdata, mqtt_message):
        message = json.loads(mqtt_message.payload)
        # 지난 실행에서 남은 online은 세지 않는다.
        if message["state"] == "online" and message.get("ts", 0) >= started - 1:
            online.add(message["node"])

    client = connect(topic="status/+", on_message=on_message)
    speed = ["--speed", str(args.speed)]
    programs = {}
    try:
        programs["safety"] = start("safety", *speed, "--baselines", "")  # 데모는 매번 새 건물이라 기준선을 기억하지 않는다
        programs["inference"] = start("inference", "--baselines", "")
        programs["guide"] = start("guide", *speed)
        programs["dashboard"] = start("dashboard")
        print("프로그램 4개를 켜는 중입니다.", flush=True)
        wait_until_ready(online, programs)

        print("준비 완료. 화면: http://127.0.0.1:8000", flush=True)
        if not args.no_browser:
            webbrowser.open("http://127.0.0.1:8000")
        time.sleep(3)
        print(f"구역 {args.zone}에서 {args.situation} 상황을 재생합니다. "
              f"처음 {60 / args.speed:.0f}초는 기준선을 잽니다.", flush=True)
        programs["publisher"] = start("publisher", "--situation", args.situation, "--zone", args.zone,
                                      "--seed", str(args.seed), "--fault", args.fault, "--people", *speed)
        programs["publisher"].wait()
        print("재생이 끝났습니다. 화면을 다 보았으면 Ctrl + C로 끄세요.", flush=True)
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n모두 끕니다.")
    finally:
        for process in reversed(list(programs.values())):
            process.terminate()
        for process in programs.values():
            process.wait(timeout=10)
        client.disconnect()
        client.loop_stop()


if __name__ == "__main__":
    main()
