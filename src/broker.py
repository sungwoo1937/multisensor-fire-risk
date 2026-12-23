"""MQTT 브로커에 연결한다. MQTT를 쓰는 프로그램들이 함께 쓴다."""

import json
import time

import paho.mqtt.client as mqtt


def send_status(client, name, state):
    """센서 노드나 프로그램의 상태(online/offline)를 status/<name>에 보낸다."""
    message = json.dumps({"node": name, "ts": round(time.time(), 1), "state": state})
    # retain: 브로커가 마지막 상태를 기억했다가, 나중에 구독한 쪽에도 알려 준다.
    return client.publish(f"status/{name}", message, qos=1, retain=True)


def connect(host="localhost", port=1883, topic=None, on_message=None, name=None):
    """브로커에 연결한다.

    topic(하나 또는 목록)을 주면 그 토픽의 메시지가 올 때마다 on_message를 부른다.
    name을 주면 연결될 때 online을 알리고, 갑자기 죽으면 브로커가 대신 offline을 알린다.
    """
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)

    def safe_on_message(client, userdata, mqtt_message):
        """처리하지 못한 오류가 나면 메시지를 받는 일이 통째로 멈춘다. 그 메시지만 버리고 계속한다."""
        try:
            on_message(client, userdata, mqtt_message)
        except Exception as error:
            print(f"메시지를 처리하지 못해 건너뜁니다: {mqtt_message.topic} ({error!r})", flush=True)

    if on_message:
        client.on_message = safe_on_message
    if name:
        # 유언(last will): 연결이 비정상적으로 끊기면 브로커가 대신 보내 주는 메시지
        client.will_set(f"status/{name}", json.dumps({"node": name, "state": "offline"}), qos=1, retain=True)

    def on_connect(client, userdata, flags, reason_code, properties):
        # 연결이 끊겼다가 다시 이어져도 구독이 유지되도록, 연결될 때마다 구독한다.
        if topic:
            topics = [topic] if isinstance(topic, str) else topic
            client.subscribe([(one, 0) for one in topics])
        if name:
            send_status(client, name, "online")

    client.on_connect = on_connect
    try:
        client.connect(host, port)
    except OSError as error:
        raise SystemExit(f"MQTT 브로커({host}:{port})에 연결할 수 없습니다. "
                         f"브로커가 켜져 있는지 확인하세요. ({error})")
    client.loop_start()  # 메시지를 주고받는 일을 뒤에서 계속 처리한다
    return client


def close(client, name=None):
    """연결을 정상적으로 끊는다. 이때는 유언이 나가지 않으므로 offline을 직접 알린다."""
    if name and client.is_connected():
        send_status(client, name, "offline").wait_for_publish(timeout=2)
    client.disconnect()
    client.loop_stop()
