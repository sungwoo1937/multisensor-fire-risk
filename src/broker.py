"""MQTT 브로커에 연결한다. publisher.py와 inference.py가 함께 쓴다."""

import paho.mqtt.client as mqtt


def connect(host="localhost", port=1883, topic=None, on_message=None):
    """브로커에 연결한다. topic을 주면 그 토픽의 메시지가 올 때마다 on_message를 부른다."""
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.on_message = on_message

    def on_connect(client, userdata, flags, reason_code, properties):
        # 연결이 끊겼다가 다시 이어져도 구독이 유지되도록, 연결될 때마다 구독한다.
        if topic:
            client.subscribe(topic)

    client.on_connect = on_connect
    try:
        client.connect(host, port)
    except OSError as error:
        raise SystemExit(f"MQTT 브로커({host}:{port})에 연결할 수 없습니다. "
                         f"브로커가 켜져 있는지 확인하세요. ({error})")
    client.loop_start()  # 메시지를 주고받는 일을 뒤에서 계속 처리한다
    return client
