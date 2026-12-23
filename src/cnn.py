"""1D-CNN: 특징을 사람이 정하지 않고, 최근 30초의 센서값에서 모델이 직접 찾게 한다.

랜덤 포레스트는 평균, 기울기처럼 우리가 고른 특징을 본다. 1D-CNN은 짧은 필터를 시간 방향으로 밀면서
"연기가 5초 동안 이런 모양으로 변했다" 같은 무늬를 찾고, 어떤 무늬가 쓸모 있는지도 데이터에서 배운다.
이 컴퓨터에 설치할 수 있는 딥러닝 라이브러리가 없어서 numpy로 직접 구현했다.

    센서값(30초 × 5개) → 합성곱 16개 → 합성곱 32개 → 시간 방향의 평균과 최댓값 → 상황별 확률
"""

import joblib
import numpy as np
from joblib import Parallel, delayed

from baseline import CALIBRATION_S, rise_from_baseline
from features import LOWEST_RISE, MIN_ROWS, SENSORS, WINDOW_S
from train import MODEL_PATH, STEP_S
from train_building import OTHER, make_training_rows, training_jobs

CNN_MODEL_PATH = MODEL_PATH.with_name("cnn_building.joblib")
CHANNELS = SENSORS + ["flame"]
SCALE = np.array([0.5, 1.5, 30, 30, 1])  # 평소에 흔들리는 크기의 몇 배쯤. 센서마다 다른 단위를 비슷하게 맞춘다
LOWEST = np.array([LOWEST_RISE[name] for name in SENSORS] + [-np.inf])

FILTERS = (16, 32)  # 층마다 찾는 무늬의 수
WIDTH = 5  # 필터 하나가 한 번에 보는 시간(초)
BATCH = 256
STEPS = 6000
LEARNING_RATE = 0.002


def make_sequence(t, values):
    """최근 30초의 값을 1초 간격의 30줄로 맞춘다. 빠진 시각은 바로 앞의 값으로 채운다.

    t는 시각, values는 기준선에서 오른 양(온도, 습도, 연기, 가스)과 불꽃이다. 마지막 줄이 지금이다.
    """
    wanted = t[-1] - np.arange(WINDOW_S - 1, -1, -1)
    rows = np.searchsorted(t, wanted, side="right") - 1
    values = np.maximum(values[np.maximum(rows, 0)], LOWEST)
    return np.arcsinh(values / SCALE).astype(np.float32)  # arcsinh: 큰 값은 로그처럼 눌러 준다


def make_sequences(data, step=1):
    """모든 회차와 노드에서 step초마다 (30초의 값, 지금의 상황)을 만든다. features.make_windows와 같은 윈도우다."""
    data = data.reset_index(drop=True)
    rise = rise_from_baseline(data, SENSORS).to_numpy()
    start = data.groupby("run_id")["ts"].transform("min").to_numpy()
    sequences, labels = [], []
    for _, group in data.groupby(["run_id", "node"]):
        t = group["ts"].to_numpy() - start[group.index[0]]
        values = np.column_stack([rise[group.index], group["flame"]])
        label = group["label"].to_numpy()
        for end in range(len(t)):
            begin = np.searchsorted(t, t[end] - WINDOW_S, side="right")
            if t[end] < CALIBRATION_S or t[end] % step != 0 or end + 1 - begin < MIN_ROWS:
                continue
            sequences.append(make_sequence(t[begin:end + 1], values[begin:end + 1]))
            labels.append(label[end])
    return np.array(sequences), np.array(labels)


def slide(x):
    """(윈도우, 시간, 채널)에서 이어진 WIDTH초씩 잘라 한 줄로 편다."""
    pieces = np.lib.stride_tricks.sliding_window_view(x, WIDTH, axis=1)
    return pieces.reshape(len(x), pieces.shape[1], -1)


def slide_back(gradient, shape):
    """slide의 반대 방향. 잘라 쓴 조각들의 기울기를 원래 시각에 더해 준다."""
    result = np.zeros(shape, dtype=gradient.dtype)
    pieces = gradient.reshape(*gradient.shape[:2], shape[2], WIDTH)
    for i in range(WIDTH):
        result[:, i:i + pieces.shape[1]] += pieces[:, :, :, i]
    return result


class Cnn:
    """작은 1D-CNN. scikit-learn 모델처럼 classes_와 predict_proba를 쓴다."""

    def __init__(self, classes, seed=0):
        self.classes_ = np.array(classes)
        rng = np.random.default_rng(seed)
        sizes = [(len(CHANNELS) * WIDTH, FILTERS[0]), (FILTERS[0] * WIDTH, FILTERS[1]), (2 * FILTERS[1], len(classes))]
        # 층마다 가중치(W)와 더하는 값(b). 처음에는 무작위로 시작한다.
        self.weights = []
        for inputs, outputs in sizes:
            self.weights.append(rng.normal(0, np.sqrt(2 / inputs), (inputs, outputs)).astype(np.float32))
            self.weights.append(np.zeros(outputs, dtype=np.float32))

    def forward(self, x):
        """확률을 계산한다. 거꾸로 계산할 때 필요한 중간값도 함께 돌려준다."""
        W1, b1, W2, b2, W3, b3 = self.weights
        piece1 = slide(x)
        hidden1 = np.maximum(piece1 @ W1 + b1, 0)  # ReLU: 0보다 작으면 0으로
        piece2 = slide(hidden1)
        hidden2 = np.maximum(piece2 @ W2 + b2, 0)
        summary = np.concatenate([hidden2.mean(axis=1), hidden2.max(axis=1)], axis=1)
        score = summary @ W3 + b3
        score = np.exp(score - score.max(axis=1, keepdims=True))
        return score / score.sum(axis=1, keepdims=True), (piece1, hidden1, piece2, hidden2, summary)

    def predict_proba(self, x):
        return np.concatenate([self.forward(x[i:i + 4096])[0] for i in range(0, len(x), 4096)])

    def gradients(self, x, answer):
        """역전파: 틀린 만큼을 뒤에서 앞으로 나누어, 가중치마다 어느 쪽으로 고칠지 구한다."""
        W1, _, W2, _, W3, _ = self.weights
        chances, (piece1, hidden1, piece2, hidden2, summary) = self.forward(x)
        rows = np.arange(len(x))
        loss = -np.log(chances[rows, answer] + 1e-9).mean()

        d_score = chances.copy()
        d_score[rows, answer] -= 1
        d_score /= len(x)
        d_summary = d_score @ W3.T
        d_mean, d_max = np.split(d_summary, 2, axis=1)
        d_hidden2 = np.repeat(d_mean[:, None] / hidden2.shape[1], hidden2.shape[1], axis=1)
        filters = np.arange(hidden2.shape[2])
        d_hidden2[rows[:, None], hidden2.argmax(axis=1), filters] += d_max  # 최댓값은 가장 컸던 시각에만 돌려준다
        d_hidden2 = d_hidden2 * (hidden2 > 0)
        d_hidden1 = slide_back(d_hidden2 @ W2.T, hidden1.shape) * (hidden1 > 0)

        def layer(piece, d):
            return [np.tensordot(piece, d, axes=([0, 1], [0, 1])), d.sum(axis=(0, 1))]
        return loss, layer(piece1, d_hidden1) + layer(piece2, d_hidden2) + [summary.T @ d_score, d_score.sum(axis=0)]

    def fit(self, x, labels, steps=STEPS, seed=0):
        """매번 상황마다 같은 수만큼 뽑아(드문 상황도 똑같이 중요하게) 조금씩 가중치를 고친다."""
        rng = np.random.default_rng(seed)
        answer = np.searchsorted(self.classes_, labels)
        members = [np.flatnonzero(answer == k) for k in range(len(self.classes_))]
        # Adam: 최근 기울기의 평균과 크기를 기억해 고치는 폭을 알아서 조절하는 방법
        speed = [np.zeros_like(w) for w in self.weights]
        size = [np.zeros_like(w) for w in self.weights]
        for step in range(1, steps + 1):
            picked = np.concatenate([rng.choice(m, BATCH // len(members)) for m in members])
            _, gradients = self.gradients(x[picked], answer[picked])
            rate = LEARNING_RATE * (1 - step / (steps + 1))  # 뒤로 갈수록 조금씩만 고친다
            for i, g in enumerate(gradients):
                speed[i] = 0.9 * speed[i] + 0.1 * g
                size[i] = 0.999 * size[i] + 0.001 * g ** 2
                fixed_speed, fixed_size = speed[i] / (1 - 0.9 ** step), size[i] / (1 - 0.999 ** step)
                self.weights[i] = (self.weights[i] - rate * fixed_speed / (np.sqrt(fixed_size) + 1e-7)).astype(np.float32)
        return self


def save_cnns(models):
    """가중치만 저장한다. 클래스째로 저장하면 다른 프로그램에서 읽지 못할 수 있다."""
    joblib.dump([(model.classes_, model.weights) for model in models], CNN_MODEL_PATH)


def load_cnns():
    models = []
    for classes, weights in joblib.load(CNN_MODEL_PATH):
        model = Cnn(classes)
        model.weights = weights
        models.append(model)
    return models


def make_training_sequences(situation, seed):
    x, labels = make_sequences(make_training_rows(situation, seed), STEP_S)
    return x, np.where(np.isin(labels, OTHER), "other", labels)


def main():
    # 랜덤 포레스트(train_building.py)와 똑같은 회차, 똑같은 윈도우로 학습한다.
    parts = Parallel(n_jobs=6)(delayed(make_training_sequences)(*job) for job in training_jobs())
    x = np.concatenate([part[0] for part in parts])
    labels = np.concatenate([part[1] for part in parts])
    # 시작하는 무작위 값이 결과를 얼마나 바꾸는지 보려고 세 개를 학습한다. 비교에는 세 개를 모두 쓴다.
    models = Parallel(n_jobs=3)(delayed(Cnn(np.unique(labels), seed).fit)(x, labels, seed=seed) for seed in range(3))
    save_cnns(models)
    print(f"윈도우 {len(x)}개로 1D-CNN {len(models)}개 학습. 모델 하나의 숫자 {sum(w.size for w in models[0].weights)}개")
    print(f"모델 저장: {CNN_MODEL_PATH} ({CNN_MODEL_PATH.stat().st_size / 1e3:.0f}KB)")


if __name__ == "__main__":
    main()
