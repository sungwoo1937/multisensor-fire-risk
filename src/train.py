"""윈도우의 특징으로 상황을 맞히는 랜덤 포레스트를 학습하고 저장한다."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix

from dataset import load_runs, split_runs
from features import FEATURES, make_windows

MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "random_forest.joblib"
STEP_S = 5  # 5초마다 윈도우를 하나씩 쓴다


def train_model(windows):
    """회복 구간을 뺀 윈도우로 랜덤 포레스트를 학습한다."""
    used = windows[~windows["recovery"]]
    model = RandomForestClassifier(
        n_estimators=100,  # 결정 나무의 수
        min_samples_leaf=5,  # 윈도우 몇 개에만 맞는 너무 세세한 규칙을 막는다
        class_weight="balanced",  # 수가 적은 상황도 normal만큼 중요하게 본다
        random_state=0,  # 다시 학습해도 같은 결과가 나오게 한다
        n_jobs=-1,
    )
    return model.fit(used[FEATURES], used["label"])


def main():
    pd.set_option("display.unicode.east_asian_width", True)
    train_data, test_data = split_runs(load_runs())
    train_windows = make_windows(train_data, STEP_S)
    test_windows = make_windows(test_data, STEP_S)

    model = train_model(train_windows)
    MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(model, MODEL_PATH)
    print(f"학습 {train_data['run_id'].nunique()}회차, 테스트 {test_data['run_id'].nunique()}회차")
    print(f"모델 저장: {MODEL_PATH} ({MODEL_PATH.stat().st_size / 1e6:.1f}MB)")

    # 학습에 쓰지 않은 회차로 시험을 본다.
    test = test_windows[~test_windows["recovery"]]
    predicted = model.predict(test[FEATURES])
    print("\n테스트 회차의 클래스별 성적")
    print(classification_report(test["label"], predicted, digits=3))

    print("혼동행렬 (행: 실제 상황, 열: 모델의 답)")
    names = list(model.classes_)
    print(pd.DataFrame(confusion_matrix(test["label"], predicted, labels=names), names, names).to_string())

    print("\n중요한 특징 10개")
    importance = pd.Series(model.feature_importances_, FEATURES)
    print(importance.sort_values(ascending=False).head(10).round(3).to_string())


if __name__ == "__main__":
    main()
