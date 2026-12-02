import pandas as pd
import joblib
import os
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance


# 1. 모델 파일 확인
model_path = "models/best_model.joblib"

if not os.path.exists(model_path):
    print("학습된 모델이 없습니다.")
    print("먼저 python3 src/train_model.py 를 실행하세요.")
    exit()

model = joblib.load(model_path)


# 2. 데이터 불러오기
df = pd.read_csv("data/student-mat.csv", sep=";")

X = df.drop("G3", axis=1)
y = df["G3"]

print("데이터 크기:", df.shape)


# 3. 학습 데이터와 테스트 데이터 분리
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# 4. 변수 중요도 계산
print("\n변수 중요도를 계산하는 중입니다...")

importance_result = permutation_importance(
    model,
    X_test,
    y_test,
    n_repeats=10,
    random_state=42,
    scoring="neg_mean_squared_error"
)


# 5. 결과 정리
importance_df = pd.DataFrame({
    "Feature": X.columns,
    "Importance": importance_result.importances_mean
})

importance_df = importance_df.sort_values(
    by="Importance",
    ascending=False
)


# 6. 중요 변수 출력
print("\n===== 성적 예측 주요 변수 =====")

for index, row in importance_df.head(15).iterrows():
    print(f"{row['Feature']}: {row['Importance']:.4f}")


# 7. 그래프 생성
top_features = importance_df.head(15).sort_values(
    by="Importance",
    ascending=True
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Importance"]
)

plt.xlabel("Permutation Importance")
plt.ylabel("Feature")
plt.title("Important Factors in Student Grade Prediction")

plt.tight_layout()


# 8. 그래프 저장
os.makedirs("results", exist_ok=True)

plt.savefig(
    "results/feature_importance.png",
    dpi=300,
    bbox_inches="tight"
)

print("\n그래프 저장 완료: results/feature_importance.png")


# 9. 그래프 표시
plt.show()
