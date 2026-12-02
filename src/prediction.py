import pandas as pd
import joblib
import os


# 1. 저장된 모델 확인
model_path = "models/best_model.joblib"

if not os.path.exists(model_path):
    print("학습된 모델이 없습니다.")
    print("먼저 python3 src/train_model.py 를 실행하세요.")
    exit()

model = joblib.load(model_path)


# 2. 데이터에서 기본 학생 정보 만들기
df = pd.read_csv("data/student-mat.csv", sep=";")

# G3는 예측 대상이므로 입력 데이터에서 제외
X = df.drop("G3", axis=1)

# 숫자형 변수는 중앙값, 문자형 변수는 최빈값으로 기본값 설정
student = {}

for column in X.columns:
    if X[column].dtype == "object":
        student[column] = X[column].mode()[0]
    else:
        student[column] = X[column].median()

# 모델이 학습할 때 사용한 변수 순서대로 구성
student_data = pd.DataFrame([student])


# 3. 사용자 입력
print("\n===== StudyInsight 성적 예측 =====")
print("학생의 학습 정보를 입력하세요.\n")

try:
    studytime = int(input("주당 공부 시간 단계 (1~4): "))
    absences = int(input("결석 횟수: "))
    failures = int(input("과거 학업 실패 횟수 (0~4): "))
    G1 = float(input("1학기 성적 (0~20): "))
    G2 = float(input("2학기 성적 (0~20): "))

    # 입력값 범위 확인
    if not 1 <= studytime <= 4:
        raise ValueError("공부 시간은 1~4 사이여야 합니다.")

    if absences < 0:
        raise ValueError("결석 횟수는 0 이상이어야 합니다.")

    if not 0 <= G1 <= 20 or not 0 <= G2 <= 20:
        raise ValueError("성적은 0~20 사이여야 합니다.")

    # 입력값 반영
    student_data.loc[0, "studytime"] = studytime
    student_data.loc[0, "absences"] = absences
    student_data.loc[0, "failures"] = failures
    student_data.loc[0, "G1"] = G1
    student_data.loc[0, "G2"] = G2

    # 4. 성적 예측
    prediction = model.predict(student_data)[0]

    # 성적 범위는 0~20점
    prediction = max(0, min(20, prediction))

    print("\n===== 예측 결과 =====")
    print(f"예측 최종 성적: {prediction:.1f}점")

    if prediction >= 16:
        print("학업 성취도가 높은 편으로 예측됩니다.")
    elif prediction >= 10:
        print("기본적인 학업 성취가 예상됩니다.")
    else:
        print("추가적인 학습 지원이 필요할 수 있습니다.")

except ValueError as error:
    print("\n입력 오류:", error)