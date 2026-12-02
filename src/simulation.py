import pandas as pd
import joblib
import os


# 1. 학습된 모델 불러오기
model_path = "models/best_model.joblib"

if not os.path.exists(model_path):
    print("학습된 모델이 없습니다.")
    print("먼저 python3 src/train_model.py 를 실행하세요.")
    exit()

model = joblib.load(model_path)


# 2. 원본 데이터 불러오기
df = pd.read_csv("data/student-mat.csv", sep=";")

# G3는 예측 대상이므로 제외
X = df.drop("G3", axis=1)


# 3. 기본 학생 정보 생성
student = {}

for column in X.columns:
    if X[column].dtype == "object":
        student[column] = X[column].mode()[0]
    else:
        student[column] = X[column].median()


student_data = pd.DataFrame([student])


# 4. 사용자 입력
print("\n===== StudyInsight 학습 조건 시뮬레이션 =====")

try:
    studytime = int(input("현재 주당 공부 시간 단계 (1~4): "))
    absences = int(input("현재 결석 횟수: "))
    failures = int(input("과거 학업 실패 횟수 (0~4): "))
    G1 = float(input("1학기 성적 (0~20): "))
    G2 = float(input("2학기 성적 (0~20): "))

    if not 1 <= studytime <= 4:
        raise ValueError("공부 시간 단계는 1~4 사이여야 합니다.")

    if absences < 0:
        raise ValueError("결석 횟수는 0 이상이어야 합니다.")

    if not 0 <= failures <= 4:
        raise ValueError("학업 실패 횟수는 0~4 사이여야 합니다.")

    if not 0 <= G1 <= 20 or not 0 <= G2 <= 20:
        raise ValueError("성적은 0~20 사이여야 합니다.")

    # 사용자 입력 반영
    student_data.loc[0, "studytime"] = studytime
    student_data.loc[0, "absences"] = absences
    student_data.loc[0, "failures"] = failures
    student_data.loc[0, "G1"] = G1
    student_data.loc[0, "G2"] = G2


    # 5. 현재 조건 예측
    baseline_prediction = model.predict(student_data)[0]

    print("\n===== 현재 조건 =====")
    print(f"공부 시간 단계: {studytime}")
    print(f"결석 횟수: {absences}")
    print(f"예측 최종 성적: {baseline_prediction:.2f}점")


    # 6. 공부 시간 변화 시뮬레이션
    print("\n===== 공부 시간 변화 시뮬레이션 =====")

    for new_studytime in range(1, 5):
        scenario = student_data.copy()

        scenario.loc[0, "studytime"] = new_studytime

        prediction = model.predict(scenario)[0]

        difference = prediction - baseline_prediction

        print(
            f"공부 시간 단계 {new_studytime}: "
            f"{prediction:.2f}점 "
            f"(현재 대비 {difference:+.2f}점)"
        )


    # 7. 결석 횟수 변화 시뮬레이션
    print("\n===== 결석 횟수 변화 시뮬레이션 =====")

    absence_scenarios = [
        max(0, absences - 5),
        absences,
        absences + 5
    ]

    for new_absences in sorted(set(absence_scenarios)):
        scenario = student_data.copy()

        scenario.loc[0, "absences"] = new_absences

        prediction = model.predict(scenario)[0]

        difference = prediction - baseline_prediction

        print(
            f"결석 {new_absences}회: "
            f"{prediction:.2f}점 "
            f"(현재 대비 {difference:+.2f}점)"
        )


except ValueError as error:
    print("\n입력 오류:", error)