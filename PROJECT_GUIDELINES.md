# Project Guidelines

## Code Modification Scope

- 주어진 코드에서 `EDIT`로 표시된 부분만 수정하여 사용한다.
- `main.py`: 전체 파이프라인 실행을 담당한다.
- `datamodule.py`: 데이터 로드, 전처리, train/validation 분할을 담당한다.
- `model.py`: 모델 학습, 평가, 예측 함수 구성을 담당한다.

## Model Constraints

- 사용할 수 있는 모델은 Decision Tree와 MLP, 총 2개만 허용한다.
- 두 모델을 활용한 앙상블은 허용한다.
- 추가 모델을 새로 도입하지 않는다.

## Evaluation Metric

- 기본 평가 지표는 F1 Score로 사용한다.
- 클래스 불균형을 고려해 macro F1을 우선적으로 확인한다.
