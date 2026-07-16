# Pokémon Type Classification

Kaggle **Pokémon Type Classification** 대회용 제출 파이프라인입니다.  
Decision Tree + MLP 앙상블로 `primary_type`을 예측하며, 평가 지표는 **Macro F1**입니다.

## Requirements

- Python 3.9+
- `data/train.csv`, `data/test.csv`

```bash
pip install -r requirements.txt
```

## Quick Start

OOF 실험에서 검증된 최적 설정으로 제출 파일을 생성합니다.

```bash
python main.py --final
```

출력 경로 예시:

```
output/final_submission_YYYYMMDD_HHMMSS/
├── submission.csv          # Kaggle 제출 파일
├── run_config.json         # 실행 설정 스냅샷
├── kaggle_score.csv        # Public/Private 점수 기록용 템플릿
└── validation_confusion_matrix_*.png
```

## `main.py` Usage

### 기본 실행

```bash
python main.py
```

기본값: `preprocess_all` 전처리, weighted ensemble, DT weight `0.6` / MLP weight `0.4`.

### 권장: 최종 제출 (`--final`)

```bash
python main.py --final
```

`--final` 플래그는 아래 설정을 자동 적용합니다.

| 항목 | 값 |
|------|-----|
| Feature ablation | `no_evochain` |
| Ensemble weights | DT `0.525` / MLP `0.475` |
| Lookup mode | `fold_safe` (validation 누수 방지) |
| Text embedding | TF-IDF 500 → SVD 30 |

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--final` | off | OOF 최적 설정으로 제출 생성 |
| `--experiment` | `preprocess_all` | 전처리 프리셋 |
| `--epochs` | `600` | MLP 최대 학습 epoch |
| `--ensemble-method` | `weighted` | `weighted`, `confidence`, `hard`, `mlp_threshold` |
| `--dt-weight` | `0.6` | Weighted ensemble DT 가중치 |
| `--mlp-weight` | `0.4` | Weighted ensemble MLP 가중치 |
| `--mlp-threshold` | `0.65` | `mlp_threshold` 방식 confidence cutoff |
| `--output-root` | `output` | 결과 저장 루트 디렉터리 |

### 예시

```bash
# 가중치 직접 지정
python main.py --dt-weight 0.525 --mlp-weight 0.475

# 앙상블 방식 변경
python main.py --final --ensemble-method confidence

# 출력 디렉터리 지정
python main.py --final --output-root output/my_runs
```

## Pipeline Overview

```
train.csv / test.csv
        │
        ▼
  datamodule.py          ← 전처리, DT/MLP feature 분리
        │
        ▼
  model.py               ← DT + sklearn MLP 학습·앙상블
        │
        ▼
  submission.csv
```

- **Decision Tree**: 수치·범주형 구조 feature (lookup, 타입 조합 interaction 등)
- **MLP**: TF-IDF + SVD로 축소한 텍스트 feature + 수치 feature
- **Ensemble**: DT/MLP 확률 가중 평균 (기본), 또는 confidence/hard/threshold 방식
- **Validation**: train fold만 fit → validation transform (lookup leakage 방지)

## Project Structure

```
.
├── main.py                 # 제출 파이프라인 진입점
├── datamodule.py           # 데이터 로드·전처리 (EDIT 구간 수정)
├── model.py                # DT/MLP/Ensemble (EDIT 구간 수정)
├── data/
│   ├── train.csv
│   └── test.csv
├── utils/
│   ├── experiment_args.py          # CLI·전처리 프리셋
│   ├── pokemon_feature_builder.py  # Kaggle feature engineering
│   ├── generate_submission_batch.py
│   ├── oof_stability_experiment.py
│   ├── submission_batch_confusion_matrix.py
│   ├── validation_outputs.py
│   └── ...
└── output/                 # 실행 결과 (gitignore)
```

## Utility Scripts

### 배치 제출 생성 (5개 plan)

```bash
python utils/generate_submission_batch.py
```

5가지 feature/가중치 조합의 `submission.csv`를 한 번에 생성합니다.

```bash
# 기존 배치 결과 재현 검증
python utils/generate_submission_batch.py --verify-dir output/submission_batch_YYYYMMDD_HHMMSS
```

### OOF 안정성·가중치 스윕

```bash
python utils/oof_stability_experiment.py
```

5×5 repeated stratified CV로 OOF Macro F1을 측정하고, DT/MLP 가중치 스윕 결과를 저장합니다.

### 배치 제출 Confusion Matrix

```bash
python utils/submission_batch_confusion_matrix.py --batch-dir output/submission_batch_YYYYMMDD_HHMMSS
```

테스트 라벨이 없으므로 train OOF 예측 기준 confusion matrix를 생성합니다.

## Customization Guide

과제 스켈레톤 규칙에 따라 **`EDIT`로 표시된 구간만** 수정합니다.

| File | 수정 위치 | 내용 |
|------|-----------|------|
| `datamodule.py` | `process_data()` EDIT 블록 | 텍스트·DT/MLP 컬럼 전처리, feature 병합 |
| `model.py` | `MLPModel`, `voting()` EDIT 블록 | MLP 구조, 앙상블 로직 |
| `main.py` | dataset/model config EDIT 블록 | 하이퍼파라미터, ensemble 설정 |

각 EDIT 구간에는 변경 내용을 설명하는 한국어 주석이 포함되어 있습니다.

## Reproducibility

- Random seed: `42` (`main.py`)
- 실행 시 `run_config.json`에 CLI 인자, 전처리 옵션, 모델 설정이 저장됩니다.
- 동일 설정 재현 시 `--verify-dir` (배치 스크립트) 또는 `run_config.json`을 참고하세요.

## References

- `PROJECT_GUIDELINES.md` — 수정 범위, 모델 제약, 평가 지표
- `MODELING_SUMMARY.md` — 실험·feature engineering 요약
