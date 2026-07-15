import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import random
import numpy as np
import pandas as pd
from tqdm import tqdm

# 시드 고정
seed = 42
random.seed(seed)
np.random.seed(seed)

from datamodule import PokemonDataset
from utils.experiment_args import (
    get_experiment_names,
    get_preprocess_options,
    make_output_dir,
    parse_args,
    save_kaggle_score_template,
    save_run_metadata,
)
from utils.validation_outputs import save_validation_confusion_matrices
from model import EnsembleClassifier


############### EDIT: 데이터셋 config 설정 ###############
dataset_config = {
    'label_column': 'primary_type',
    'shuffle': True,
    'random_state': seed,
    'verbose': 1,
    'seed': seed,
}

#################################################
args = parse_args()
if args.final:
    args.dt_weight = 0.525
    args.mlp_weight = 0.475
output_dir = make_output_dir(args.output_root, final=args.final)
experiment_name = get_experiment_names(args)[0]
preprocess_options = get_preprocess_options(experiment_name, args)

dataset_config = {
    **dataset_config,
    "preprocess_options": preprocess_options,
}
dataset = PokemonDataset(config=dataset_config)
num_classes = len(dataset.class_label_map)
input_shape = dataset.mlp_train_data.shape[1:]


############## EDIT: 모델 및 train config 설정 ##############
# --final: OOF 5x5 best (ablation_no_evochain, weighted_soft_0.525)
decision_tree_config = {
    'max_depth': 7,
    'min_samples_split': 5,
    'min_samples_leaf': 3,
    'random_state': seed,
    'class_weight': 'balanced',
    'criterion': 'entropy',
}
mlp_config = {
    'input_shape': input_shape,
    'num_classes': num_classes,
    'hidden_layer_sizes': (64, 32),
    'activation': 'relu',
    'alpha': 1e-4,
    'batch_size': 32,
    'max_iter': 500,
    'lr': 0.001,
    'random_state': seed,
    'early_stopping': True,
    'validation_fraction': 0.1,
    'n_iter_no_change': 30,
    'ensemble_method': 'weighted',
    'dt_weight': args.dt_weight,
    'mlp_weight': args.mlp_weight,
    'mlp_threshold': args.mlp_threshold,
}
mlp_train_config = {
    'validation_size': 0.2,
    'balance_mlp': False,
    'use_f1_early_stopping': False,
}
#################################################
save_run_metadata(
    output_dir,
    args,
    experiment_name,
    preprocess_options,
    decision_tree_config,
    mlp_config,
    mlp_train_config,
    extra_metadata={
        "selection_source": "oof_stability_20260714_122358",
        "selected_experiment_id": "ablation_no_evochain",
        "oof_mean_macro_f1": 0.8396,
        "previous_submission": "output/submissions_20260714_115742/submission.csv",
        "changes_vs_previous": "no_evochain ablation, ensemble weight 0.525/0.475 (was 0.6/0.4 full features)",
    } if args.final else None,
)
model = EnsembleClassifier(mlp_config=mlp_config, decision_tree_config=decision_tree_config)
model.train_models(dataset, mlp_train_config=mlp_train_config)
save_validation_confusion_matrices(output_dir, model.validation_results, dataset.class_label_map)


# 테스트셋에 대한 정답 라벨 예측 (수정 금지)
all_preds = []
all_ids = []
dataset.class_label_map_inv = {v: k for k, v in dataset.class_label_map.items()}
for id, dt_x, mlp_x in tqdm(
    zip(dataset.test_ids, dataset.dt_test_data, dataset.mlp_test_data),
    desc="Making predictions",
    total=len(dataset.dt_test_data),
):
    pred = model.voting(dt_x, mlp_x)
    predicted_label = dataset.class_label_map_inv[int(pred)]
    all_preds.append(predicted_label)
    all_ids.append(id)

result = pd.DataFrame({'id': all_ids, 'primary_type': all_preds})
submission_path = output_dir / "submission.csv"
result.to_csv(submission_path, index=False, header=True)
save_kaggle_score_template(output_dir, ["submission.csv"])
print(f"Predictions saved to {submission_path}")
print(f"All submission files saved to: {output_dir.resolve()}")
