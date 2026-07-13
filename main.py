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
from model import EnsembleClassifier


############### EDIT: 데이터셋 config 설정 ###############
dataset_config = {
    'label_column': 'primary_type',
    'test_ratio': 0.2,
    'val_ratio': 0.2,
    'train_ratio': 0.6,
    'shuffle': True,
    'random_state': seed,
    'verbose': 1,
    'seed': seed,
    'num_workers': 4,
    'pin_memory': True,
    'drop_last': True,
}

#################################################
args = parse_args()
output_dir = make_output_dir(args.output_root)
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
decision_tree_config = {
    'max_depth': 7,
    'min_samples_split': 5,
    'min_samples_leaf': 5,
    'random_state': seed,
    'class_weight': 'balanced',
}
mlp_config = {
    'input_shape': input_shape,
    'num_classes': num_classes,
    'hidden_layer_sizes': (64, 32),
    'max_iter': 600,
    'lr': 0.001,
    'random_state': seed,
    'early_stopping': False,
    'validation_fraction': 0.1,
    'n_iter_no_change': 30,
    'ensemble_method': args.ensemble_method,
    'dt_weight': args.dt_weight,
    'mlp_weight': args.mlp_weight,
    'mlp_threshold': args.mlp_threshold,
}
mlp_train_config = {
    'epochs': args.epochs,
    'validation_size': 0.2,
    'balance_mlp': True,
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
)
model = EnsembleClassifier(mlp_config=mlp_config, decision_tree_config=decision_tree_config)
model.train_models(dataset, mlp_train_config=mlp_train_config)


# 테스트셋에 대한 정답 라벨 예측 (수정 금지)
all_preds = []
all_ids = []
dataset.class_label_map_inv = {v: k for k, v in dataset.class_label_map.items()}
for id, dt_x, mlp_x in tqdm(zip(dataset.test_ids, dataset.dt_test_data, dataset.mlp_test_data), desc="Making predictions", total=len(dataset.dt_test_data)):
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