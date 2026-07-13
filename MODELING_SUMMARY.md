# Modeling Summary

## Current Best Setup

- Submission target: `output/submissions_YYYYMMDD_HHMMSS/submission.csv`
- Best observed ensemble setting: `Decision Tree 0.4 + MLP 0.6`
- Main metric: macro F1 score
- Allowed models only: Decision Tree and MLP

## Preprocessing

The current main run uses the `preprocess_all` option from `utils/experiment_args.py`.

Applied feature processing:

- Numeric cleanup for battle stats, body profile, capture rate, gender ratio, legendary flags, and type-effectiveness score columns.
- `capture_rate_num`: extracts the first numeric value from mixed strings such as `30 (Meteorite)255 (Core)`.
- Log-derived features for skewed numeric columns:
  - `height_m_log`
  - `weight_kg_log`
  - `base_egg_steps_log`
- Missingness and form indicators:
  - `has_secondary_type`
  - `is_genderless`
  - `has_mega_evolution`
  - `has_gigantamax`
  - `has_hidden_ability`
- Ability and evolution summary features:
  - `num_abilities`
  - `evochain_length`
  - `has_trade_evolution`
  - `has_level_evolution`
- Stat summary features:
  - `stat_total_calc`
  - `stat_range`
  - `physical_bulk`
  - `special_bulk`
  - `attack_gap`
- Body ratio features:
  - `weight_height_ratio`
  - `body_mass_proxy`
- One-hot categorical features:
  - `gen`
  - `secondary_type`
  - `abilities_0`
  - `abilities_1`
  - `abilities_hidden`
- TF-IDF text features from all `version*_description` columns:
  - `max_features=300`
  - `min_df=2`
  - unigram only
  - NLTK English stopwords removed before vectorization
  - `TfidfVectorizer(stop_words="english")`
  - `sublinear_tf=False`
- Numeric scaling:
  - `RobustScaler`

## Model Training

### Decision Tree

Configured in the `EDIT` section of `main.py`.

- Model: `DecisionTreeClassifier`
- `max_depth=7`
- `min_samples_split=5`
- `min_samples_leaf=5`
- `class_weight='balanced'`
- `random_state=42`

### MLP

Configured in the `EDIT` section of `main.py` and implemented in `model.py`.

- Model: `MLPClassifier`
- Hidden layers: `(64, 32)`
- Activation: `relu`
- Solver: `adam`
- Learning rate: `0.001`
- Default max epochs: `600`
- Class balancing: oversampling is applied to the MLP training split only.
- Early stopping: disabled by default for the current best historical configuration.
- MLP uses `max_iter=600` with class-balanced oversampling on the MLP training split.

## Ensemble

Current default:

```text
0.4 * DecisionTree probability + 0.6 * MLP probability
```

Additional ensemble options are available:

- `weighted`
- `confidence`
- `hard`
- `mlp_threshold`

Example:

```bash
python main.py --ensemble-method weighted --dt-weight 0.4 --mlp-weight 0.6
```

## Output Metadata

Each main run now saves the exact run configuration next to the submission:

- `run_config.json`
- `kaggle_score.csv`
- `submission.csv`

These files record:

- command-line arguments
- preprocessing options
- Decision Tree config
- MLP config
- MLP training config

`kaggle_score.csv` is a per-output-folder score log. Fill in the Kaggle public/private score after submitting that folder's submission file.

Bonus Bayesian ensemble runs under `utils/bonus_bayesian_mlp.py` also save `run_config.json` and `kaggle_score.csv`.
