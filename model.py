import numpy as np
from copy import deepcopy
from sklearn.metrics import accuracy_score, f1_score
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from tqdm import tqdm


class DecisionTreeModel:
    ''' Decision Tree Classifier Model '''
    def __init__(self, config):
        self.config = config
        self.classifier = DecisionTreeClassifier(**config)

    def fit(self, X_train, y_train):
        self.classifier.fit(X_train, y_train)

    def predict_proba(self, X_test):
        return self.classifier.predict_proba(X_test)

    def predict(self, X_test):
        return self.classifier.predict(X_test)

    def evaluate(self, X_test, y_test):
        ##### EDIT: Evaluation score 계산 및 반환 ##################
        # macro F1·Accuracy로 Decision Tree 검증 성능을 측정
        y_pred = self.predict(X_test)
        f1 = f1_score(y_test, y_pred, average='macro')
        acc = accuracy_score(y_test, y_pred)
        #########################################################
        return f1, acc


class MLPModel:
    ''' MLP Classifier Model '''

    def __init__(self, config):
        self.config = config
        self.num_classes = config['num_classes']
        self.classifier = self._build_classifier()

    def _build_classifier(self):
        ################# EDIT: MLP 구현 ###########################
        # sklearn MLP(64-32) + Adam으로 텍스트·수치 혼합 feature 분류
        classifier = MLPClassifier(
            hidden_layer_sizes=self.config.get('hidden_layer_sizes', (128, 64)),
            activation=self.config.get('activation', 'relu'),
            solver=self.config.get('solver', 'adam'),
            alpha=self.config.get('alpha', 0.0001),
            learning_rate_init=self.config.get('lr', 0.001),
            batch_size=self.config.get('batch_size', 'auto'),
            max_iter=self.config.get('max_iter', 200),
            random_state=self.config.get('random_state', 42),
            early_stopping=self.config.get('early_stopping', True),
            validation_fraction=self.config.get('validation_fraction', 0.1),
            n_iter_no_change=self.config.get('n_iter_no_change', 20),
            verbose=self.config.get('verbose', False),
        )
        ###########################################################
        return classifier

    def fit(self, x_train, y_train, verbose, **train_config):
        validation_data = train_config.pop('validation_data', None)
        classes = train_config.pop('classes', None)
        patience = train_config.pop('patience', self.config.get('n_iter_no_change', 30))
        tol = train_config.pop('tol', 1e-4)
        use_f1_early_stopping = train_config.pop('use_f1_early_stopping', True)

        if 'epochs' in train_config:
            epochs = train_config.pop('epochs')
        else:
            epochs = self.config.get('max_iter', 200)

        self.classifier.set_params(verbose=False)

        if use_f1_early_stopping and validation_data is not None:
            return self._fit_with_f1_early_stopping(
                x_train,
                y_train,
                validation_data,
                classes,
                epochs,
                patience,
                tol,
                verbose,
            )

        self.classifier.set_params(max_iter=epochs)
        return self.classifier.fit(x_train, y_train)

    def _fit_with_f1_early_stopping(
        self,
        x_train,
        y_train,
        validation_data,
        classes,
        epochs,
        patience,
        tol,
        verbose,
    ):
        x_valid, y_valid = validation_data
        if classes is None:
            classes = np.arange(self.num_classes)

        best_f1 = -np.inf
        best_coefs = None
        best_intercepts = None
        rounds_without_improvement = 0

        epoch_iterator = range(1, epochs + 1)
        if verbose:
            epoch_iterator = tqdm(epoch_iterator, desc="Training MLP", leave=False)

        for epoch in epoch_iterator:
            self.classifier.partial_fit(x_train, y_train, classes=classes)
            valid_pred = self.classifier.predict(x_valid)
            valid_f1 = f1_score(y_valid, valid_pred, average='macro')

            if verbose:
                epoch_iterator.set_postfix(
                    {
                        "val_f1": f"{valid_f1:.4f}",
                        "best_f1": f"{max(best_f1, valid_f1):.4f}",
                    }
                )

            if valid_f1 > best_f1 + tol:
                best_f1 = valid_f1
                best_coefs = deepcopy(self.classifier.coefs_)
                best_intercepts = deepcopy(self.classifier.intercepts_)
                rounds_without_improvement = 0
            else:
                rounds_without_improvement += 1

            if rounds_without_improvement >= patience:
                if verbose:
                    tqdm.write(
                        f"Validation macro F1 did not improve more than tol={tol:.6f} "
                        f"for {patience} consecutive epochs. Stopping."
                    )
                break

        if best_coefs is not None and best_intercepts is not None:
            self.classifier.coefs_ = best_coefs
            self.classifier.intercepts_ = best_intercepts

        return self.classifier

    def evaluate(self, x_test, y_test):
        ############### EDIT: Evaluation score 계산 및 반환 ################
        # macro F1·Accuracy로 MLP 검증 성능을 측정
        y_pred = self.predict(x_test)
        f1 = f1_score(y_test, y_pred, average='macro')
        acc = accuracy_score(y_test, y_pred)
        #################################################################
        return f1, acc

    def predict_proba(self, x):
        ################ EDIT: MLP 예측 확률 반환 ###########################
        # sklearn MLP의 클래스별 예측 확률을 반환
        x = np.asarray(x)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        return self.classifier.predict_proba(x)
        ##################################################################

    def predict(self, x):
        ################# EDIT: MLP 예측 클래스 반환 #########################
        # argmax 클래스 인덱스를 반환
        return self.classifier.predict(x)
        ##################################################################


class EnsembleClassifier:
    def __init__(self, mlp_config, decision_tree_config):
        self.decision_tree_model = DecisionTreeModel(decision_tree_config)
        self.mlp_model = MLPModel(mlp_config)
        self.num_classes = mlp_config['num_classes']
        self.ensemble_method = mlp_config.get('ensemble_method', 'weighted')
        self.dt_weight = mlp_config.get('dt_weight', 0.5)
        self.mlp_weight = mlp_config.get('mlp_weight', 0.5)
        self.mlp_threshold = mlp_config.get('mlp_threshold', 0.65)

    def train_models(self, dataset, mlp_train_config):
        ''' 각 모델을 학습시키고, 검증 데이터셋에 대한 성능을 평가 '''

        validation_size = mlp_train_config.pop('validation_size', 0.2)
        balance_mlp = mlp_train_config.pop('balance_mlp', False)
        mlp_train_config.pop('use_class_weight', None)

        if dataset.preprocess_options.get("use_kaggle_feature_builder", False):
            # validation은 train fold만 fit해서 lookup 누수 방지
            train_idx, valid_idx = train_test_split(
                np.arange(len(dataset.train_labels)),
                test_size=validation_size,
                stratify=dataset.train_labels,
                random_state=42,
            )
            (
                dt_x_train,
                dt_x_valid,
                mlp_x_train,
                mlp_x_valid,
                y_train,
                y_valid,
            ) = dataset.build_validation_features(train_idx, valid_idx)
        else:
            dt_x_train, dt_x_valid, mlp_x_train, mlp_x_valid, y_train, y_valid = train_test_split(
                dataset.dt_train_data,
                dataset.mlp_train_data,
                dataset.train_labels,
                test_size=validation_size,
                stratify=dataset.train_labels,
                random_state=42,
            )

        print("=================Decision Tree==================")
        self.decision_tree_model.fit(dt_x_train, y_train)
        f1, acc = self.decision_tree_model.evaluate(dt_x_valid, y_valid)
        dt_valid_pred = self.decision_tree_model.predict(dt_x_valid)
        print(f"Decision Tree F1 Score: {f1:.4f}")
        print(f"Decision Tree Accuracy: {acc:.4f}")

        print("=====================MLP========================")
        if balance_mlp:
            mlp_x_train, y_train_for_mlp = self._balance_training_data(mlp_x_train, y_train)
        else:
            y_train_for_mlp = y_train
        self.mlp_model.fit(
            mlp_x_train,
            y_train_for_mlp,
            verbose=1,
            validation_data=(mlp_x_valid, y_valid),
            classes=np.arange(self.num_classes),
            **mlp_train_config,
        )
        f1, acc = self.mlp_model.evaluate(mlp_x_valid, y_valid)
        mlp_valid_pred = self.mlp_model.predict(mlp_x_valid)
        print(f"MLP F1 Score: {f1:.4f}")
        print(f"MLP Accuracy: {acc:.4f}")

        print("=====================Ensemble===================")
        f1, acc = self.evaluate_ensemble(dt_x_valid, mlp_x_valid, y_valid)
        ensemble_valid_pred = self.voting(dt_x_valid, mlp_x_valid)
        print(f"Ensemble F1 Score: {f1:.4f}")
        print(f"Ensemble Accuracy: {acc:.4f}")

        print("================================================")
        self.validation_results = {
            "y_true": y_valid,
            "decision_tree_pred": dt_valid_pred,
            "mlp_pred": mlp_valid_pred,
            "ensemble_pred": ensemble_valid_pred,
        }

        print("=================Retrain on full train==================")
        # 제출용은 full train으로 재학습
        self.decision_tree_model.fit(dataset.dt_train_data, dataset.train_labels)
        self.mlp_model.fit(
            dataset.mlp_train_data,
            dataset.train_labels,
            verbose=0,
            use_f1_early_stopping=False,
        )
        print("Final models refit on full training data.")
        print("================================================")

    def _balance_training_data(self, x_train, y_train):
        classes, counts = np.unique(y_train, return_counts=True)
        max_count = counts.max()
        rng = np.random.default_rng(42)

        sampled_indices = []
        for cls, count in zip(classes, counts):
            cls_indices = np.where(y_train == cls)[0]
            extra_indices = rng.choice(cls_indices, size=max_count - count, replace=True)
            sampled_indices.extend(cls_indices.tolist())
            sampled_indices.extend(extra_indices.tolist())

        sampled_indices = np.array(sampled_indices)
        rng.shuffle(sampled_indices)
        return x_train[sampled_indices], y_train[sampled_indices]

    def voting(self, dt_x, mlp_x):
        ''' 각 모델의 예측 확률 또는 클래스를 앙상블하여, 최종 예측 클래스 반환 '''
        ################ EDIT: 앙상블 예측 구현 ##########################
        # DT·MLP 확률을 정렬한 뒤 가중 앙상블로 최종 클래스를 선택
        dt_x = np.asarray(dt_x)
        mlp_x = np.asarray(mlp_x)
        is_single = dt_x.ndim == 1
        if is_single:
            dt_x = dt_x.reshape(1, -1)
            mlp_x = mlp_x.reshape(1, -1)

        dt_prob = self._align_decision_tree_proba(self.decision_tree_model.predict_proba(dt_x))
        mlp_prob = self._align_mlp_proba(self.mlp_model.predict_proba(mlp_x))
        pred = self._ensemble_predict(dt_prob, mlp_prob)
        if is_single:
            pred = int(pred[0])
        ###############################################################
        return pred

    def _ensemble_predict(self, dt_prob, mlp_prob):
        # DT/MLP 확률 가중 평균(기본) 또는 confidence/hard/threshold 방식
        dt_pred = np.argmax(dt_prob, axis=1)
        mlp_pred = np.argmax(mlp_prob, axis=1)
        total_weight = self.dt_weight + self.mlp_weight
        weighted_prob = (self.dt_weight * dt_prob + self.mlp_weight * mlp_prob) / total_weight
        weighted_pred = np.argmax(weighted_prob, axis=1)

        if self.ensemble_method == 'hard':
            return np.where(dt_pred == mlp_pred, mlp_pred, weighted_pred)

        if self.ensemble_method == 'confidence':
            dt_confidence = np.max(dt_prob, axis=1)
            mlp_confidence = np.max(mlp_prob, axis=1)
            return np.where(mlp_confidence >= dt_confidence, mlp_pred, dt_pred)

        if self.ensemble_method == 'mlp_threshold':
            mlp_confidence = np.max(mlp_prob, axis=1)
            return np.where(mlp_confidence >= self.mlp_threshold, mlp_pred, dt_pred)

        return weighted_pred

    def _align_decision_tree_proba(self, prob):
        aligned = np.zeros((prob.shape[0], self.num_classes), dtype=float)
        for source_idx, class_idx in enumerate(self.decision_tree_model.classifier.classes_):
            aligned[:, int(class_idx)] = prob[:, source_idx]
        return aligned

    def _align_mlp_proba(self, prob):
        aligned = np.zeros((prob.shape[0], self.num_classes), dtype=float)
        for source_idx, class_idx in enumerate(self.mlp_model.classifier.classes_):
            aligned[:, int(class_idx)] = prob[:, source_idx]
        return aligned

    def evaluate_ensemble(self, dt_x_valid, mlp_x_valid, y_valid):
        ''' 앙상블 모델의 성능을 평가 '''
        all_preds = []
        all_labels = []
        for dt_x, mlp_x, label in tqdm(
            zip(dt_x_valid, mlp_x_valid, y_valid),
            desc="Evaluating Ensemble",
            total=len(dt_x_valid),
            leave=False,
        ):
            pred = self.voting(dt_x, mlp_x)
            all_preds.append(pred)
            all_labels.append(label)

        ################# EDIT: 앙상블 모델 평가 구현 ######################
        # 전체 검증 샘플에 대해 macro F1·Accuracy를 계산
        f1 = f1_score(all_labels, all_preds, average='macro')
        acc = accuracy_score(all_labels, all_preds)
        ###############################################################
        return f1, acc
