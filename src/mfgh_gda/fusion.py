"""基于分组折外预测选择最佳单模型。

v4 第 0 步取消自动 stacking：二级逻辑回归曾在同一张 OOF 表上训练并评价，
会高估融合收益。正式选择只比较基础模型的分组折外平均精确率。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _base_models(seed: int, fast: bool) -> dict[str, object]:
    """创建尚未拟合的基础分类器。

    fast=True 对应正式两模型协议；false 会额外加入计算量更高的极端随机树。
    每次调用都返回新对象，避免不同折之间共享已拟合状态。第28–46行定义了两个候选打分器：
    """

    models: dict[str, object] = {
        "histogram_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05,
            max_iter=320,
            max_leaf_nodes=31,
            min_samples_leaf=20,
            l2_regularization=0.5,
            random_state=seed,
        ),
        "logistic": make_pipeline(
            StandardScaler(),
            LogisticRegression(
                C=1.0,
                max_iter=1000,
                class_weight="balanced",
                random_state=seed,
            ),
        ),
    }
    if not fast:
        models["extra_trees"] = ExtraTreesClassifier(
            n_estimators=180,
            min_samples_leaf=3,
            max_features="sqrt",
            class_weight="balanced",
            n_jobs=-1,
            random_state=seed,
        )
    return models


def positive_probability(model: object, features: np.ndarray) -> np.ndarray:
    """统一提取二分类器的正类概率列。"""

    probability = model.predict_proba(features)
    return np.asarray(probability[:, 1], dtype=np.float64)


def balance_train_indices(
    train_index: np.ndarray, labels: np.ndarray, seed: int
) -> np.ndarray:
    """只在训练子集内复制正样本，使训练折正负行数相等。"""

    train_index = np.asarray(train_index, dtype=np.int64)
    train_labels = np.asarray(labels, dtype=np.int8)[train_index]
    positive = train_index[train_labels == 1]
    negative = train_index[train_labels == 0]
    if len(positive) == 0 or len(negative) == 0:
        return train_index
    repeats = int(np.ceil(len(negative) / len(positive)))
    tiled = np.tile(positive, repeats)[: len(negative)]
    combined = np.concatenate([tiled, negative])
    rng = np.random.default_rng(seed)
    return combined[rng.permutation(len(combined))]


@dataclass
class AdaptiveStackingFusion:
    """由分组折外 AP 选择的最佳单模型打分器。

    类名保留历史接口。v4 不再训练二级 stacking，也不再按行划分复制后的
    正样本。predict_scores 仍提供统一打分接口。
    """

    seed: int = 20260826
    fast: bool = False
    models: dict[str, object] = field(default_factory=dict, init=False)
    meta_model: object | None = field(default=None, init=False)
    selected: str = field(default="", init=False)
    oof_scores_: np.ndarray | None = field(default=None, init=False)
    oof_aupr_: dict[str, float] = field(default_factory=dict, init=False)
    split_protocol: str = field(default="", init=False)

    def fit(
        self,
        features: np.ndarray,
        labels: np.ndarray,
        *,
        groups: np.ndarray | None = None,
    ) -> "AdaptiveStackingFusion":
        """通过三折交叉验证拟合并选择最佳基础模型。

        提供 ``groups`` 时使用分层分组交叉验证，确保同一真实关联及其对应的
        同疾病未知样本不会被拆到训练集和验证集两侧。正样本复制只发生在每个
        内部训练子集，折外验证部分始终保持原始样本分布。
        """

        features = np.asarray(features, dtype=np.float32)
        labels = np.asarray(labels, dtype=np.int8)
        factories = _base_models(self.seed, self.fast)
        names = tuple(factories)
        n_splits = 3
        if groups is None:
            splitter = StratifiedKFold(
                n_splits=n_splits, shuffle=True, random_state=self.seed
            )
            split_iter = splitter.split(features, labels)
            self.split_protocol = "stratified_rows"
        else:
            groups = np.asarray(groups)
            n_splits = min(n_splits, len(np.unique(groups)))
            if n_splits < 2:
                raise ValueError("grouped fusion requires at least two groups")
            splitter = StratifiedGroupKFold(
                n_splits=n_splits, shuffle=True, random_state=self.seed
            )
            split_iter = splitter.split(features, labels, groups)
            self.split_protocol = "stratified_group"

        oof = np.zeros((len(labels), len(names)), dtype=np.float64)
        for fold_id, (train_index, valid_index) in enumerate(split_iter):
            if groups is not None:
                train_groups = set(groups[train_index].tolist())
                valid_groups = set(groups[valid_index].tolist())
                if train_groups.intersection(valid_groups):
                    raise RuntimeError("group split leaked anchor_id across folds")
            balanced = balance_train_indices(
                train_index, labels, seed=self.seed + fold_id
            )
            for column, name in enumerate(names):
                model = clone(factories[name])
                model.fit(features[balanced], labels[balanced])
                oof[valid_index, column] = positive_probability(
                    model, features[valid_index]
                )
        for column, name in enumerate(names):
            self.oof_aupr_[name] = float(
                average_precision_score(labels, oof[:, column])
            )
        # 不再拟合二级融合器；OOF 表只用于比较基础模型。
        self.meta_model = None
        # 使用真正的折外 AUPR 选择单个基础模型，不对同一张 OOF 表再拟合
        # 二级模型，从而避免对 stacking 收益作出偏乐观的估计。
        best_base = max(names, key=lambda name: self.oof_aupr_[name])
        self.selected = best_base
        self.oof_scores_ = oof[:, names.index(best_base)]
        balanced_all = balance_train_indices(
            np.arange(len(labels), dtype=np.int64), labels, seed=self.seed + 97
        )
        self.models = {}
        for name, model in factories.items():
            fitted = clone(model)
            fitted.fit(features[balanced_all], labels[balanced_all])
            self.models[name] = fitted
        return self

    def predict_scores(self, features: np.ndarray) -> np.ndarray:
        """按 fit 阶段选定的单模型返回正类分数。"""

        if not self.models or self.oof_scores_ is None:
            raise RuntimeError("fusion model is not fitted")
        features = np.asarray(features, dtype=np.float32)
        return positive_probability(self.models[self.selected], features)

    def report(self) -> dict[str, object]:
        """返回可直接写入 JSON 的模型选择与折外 AP 摘要。"""

        return {
            "selected": self.selected,
            "oof_aupr": self.oof_aupr_,
            "base_models": list(self.models),
            "split_protocol": self.split_protocol,
            "stacking_enabled": False,
        }
