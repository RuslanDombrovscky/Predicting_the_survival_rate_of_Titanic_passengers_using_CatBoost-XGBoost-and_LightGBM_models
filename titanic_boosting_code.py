import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, confusion_matrix, classification_report)

from catboost import CatBoostClassifier, Pool
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier

# ---------- 1. Данные ----------
df = pd.read_csv("titanic.csv")                 # train.csv с Kaggle

X = df[["sex", "age", "fare"]].copy()
y = df["survived"]
X["sex"] = X["sex"].map({"male": 0, "female": 1})
X["age"] = X["age"].fillna(X["age"].median())   # медианное заполнение, как раньше

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

# ---------- 2. Три модели градиентного бустинга ----------
cat = CatBoostClassifier(iterations=300, depth=4, learning_rate=0.1,
                         verbose=0, random_seed=42)
xgb = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                    eval_metric="logloss", random_state=42)
lgb = LGBMClassifier(n_estimators=300, max_depth=4, learning_rate=0.1,
                     random_state=42, verbose=-1)

models = {"CatBoost": cat, "XGBoost": xgb, "LightGBM": lgb}

# ---------- 3. Обучение и метрики ----------
rows = []
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    rows.append({
        "Модель":   name,
        "Accuracy":  round(accuracy_score(y_test, pred), 3),
        "Precision": round(precision_score(y_test, pred, zero_division=0), 3),
        "Recall":    round(recall_score(y_test, pred), 3),
        "F1-score":  round(f1_score(y_test, pred), 3),
    })
    print(f"\n{name}: матрица ошибок\n", confusion_matrix(y_test, pred))
    print(classification_report(y_test, pred))

print("\n=== Сводная таблица ===")
print(pd.DataFrame(rows).to_string(index=False))

# ---------- 4. Визуализация деревьев ----------
# XGBoost: matplotlib-рендер без graphviz
import matplotlib.pyplot as plt
from xgboost import plot_tree as xgb_plot_tree

fig, ax = plt.subplots(figsize=(16, 8))
xgb_plot_tree(xgb, num_trees=0, rankdir="LR", ax=ax)   # num_trees=0 — первое дерево
plt.title("XGBoost: дерево №1 (из 300)")
plt.tight_layout(); plt.savefig("xgb_tree.png", dpi=150); plt.close()

fig, ax = plt.subplots(figsize=(16, 8))
xgb_plot_tree(xgb, num_trees=1, rankdir="LR", ax=ax)   # второе дерево
plt.title("XGBoost: дерево №2")
plt.tight_layout(); plt.savefig("xgb_tree2.png", dpi=150); plt.close()

# LightGBM: рисует первое дерево (нужен пакет graphviz)
import lightgbm as lgbm
ax = lgbm.plot_tree(lgb, tree_index=0, figsize=(16, 8), show_info=["split_gain", "internal_value"])
plt.title("LightGBM: дерево №1")
plt.tight_layout(); plt.savefig("lgb_tree.png", dpi=150); plt.close()

# CatBoost: встроенная отрисовка, возвращает Image
cat.plot_tree(tree_idx=0)          # в Jupyter откроется интерактивная схема
# в скрипте можно сохранить: img = cat.plot_tree(0, format="png")

# ---------- 5. Важность признаков ----------
imp = pd.DataFrame({
    "CatBoost": cat.get_feature_importance(),
    "XGBoost":  xgb.feature_importances_,
    "LightGBM": lgb.feature_importances_,
}, index=X.columns).round(3)
print("\n=== Важность признаков ===")
print(imp)

imp.plot.barh(figsize=(8, 3.5))
plt.title("Важность признаков: CatBoost vs XGBoost vs LightGBM")
plt.tight_layout(); plt.savefig("importance_compare.png", dpi=150); plt.close()

# ---------- 6. Выводы ----------
best = max(rows, key=lambda r: r["F1-score"])
print(f"\nЛучшая модель по F1: {best['Модель']} ({best['F1-score']})")
print("Во всех трёх моделях главные признаки — пол и цена билета (суррогат класса), возраст играет меньшую роль.")
