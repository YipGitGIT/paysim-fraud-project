from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "work" / "paysim1" / "PS_20174392719_1491204439457_log.csv"
OUT_DIR = ROOT / "outputs"
RANDOM_SEED = 42


def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.clip(z, -35, 35)
    return 1.0 / (1.0 + np.exp(-z))


def average_precision(y_true: np.ndarray, scores: np.ndarray) -> float:
    order = np.argsort(-scores)
    y = y_true[order]
    positives = y.sum()
    if positives == 0:
        return float("nan")
    tp = np.cumsum(y)
    precision = tp / (np.arange(len(y)) + 1)
    recall_delta = y / positives
    return float(np.sum(precision * recall_delta))


def roc_auc_fast(y_true: np.ndarray, scores: np.ndarray) -> float:
    positives = int(y_true.sum())
    negatives = len(y_true) - positives
    if positives == 0 or negatives == 0:
        return float("nan")
    order = np.argsort(scores)
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    rank_sum_pos = ranks[y_true == 1].sum()
    return float((rank_sum_pos - positives * (positives + 1) / 2) / (positives * negatives))


def classification_metrics(y_true: np.ndarray, scores: np.ndarray, label: str) -> dict:
    y_true = y_true.astype(np.int8)
    scores = scores.astype(np.float64)
    n = len(y_true)
    positives = int(y_true.sum())
    negatives = n - positives
    order = np.argsort(-scores)
    sorted_y = y_true[order]
    tp = np.cumsum(sorted_y)
    fp = np.cumsum(1 - sorted_y)
    precision = tp / np.maximum(tp + fp, 1)
    recall = tp / max(positives, 1)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    best_i = int(np.nanargmax(f1))

    top_k = min(max(positives, 1), n)
    top_k_tp = int(sorted_y[:top_k].sum())
    recall_target_idx = np.argmax(recall >= 0.90) if np.any(recall >= 0.90) else len(recall) - 1

    return {
        "model": label,
        "rows": n,
        "fraud_cases": positives,
        "fraud_rate": positives / n,
        "roc_auc": roc_auc_fast(y_true, scores),
        "average_precision": average_precision(y_true, scores),
        "best_f1": float(f1[best_i]),
        "best_threshold": float(scores[order][best_i]),
        "best_precision": float(precision[best_i]),
        "best_recall": float(recall[best_i]),
        "top_k": top_k,
        "precision_at_actual_fraud_count": top_k_tp / top_k,
        "recall_at_actual_fraud_count": top_k_tp / max(positives, 1),
        "threshold_for_90pct_recall": float(scores[order][recall_target_idx]),
        "precision_at_90pct_recall": float(precision[recall_target_idx]),
        "review_rate_at_90pct_recall": float((recall_target_idx + 1) / n),
        "false_positive_rate_at_90pct_recall": float(fp[recall_target_idx] / max(negatives, 1)),
    }


def make_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    type_values = df["type"].astype("string")
    features = {}
    for tx_type in ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]:
        features[f"type_{tx_type}"] = (type_values == tx_type).astype(np.float64).to_numpy()

    amount = df["amount"].to_numpy(np.float64)
    old_orig = df["oldbalanceOrg"].to_numpy(np.float64)
    new_orig = df["newbalanceOrig"].to_numpy(np.float64)
    old_dest = df["oldbalanceDest"].to_numpy(np.float64)
    new_dest = df["newbalanceDest"].to_numpy(np.float64)

    orig_error = old_orig - amount - new_orig
    dest_error = old_dest + amount - new_dest
    step = df["step"].to_numpy(np.float64)

    features["log_amount"] = np.log1p(amount)
    features["log_oldbalance_orig"] = np.log1p(old_orig)
    features["log_newbalance_orig"] = np.log1p(new_orig)
    features["log_oldbalance_dest"] = np.log1p(old_dest)
    features["log_newbalance_dest"] = np.log1p(new_dest)
    features["log_abs_orig_balance_error"] = np.log1p(np.abs(orig_error))
    features["log_abs_dest_balance_error"] = np.log1p(np.abs(dest_error))
    features["orig_error_is_zero"] = (np.abs(orig_error) < 0.01).astype(np.float64)
    features["dest_error_is_zero"] = (np.abs(dest_error) < 0.01).astype(np.float64)
    features["origin_drained"] = ((old_orig > 0) & (new_orig == 0)).astype(np.float64)
    features["amount_to_old_orig"] = np.clip(amount / (old_orig + 1.0), 0, 50)
    features["old_orig_zero"] = (old_orig == 0).astype(np.float64)
    features["old_dest_zero"] = (old_dest == 0).astype(np.float64)
    features["step_scaled"] = step / max(step.max(), 1)
    features["dest_is_merchant"] = df["nameDest"].astype("string").str.startswith("M").fillna(False).astype(np.float64).to_numpy()

    names = list(features.keys())
    matrix = np.column_stack([features[name] for name in names]).astype(np.float64)
    return matrix, names


def fit_logistic_regression(
    x_train: np.ndarray,
    y_train: np.ndarray,
    iterations: int = 550,
    learning_rate: float = 0.08,
    l2: float = 0.002,
) -> tuple[np.ndarray, dict]:
    mean = x_train.mean(axis=0)
    std = x_train.std(axis=0)
    std[std == 0] = 1.0
    x_scaled = (x_train - mean) / std
    x_aug = np.column_stack([np.ones(len(x_scaled)), x_scaled])

    y = y_train.astype(np.float64)
    pos = max(y.sum(), 1.0)
    neg = max(len(y) - pos, 1.0)
    sample_weight = np.where(y == 1, len(y) / (2 * pos), len(y) / (2 * neg))
    sample_weight = sample_weight / sample_weight.mean()

    beta = np.zeros(x_aug.shape[1], dtype=np.float64)
    for _ in range(iterations):
        pred = sigmoid(x_aug @ beta)
        error = (pred - y) * sample_weight
        grad = (x_aug.T @ error) / len(y)
        grad[1:] += l2 * beta[1:]
        beta -= learning_rate * grad

    params = {"mean": mean.tolist(), "std": std.tolist(), "beta": beta.tolist()}
    return beta, params


def score_logistic(x: np.ndarray, params: dict) -> np.ndarray:
    mean = np.array(params["mean"], dtype=np.float64)
    std = np.array(params["std"], dtype=np.float64)
    beta = np.array(params["beta"], dtype=np.float64)
    x_scaled = (x - mean) / std
    x_aug = np.column_stack([np.ones(len(x_scaled)), x_scaled])
    return sigmoid(x_aug @ beta)


def money_fmt(value: float) -> str:
    return f"${value:,.0f}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    dtype = {
        "step": "int16",
        "type": "category",
        "amount": "float64",
        "oldbalanceOrg": "float64",
        "newbalanceOrig": "float64",
        "oldbalanceDest": "float64",
        "newbalanceDest": "float64",
        "isFraud": "int8",
        "isFlaggedFraud": "int8",
    }
    usecols = list(dtype.keys()) + ["nameDest"]
    df = pd.read_csv(DATA_PATH, usecols=usecols, dtype=dtype)

    y = df["isFraud"].to_numpy(np.int8)
    total_rows = len(df)
    total_fraud = int(y.sum())

    type_summary = (
        df.groupby("type", observed=True)
        .agg(
            transactions=("isFraud", "size"),
            fraud_cases=("isFraud", "sum"),
            flagged_cases=("isFlaggedFraud", "sum"),
            total_amount=("amount", "sum"),
            average_amount=("amount", "mean"),
            median_amount=("amount", "median"),
        )
        .reset_index()
    )
    type_summary["fraud_rate"] = type_summary["fraud_cases"] / type_summary["transactions"]
    type_summary = type_summary.sort_values("fraud_rate", ascending=False)

    df["day"] = ((df["step"].astype("int32") - 1) // 24 + 1).astype("int16")
    daily_summary = (
        df.groupby("day", observed=True)
        .agg(transactions=("isFraud", "size"), fraud_cases=("isFraud", "sum"), total_amount=("amount", "sum"))
        .reset_index()
    )
    daily_summary["fraud_rate"] = daily_summary["fraud_cases"] / daily_summary["transactions"]

    fraud_amounts = df.loc[df["isFraud"] == 1, "amount"]
    normal_amounts = df.loc[df["isFraud"] == 0, "amount"]
    quantiles = [0.25, 0.50, 0.75, 0.90, 0.99]
    amount_summary = pd.DataFrame(
        {
            "quantile": quantiles,
            "fraud_amount": fraud_amounts.quantile(quantiles).to_numpy(),
            "normal_amount": normal_amounts.quantile(quantiles).to_numpy(),
        }
    )

    orig_error = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    dest_error = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]
    balance_summary = pd.DataFrame(
        [
            {
                "metric": "origin_balance_exact_after_debit",
                "all_rate": float((orig_error.abs() < 0.01).mean()),
                "fraud_rate": float((orig_error[df["isFraud"] == 1].abs() < 0.01).mean()),
                "normal_rate": float((orig_error[df["isFraud"] == 0].abs() < 0.01).mean()),
            },
            {
                "metric": "destination_balance_exact_after_credit",
                "all_rate": float((dest_error.abs() < 0.01).mean()),
                "fraud_rate": float((dest_error[df["isFraud"] == 1].abs() < 0.01).mean()),
                "normal_rate": float((dest_error[df["isFraud"] == 0].abs() < 0.01).mean()),
            },
            {
                "metric": "origin_account_drained",
                "all_rate": float(((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)).mean()),
                "fraud_rate": float(((df.loc[df["isFraud"] == 1, "oldbalanceOrg"] > 0) & (df.loc[df["isFraud"] == 1, "newbalanceOrig"] == 0)).mean()),
                "normal_rate": float(((df.loc[df["isFraud"] == 0, "oldbalanceOrg"] > 0) & (df.loc[df["isFraud"] == 0, "newbalanceOrig"] == 0)).mean()),
            },
        ]
    )

    split_step = int(df["step"].quantile(0.80, interpolation="higher"))
    train_mask = df["step"] <= split_step
    test_mask = ~train_mask
    if int(df.loc[test_mask, "isFraud"].sum()) == 0:
        split_step = int(df["step"].quantile(0.75, interpolation="higher"))
        train_mask = df["step"] <= split_step
        test_mask = ~train_mask

    train_idx_all = np.flatnonzero(train_mask.to_numpy())
    test_idx = np.flatnonzero(test_mask.to_numpy())
    train_fraud_idx = train_idx_all[y[train_idx_all] == 1]
    train_normal_idx = train_idx_all[y[train_idx_all] == 0]

    rng = np.random.default_rng(RANDOM_SEED)
    max_normals = min(450_000, len(train_normal_idx))
    train_normal_sample = rng.choice(train_normal_idx, size=max_normals, replace=False)
    train_idx = np.concatenate([train_fraud_idx, train_normal_sample])
    rng.shuffle(train_idx)

    x_all, feature_names = make_features(df)
    x_train = x_all[train_idx]
    y_train = y[train_idx]
    x_test = x_all[test_idx]
    y_test = y[test_idx]

    beta, params = fit_logistic_regression(x_train, y_train)
    logistic_scores = score_logistic(x_test, params)

    test_df = df.iloc[test_idx]
    rule_scores = (
        test_df["type"].astype("string").isin(["TRANSFER", "CASH_OUT"])
        & (test_df["oldbalanceOrg"] > 0)
        & (test_df["newbalanceOrig"] == 0)
        & (test_df["amount"] >= test_df["oldbalanceOrg"] * 0.99)
    ).astype(float).to_numpy()
    flag_scores = test_df["isFlaggedFraud"].astype(float).to_numpy()

    metrics = pd.DataFrame(
        [
            classification_metrics(y_test, logistic_scores, "Custom logistic regression"),
            classification_metrics(y_test, rule_scores, "Rule baseline: high-risk drained transfer/cash-out"),
            classification_metrics(y_test, flag_scores, "Built-in isFlaggedFraud flag"),
        ]
    )

    coefficients = pd.DataFrame(
        {
            "feature": ["intercept"] + feature_names,
            "coefficient": beta,
            "abs_coefficient": np.abs(beta),
        }
    ).sort_values("abs_coefficient", ascending=False)

    overview = {
        "dataset": "PaySim1 synthetic mobile money transactions",
        "source_url": "https://www.kaggle.com/datasets/ealaxi/paysim1",
        "rows": int(total_rows),
        "columns": int(len(df.columns) - 1),
        "steps_min": int(df["step"].min()),
        "steps_max": int(df["step"].max()),
        "days": int(df["day"].max()),
        "fraud_cases": total_fraud,
        "fraud_rate": float(total_fraud / total_rows),
        "flagged_fraud_cases": int(df["isFlaggedFraud"].sum()),
        "total_amount": float(df["amount"].sum()),
        "fraud_amount": float(df.loc[df["isFraud"] == 1, "amount"].sum()),
        "split_step": split_step,
        "train_rows_full": int(train_mask.sum()),
        "train_rows_sampled": int(len(train_idx)),
        "test_rows": int(test_mask.sum()),
        "test_fraud_cases": int(y_test.sum()),
        "random_seed": RANDOM_SEED,
    }

    top_fraud_days = daily_summary.sort_values("fraud_cases", ascending=False).head(10)

    type_summary.to_csv(OUT_DIR / "type_summary.csv", index=False)
    daily_summary.to_csv(OUT_DIR / "daily_fraud_summary.csv", index=False)
    amount_summary.to_csv(OUT_DIR / "amount_quantiles.csv", index=False)
    balance_summary.to_csv(OUT_DIR / "balance_quality_summary.csv", index=False)
    metrics.to_csv(OUT_DIR / "model_metrics.csv", index=False)
    coefficients.to_csv(OUT_DIR / "logistic_coefficients.csv", index=False)
    top_fraud_days.to_csv(OUT_DIR / "top_fraud_days.csv", index=False)
    with (OUT_DIR / "project_summary.json").open("w", encoding="utf-8") as f:
        json.dump(overview, f, indent=2, ensure_ascii=False)

    best = metrics.loc[metrics["model"] == "Custom logistic regression"].iloc[0]
    rule = metrics.loc[metrics["model"].str.startswith("Rule baseline")].iloc[0]
    flag = metrics.loc[metrics["model"].str.startswith("Built-in")].iloc[0]
    cashout_transfer_fraud = type_summary.loc[type_summary["type"].isin(["CASH_OUT", "TRANSFER"]), "fraud_cases"].sum()

    report = f"""# PaySim1 Fraud Detection Project

## 1. 项目目标

本项目使用 Kaggle 的 PaySim1 synthetic mobile money transaction 数据集，目标是识别欺诈交易并给出可执行的风控建议。数据是模拟移动支付交易，不包含真实个人隐私信息，因此结论适合作为建模和风控流程演示，不应直接等同真实银行生产表现。

数据来源：{overview["source_url"]}

## 2. 数据概况

- 总交易数：{total_rows:,}
- 欺诈交易数：{total_fraud:,}
- 欺诈率：{overview["fraud_rate"]:.4%}
- 时间跨度：step {overview["steps_min"]} 到 {overview["steps_max"]}，约 {overview["days"]} 天
- 总交易金额：{money_fmt(overview["total_amount"])}
- 欺诈交易金额：{money_fmt(overview["fraud_amount"])}
- 系统自带 `isFlaggedFraud` 标记数：{overview["flagged_fraud_cases"]:,}

## 3. 关键发现

1. 欺诈高度集中在 `TRANSFER` 和 `CASH_OUT` 两类交易中；这两类覆盖欺诈交易 {int(cashout_transfer_fraud):,} 笔，占全部欺诈的 {cashout_transfer_fraud / total_fraud:.2%}。
2. 数据极度不平衡，欺诈率只有 {overview["fraud_rate"]:.4%}，因此不能只看 accuracy，应重点看 Average Precision、召回率、Precision@K 和人工审核比例。
3. 官方 `isFlaggedFraud` 规则非常保守，在 holdout 集上的召回很低；它适合作为高置信度规则，不适合作为完整欺诈检测系统。
4. 账户被清空、交易类型、交易金额与原始余额之间的关系，是最强的风险信号。

## 4. 建模方法

采用按时间步切分的 holdout 验证：`step <= {split_step}` 作为训练期，后续 step 作为测试期。训练时保留全部训练期欺诈样本，并随机抽样最多 450,000 条正常样本，以控制类别不平衡和运行成本。

模型包含三个对照：

- Custom logistic regression：使用 NumPy 实现的加权逻辑回归
- Rule baseline：`TRANSFER/CASH_OUT` 且来源账户近似被清空
- Built-in flag：数据集自带 `isFlaggedFraud`

## 5. Holdout 结果

| Model | ROC AUC | Avg Precision | Best F1 | Precision @ actual fraud count | Recall @ actual fraud count | Review rate for 90% recall |
|---|---:|---:|---:|---:|---:|---:|
| Custom logistic regression | {best["roc_auc"]:.4f} | {best["average_precision"]:.4f} | {best["best_f1"]:.4f} | {best["precision_at_actual_fraud_count"]:.4f} | {best["recall_at_actual_fraud_count"]:.4f} | {best["review_rate_at_90pct_recall"]:.4%} |
| Rule baseline | {rule["roc_auc"]:.4f} | {rule["average_precision"]:.4f} | {rule["best_f1"]:.4f} | {rule["precision_at_actual_fraud_count"]:.4f} | {rule["recall_at_actual_fraud_count"]:.4f} | {rule["review_rate_at_90pct_recall"]:.4%} |
| Built-in flag | {flag["roc_auc"]:.4f} | {flag["average_precision"]:.4f} | {flag["best_f1"]:.4f} | {flag["precision_at_actual_fraud_count"]:.4f} | {flag["recall_at_actual_fraud_count"]:.4f} | {flag["review_rate_at_90pct_recall"]:.4%} |

## 6. 建议

- 使用模型分数做分层处理：最高风险交易可自动冻结或二次验证，中高风险交易进入人工审核，低风险交易继续放行。
- 不建议单独依赖 `isFlaggedFraud`，因为它漏报严重。
- 生产环境应区分“交易前可用特征”和“交易后结算特征”。本项目使用了余额变化字段，适合交易后监控和案例分流；如果用于实时拦截，应重新训练只使用交易前可获得的字段。
- 下一步可加入更强模型，如 Random Forest、Gradient Boosting 或 XGBoost，并做阈值成本优化：误杀成本、漏报成本、人工审核产能三者一起决定阈值。

## 7. 交付文件

- `run_paysim_project.py`：完整可复现实验脚本
- `model_metrics.csv`：模型评估指标
- `type_summary.csv`：交易类型和欺诈率摘要
- `daily_fraud_summary.csv`：按天欺诈趋势
- `PaySim_Fraud_Project_Summary.xlsx`：项目摘要工作簿
"""
    (OUT_DIR / "final_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(overview, indent=2))
    print(metrics.to_string(index=False))


if __name__ == "__main__":
    main()
