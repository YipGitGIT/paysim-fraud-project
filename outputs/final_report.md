# PaySim1 Fraud Detection Project

## 1. 项目目标

本项目使用 Kaggle 的 PaySim1 synthetic mobile money transaction 数据集，目标是识别欺诈交易并给出可执行的风控建议。数据是模拟移动支付交易，不包含真实个人隐私信息，因此结论适合作为建模和风控流程演示，不应直接等同真实银行生产表现。

数据来源：https://www.kaggle.com/datasets/ealaxi/paysim1

## 2. 数据概况

- 总交易数：6,362,620
- 欺诈交易数：8,213
- 欺诈率：0.1291%
- 时间跨度：step 1 到 743，约 31 天
- 总交易金额：$1,144,392,944,760
- 欺诈交易金额：$12,056,415,428
- 系统自带 `isFlaggedFraud` 标记数：16

## 3. 关键发现

1. 欺诈高度集中在 `TRANSFER` 和 `CASH_OUT` 两类交易中；这两类覆盖欺诈交易 8,213 笔，占全部欺诈的 100.00%。
2. 数据极度不平衡，欺诈率只有 0.1291%，因此不能只看 accuracy，应重点看 Average Precision、召回率、Precision@K 和人工审核比例。
3. 官方 `isFlaggedFraud` 规则非常保守，在 holdout 集上的召回很低；它适合作为高置信度规则，不适合作为完整欺诈检测系统。
4. 账户被清空、交易类型、交易金额与原始余额之间的关系，是最强的风险信号。

## 4. 建模方法

采用按时间步切分的 holdout 验证：`step <= 355` 作为训练期，后续 step 作为测试期。训练时保留全部训练期欺诈样本，并随机抽样最多 450,000 条正常样本，以控制类别不平衡和运行成本。

模型包含三个对照：

- Custom logistic regression：使用 NumPy 实现的加权逻辑回归
- Rule baseline：`TRANSFER/CASH_OUT` 且来源账户近似被清空
- Built-in flag：数据集自带 `isFlaggedFraud`

## 5. Holdout 结果

| Model | ROC AUC | Avg Precision | Best F1 | Precision @ actual fraud count | Recall @ actual fraud count | Review rate for 90% recall |
|---|---:|---:|---:|---:|---:|---:|
| Custom logistic regression | 0.9977 | 0.9941 | 0.9961 | 0.9939 | 0.9939 | 0.3063% |
| Rule baseline | 0.9269 | 0.0855 | 0.1071 | 0.0849 | 0.0849 | 12.9884% |
| Built-in flag | 0.7719 | 0.0126 | 0.0210 | 0.0111 | 0.0111 | 99.0880% |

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
