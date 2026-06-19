# 信用卡欺诈检测 — Lambda 架构实时 ML 系统

## 项目简介

基于 **Lambda 架构** 的信用卡交易欺诈检测系统：

- **实时层 (Flink)**: 毫秒级交易处理、增量特征工程、模型推理、告警
- **批处理层 (Spark)**: 每日全量特征计算、模型训练、评估上线
- **特征存储 (Redis)**: 在线特征 < 1ms 查询，离线特征存 Iceberg

业务场景：银行信用卡中心需要实时拦截欺诈交易，每日基于全量数据重训模型。

## 架构图

```
Kafka(raw_txns) ──► Flink Streaming ──► 欺诈告警
    │                    │
    │              ┌─────▼──────┐
    │              │   Redis    │ ← 在线特征 (Flink 增量更新)
    │              │ FeatureStore│ ← 静态画像 (Spark 每日同步)
    │              └────────────┘
    │
    └──► Iceberg ──► Spark Daily Batch
         (数据湖)       ├─ 全量特征工程
                        ├─ 模型训练
                        ├─ 评估 & 上线决策
                        └─ Redis 特征同步
```

## 技术栈

| 组件 | 生产环境 | 本地 Demo |
|------|---------|----------|
| 消息队列 | Kafka | Python Queue |
| 流处理 | PyFlink | Python 线程模拟器 |
| 批处理 | PySpark ML | sklearn |
| 在线特征 | Redis | MemoryFeatureStore |
| 离线特征 | Apache Iceberg | Iceberg (同生产) |
| 模型注册 | MLflow | 文件系统 + JSON |

## 项目结构

```
ml_demo/
├── config/
│   ├── streaming_config.py   # Kafka/Redis/Flink 配置
│   └── feature_config.py     # 增量/全量特征定义
├── streaming/                 # 实时流水线
│   ├── kafka_producer.py     # 模拟交易流生成器
│   ├── flink_pipeline.py     # PyFlink 生产代码
│   ├── stream_simulator.py   # 本地线程模拟器
│   └── data_cleaner.py       # 实时数据清洗
├── batch/                     # 批处理流水线
│   ├── spark_daily_train.py  # 每日训练 + 特征工程
│   ├── feature_engineering.py# 全量特征计算
│   └── model_evaluator.py    # 模型评估 & 上线决策
├── feature_store/             # 特征存储
│   ├── redis_client.py       # Redis 在线存储 (生产)
│   ├── memory_store.py       # 内存存储 (开发/测试)
│   ├── feature_merger.py     # 增量+全量特征合并
│   └── iceberg_reader.py     # Iceberg 离线读取
├── model_serving/             # 模型服务
│   ├── inference_engine.py   # 统一推理引擎
│   └── mlflow_registry.py    # 模型注册 & 版本管理
├── run_demo.py                # 一键 Demo
├── docker-compose.yml         # Redis + Kafka 容器
├── [已有] config.py           # 特征/模型配置
├── [已有] generate_data.py    # 历史数据生成
├── [已有] train_model.py      # 单次训练
└── [已有] model_comparison.py # 四模型对比
├── README.md
└── COMPARISON_REPORT.md     # 模型对比报告
```

## 快速开始

### 环境要求

- Python 3.9+
- Java 8 (推荐) / 11 (仅 `generate_data.py` 需要)
- Windows: `winutils.exe` 已内置在 `hadoop/bin/`

### 安装

```bash
pip install -r requirements.txt
```

### 一键 Demo（推荐）

```bash
# 完整流程: 数据生成 → 训练上线 → 实时检测
python run_demo.py

# 自定义参数
python run_demo.py --duration 60 --tps 20 --verbose

# 跳过数据生成 (数据已存在)
python run_demo.py --skip-gen
```

输出：
```
Phase 1: 生成 30,000 行历史数据 → Iceberg 表
Phase 2: 全量特征工程 + 模型训练 + 评估上线
Phase 3: 实时流处理 (30s, 10 TPS) → 告警输出
```

### 手动分步运行

```bash
# 第一步: 生成历史数据
python generate_data.py

# 第二步: 批量训练
python train_model.py

# 第三步: 运行对比实验 (可选)
python model_comparison.py
```

## 特征说明

18 个特征字段：

| 类别 | 字段 | 说明 |
|------|------|------|
| 标识 | `transaction_id` | 交易唯一 ID |
| 时间 | `transaction_time` | 交易时间戳 |
| 数值 | `amount` | 交易金额 |
| 客户 | `customer_age` | 客户年龄 |
| 客户 | `customer_income` | 年收入 |
| 客户 | `customer_credit_score` | 信用评分 |
| 行为 | `distance_from_home_km` | 距家庭地址距离 |
| 行为 | `transaction_count_24h` | 24 小时内交易次数 |
| 行为 | `is_weekend` | 是否周末 |
| 行为 | `is_night` | 是否深夜 (22:00-06:00) |
| 类别 | `merchant_category` | 商户类别 |
| 类别 | `merchant_name` | 商户名称 |
| 类别 | `card_type` | 卡类型 (credit/debit) |
| 类别 | `device_type` | 设备类型 (mobile/web/pos) |
| 历史 | `previous_fraud_flag` | 历史欺诈标记 |
| 时间 | `customer_tenure_days` | 客户注册天数 |
| 时间 | `card_age_days` | 卡片开通天数 |
| 目标 | `label` | 0=正常, 1=欺诈 |

## 数据清洗规则

| 步骤 | 方法 | 说明 |
|------|------|------|
| 去重 | `drop_duplicates` | 按 transaction_id |
| 缺失值-数值 | 中位数填充 | `amount`, `customer_income`, `customer_credit_score` |
| 缺失值-类别 | 'Unknown' 填充 | `merchant_category` 等 |
| 异常值-绝对 | `[0.5, 50000]` | 金额硬截断 |
| 异常值-IQR | Q1 - 1.5×IQR ~ Q3 + 1.5×IQR | 金额分布过滤 |

## 模型对比

| 模型 | AUC-ROC | Recall | Precision | F1 | 耗时 | 模型大小 |
|------|---------|--------|-----------|----|----|---------|
| RandomForest | 0.9999 | **1.0000** | 0.8983 | 0.9464 | 6.3s | 1048 KB |
| LogisticRegression | 0.9999 | **1.0000** | 0.8154 | 0.8983 | 0.4s | 5 KB |
| LightGBM | 0.9999 | 0.9811 | 0.8814 | 0.9286 | 2.4s | 94 KB |
| XGBoost | 0.9999 | 0.9245 | 0.9800 | 0.9515 | 3.0s | 121 KB |

详细对比：见 [COMPARISON_REPORT.md](COMPARISON_REPORT.md)

## 自动化测试

```bash
# 全自动测试 (推荐)
bash run_all.sh

# 快速模式 (跳过数据生成)
bash run_all.sh --quick
```

## 生产部署指南

详细架构文档: [ARCHITECTURE.md](ARCHITECTURE.md)

### 部署步骤

| 步骤 | 操作 | 命令 |
|------|------|------|
| 1 | 启动基础设施 | `docker-compose up -d` |
| 2 | 替换特征存储 | `MemoryFeatureStore` → `RedisFeatureStore` |
| 3 | 部署 Flink Job | `flink run -py streaming/flink_pipeline.py` |
| 4 | 部署每日训练 | Airflow DAG: `batch/spark_daily_train.py` |
| 5 | 启动 MLflow | `mlflow server --backend-store-uri sqlite:///mlflow.db` |
| 6 | 验证全流程 | 发送测试交易 → 检查告警 → 查看 MLflow |

### 生产 vs 本地对照

| 组件 | 本地 Demo | 生产环境 |
|------|----------|---------|
| 消息队列 | Python Queue | Kafka |
| 流处理 | stream_simulator.py | PyFlink |
| 批处理 | sklearn | PySpark ML |
| 在线特征 | MemoryFeatureStore | Redis |
| 离线特征 | Iceberg (Hadoop) | Iceberg (S3/HDFS) |
| 模型注册 | 文件系统 + JSON | MLflow Server |

### 运行结果示例

```
============================================================
  信用卡欺诈检测 — 实时 Lambda 架构 Demo
============================================================
Phase 1/3: 生成历史数据 → Iceberg 表           [OK]
Phase 2/3: 每日批处理 (全量特征 + 模型训练 + 上线)
  模型: AUC=1.0000, Recall=1.0000, F1=0.9464
  决策: PROMOTE                                [OK]
Phase 3/3: 实时流处理 (30s, 10 TPS)
  处理: 300 笔, 告警: 9, 告警率: 3.00%         [OK]
============================================================
```

## 文档索引

| 文档 | 内容 |
|------|------|
| [README.md](README.md) | 项目介绍 & 快速开始 |
| [ARCHITECTURE.md](ARCHITECTURE.md) | 业务方案 & 技术架构 & 流程图 |
| [COMPARISON_REPORT.md](COMPARISON_REPORT.md) | 四模型精度/速度对比 |

## License

MIT
