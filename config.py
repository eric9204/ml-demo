"""
信用卡欺诈检测项目 — 全局配置中心

设计原则:
  1. 单一数据源 (Single Source of Truth): 所有脚本共享同一份配置，避免口径不一致
  2. 分层管理: 路径/数据Schema/模型超参/阈值分开，各司其职
  3. 可复现: 固定 RANDOM_SEED，保证每次运行结果一致

学习方法:
  - 先看"数据 Schema 字段定义"了解有哪些特征
  - 再看"模型超参数"了解训练配置
  - 最后看其他参数（路径、阈值等）

生产注意:
  - 生产环境从 YAML/环境变量读取配置，不要硬编码
  - 超参数应该由实验确定，不要随意修改
"""

import os

# =============================================================================
# 路径配置
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WAREHOUSE_DIR = os.path.join(BASE_DIR, "warehouse")
MODEL_DIR = os.path.join(BASE_DIR, "models")
TEMP_PARQUET_DIR = os.path.join(BASE_DIR, "temp_parquet")

# Iceberg 表元数据
ICEBERG_CATALOG = "local"
ICEBERG_DATABASE = "demo"
ICEBERG_TABLE = "fraud_transactions"
FULL_TABLE_NAME = f"{ICEBERG_CATALOG}.{ICEBERG_DATABASE}.{ICEBERG_TABLE}"

# =============================================================================
# 数据生成参数
# =============================================================================
NUM_ROWS = 30_000           # 总行数（生产环境实际为每分钟 300 万+）
FRAUD_RATE = 0.03           # 欺诈比例 (3%)
MISSING_RATE = 0.02         # 缺失值比例 (2%)
OUTLIER_RATE = 0.01         # 极端异常值比例 (1%)
RANDOM_SEED = 42

# =============================================================================
# Spark 应用名称
# =============================================================================
SPARK_APP_NAME_DATA = "IcebergFraudDataGenerator"
SPARK_APP_NAME_TRAIN = "IcebergFraudModelTrainer"

# =============================================================================
# 数据 Schema 字段定义
# =============================================================================

# 数值型特征 (参与模型训练)
NUMERIC_FEATURES = [
    "amount",
    "customer_age",
    "customer_income",
    "customer_credit_score",
    "distance_from_home_km",
    "transaction_count_24h",
    "customer_tenure_days",
    "card_age_days",
    "is_weekend",
    "is_night",
    "previous_fraud_flag",
]

# 类别型特征 (需要编码)
CATEGORICAL_FEATURES = [
    "merchant_category",
    "card_type",
    "device_type",
]

# 标识列 / 不参与训练
ID_COLUMN = "transaction_id"
TIMESTAMP_COLUMN = "transaction_time"
LABEL_COLUMN = "label"

# 所有输入列的顺序
ALL_COLUMNS = (
    [ID_COLUMN, TIMESTAMP_COLUMN]
    + NUMERIC_FEATURES
    + CATEGORICAL_FEATURES
    + [LABEL_COLUMN]
)

# =============================================================================
# 商户类别分布 (用于模拟数据)
# =============================================================================
MERCHANT_CATEGORIES = {
    "餐饮": 0.25,
    "零售": 0.30,
    "旅行": 0.15,
    "娱乐": 0.10,
    "医疗": 0.08,
    "交通": 0.07,
    "其他": 0.05,
}

MERCHANT_NAMES = {
    "餐饮": ["美味餐厅", "快餐王", "海鲜阁", "火锅世家", "日料亭"],
    "零售": ["百货大楼", "电子城", "服装坊", "书虫书店", "居家用品"],
    "旅行": ["环球航空", "快捷酒店", "租车行", "景区门票", "邮轮假期"],
    "娱乐": ["影城在线", "游戏世界", "KTV包厢", "健身房", "直播平台"],
    "医疗": ["综合医院", "牙科诊所", "药房网", "体检中心", "眼科医院"],
    "交通": ["加油站", "地铁通", "打车软件", "停车场", "高速收费"],
    "其他": ["教育培训", "保险服务", "物业费", "慈善捐款", "税务缴纳"],
}

DEVICE_TYPES = ["mobile", "web", "pos"]
CARD_TYPES = ["credit", "debit"]

# =============================================================================
# 数据生成 — 分布参数
# =============================================================================
# 正常交易金额：对数正态分布 (mean ≈ $80)
NORMAL_AMOUNT_MEAN = 3.8   # log-space mean
NORMAL_AMOUNT_SIGMA = 0.9  # log-space std

# 欺诈交易金额：对数正态分布 (mean ≈ $500)
FRAUD_AMOUNT_MEAN = 5.8    # log-space mean
FRAUD_AMOUNT_SIGMA = 1.2   # log-space std

# =============================================================================
# 异常值过滤参数
# =============================================================================
# IQR 倍数阈值 (amount 字段)
IQR_MULTIPLIER = 1.5

# 绝对阈值裁剪 (防止 IQR 范围过窄)
AMOUNT_MIN = 0.5            # 最低交易金额
AMOUNT_MAX_CAP = 50000.0    # 最高交易金额硬截断

# =============================================================================
# 模型超参数
# =============================================================================
# Train / Test 分割比例
TRAIN_SPLIT_RATIO = 0.8

# RandomForest 参数
RF_NUM_TREES = 100
RF_MAX_DEPTH = 12
RF_MIN_INSTANCES_PER_NODE = 5
RF_MAX_BINS = 32

# 交叉验证
CV_NUM_FOLDS = 3            # 生产调参建议 5，为加速演示用 3
CV_PARAM_GRID_NUM_TREES = [50, 100]
CV_PARAM_GRID_MAX_DEPTH = [8, 12]
CV_PARAM_GRID_MIN_INSTANCES = [5, 10]

# =============================================================================
# 评估阈值
# =============================================================================
# 概率阈值 (默认 0.5，可根据业务调整)
PROBABILITY_THRESHOLD = 0.5
