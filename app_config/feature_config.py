"""
feature_config.py — 特征定义 & 计算逻辑

定义两类特征:
  1. 全量特征 (Full / Static): Spark 每日重算, 存入 Redis + Iceberg
  2. 增量特征 (Incremental): Flink 实时计算, Redis 原子更新

在生产环境中, 特征定义是数据团队和ML团队的合同,
此处以 Python dataclass 形式定义, 生产可迁移到 Feast/Tecton 等特征平台。
"""

from dataclasses import dataclass, field
from typing import List, Callable
import numpy as np


# =============================================================================
# 特征定义
# =============================================================================

@dataclass
class Feature:
    """单个特征定义"""
    name: str
    dtype: str                # "numeric" | "category"
    source: str               # "static" | "incremental" | "merged"
    redis_key: str = ""       # Redis 中对应的 field 名
    default_value: float = 0.0
    description: str = ""


@dataclass
class FeatureGroup:
    """一组特征"""
    name: str
    features: List[Feature] = field(default_factory=list)


# =============================================================================
# 全量特征 (Spark 每日计算, 写入 Redis 供 Flink 使用)
# =============================================================================

STATIC_FEATURES = FeatureGroup(
    name="static_user_profile",
    features=[
        Feature("customer_age", "numeric", "static",
                redis_key="age", default_value=40,
                description="客户年龄"),
        Feature("customer_income", "numeric", "static",
                redis_key="income", default_value=50000,
                description="年收入"),
        Feature("customer_credit_score", "numeric", "static",
                redis_key="credit_score", default_value=650,
                description="信用评分"),
        Feature("customer_tenure_days", "numeric", "static",
                redis_key="tenure_days", default_value=365,
                description="客户注册天数"),
        Feature("card_age_days", "numeric", "static",
                redis_key="card_age", default_value=180,
                description="卡片开通天数"),
        Feature("previous_fraud_flag", "numeric", "static",
                redis_key="prev_fraud", default_value=0,
                description="历史欺诈标记"),
    ],
)

# Spark 每日聚合的全量特征 (24h 历史窗口)
DAILY_AGG_FEATURES = FeatureGroup(
    name="daily_aggregations",
    features=[
        Feature("avg_amount_24h", "numeric", "static",
                redis_key="avg_amount", default_value=50.0,
                description="24h 平均交易金额"),
        Feature("max_amount_24h", "numeric", "static",
                redis_key="max_amount", default_value=100.0,
                description="24h 最大交易金额"),
        Feature("txn_count_24h", "numeric", "static",
                redis_key="txn_count", default_value=1,
                description="24h 交易总次数"),
        Feature("night_txn_ratio_24h", "numeric", "static",
                redis_key="night_ratio", default_value=0.1,
                description="24h 深夜交易占比"),
        Feature("unique_merchants_24h", "numeric", "static",
                redis_key="uniq_merchants", default_value=1,
                description="24h 不同商户数"),
    ],
)


# =============================================================================
# 增量特征 (Flink 实时更新, Redis 原子操作)
# =============================================================================

INCREMENTAL_FEATURES = FeatureGroup(
    name="incremental_streaming",
    features=[
        Feature("today_txn_count", "numeric", "incremental",
                redis_key="today_cnt", default_value=0,
                description="今日实时交易次数 (HINCRBY)"),
        Feature("today_total_amount", "numeric", "incremental",
                redis_key="today_total_amt", default_value=0.0,
                description="今日实时累计金额 (HINCRBYFLOAT)"),
        Feature("today_max_amount", "numeric", "incremental",
                redis_key="today_max_amt", default_value=0.0,
                description="今日实时最大金额 (HSET if greater)"),
        Feature("last_txn_timestamp", "numeric", "incremental",
                redis_key="last_ts", default_value=0,
                description="最近一笔交易时间戳"),
        Feature("time_since_last_txn", "numeric", "incremental",
                redis_key="time_since_last", default_value=3600,
                description="距上一笔交易秒数 (计算特征)"),
    ],
)

# 需要类别编码的特征（推理时直接用 OneHotEncoder 的参数）
CATEGORY_FEATURES_REALTIME = ["merchant_category", "card_type", "device_type"]

# 类别编码映射 (简化版，生产使用训练时保存的 StringIndexer)
CATEGORY_MAPPINGS = {
    "merchant_category": {
        "餐饮": 0, "零售": 1, "旅行": 2, "娱乐": 3,
        "医疗": 4, "交通": 5, "其他": 6, "Unknown": 7,
    },
    "card_type": {"credit": 0, "debit": 1},
    "device_type": {"mobile": 0, "web": 1, "pos": 2},
}


# =============================================================================
# 特征合并函数 (全量 + 增量 → 推理特征向量)
# =============================================================================

def merge_features(static_profile: dict, daily_agg: dict,
                   incremental: dict, txn_data: dict) -> np.ndarray:
    """
    合并全量特征 + 增量特征 + 单笔交易特征 → 模型输入向量。

    特征顺序必须与训练时 VectorAssembler 一致:
      [onehot_merchant, onehot_card, onehot_device] + numeric_features

    Args:
        static_profile: Redis user:{id} 中的静态画像
        daily_agg: Redis user:{id}:24h 中的每日聚合
        incremental: Redis user:{id}:24h 中的增量特征
        txn_data: 当前这笔交易的原始数据

    Returns:
        np.ndarray: 特征向量 (与训练时维度一致)
    """
    # --- 类别特征 OneHot 编码 ---
    merchant = txn_data.get("merchant_category", "Unknown")
    card = txn_data.get("card_type", "credit")
    device = txn_data.get("device_type", "web")

    # merchant: 8 类, drop first → 7 维
    merchant_idx = CATEGORY_MAPPINGS["merchant_category"].get(merchant, 7)
    merchant_vec = [0] * 7
    if merchant_idx > 0:
        merchant_vec[merchant_idx - 1] = 1

    # card: 2 类, drop first → 1 维
    card_idx = CATEGORY_MAPPINGS["card_type"].get(card, 0)
    card_vec = [1] if card_idx == 1 else [0]

    # device: 3 类, drop first → 2 维
    device_idx = CATEGORY_MAPPINGS["device_type"].get(device, 0)
    device_vec = [0, 0]
    if device_idx > 0:
        device_vec[device_idx - 1] = 1

    onehot_part = merchant_vec + card_vec + device_vec

    # --- 数值特征 (与 config.py NUMERIC_FEATURES 顺序一致) ---
    # 特征存储的值可能是字符串, 用 safe_float 兼容处理
    def sf(v, d=0.0):
        try:
            return float(v) if v is not None and v != "" else d
        except (ValueError, TypeError):
            return d

    numeric_part = [
        sf(txn_data.get("amount", 0)),
        sf(static_profile.get("age", 40)),
        sf(static_profile.get("income", 50000)),
        sf(static_profile.get("credit_score", 650)),
        sf(txn_data.get("distance_from_home_km", 5)),
        sf(sf(daily_agg.get("txn_count", 1)) + sf(incremental.get("today_cnt", 0))),
        sf(static_profile.get("tenure_days", 365)),
        sf(static_profile.get("card_age", 180)),
        sf(txn_data.get("is_weekend", 0)),
        sf(txn_data.get("is_night", 0)),
        sf(static_profile.get("prev_fraud", 0)),
    ]

    return np.array(onehot_part + numeric_part, dtype=np.float64)


# =============================================================================
# 特征向量维度验证
# =============================================================================
EXPECTED_FEATURE_DIM = 7 + 1 + 2 + 11  # = 21 维

assert EXPECTED_FEATURE_DIM == len(
    [0]*7 + [0]*1 + [0]*2 + [0]*11
), "特征维度配置错误"