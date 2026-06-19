"""
data_cleaner.py — 实时数据清洗 (纯函数, 可用于 Flink UDF)

═══════════════════════════════════════════════════════════════
设计原则: 纯函数 (Pure Function)
═══════════════════════════════════════════════════════════════
  - 输入: dict → 输出: dict | None
  - 无副作用 (不修改全局状态)
  - 可序列化 (可部署为 Flink UDF)
  - 规则与 Spark 批处理版本完全一致

═══════════════════════════════════════════════════════════════
每条清洗规则的业务理由:
═══════════════════════════════════════════════════════════════
  1. 必填字段校验: 缺少 transaction_id 的数据无法追溯, 直接丢弃
  2. 缺失值填充: 传感器故障/系统延迟导致字段为空, 用统计中位数补全
  3. 金额边界: amount<0.5(测试交易) 或 >50000(系统错误) 视为无效
  4. 默认年龄 40: 取整体客户群的中位数, 是安全的缺省假设
  5. Unknown 填充: 类别字段缺失无法推断, "Unknown" 作为单独类别处理

═══════════════════════════════════════════════════════════════
生产环境作为 Flink MapFunction 运行,
本地 Demo 作为 Python 函数调用。
═══════════════════════════════════════════════════════════════
"""

from typing import Dict, Optional
import math


def clean_transaction(txn: dict) -> Optional[dict]:
    """
    实时清洗单笔交易

    规则 (与 Spark 批处理一致):
      1. 必填字段校验
      2. 缺失值默认填充
      3. 异常金额过滤

    Returns:
        清洗后的交易 dict, 如果数据无效返回 None
    """
    # 必填字段
    if not txn.get("transaction_id"):
        return None

    cleaned = {}

    # 交易标识
    cleaned["transaction_id"] = str(txn["transaction_id"])
    cleaned["transaction_time"] = str(txn.get("transaction_time", ""))

    # 金额: 填充 + 边界裁剪
    amount = txn.get("amount")
    if amount is None or (isinstance(amount, float) and math.isnan(amount)):
        amount = 50.0  # 默认中位数
    amount = float(amount)
    if amount < 0.5 or amount > 50000.0:
        return None  # 异常金额, 丢弃
    cleaned["amount"] = amount

    # 客户画像 (缺失 → 默认值)
    cleaned["customer_age"] = int(txn.get("customer_age", 40) or 40)
    cleaned["customer_income"] = float(txn.get("customer_income", 50000) or 50000)
    cleaned["customer_credit_score"] = float(txn.get("customer_credit_score", 650) or 650)

    # 行为特征
    cleaned["distance_from_home_km"] = float(txn.get("distance_from_home_km", 5) or 5)
    cleaned["transaction_count_24h"] = int(txn.get("transaction_count_24h", 1) or 1)
    cleaned["is_weekend"] = int(txn.get("is_weekend", 0) or 0)
    cleaned["is_night"] = int(txn.get("is_night", 0) or 0)

    # 类别特征 (缺失 → Unknown)
    cleaned["merchant_category"] = str(txn.get("merchant_category") or "Unknown")
    cleaned["merchant_name"] = str(txn.get("merchant_name") or "Unknown")
    cleaned["card_type"] = str(txn.get("card_type") or "credit")
    cleaned["device_type"] = str(txn.get("device_type") or "web")

    # 标记
    cleaned["previous_fraud_flag"] = int(txn.get("previous_fraud_flag", 0) or 0)

    # 时间特征
    cleaned["customer_tenure_days"] = int(txn.get("customer_tenure_days", 365) or 365)
    cleaned["card_age_days"] = int(txn.get("card_age_days", 180) or 180)

    # 标签 (可能不存在, 推理时无 label)
    cleaned["label"] = int(txn.get("label", -1) or -1)

    # 客户 ID (用于 Redis 查找)
    cleaned["customer_id"] = str(txn.get("customer_id", cleaned["transaction_id"]))

    return cleaned