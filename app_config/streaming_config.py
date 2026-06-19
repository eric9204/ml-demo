"""
streaming_config.py — 实时流处理全局配置

集中管理 Kafka / Redis / Flink / 模拟器的所有连接参数。
"""

import os

# =============================================================================
# Redis 配置
# =============================================================================
REDIS_HOST = os.getenv("REDIS_HOST", "localhost")
REDIS_PORT = int(os.getenv("REDIS_PORT", 6379))
REDIS_DB = int(os.getenv("REDIS_DB", 0))
REDIS_PASSWORD = os.getenv("REDIS_PASSWORD", None)

# Redis Key 命名规范
REDIS_KEY_USER_PROFILE = "user:{user_id}"             # Hash: 静态画像
REDIS_KEY_USER_24H = "user:{user_id}:24h"             # Hash: 24h 滑动窗口
REDIS_KEY_MODEL_CURRENT = "model:current"              # String: 当前生产模型 URI
REDIS_KEY_MODEL_META = "model:meta"                    # Hash: 模型元信息
REDIS_KEY_ALERTS_RECENT = "alerts:recent"             # ZSet: 最近告警 (去重/限流)
REDIS_KEY_DAILY_STATS = "stats:daily"                  # Hash: 每日统计

# 特征 TTL
REDIS_USER_PROFILE_TTL = 86400 * 7     # 7 天
REDIS_USER_24H_TTL = 86400 * 2         # 2 天 (跨天)
REDIS_ALERTS_TTL = 3600                # 1 小时

# =============================================================================
# Kafka 配置
# =============================================================================
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")

KAFKA_TOPIC_RAW_TRANSACTIONS = "raw_transactions"
KAFKA_TOPIC_FRAUD_ALERTS = "fraud_alerts"
KAFKA_TOPIC_FEATURE_UPDATES = "feature_updates"

KAFKA_CONSUMER_GROUP = "fraud_detection_group"

# =============================================================================
# Flink 配置
# =============================================================================
FLINK_JOB_NAME = "FraudDetectionStreaming"
FLINK_CHECKPOINT_INTERVAL_MS = 10000        # 10 秒 checkpoint
FLINK_PARALLELISM = 2                       # 本地并行度
FLINK_WATERMARK_INTERVAL_MS = 1000          # watermark 间隔

# 窗口大小
FLINK_TUMBLING_WINDOW_SEC = 10              # 滚动窗口 (实时聚合)
FLINK_SLIDING_WINDOW_SEC = 60               # 滑动窗口 (趋势计算)
FLINK_ALLOWED_LATENESS_SEC = 5              # 允许迟到

# =============================================================================
# 模拟器配置 (本地 Demo 用)
# =============================================================================
SIMULATOR_TPS = 10                          # 每秒生成交易数
SIMULATOR_FRAUD_RATE = 0.03                 # 欺诈比例
SIMULATOR_DURATION_SEC = 30                 # 模拟时长 (秒), 0 = 无限
SIMULATOR_NUM_USERS = 500                   # 模拟用户数

# 告警限流 (同一用户 N 分钟内只告警一次)
ALERT_RATE_LIMIT_MINUTES = 5

# =============================================================================
# MLflow 配置
# =============================================================================
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", f"file:///{os.path.dirname(os.path.dirname(os.path.abspath(__file__))).replace(os.sep, '/')}/mlruns")
MLFLOW_EXPERIMENT_NAME = "fraud_detection_production"
MLFLOW_MODEL_NAME = "fraud_detector"