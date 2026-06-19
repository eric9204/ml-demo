"""
redis_client.py — Redis 特征存储客户端

提供在线特征读写的统一接口:
  - 静态画像 (HSET/HGET)
  - 24h 聚合 (HINCRBY 原子累加)
  - 模型版本管理
  - 告警缓存 & 限流
"""

import time
import json
from typing import Optional, Dict, Any
import redis

from app_config.streaming_config import (
    REDIS_HOST, REDIS_PORT, REDIS_DB, REDIS_PASSWORD,
    REDIS_KEY_USER_PROFILE, REDIS_KEY_USER_24H,
    REDIS_KEY_MODEL_CURRENT, REDIS_KEY_MODEL_META,
    REDIS_KEY_ALERTS_RECENT, REDIS_KEY_DAILY_STATS,
    REDIS_USER_PROFILE_TTL, REDIS_USER_24H_TTL,
    REDIS_ALERTS_TTL, ALERT_RATE_LIMIT_MINUTES,
)


class RedisFeatureStore:
    """Redis 在线特征存储"""

    def __init__(self):
        self.client = redis.Redis(
            host=REDIS_HOST,
            port=REDIS_PORT,
            db=REDIS_DB,
            password=REDIS_PASSWORD,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3,
        )
        self._check_connection()

    def _check_connection(self):
        try:
            self.client.ping()
            print("[redis] 连接成功")
        except Exception as e:
            print(f"[redis] 连接失败: {e}")
            print("[redis] 将以无缓存模式运行")

    # =========================================================================
    # 静态画像 (每天 Spark 写入一次)
    # =========================================================================

    def set_user_profile(self, user_id: str, profile: Dict[str, Any]):
        """写入用户静态画像"""
        key = REDIS_KEY_USER_PROFILE.format(user_id=user_id)
        # 确保所有值都是字符串
        str_profile = {k: str(v) for k, v in profile.items()}
        self.client.hset(key, mapping=str_profile)
        self.client.expire(key, REDIS_USER_PROFILE_TTL)

    def get_user_profile(self, user_id: str) -> Dict[str, str]:
        """读取用户静态画像"""
        key = REDIS_KEY_USER_PROFILE.format(user_id=user_id)
        return self.client.hgetall(key)

    # =========================================================================
    # 24h 聚合特征 (Flink 实时增量更新 + Spark 每日全量覆盖)
    # =========================================================================

    def set_daily_agg(self, user_id: str, agg: Dict[str, Any]):
        """Spark 写入全量 24h 聚合"""
        key = REDIS_KEY_USER_24H.format(user_id=user_id)
        str_agg = {k: str(v) for k, v in agg.items()}
        self.client.hset(key, mapping=str_agg)
        self.client.expire(key, REDIS_USER_24H_TTL)

    def incr_txn_count(self, user_id: str) -> int:
        """原子递增今日交易次数 (Flink 调用)"""
        key = REDIS_KEY_USER_24H.format(user_id=user_id)
        new_val = self.client.hincrby(key, "today_cnt", 1)
        self.client.expire(key, REDIS_USER_24H_TTL)
        return new_val

    def incr_total_amount(self, user_id: str, amount: float) -> float:
        """原子累加今日交易金额"""
        key = REDIS_KEY_USER_24H.format(user_id=user_id)
        new_val = self.client.hincrbyfloat(key, "today_total_amt", amount)
        self.client.expire(key, REDIS_USER_24H_TTL)
        return new_val

    def update_max_amount(self, user_id: str, amount: float):
        """更新今日最大金额 (仅当更大时)"""
        key = REDIS_KEY_USER_24H.format(user_id=user_id)
        current = self.client.hget(key, "today_max_amt")
        if current is None or float(current) < amount:
            self.client.hset(key, "today_max_amt", str(amount))
        self.client.expire(key, REDIS_USER_24H_TTL)

    def update_last_txn_time(self, user_id: str, timestamp: float):
        """更新最近交易时间"""
        key = REDIS_KEY_USER_24H.format(user_id=user_id)
        self.client.hset(key, "last_ts", str(timestamp))
        self.client.expire(key, REDIS_USER_24H_TTL)

    def get_daily_agg(self, user_id: str) -> Dict[str, str]:
        """读取 24h 聚合特征"""
        key = REDIS_KEY_USER_24H.format(user_id=user_id)
        return self.client.hgetall(key)

    # =========================================================================
    # 模型版本管理
    # =========================================================================

    def set_current_model(self, model_uri: str, metrics: Dict[str, Any]):
        """更新当前生产模型"""
        self.client.set(REDIS_KEY_MODEL_CURRENT, model_uri)
        self.client.hset(REDIS_KEY_MODEL_META, mapping={
            "uri": model_uri,
            "updated_at": str(time.time()),
            **{k: str(v) for k, v in metrics.items()},
        })

    def get_current_model_uri(self) -> Optional[str]:
        """获取当前生产模型 URI"""
        return self.client.get(REDIS_KEY_MODEL_CURRENT)

    def get_model_meta(self) -> Dict[str, str]:
        """获取模型元信息"""
        return self.client.hgetall(REDIS_KEY_MODEL_META)

    # =========================================================================
    # 告警管理 (去重 & 限流)
    # =========================================================================

    def should_alert(self, user_id: str) -> bool:
        """
        检查是否应发送告警 (限流: 同一用户 5 分钟内不重复告警)
        """
        score = self.client.zscore(REDIS_KEY_ALERTS_RECENT, user_id)
        if score is None:
            return True
        # score = 上次告警时间戳
        elapsed = time.time() - score
        return elapsed > (ALERT_RATE_LIMIT_MINUTES * 60)

    def record_alert(self, user_id: str, txn_id: str, fraud_prob: float):
        """记录告警"""
        self.client.zadd(REDIS_KEY_ALERTS_RECENT, {user_id: time.time()})
        self.client.expire(REDIS_KEY_ALERTS_RECENT, REDIS_ALERTS_TTL)

    def get_alert_count(self) -> int:
        """获取当前窗口内告警数"""
        # 清理过期
        cutoff = time.time() - REDIS_ALERTS_TTL
        self.client.zremrangebyscore(REDIS_KEY_ALERTS_RECENT, 0, cutoff)
        return self.client.zcard(REDIS_KEY_ALERTS_RECENT)

    # =========================================================================
    # 每日统计
    # =========================================================================

    def incr_daily_stat(self, stat_name: str, delta: int = 1):
        self.client.hincrby(REDIS_KEY_DAILY_STATS, stat_name, delta)

    def get_daily_stats(self) -> Dict[str, str]:
        return self.client.hgetall(REDIS_KEY_DAILY_STATS)

    def reset_daily_stats(self):
        self.client.delete(REDIS_KEY_DAILY_STATS)

    # =========================================================================
    # 批量操作
    # =========================================================================

    def batch_set_user_profiles(self, profiles: Dict[str, Dict[str, Any]]):
        """批量写入用户画像 (Spark 每日同步)"""
        pipe = self.client.pipeline()
        for user_id, profile in profiles.items():
            key = REDIS_KEY_USER_PROFILE.format(user_id=user_id)
            str_profile = {k: str(v) for k, v in profile.items()}
            pipe.hset(key, mapping=str_profile)
            pipe.expire(key, REDIS_USER_PROFILE_TTL)
        pipe.execute()
        print(f"[redis] 批量写入 {len(profiles)} 个用户画像")

    def reset_user_windows(self):
        """每日零点重置增量特征窗口 (Spark 全量覆盖后调用)"""
        # 批量删除 today_* 字段
        pattern = REDIS_KEY_USER_24H.format(user_id="*")
        keys = list(self.client.scan_iter(match=pattern, count=100))
        pipe = self.client.pipeline()
        for key in keys:
            pipe.hdel(key, "today_cnt", "today_total_amt", "today_max_amt")
        pipe.execute()
        print(f"[redis] 重置 {len(keys)} 个用户的增量窗口")