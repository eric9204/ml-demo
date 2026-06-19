"""
memory_store.py — 内存特征存储 (开发/测试用, 接口与 RedisFeatureStore 一致)

生产环境替换为 redis_client.RedisFeatureStore。
两个实现遵循相同接口, 通过依赖注入切换。
"""

import time
import threading
from typing import Dict, Optional, Any


class MemoryFeatureStore:
    """线程安全的内存特征存储, 用于本地开发测试"""

    def __init__(self):
        self._lock = threading.Lock()
        self._profiles: Dict[str, Dict[str, str]] = {}     # user:{id}
        self._daily_agg: Dict[str, Dict[str, str]] = {}    # user:{id}:24h
        self._model_current: Optional[str] = None
        self._model_meta: Dict[str, str] = {}
        self._alerts: Dict[str, float] = {}                # user_id → timestamp
        self._stats: Dict[str, int] = {}

    # ===== 静态画像 =====
    def set_user_profile(self, user_id: str, profile: Dict[str, Any]):
        with self._lock:
            self._profiles[user_id] = {k: str(v) for k, v in profile.items()}

    def get_user_profile(self, user_id: str) -> Dict[str, str]:
        return self._profiles.get(user_id, {})

    # ===== 每日聚合 =====
    def set_daily_agg(self, user_id: str, agg: Dict[str, Any]):
        with self._lock:
            self._daily_agg[user_id] = {k: str(v) for k, v in agg.items()}

    def incr_txn_count(self, user_id: str) -> int:
        with self._lock:
            d = self._daily_agg.setdefault(user_id, {})
            val = int(d.get("today_cnt", "0")) + 1
            d["today_cnt"] = str(val)
            return val

    def incr_total_amount(self, user_id: str, amount: float) -> float:
        with self._lock:
            d = self._daily_agg.setdefault(user_id, {})
            val = float(d.get("today_total_amt", "0")) + amount
            d["today_total_amt"] = str(round(val, 2))
            return val

    def update_max_amount(self, user_id: str, amount: float):
        with self._lock:
            d = self._daily_agg.setdefault(user_id, {})
            current = float(d.get("today_max_amt", "0"))
            if amount > current:
                d["today_max_amt"] = str(amount)

    def update_last_txn_time(self, user_id: str, timestamp: float):
        with self._lock:
            d = self._daily_agg.setdefault(user_id, {})
            d["last_ts"] = str(timestamp)

    def get_daily_agg(self, user_id: str) -> Dict[str, str]:
        return self._daily_agg.get(user_id, {})

    # ===== 模型版本 =====
    def set_current_model(self, model_uri: str, metrics: Dict[str, Any]):
        with self._lock:
            self._model_current = model_uri
            self._model_meta = {
                "uri": model_uri,
                "updated_at": str(time.time()),
                **{k: str(v) for k, v in metrics.items()},
            }

    def get_current_model_uri(self) -> Optional[str]:
        return self._model_current

    def get_model_meta(self) -> Dict[str, str]:
        return self._model_meta

    # ===== 告警管理 =====
    def should_alert(self, user_id: str) -> bool:
        last = self._alerts.get(user_id, 0)
        from app_config.streaming_config import ALERT_RATE_LIMIT_MINUTES
        return (time.time() - last) > (ALERT_RATE_LIMIT_MINUTES * 60)

    def record_alert(self, user_id: str, txn_id: str, fraud_prob: float):
        self._alerts[user_id] = time.time()

    def get_alert_count(self) -> int:
        return len(self._alerts)

    # ===== 批量操作 =====
    def batch_set_user_profiles(self, profiles: Dict[str, Dict[str, Any]]):
        with self._lock:
            for uid, p in profiles.items():
                self._profiles[uid] = {k: str(v) for k, v in p.items()}

    def reset_user_windows(self):
        with self._lock:
            for d in self._daily_agg.values():
                for key in ["today_cnt", "today_total_amt", "today_max_amt"]:
                    d.pop(key, None)

    # ===== 统计 =====
    def incr_daily_stat(self, stat_name: str, delta: int = 1):
        with self._lock:
            self._stats[stat_name] = self._stats.get(stat_name, 0) + delta

    def get_daily_stats(self) -> Dict[str, str]:
        return {k: str(v) for k, v in self._stats.items()}

    def reset_daily_stats(self):
        with self._lock:
            self._stats.clear()