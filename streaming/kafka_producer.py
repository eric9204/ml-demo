"""
kafka_producer.py — 模拟交易流生成器

生成模拟的信用卡交易流, 推送到 Kafka (或 Python Queue):
  - 每秒 SIMULATOR_TPS 笔交易
  - 3% 欺诈率
  - 交易特征分布与 generate_data.py 一致

生产环境: Kafka Producer
本地 Demo: threading + queue.Queue
"""

import time
import random
import threading
import uuid
from queue import Queue
from typing import Callable
import numpy as np

from app_config.streaming_config import (
    SIMULATOR_TPS, SIMULATOR_FRAUD_RATE, SIMULATOR_DURATION_SEC,
    SIMULATOR_NUM_USERS,
)
from config import (
    NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    MERCHANT_CATEGORIES, DEVICE_TYPES, CARD_TYPES,
    NORMAL_AMOUNT_MEAN, NORMAL_AMOUNT_SIGMA,
    FRAUD_AMOUNT_MEAN, FRAUD_AMOUNT_SIGMA,
    RANDOM_SEED,
)


class TransactionStreamGenerator:
    """
    交易流生成器

    生产环境: 替换为 Kafka Producer, 从真实数据源读取
    本地 Demo: 随机生成模拟交易, 推送至 Queue
    """

    def __init__(self, seed: int = RANDOM_SEED):
        self.rng = np.random.RandomState(seed)
        self.txn_counter = 0
        self.user_ids = [f"USR_{i:06d}" for i in range(SIMULATOR_NUM_USERS)]

    def generate_one(self) -> dict:
        """生成一笔模拟交易"""
        self.txn_counter += 1
        is_fraud = self.rng.random() < SIMULATOR_FRAUD_RATE

        # 金额
        if is_fraud:
            amount = np.round(self.rng.lognormal(FRAUD_AMOUNT_MEAN, FRAUD_AMOUNT_SIGMA), 2)
        else:
            amount = np.round(self.rng.lognormal(NORMAL_AMOUNT_MEAN, NORMAL_AMOUNT_SIGMA), 2)
        amount = max(0.5, min(amount, 50000.0))

        # 用户 & 行为
        user_id = self.rng.choice(self.user_ids)
        if is_fraud:
            distance = np.round(self.rng.exponential(scale=50), 2)
            txn_count = int(self.rng.poisson(lam=8) + 2)
            is_night = 1 if self.rng.random() < 0.3 else 0
            device = self.rng.choice(DEVICE_TYPES, p=[0.55, 0.30, 0.15])
        else:
            distance = np.round(self.rng.exponential(scale=5), 2)
            txn_count = int(self.rng.poisson(lam=1.5))
            is_night = 1 if self.rng.random() < 0.08 else 0
            device = self.rng.choice(DEVICE_TYPES, p=[0.25, 0.30, 0.45])

        # 类别
        cats = list(MERCHANT_CATEGORIES.keys())
        cat_probs = list(MERCHANT_CATEGORIES.values())
        merchant = self.rng.choice(cats, p=np.array(cat_probs) / sum(cat_probs))
        card = self.rng.choice(CARD_TYPES, p=[0.65, 0.35])

        txn_id = f"TXN_STREAM_{int(time.time()*1000)}_{self.txn_counter:07d}"

        return {
            "transaction_id": txn_id,
            "transaction_time": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "amount": amount,
            "customer_age": int(np.clip(self.rng.normal(40, 12), 18, 85)),
            "customer_income": np.round(np.clip(self.rng.lognormal(10.8, 0.6), 10000, 500000), 2),
            "customer_credit_score": float(np.clip(self.rng.normal(650, 80), 300, 850)),
            "distance_from_home_km": distance,
            "transaction_count_24h": np.clip(txn_count, 0, 30),
            "is_weekend": 1 if time.localtime().tm_wday >= 5 else 0,
            "is_night": is_night,
            "merchant_category": merchant,
            "merchant_name": f"{merchant}_商户",
            "card_type": card,
            "device_type": device,
            "previous_fraud_flag": int(self.rng.random() < 0.35 if is_fraud else self.rng.random() < 0.03),
            "customer_tenure_days": int(np.clip(self.rng.exponential(500), 1, 5000)),
            "card_age_days": int(np.clip(self.rng.exponential(90 if is_fraud else 300), 1, 3000)),
            "label": int(is_fraud),
            "customer_id": user_id,
        }

    def run_stream(self, queue: Queue, stop_event: threading.Event,
                   callback: Callable = None):
        """
        启动交易生成流

        Args:
            queue: Python Queue, 推送交易到此队列
            stop_event: 停止信号
            callback: 每笔交易推送后的回调
        """
        start_time = time.time()
        txn_in_second = 0
        last_report = start_time

        print(f"[producer] 启动交易流: {SIMULATOR_TPS} TPS, "
              f"欺诈率 {SIMULATOR_FRAUD_RATE*100:.0f}%, "
              f"用户 {SIMULATOR_NUM_USERS} 人")

        while not stop_event.is_set():
            loop_start = time.time()

            # 生成 SIMULATOR_TPS 笔交易
            for _ in range(SIMULATOR_TPS):
                txn = self.generate_one()
                queue.put(txn)
                txn_in_second += 1

                if callback:
                    callback(txn)

            # 速率控制: 每秒一批
            elapsed = time.time() - loop_start
            if elapsed < 1.0:
                time.sleep(1.0 - elapsed)

            # 每秒统计
            if time.time() - last_report >= 5.0:
                rate = txn_in_second / (time.time() - last_report)
                qsize = queue.qsize()
                print(f"[producer] 已生成 {self.txn_counter:,} 笔, "
                      f"速率 {rate:.0f} TPS, 队列深度 {qsize}")
                txn_in_second = 0
                last_report = time.time()

            # 时长控制
            if SIMULATOR_DURATION_SEC > 0:
                if time.time() - start_time >= SIMULATOR_DURATION_SEC:
                    print(f"[producer] 达到设定时长 {SIMULATOR_DURATION_SEC}s, 停止生成")
                    break

        print(f"[producer] 流生成结束, 总计 {self.txn_counter:,} 笔")