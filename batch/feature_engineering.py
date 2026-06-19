"""
feature_engineering.py — 全量特征工程 (Spark / pandas)

每日运行, 从 Iceberg 表读取前一天数据:
  1. 计算用户级别的全量聚合特征
  2. 输出到: Redis (在线) + Iceberg (离线特征表)

生产环境: PySpark DataFrame API
本地 Demo: pandas 实现 (逻辑一致, API 可迁移)
"""

import os
import time
from collections import defaultdict
import numpy as np
import pandas as pd

from feature_store.iceberg_reader import IcebergReader
from config import NUMERIC_FEATURES, CATEGORICAL_FEATURES


class FullFeatureEngineer:
    """全量特征工程器"""

    def __init__(self, store=None):
        self.store = store
        self.reader = IcebergReader()

    def compute_user_profiles(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算用户静态画像 (最慢变化, 每日更新)

        返回: DataFrame with columns [user_id, age, income, credit_score,
               tenure_days, card_age, prev_fraud, ...]
        """
        print("[features] 计算用户画像 ...")
        t0 = time.time()

        # 按用户 ID 聚合 (兼容历史数据和流数据)
        if "customer_id" in df.columns:
            df["user_id"] = df["customer_id"].fillna(df["transaction_id"].str[:15])
        else:
            df["user_id"] = df["transaction_id"].str[:15]

        # 取每个用户最新一笔交易作为画像
        profiles = df.groupby("user_id").agg(
            age=("customer_age", "last"),
            income=("customer_income", "last"),
            credit_score=("customer_credit_score", "last"),
            tenure_days=("customer_tenure_days", "max"),
            card_age=("card_age_days", "max"),
            prev_fraud=("previous_fraud_flag", "max"),
        ).reset_index()

        elapsed = time.time() - t0
        print(f"[features]   用户数: {len(profiles):,}, 耗时 {elapsed:.2f}s")
        return profiles

    def compute_daily_aggregations(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算 24h 聚合特征 (每日重算)

        返回: DataFrame with [user_id, avg_amount, max_amount,
              txn_count, night_ratio, unique_merchants]
        """
        print("[features] 计算 24h 聚合特征 ...")
        t0 = time.time()

        if "customer_id" in df.columns:
            df["user_id"] = df["customer_id"].fillna(df["transaction_id"].str[:15])
        else:
            df["user_id"] = df["transaction_id"].str[:15]

        daily = df.groupby("user_id").agg(
            avg_amount=("amount", "mean"),
            max_amount=("amount", "max"),
            txn_count=("transaction_id", "count"),
            night_ratio=("is_night", "mean"),
            unique_merchants=("merchant_name", "nunique"),
        ).reset_index()

        elapsed = time.time() - t0
        print(f"[features]   用户数: {len(daily):,}, 耗时 {elapsed:.2f}s")
        return daily

    def sync_to_store(self, profiles: pd.DataFrame, daily: pd.DataFrame):
        """将全量特征同步到在线存储 (Redis / Memory)"""
        if self.store is None:
            print("[features] 无在线存储, 跳过同步")
            return

        print("[features] 同步特征到在线存储 ...")
        t0 = time.time()

        # 合并画像 + 聚合
        merged = profiles.merge(daily, on="user_id", how="outer", suffixes=("", "_daily"))

        count = 0
        for _, row in merged.iterrows():
            uid = row["user_id"]
            profile = {
                "age": row.get("age", 40),
                "income": row.get("income", 50000),
                "credit_score": row.get("credit_score", 650),
                "tenure_days": row.get("tenure_days", 365),
                "card_age": row.get("card_age", 180),
                "prev_fraud": row.get("prev_fraud", 0),
            }
            agg = {
                "avg_amount": row.get("avg_amount", 50),
                "max_amount": row.get("max_amount", 100),
                "txn_count": row.get("txn_count", 1),
                "night_ratio": row.get("night_ratio", 0.1),
                "uniq_merchants": row.get("unique_merchants", 1),
            }
            self.store.set_user_profile(uid, profile)
            self.store.set_daily_agg(uid, agg)
            count += 1

        elapsed = time.time() - t0
        print(f"[features]   同步 {count:,} 用户, 耗时 {elapsed:.2f}s")

    def run_daily(self):
        """每日特征工程主流程"""
        print("\n" + "=" * 60)
        print("[features] 全量特征工程 - 每日批处理")
        print("=" * 60)

        # 从 Iceberg 读取全量数据
        df = self.reader.read_all()
        print(f"[features] 读取 {len(df):,} 行")

        # 计算特征
        profiles = self.compute_user_profiles(df)
        daily = self.compute_daily_aggregations(df)

        # 同步到在线存储
        self.sync_to_store(profiles, daily)

        # 重置增量窗口 (新的一天)
        if self.store:
            self.store.reset_user_windows()

        print(f"[features] 全量特征工程完成\n")