"""
iceberg_reader.py — Iceberg 离线特征读取

从 Iceberg 表读取历史数据, 供 Spark 批处理使用。
"""

import os
import pandas as pd

from config import WAREHOUSE_DIR, ICEBERG_DATABASE, ICEBERG_TABLE


class IcebergReader:
    """Iceberg 离线数据读取器"""

    def __init__(self):
        self.data_dir = os.path.join(
            WAREHOUSE_DIR, ICEBERG_DATABASE, ICEBERG_TABLE, "data"
        )

    def read_all(self) -> pd.DataFrame:
        """读取全量数据"""
        if not os.path.exists(self.data_dir):
            raise FileNotFoundError(f"Iceberg 数据目录不存在: {self.data_dir}")
        return pd.read_parquet(self.data_dir)

    def read_time_range(self, start_ts: str, end_ts: str) -> pd.DataFrame:
        """按时间范围读取"""
        df = self.read_all()
        df["transaction_time"] = pd.to_datetime(df["transaction_time"])
        return df[(df["transaction_time"] >= start_ts) &
                  (df["transaction_time"] < end_ts)]

    def get_unique_users(self) -> list:
        """获取所有用户 ID"""
        df = self.read_all()
        return df["transaction_id"].str[:15].unique().tolist()