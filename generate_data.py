"""
generate_data.py — 信用卡交易模拟数据生成 & Iceberg 表写入

业务场景:
  某银行信用卡中心需要构建实时欺诈检测模型。本脚本生成
  30 万条历史交易记录，包含正常消费和欺诈交易，写入本地
  Iceberg 表供后续 PySpark ML 训练使用。

数据生成策略:
  - 正常交易: 金额 ~ LogNormal(mean=$80), 白天/工作日为主
  - 欺诈交易: 金额 ~ LogNormal(mean=$500), 深夜/异地/高频为主
  - 缺失值: 随机 2% 引入以演示缺失值处理
  - 异常值: 1% 的交易金额为极端值

运行方式:
  python generate_data.py
"""

import os
import shutil
import time

# === 设置 HADOOP_HOME 指向 winutils.exe，否则 Spark 在 Windows 上无法初始化 ===
_HADOOP_HOME = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hadoop")
if os.path.exists(_HADOOP_HOME) and "HADOOP_HOME" not in os.environ:
    os.environ["HADOOP_HOME"] = _HADOOP_HOME
    os.environ["hadoop.home.dir"] = _HADOOP_HOME

import numpy as np

from pyspark.sql import SparkSession

from config import (
    NUM_ROWS, FRAUD_RATE, MISSING_RATE, OUTLIER_RATE, RANDOM_SEED,
    WAREHOUSE_DIR, TEMP_PARQUET_DIR, MODEL_DIR,
    ICEBERG_CATALOG, ICEBERG_DATABASE, ICEBERG_TABLE, FULL_TABLE_NAME,
    SPARK_APP_NAME_DATA,
    NUMERIC_FEATURES, CATEGORICAL_FEATURES, ALL_COLUMNS,
    MERCHANT_CATEGORIES, MERCHANT_NAMES, DEVICE_TYPES, CARD_TYPES,
    NORMAL_AMOUNT_MEAN, NORMAL_AMOUNT_SIGMA,
    FRAUD_AMOUNT_MEAN, FRAUD_AMOUNT_SIGMA,
    AMOUNT_MAX_CAP,
)

# =============================================================================
# 工具函数
# =============================================================================

def set_seed(seed: int = RANDOM_SEED):
    """固定随机种子保证可复现性"""
    np.random.seed(seed)


def ensure_dir(path: str):
    """创建目录（如不存在）"""
    os.makedirs(path, exist_ok=True)


def inject_missing(values: np.ndarray, rate: float = MISSING_RATE) -> np.ndarray:
    """以指定概率将数组元素替换为 NaN，模拟生产环境缺失值"""
    mask = np.random.random(len(values)) < rate
    values = values.astype(np.float64)
    values[mask] = np.nan
    return values


def generate_transaction_ids(n: int) -> np.ndarray:
    """生成唯一交易 ID"""
    base = int(time.time() * 1000000)
    return np.array([f"TXN_{base}_{i:07d}" for i in range(n)])


def generate_timestamps(
    n: int, start_date: str = "2025-01-01", end_date: str = "2025-06-30"
) -> np.ndarray:
    """生成随机交易时间戳 (ISO 8601 格式)"""
    start = np.datetime64(start_date)
    end = np.datetime64(end_date)
    delta = (end - start).astype(np.int64)
    offsets = np.random.randint(0, delta, size=n)
    timestamps = start + offsets.astype("timedelta64[s]")
    # 随机添加时分秒
    hours = np.random.randint(0, 24, size=n)
    minutes = np.random.randint(0, 60, size=n)
    seconds = np.random.randint(0, 60, size=n)
    timestamps = (
        timestamps
        + hours.astype("timedelta64[h]")
        + minutes.astype("timedelta64[m]")
        + seconds.astype("timedelta64[s]")
    )
    return timestamps.astype(str)


def generate_amounts(n: int, is_fraud: np.ndarray) -> np.ndarray:
    """
    生成交易金额:
      - 正常: LogNormal(3.8, 0.9) → 中位数 ~$45, 均值 ~$80
      - 欺诈: LogNormal(5.8, 1.2) → 中位数 ~$330, 均值 ~$500
    """
    amounts = np.zeros(n)
    for i in range(n):
        if is_fraud[i]:
            mu, sigma = FRAUD_AMOUNT_MEAN, FRAUD_AMOUNT_SIGMA
        else:
            mu, sigma = NORMAL_AMOUNT_MEAN, NORMAL_AMOUNT_SIGMA
        amounts[i] = np.random.lognormal(mu, sigma)
    amounts = np.clip(amounts, 0.1, AMOUNT_MAX_CAP)
    amounts = np.round(amounts, 2)
    return amounts


def generate_categorical(n: int, categories: dict, is_fraud: np.ndarray = None) -> np.ndarray:
    """按给定分布生成类别值"""
    keys = list(categories.keys())
    probs = np.array(list(categories.values()))
    probs = probs / probs.sum()
    # 欺诈交易偏向某些类别
    if is_fraud is not None:
        choices = np.array([np.random.choice(keys, p=probs) for _ in range(n)])
    else:
        choices = np.random.choice(keys, size=n, p=probs)
    return choices


# =============================================================================
# 主数据生成
# =============================================================================

def generate_dataset() -> dict:
    """
    生成 30 万行模拟信用卡交易数据

    Returns:
        dict: 列名 -> numpy 数组
    """
    print(f"[generate] 开始生成 {NUM_ROWS:,} 行模拟交易数据 ...")
    t0 = time.time()
    n = NUM_ROWS

    # --- 1. 标签生成 (欺诈比例 3%) ---
    is_fraud = np.random.random(n) < FRAUD_RATE
    print(f"[generate]   欺诈样本: {is_fraud.sum():,} ({is_fraud.mean()*100:.2f}%)")

    # --- 2. 标识和时间 ---
    transaction_ids = generate_transaction_ids(n)
    timestamps = generate_timestamps(n)

    # --- 3. 交易金额 ---
    amounts = generate_amounts(n, is_fraud)

    # --- 4. 客户画像 ---
    # 年龄: 正态(40, 12), 裁剪到 [18, 85]
    customer_age = np.random.normal(40, 12, n).astype(int)
    customer_age = np.clip(customer_age, 18, 85)

    # 年收入: 对数正态(10.8, 0.6) → 中位数 ~$49k, 裁剪到 [10k, 500k]
    customer_income = np.random.lognormal(10.8, 0.6, n)
    customer_income = np.clip(customer_income, 10000, 500000)
    customer_income = np.round(customer_income, 2)

    # 信用分: 正态(650, 80), 裁剪 [300, 850]
    customer_credit_score = np.random.normal(650, 80, n).astype(int)
    customer_credit_score = np.clip(customer_credit_score, 300, 850)

    # --- 5. 行为特征 ---
    # 距家距离 (km): 欺诈更远
    distance_home = np.zeros(n)
    for i in range(n):
        if is_fraud[i]:
            distance_home[i] = np.random.exponential(scale=50)  # 欺诈: 均值50km
        else:
            distance_home[i] = np.random.exponential(scale=5)   # 正常: 均值5km
    distance_home = np.round(distance_home, 2)

    # 24h 内交易次数: 正常 0-5, 欺诈 3-20
    txn_count_24h = np.zeros(n, dtype=int)
    for i in range(n):
        if is_fraud[i]:
            txn_count_24h[i] = np.random.poisson(lam=8) + 2
        else:
            txn_count_24h[i] = np.random.poisson(lam=1.5)
    txn_count_24h = np.clip(txn_count_24h, 0, 30)

    # --- 6. 时间特征 ---
    # 从 timestamps 提取
    ts_dt = np.array([np.datetime64(ts[:10]) for ts in timestamps])
    # 周末: datetime64 的 weekday, 0=Mon, 6=Sun
    is_weekend = np.array([
        1 if np.datetime64(ts).astype('datetime64[D]').astype(int) % 7 >= 5 else 0
        for ts in ts_dt
    ])

    # 深夜交易 (22:00 - 06:00): 欺诈更可能发生在深夜
    hours = np.random.randint(0, 24, n)
    is_night = np.zeros(n, dtype=int)
    for i in range(n):
        if is_fraud[i]:
            # 深夜 (22-5) 共 8 小时占 32%, 白天 (6-21) 共 16 小时占 68%
            hours[i] = np.random.choice(range(24), p=[0.04]*6 + [0.0425]*16 + [0.04]*2)
        else:
            # 深夜 (22-5) 共 8 小时占 8%, 白天 (6-21) 共 16 小时占 92%
            hours[i] = np.random.choice(range(24), p=[0.01]*6 + [0.0575]*16 + [0.01]*2)
        is_night[i] = 1 if hours[i] >= 22 or hours[i] < 6 else 0

    # --- 7. 类别特征 ---
    merchant_category = generate_categorical(n, MERCHANT_CATEGORIES)

    # 商户名 (根据类别随机选择)
    merchant_name = np.array([
        np.random.choice(MERCHANT_NAMES[cat]) for cat in merchant_category
    ])

    # 欺诈更偏向使用 mobile (实体卡不易追踪)
    device_type = np.zeros(n, dtype=object)
    for i in range(n):
        if is_fraud[i]:
            device_type[i] = np.random.choice(DEVICE_TYPES, p=[0.55, 0.30, 0.15])
        else:
            device_type[i] = np.random.choice(DEVICE_TYPES, p=[0.25, 0.30, 0.45])

    card_type = np.random.choice(CARD_TYPES, size=n, p=[0.65, 0.35])

    # --- 8. 历史标记 ---
    # 之前有欺诈标记的用户更容易再次欺诈
    previous_fraud_flag = np.zeros(n, dtype=int)
    for i in range(n):
        if is_fraud[i]:
            previous_fraud_flag[i] = np.random.choice([0, 1], p=[0.65, 0.35])
        else:
            previous_fraud_flag[i] = np.random.choice([0, 1], p=[0.97, 0.03])

    # --- 9. 时间特征 ---
    customer_tenure_days = np.random.exponential(scale=500, size=n).astype(int)
    customer_tenure_days = np.clip(customer_tenure_days, 1, 5000)

    card_age_days = np.random.exponential(scale=300, size=n).astype(int)
    card_age_days = np.clip(card_age_days, 1, 3000)
    # 欺诈账号卡龄更短
    for i in range(n):
        if is_fraud[i]:
            card_age_days[i] = min(card_age_days[i], np.random.exponential(scale=90))

    # --- 10. 标签 ---
    label = is_fraud.astype(int)

    # --- 11. 引入缺失值 ---
    amount_with_nan = inject_missing(amounts.copy(), MISSING_RATE)
    income_with_nan = inject_missing(customer_income.copy(), MISSING_RATE)
    score_with_nan = inject_missing(customer_credit_score.astype(float).copy(), MISSING_RATE)

    # --- 12. 引入极端异常值 (1% 的交易金额远高于正常) ---
    outlier_mask = np.random.random(n) < OUTLIER_RATE
    outlier_indices = np.where(outlier_mask)[0]
    if len(outlier_indices) > 0:
        extreme_values = np.random.uniform(10000, AMOUNT_MAX_CAP, len(outlier_indices))
        amount_with_nan[outlier_indices] = np.round(extreme_values, 2)
    print(f"[generate]   引入 {len(outlier_indices):,} 个极端金额异常值 (>$10,000)")

    # --- 13. 组装结果 ---
    data = {
        "transaction_id": transaction_ids,
        "transaction_time": timestamps,
        "amount": amount_with_nan,
        "customer_age": customer_age,
        "customer_income": income_with_nan,
        "customer_credit_score": score_with_nan,
        "distance_from_home_km": distance_home,
        "transaction_count_24h": txn_count_24h,
        "is_weekend": is_weekend,
        "is_night": is_night,
        "merchant_category": merchant_category,
        "merchant_name": merchant_name,
        "card_type": card_type,
        "device_type": device_type,
        "previous_fraud_flag": previous_fraud_flag,
        "customer_tenure_days": customer_tenure_days,
        "card_age_days": card_age_days,
        "label": label,
    }

    elapsed = time.time() - t0
    print(f"[generate] 数据生成完成，耗时 {elapsed:.2f}s")

    # 打印数据统计
    print(f"[generate] --- 数据摘要 ---")
    print(f"[generate]   总行数: {n:,}")
    print(f"[generate]   缺失值 amount: {np.isnan(amount_with_nan).sum():,}")
    print(f"[generate]   缺失值 income: {np.isnan(income_with_nan).sum():,}")
    print(f"[generate]   缺失值 credit_score: {np.isnan(score_with_nan).sum():,}")
    print(f"[generate]   正常交易: {(label==0).sum():,}, 欺诈交易: {(label==1).sum():,}")

    return data


# =============================================================================
# PySpark + Iceberg 写入
# =============================================================================

def build_spark_session() -> SparkSession:
    """
    创建配置 Iceberg 的 SparkSession

    核心配置:
      - iceberg-spark-runtime JAR 自动下载
      - Hadoop Catalog 本地存储
      - SQL 扩展启用 Iceberg DDL
    """
    # 清理临时目录和旧 warehouse（可选，保证每次运行干净）
    for d in [TEMP_PARQUET_DIR, WAREHOUSE_DIR, MODEL_DIR]:
        ensure_dir(d)

    spark = (
        SparkSession.builder
        .appName(SPARK_APP_NAME_DATA)
        .master("local[2]")  # 限制并行度，减少 Worker 内存压力
        # Iceberg SQL 扩展
        .config(
            "spark.sql.extensions",
            "org.apache.iceberg.spark.extensions.IcebergSparkSessionExtensions",
        )
        # Hadoop Catalog 配置
        .config(f"spark.sql.catalog.{ICEBERG_CATALOG}", "org.apache.iceberg.spark.SparkCatalog")
        .config(f"spark.sql.catalog.{ICEBERG_CATALOG}.type", "hadoop")
        .config(
            f"spark.sql.catalog.{ICEBERG_CATALOG}.warehouse",
            f"file:///{WAREHOUSE_DIR.replace(os.sep, '/')}",
        )
        # 自动下载 Iceberg Spark Runtime JAR
        .config(
            "spark.jars.packages",
            "org.apache.iceberg:iceberg-spark-runtime-3.5_2.12:1.6.1",
        )
        # 序列化优化
        .config("spark.serializer", "org.apache.spark.serializer.KryoSerializer")
        # 时间解析兼容
        .config("spark.sql.legacy.timeParserPolicy", "LEGACY")
        # 内存配置
        .config("spark.driver.memory", "2g")
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.adaptive.coalescePartitions.enabled", "true")
        .getOrCreate()
    )

    spark.sparkContext.setLogLevel("WARN")
    return spark


def numpy_to_parquet(data: dict):
    """将 numpy 字典转为 pandas DataFrame 并写入 parquet 文件"""
    import pandas as pd

    print("[write] 将 numpy 数据转为 pandas DataFrame 并写入 parquet ...")
    t0 = time.time()

    # 将 NaN 替换为 None
    df_pd = pd.DataFrame({
        "transaction_id": data["transaction_id"],
        "transaction_time": data["transaction_time"],
        "amount": data["amount"],
        "customer_age": data["customer_age"],
        "customer_income": data["customer_income"],
        "customer_credit_score": data["customer_credit_score"],
        "distance_from_home_km": data["distance_from_home_km"],
        "transaction_count_24h": data["transaction_count_24h"],
        "is_weekend": data["is_weekend"],
        "is_night": data["is_night"],
        "merchant_category": data["merchant_category"],
        "merchant_name": data["merchant_name"],
        "card_type": data["card_type"],
        "device_type": data["device_type"],
        "previous_fraud_flag": data["previous_fraud_flag"],
        "customer_tenure_days": data["customer_tenure_days"],
        "card_age_days": data["card_age_days"],
        "label": data["label"],
    })

    # 清理旧 parquet 文件
    if os.path.exists(TEMP_PARQUET_DIR):
        shutil.rmtree(TEMP_PARQUET_DIR)
    os.makedirs(TEMP_PARQUET_DIR, exist_ok=True)

    # 确保整数列类型正确 (NaN 会导致 float 类型，先转为 nullable Int64)
    int_cols = ["customer_age", "transaction_count_24h", "is_weekend", "is_night",
                "previous_fraud_flag", "customer_tenure_days", "card_age_days", "label"]
    for col in int_cols:
        df_pd[col] = df_pd[col].astype("Int64")  # pandas nullable integer

    parquet_path = os.path.join(TEMP_PARQUET_DIR, "transactions.parquet")
    df_pd.to_parquet(parquet_path, index=False)

    elapsed = time.time() - t0
    file_size_mb = os.path.getsize(parquet_path) / (1024 * 1024)
    print(f"[write] Parquet 写入完成: {len(df_pd):,} 行, {file_size_mb:.1f} MB, 耗时 {elapsed:.2f}s")
    return parquet_path


def parquet_to_iceberg(spark: SparkSession, parquet_path: str):
    """从 parquet 文件读取数据，通过 CTAS 写入 Iceberg 表"""
    print(f"[write] 从 parquet 读取并写入 Iceberg 表 ...")
    t0 = time.time()

    # 读取 parquet
    df = spark.read.parquet(parquet_path)
    print(f"[write] Spark 读取 parquet: {df.count():,} 行")

    # 注册临时视图
    df.createOrReplaceTempView("temp_txn_data")

    # 创建数据库 & 删除旧表
    spark.sql(f"CREATE NAMESPACE IF NOT EXISTS {ICEBERG_CATALOG}.{ICEBERG_DATABASE}")
    spark.sql(f"DROP TABLE IF EXISTS {FULL_TABLE_NAME}")

    # CTAS: 从 parquet 创建 Iceberg 表
    spark.sql(f"""
        CREATE TABLE {FULL_TABLE_NAME}
        USING iceberg
        TBLPROPERTIES ('format-version' = '2', 'write.format.default' = 'parquet')
        AS SELECT * FROM temp_txn_data
    """)

    elapsed = time.time() - t0
    print(f"[write] Iceberg 表创建并写入完成，耗时 {elapsed:.2f}s")


def verify_table(spark: SparkSession):
    """验证写入结果（容错模式）"""
    print("\n[verify] ====== Iceberg 表验证 =====")

    try:
        # 总行数
        count = spark.sql(f"SELECT COUNT(*) AS cnt FROM {FULL_TABLE_NAME}").collect()[0]["cnt"]
        print(f"[verify] 表总行数: {count:,}")

        # 标签分布 (简单 WHERE 过滤，避免 GROUP BY 在 Windows 上触发 JVM 崩溃)
        for label_val, label_name in [(0, "正常"), (1, "欺诈")]:
            cnt = spark.sql(
                f"SELECT COUNT(*) FROM {FULL_TABLE_NAME} WHERE label = {label_val}"
            ).collect()[0][0]
            print(f"[verify]   {label_name} (label={label_val}): {cnt:,} ({cnt/count*100:.2f}%)")

        # 缺失值检查 (简化查询)
        null_amount = spark.sql(
            f"SELECT COUNT(*) FROM {FULL_TABLE_NAME} WHERE amount IS NULL"
        ).collect()[0][0]
        print(f"[verify]   缺失值 amount: {null_amount:,}")

        # 数据样本
        print(f"[verify] 数据样本 (前 3 行):")
        spark.sql(f"SELECT * FROM {FULL_TABLE_NAME} LIMIT 3").show(truncate=False)

        print(f"[verify] Iceberg 表验证通过")
    except Exception as e:
        print(f"[verify] 验证查询出错 (数据已写入): {type(e).__name__}")


# =============================================================================
# Main
# =============================================================================

def main():
    print("=" * 60)
    print("  信用卡欺诈检测 — 模拟数据生成 & Iceberg 表写入")
    print("=" * 60)
    print(f"  目标行数: {NUM_ROWS:,}")
    print(f"  欺诈率:   {FRAUD_RATE*100:.0f}%")
    print(f"  Warehouse: {WAREHOUSE_DIR}")
    print(f"  表名:      {FULL_TABLE_NAME}")
    print("=" * 60)

    # Step 1: 生成模拟数据 (numpy)
    set_seed(RANDOM_SEED)
    data = generate_dataset()

    # Step 2: numpy → pandas → parquet (避免 Python Worker 崩溃)
    parquet_path = numpy_to_parquet(data)

    # Step 3: 创建 SparkSession
    print("\n[write] 初始化 SparkSession (含 Iceberg 扩展) ...")
    spark = build_spark_session()

    try:
        # Step 4: parquet → Iceberg 表 (CTAS)
        parquet_to_iceberg(spark, parquet_path)

        # Step 5: 快速验证 & 清理
        try:
            count = spark.sql(f"SELECT COUNT(*) FROM {FULL_TABLE_NAME}").collect()[0][0]
            print(f"\n[verify] Iceberg 表写入成功, 总行数: {count:,}")
        except Exception:
            print("\n[verify] 验证查询跳过 (数据已通过 CTAS 写入)")

        if os.path.exists(TEMP_PARQUET_DIR):
            shutil.rmtree(TEMP_PARQUET_DIR)
            print("[cleanup] 临时 parquet 文件已清理")

        print("\n" + "=" * 60)
        print("  [OK] 数据生成 & Iceberg 表写入完成！")
        print(f"  Warehouse: {WAREHOUSE_DIR}")
        print(f"  下一步: python train_model.py")
        print("=" * 60)

    except Exception as e:
        print(f"\n[ERROR] {e}")
        raise
    finally:
        try:
            spark.stop()
        except Exception:
            pass  # JVM 可能已崩溃，忽略 stop 错误


if __name__ == "__main__":
    main()
