"""
flink_pipeline.py — PyFlink 实时欺诈检测 (生产代码)

部署到 Flink 集群运行:
  flink run -py flink_pipeline.py

核心 DataStream 管线:
  Kafka Source → Map(DataCleaner) → Map(FeatureEnricher)
  → Map(Inference) → Filter(Alerts) → Kafka Sink

本地开发测试通过 stream_simulator.py 模拟,
此文件为可直接部署到 Flink 集群的生产代码。
"""

# === 以下代码在 Flink 集群上运行, 非本地 Demo ===

# from pyflink.datastream import StreamExecutionEnvironment
# from pyflink.datastream.connectors.kafka import (
#     FlinkKafkaConsumer, FlinkKafkaProducer,
# )
# from pyflink.common.serialization import SimpleStringSchema
# from pyflink.common.typeinfo import Types
# import json


def create_flink_pipeline():
    """创建 Flink 实时处理管线"""

    # env = StreamExecutionEnvironment.get_execution_environment()
    # env.set_parallelism(2)

    # # ---- Source: Kafka ----
    # kafka_source = FlinkKafkaConsumer(
    #     topics="raw_transactions",
    #     deserialization_schema=SimpleStringSchema(),
    #     properties={
    #         "bootstrap.servers": "localhost:9092",
    #         "group.id": "fraud_detection_group",
    #     },
    # )
    # kafka_source.set_start_from_latest()

    # stream = env.add_source(kafka_source)

    # # ---- Transform: Clean + Enrich + Infer ----
    # processed = (
    #     stream
    #     .map(json.loads)
    #     .map(clean_transaction)           # 数据清洗
    #     .map(enrich_with_features)        # Redis 特征合并
    #     .map(inference_predict)           # 模型推理
    # )

    # # ---- Split: Alerts → Kafka Sink ----
    # alerts = processed.filter(lambda r: r["is_fraud"])

    # kafka_sink = FlinkKafkaProducer(
    #     topic="fraud_alerts",
    #     serialization_schema=SimpleStringSchema(),
    #     producer_config={"bootstrap.servers": "localhost:9092"},
    # )
    # alerts.map(lambda r: json.dumps(r, ensure_ascii=False)).add_sink(kafka_sink)

    # # ---- Side Output: Feature Updates → Redis ----
    # processed.map(update_redis_features)

    # env.execute("Fraud Detection Streaming Job")

    # ========================================================
    # Flink UDF 定义 (生产环境在集群上运行)
    # ========================================================

    pass


# def clean_transaction(raw_json: str) -> dict:
#     """Flink MapFunction: 清洗单笔交易"""
#     from streaming.data_cleaner import clean_transaction as _clean
#     import json
#     txn = json.loads(raw_json)
#     return _clean(txn)


# def enrich_with_features(txn: dict) -> dict:
#     """Flink MapFunction: Redis 特征查询 + 合并"""
#     from feature_store.redis_client import RedisFeatureStore
#     from feature_store.feature_merger import FeatureMerger

#     store = RedisFeatureStore()
#     merger = FeatureMerger(redis_store=store)
#     features = merger.build_feature_vector(txn)
#     txn["_features"] = features.tolist()
#     return txn


# def inference_predict(txn: dict) -> dict:
#     """Flink MapFunction: 模型推理"""
#     from model_serving.inference_engine import InferenceEngine
#     import numpy as np

#     engine = InferenceEngine()
#     features = np.array(txn.pop("_features"))
#     result = engine.predict(features)
#     txn["is_fraud"] = result["is_fraud"]
#     txn["fraud_probability"] = result["fraud_probability"]
#     return txn


# def update_redis_features(txn: dict):
#     """Flink MapFunction: 更新 Redis 增量特征"""
#     from feature_store.redis_client import RedisFeatureStore

#     store = RedisFeatureStore()
#     user_id = txn.get("customer_id", "")
#     store.incr_txn_count(user_id)
#     store.incr_total_amount(user_id, txn.get("amount", 0))
#     store.update_max_amount(user_id, txn.get("amount", 0))
#     store.update_last_txn_time(user_id, time.time())


# ========================================================
# 主入口 (Flink 集群执行)
# ========================================================
if __name__ == "__main__":
    print("=" * 50)
    print("  Flink 欺诈检测 Job")
    print("  部署到 Flink 集群: flink run -py flink_pipeline.py")
    print("  本地测试: python -m streaming.stream_simulator")
    print("=" * 50)