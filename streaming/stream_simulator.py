"""
stream_simulator.py — 实时流处理模拟器 (本地 Demo)

═══════════════════════════════════════════════════════════════
为什么需要这个文件？
═══════════════════════════════════════════════════════════════
在生产环境中，实时流处理由 Apache Flink 完成（flink_pipeline.py）。
但 Flink 需要集群部署，不适合本地开发调试。

本文件用 Python 线程 + Queue 精确模拟 Flink 的处理管线，
逻辑与 Flink 版本 100% 一致，方便本地开发和理解业务逻辑。

═══════════════════════════════════════════════════════════════
模拟的 Flink 处理管线 (DataStream):
═══════════════════════════════════════════════════════════════
  1. Source:     Kafka Consumer → Queue.get()           # 从消息队列拉取交易
  2. Map:        DataCleaner     → clean_transaction()  # 清洗 + 校验
  3. Map:        FeatureLookup   → Redis/Memory GET     # 查在线特征
  4. Map:        FeatureMerge    → build_feature_vector # 合并全量+增量
  5. Map:        Inference       → model.predict()      # 模型推理
  6. Filter:     AlertDecider    → if fraud → alert     # 欺诈判定
  7. SideOutput: FeatureUpdater  → Redis INCRBY         # 更新增量特征
  8. Sink:       Kafka Producer  → alerts topic         # 输出告警

═══════════════════════════════════════════════════════════════
关键设计决策：
═══════════════════════════════════════════════════════════════
  - 告警限流: 同一用户 5 分钟内只发一次告警（防止告警轰炸）
  - 错误容错: 单笔交易失败不影响后续处理（try/except）
  - 统计监控: 每 10 秒输出处理速率、告警数
"""

import time
import threading
from queue import Queue, Empty
from collections import defaultdict

from streaming.data_cleaner import clean_transaction
from streaming.kafka_producer import TransactionStreamGenerator
from feature_store.memory_store import MemoryFeatureStore
from feature_store.feature_merger import FeatureMerger
from model_serving.inference_engine import InferenceEngine


class StreamProcessor:
    """
    实时流处理器 — 模拟 Flink DataStream Job

    职责: 消费交易队列 → 清洗 → 特征 → 推理 → 告警

    设计要点:
      - 线程安全: 所有统计更新通过 _lock 保护
      - 非阻塞: queue.get(timeout=0.5) 避免死循环
      - 优雅停止: stop_event 信号控制退出
    """

    def __init__(self, feature_store=None, engine=None):
        self.store = feature_store or MemoryFeatureStore()
        self.engine = engine or InferenceEngine()
        self.merger = FeatureMerger(redis_store=self.store)

        # 统计
        self.stats = defaultdict(int)
        self.alerts = []  # 最近告警
        self._lock = threading.Lock()

    def process_one(self, raw_txn: dict) -> dict:
        """处理单笔交易 (Flink MapFunction)"""
        result = {
            "txn_id": raw_txn.get("transaction_id", "?"),
            "timestamp": time.time(),
            "action": "pass",
            "fraud_prob": 0.0,
        }

        # Step 1: 清洗
        txn = clean_transaction(raw_txn)
        if txn is None:
            result["action"] = "filtered"
            with self._lock:
                self.stats["filtered"] += 1
            return result

        # Step 2: 特征合并
        user_id = txn.get("customer_id", "?")
        features = self.merger.build_feature_vector(txn)

        # Step 3: 推理
        try:
            pred = self.engine.predict(features)
            fraud_prob = pred["fraud_probability"]
            result["fraud_prob"] = fraud_prob

            if pred["is_fraud"]:
                # Step 4: 告警限流
                if self.store.should_alert(user_id):
                    result["action"] = "alert"
                    self.store.record_alert(user_id, txn["transaction_id"], fraud_prob)
                    with self._lock:
                        self.stats["alerts"] += 1
                        self.alerts.append({
                            "txn_id": txn["transaction_id"],
                            "user_id": user_id,
                            "amount": txn["amount"],
                            "fraud_prob": fraud_prob,
                            "time": time.strftime("%H:%M:%S"),
                        })
                        if len(self.alerts) > 50:
                            self.alerts = self.alerts[-50:]
                else:
                    result["action"] = "rate_limited"
                    with self._lock:
                        self.stats["rate_limited"] += 1
            else:
                with self._lock:
                    self.stats["passed"] += 1

        except Exception as e:
            result["action"] = "error"
            result["error"] = str(e)
            with self._lock:
                self.stats["errors"] += 1

        # Step 5: 更新增量特征 (Flink 侧输出)
        try:
            self.store.incr_txn_count(user_id)
            self.store.incr_total_amount(user_id, txn["amount"])
            self.store.update_max_amount(user_id, txn["amount"])
            self.store.update_last_txn_time(user_id, time.time())
        except Exception:
            pass

        return result

    def run(self, queue: Queue, stop_event: threading.Event, verbose: bool = True):
        """主循环: 持续消费队列中的交易"""
        print("\n[processor] 实时处理器启动")
        t0 = time.time()
        last_report = t0

        while not stop_event.is_set():
            try:
                txn = queue.get(timeout=0.5)
                result = self.process_one(txn)

                if verbose and result["action"] == "alert":
                    print(f"\n  ⚠ 欺诈告警! TXN={result['txn_id'][:25]}... "
                          f"Prob={result['fraud_prob']:.3f}")

            except Empty:
                pass

            # 定期打印统计
            if time.time() - last_report >= 10:
                elapsed = time.time() - t0
                total = sum(self.stats.values())
                tps = total / elapsed if elapsed > 0 else 0
                print(f"\n[processor] === 实时统计 ({elapsed:.0f}s) ===")
                print(f"[processor]   处理: {total} 笔, 速率: {tps:.1f} TPS")
                print(f"[processor]   通过: {self.stats['passed']}, "
                      f"告警: {self.stats['alerts']}, "
                      f"限流: {self.stats['rate_limited']}")
                print(f"[processor]   过滤: {self.stats['filtered']}, "
                      f"错误: {self.stats['errors']}")
                last_report = time.time()

        # 最终统计
        elapsed = time.time() - t0
        total = sum(self.stats.values())
        print(f"\n[processor] === 最终统计 === ")
        print(f"[processor]   运行: {elapsed:.1f}s, 处理: {total} 笔")
        print(f"[processor]   通过: {self.stats['passed']}, 告警: {self.stats['alerts']}")
        alert_rate = self.stats['alerts'] / max(total, 1) * 100
        print(f"[processor]   告警率: {alert_rate:.2f}%")
        if self.alerts:
            print(f"[processor]   最近 5 条告警:")
            for a in self.alerts[-5:]:
                print(f"[processor]     {a['time']} | {a['txn_id'][:20]} | "
                      f"金额={a.get('amount','?'):.0f} | Prob={a['fraud_prob']:.3f}")