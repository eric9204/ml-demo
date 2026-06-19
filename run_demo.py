"""
run_demo.py — 一键启动完整 Demo

流程:
  Phase 1: 生成历史数据 → Iceberg 表
  Phase 2: 每日批处理 → 全量特征 + 模型训练 + 上线
  Phase 3: 启动实时流 → 模拟交易 + 特征查询 + 推理 + 告警
  Phase 4: 结果展示

用法:
  python run_demo.py              # 全部阶段 (默认 30s 流)
  python run_demo.py --skip-gen   # 跳过数据生成
  python run_demo.py --duration 60  # 流运行 60 秒

依赖:
  - generate_data.py (已生成 Iceberg 表) → 可跳过
  - 无需 Docker (使用内存特征存储)
  - 无需 Redis / Kafka (本地 Demo 模式)
"""

import os
import sys
import time
import threading
import argparse
from queue import Queue

# 添加项目根目录
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def parse_args():
    parser = argparse.ArgumentParser(description="欺诈检测实时 Demo")
    parser.add_argument("--skip-gen", action="store_true", help="跳过数据生成")
    parser.add_argument("--duration", type=int, default=30,
                        help="流运行时长 (秒), 默认 30")
    parser.add_argument("--tps", type=int, default=10,
                        help="每秒交易数, 默认 10")
    parser.add_argument("--verbose", action="store_true", help="打印每条告警")
    return parser.parse_args()


def phase1_generate_data():
    """Phase 1: 生成历史数据 → Iceberg"""
    print("\n" + "█" * 60)
    print("█  Phase 1/3: 生成历史数据 → Iceberg 表")
    print("█" * 60)
    import subprocess
    result = subprocess.run(
        [sys.executable, "generate_data.py"],
        cwd=os.path.dirname(os.path.abspath(__file__)),
        capture_output=False,
    )
    if result.returncode != 0:
        print("[ERROR] 数据生成失败, 请检查 generate_data.py")
        sys.exit(1)


def phase2_daily_training():
    """Phase 2: 每日批处理 (特征工程 + 训练 + 上线)"""
    print("\n" + "█" * 60)
    print("█  Phase 2/3: 每日批处理 (全量特征 + 模型训练 + 上线)")
    print("█" * 60)

    from feature_store.memory_store import MemoryFeatureStore
    from batch.spark_daily_train import DailyTrainingPipeline

    store = MemoryFeatureStore()
    pipeline = DailyTrainingPipeline(store=store)
    decision = pipeline.run_daily()

    return store, pipeline.engine


def phase3_streaming(store, engine, duration: int, tps: int, verbose: bool):
    """Phase 3: 启动实时流处理"""
    print("\n" + "█" * 60)
    print(f"█  Phase 3/3: 实时流处理 ({duration}s, {tps} TPS)")
    print("█" * 60)

    # 动态设置 TPS
    from app_config import streaming_config
    streaming_config.SIMULATOR_TPS = tps
    streaming_config.SIMULATOR_DURATION_SEC = duration

    from streaming.kafka_producer import TransactionStreamGenerator
    from streaming.stream_simulator import StreamProcessor

    queue = Queue(maxsize=1000)
    stop_event = threading.Event()

    # 启动处理器
    processor = StreamProcessor(feature_store=store, engine=engine)
    proc_thread = threading.Thread(
        target=processor.run,
        args=(queue, stop_event, verbose),
        daemon=True,
    )

    # 启动生成器
    generator = TransactionStreamGenerator()

    print("\n[run_demo] 启动流处理管线 ...")
    proc_thread.start()
    time.sleep(0.5)

    print("[run_demo] 启动交易生成器 ...")
    gen_thread = threading.Thread(
        target=generator.run_stream,
        args=(queue, stop_event, None),
        daemon=True,
    )
    gen_thread.start()

    # 等待完成
    try:
        gen_thread.join(timeout=duration + 5)
    except KeyboardInterrupt:
        print("\n[run_demo] 用户中断")

    stop_event.set()
    proc_thread.join(timeout=5)
    gen_thread.join(timeout=5)

    return processor


def main():
    args = parse_args()

    print("=" * 60)
    print("  信用卡欺诈检测 — 实时 Lambda 架构 Demo")
    print("=" * 60)
    print(f"  流时长: {args.duration}s | TPS: {args.tps}")
    print(f"  特征存储: 内存 (MemoryFeatureStore)")
    print(f"  流处理: Python 线程模拟器 (生产: Flink)")
    print(f"  批处理: sklearn (生产: Spark ML)")
    print("=" * 60)

    t_start = time.time()

    # Phase 1
    if not args.skip_gen:
        phase1_generate_data()
    else:
        print("\n[run_demo] 跳过数据生成 (--skip-gen)")

    # Phase 2
    store, engine = phase2_daily_training()

    # Phase 3
    processor = phase3_streaming(store, engine, args.duration, args.tps, args.verbose)

    # Phase 4: 总结
    elapsed = time.time() - t_start
    print("\n" + "█" * 60)
    print("█  Demo 完成")
    print("█" * 60)
    print(f"  总耗时: {elapsed:.1f}s")
    print(f"  处理交易: {sum(processor.stats.values())}")
    print(f"  欺诈告警: {processor.stats['alerts']}")
    print(f"  告警率: {processor.stats['alerts'] / max(sum(processor.stats.values()), 1) * 100:.2f}%")

    if processor.alerts:
        print(f"\n  最近告警记录:")
        for a in processor.alerts[-5:]:
            print(f"    {a['time']} | {a['txn_id'][:25]} | "
                  f"金额={a.get('amount','?'):.0f} | Prob={a['fraud_prob']:.3f}")

    print("\n  生产部署检查清单:")
    print("    [ ] Redis: 替换 MemoryStore → RedisFeatureStore")
    print("    [ ] Flink: 替换 stream_simulator → flink_pipeline.py")
    print("    [ ] Spark: 替换 sklearn → Spark ML Pipeline")
    print("    [ ] Kafka: 启用 docker-compose --profile kafka up")
    print("    [ ] MLflow: 启动 mlflow server + 配置 tracking URI")
    print("    [ ] Airflow: 调度 spark_daily_train.py (每日 T+1)")

    print("\n  [OK] Demo 运行结束")
    print("=" * 60)


if __name__ == "__main__":
    main()