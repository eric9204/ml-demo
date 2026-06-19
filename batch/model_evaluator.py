"""
model_evaluator.py — 模型评估器

每日 Spark 训练完成后:
  1. 评估新模型 vs 当前生产模型
  2. 达标 → Promote
  3. 不达标 → 保留旧模型, 记录原因
"""

import json
import os

from config import MODEL_DIR


class ModelEvaluator:
    """
    模型评估 & 上线决策器

    决策规则:
      - 必须有改进 (Recall + Precision 不退化)
      - 可将规则扩展为更复杂的多目标优化
    """

    def __init__(self, registry=None, store=None):
        self.registry = registry
        self.store = store
        self.decision_log_path = os.path.join(MODEL_DIR, "promotion_log.json")
        self.decisions = self._load_log()

    def _load_log(self) -> list:
        if os.path.exists(self.decision_log_path):
            with open(self.decision_log_path, "r") as f:
                return json.load(f)
        return []

    def _save_decision(self, decision: dict):
        self.decisions.append(decision)
        with open(self.decision_log_path, "w", encoding="utf-8") as f:
            json.dump(self.decisions[-50:], f, indent=2, ensure_ascii=False)

    def evaluate_and_decide(self, new_metrics: dict,
                            current_metrics: dict = None) -> dict:
        """
        评估并决定是否上线新模型

        Returns:
            {
                "promoted": bool,
                "reason": str,
                "new_metrics": {...},
                "current_metrics": {...},
            }
        """
        print("\n" + "=" * 60)
        print("[evaluator] 模型上线评估")
        print("=" * 60)

        if current_metrics is None:
            # 从注册中心获取当前模型指标
            if self.registry:
                current_metrics = self.registry.get_current_metrics()

        # 打印对比
        print(f"\n[evaluator] 新模型指标:")
        for k, v in new_metrics.items():
            if isinstance(v, float):
                print(f"[evaluator]   {k}: {v:.6f}")
        if current_metrics:
            print(f"\n[evaluator] 当前模型指标:")
            for k, v in current_metrics.items():
                if isinstance(v, float):
                    print(f"[evaluator]   {k}: {v:.6f}")

        # 决策
        if self.registry:
            should_promote, reason = self.registry.evaluate_promotion(
                new_metrics, current_metrics
            )
        else:
            # 简化规则
            if current_metrics:
                recall_ok = new_metrics.get("recall", 0) >= current_metrics.get("recall", 0)
                precision_ok = (new_metrics.get("precision", 0)
                                >= current_metrics.get("precision", 0) * 0.95)
                should_promote = recall_ok and precision_ok
                reason = f"Recall {'OK' if recall_ok else 'DOWN'}, Precision {'OK' if precision_ok else 'DOWN >5%'}"
            else:
                should_promote = True
                reason = "首个生产模型"

        decision = {
            "timestamp": __import__("time").strftime("%Y-%m-%d %H:%M:%S"),
            "promoted": should_promote,
            "reason": reason,
            "new_recall": new_metrics.get("recall"),
            "new_f1": new_metrics.get("f1"),
            "current_recall": current_metrics.get("recall") if current_metrics else None,
            "current_f1": current_metrics.get("f1") if current_metrics else None,
        }
        self._save_decision(decision)

        print(f"\n[evaluator] 决策: {'PROMOTE ↑' if should_promote else 'REJECT ✗'}")
        print(f"[evaluator] 原因: {reason}")

        return decision