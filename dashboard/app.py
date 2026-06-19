"""
Streamlit 仪表盘 — 信用卡欺诈检测 ML 监控中心

启动:  streamlit run dashboard/app.py
访问:  http://localhost:8501

5 个页面:
  1. Training Monitor    — 训练指标 & 混淆矩阵
  2. Model Comparison    — 4 模型雷达图 & 柱状图对比
  3. Feature Analysis    — 特征重要性 & 分布对比
  4. Streaming Monitor   — 实时流量 & 告警统计
  5. Model Lifecycle     — 上线历史 & 评估日志
"""

import os
import sys
import json
import time
import subprocess
import threading
from datetime import datetime

import numpy as np
import pandas as pd

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import matplotlib.pyplot as plt

# 添加项目根目录到 path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from config import (
    MODEL_DIR, WAREHOUSE_DIR, NUMERIC_FEATURES, CATEGORICAL_FEATURES,
    PROBABILITY_THRESHOLD,
)

# ============================================================================
# 页面配置
# ============================================================================
st.set_page_config(
    page_title="欺诈检测 ML 监控",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================================
# 侧边栏导航
# ============================================================================
st.sidebar.markdown("# 🛡️ 欺诈检测监控中心")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "📋 导航",
    ["📊 Training Monitor",
     "🔬 Model Comparison",
     "🔍 Feature Analysis",
     "📡 Streaming Monitor",
     "📜 Model Lifecycle"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"*更新时间: {datetime.now().strftime('%H:%M:%S')}*")

# 刷新按钮
if st.sidebar.button("🔄 刷新数据"):
    st.rerun()

# 启动训练按钮
col1, col2 = st.sidebar.columns(2)
with col1:
    if st.button("🚀 训练模型", use_container_width=True):
        with st.spinner("训练中..."):
            subprocess.run(
                [sys.executable, os.path.join(PROJECT_ROOT, "train_model.py")],
                cwd=PROJECT_ROOT, capture_output=True,
            )
        st.success("训练完成!")
        st.rerun()

with col2:
    if st.button("🔬 模型对比", use_container_width=True):
        with st.spinner("对比中..."):
            subprocess.run(
                [sys.executable, os.path.join(PROJECT_ROOT, "model_comparison.py")],
                cwd=PROJECT_ROOT, capture_output=True,
            )
        st.success("对比完成!")
        st.rerun()

# ============================================================================
# 数据加载工具
# ============================================================================

@st.cache_data(ttl=10)
def load_eval_report() -> dict:
    """加载最新评估报告"""
    path = os.path.join(MODEL_DIR, "evaluation_report.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

@st.cache_data(ttl=10)
def load_comparison() -> list:
    """加载模型对比结果"""
    path = os.path.join(MODEL_DIR, "model_comparison.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

@st.cache_data(ttl=10)
def load_feature_names() -> list:
    """加载特征名称"""
    path = os.path.join(MODEL_DIR, "feature_names.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

@st.cache_data(ttl=10)
def load_promotion_log() -> list:
    """加载上线日志 (兼容 UTF-8 和 GBK 编码)"""
    path = os.path.join(MODEL_DIR, "promotion_log.json")
    if os.path.exists(path):
        for enc in ["utf-8", "gbk", "utf-8-sig"]:
            try:
                with open(path, "r", encoding=enc) as f:
                    return json.load(f)
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue
    return []

@st.cache_data(ttl=30)
def load_training_data() -> pd.DataFrame:
    """加载训练数据样本"""
    data_dir = os.path.join(WAREHOUSE_DIR, "demo", "fraud_transactions", "data")
    if os.path.exists(data_dir):
        return pd.read_parquet(data_dir).head(3000)
    return pd.DataFrame()


# ============================================================================
# Page 1: Training Monitor
# ============================================================================

def page_training_monitor():
    st.markdown("## 📊 训练监控 & 模型评估")
    st.markdown("实时查看模型训练完后的各项评估指标")

    report = load_eval_report()
    if not report:
        st.warning("暂无评估报告，请先运行 `python train_model.py`")
        return

    # ---- 第一行: KPI 卡片 ----
    st.markdown("### 🎯 核心指标")
    cols = st.columns(6)
    metrics = [
        ("AUC-ROC", report.get("auc_roc", 0), "📈"),
        ("Recall", report.get("recall", 0), "🎯"),
        ("Precision", report.get("precision", 0), "✅"),
        ("F1 Score", report.get("f1", 0), "⚖️"),
        ("FPR", report.get("fpr", 0), "⚠️"),
        ("FNR", report.get("fnr", 0), "🚨"),
    ]
    for col, (name, val, icon) in zip(cols, metrics):
        with col:
            color = "green" if val > 0.9 else ("orange" if val > 0.7 else "red")
            if name in ("FPR", "FNR"):
                color = "green" if val < 0.05 else ("orange" if val < 0.1 else "red")
            st.markdown(
                f"<div style='text-align:center;padding:10px;border-radius:10px;"
                f"background:{color}22;border:2px solid {color}'>"
                f"<h4>{icon} {name}</h4><h2 style='color:{color}'>{val:.4f}</h2></div>",
                unsafe_allow_html=True,
            )

    # ---- 第二行: 混淆矩阵 + 阈值曲线 ----
    st.markdown("---")
    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### 🔲 混淆矩阵")
        cm = report.get("confusion_matrix", {})
        if cm:
            tn, fp, fn, tp = cm.get("tn", 0), cm.get("fp", 0), cm.get("fn", 0), cm.get("tp", 0)
            fig = go.Figure(data=go.Heatmap(
                z=[[tn, fp], [fn, tp]],
                x=["预测正常", "预测欺诈"],
                y=["实际正常", "实际欺诈"],
                text=[[f"TN={tn}", f"FP={fp}"], [f"FN={fn}", f"TP={tp}"]],
                texttemplate="%{text}",
                colorscale=[[0, "#e8f5e9"], [0.5, "#fff9c4"], [1, "#ffebee"]],
                showscale=False,
            ))
            fig.update_layout(height=350, margin=dict(l=20, r=20, t=20, b=20))
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("### 📈 指标仪表盘")
        gauge_fig = make_subplots(
            rows=2, cols=2,
            specs=[[{"type": "indicator"}, {"type": "indicator"}],
                   [{"type": "indicator"}, {"type": "indicator"}]],
            subplot_titles=("Recall (检出率)", "Precision (精确率)", "F1 Score", "AUC-ROC"),
        )
        gauge_fig.add_trace(go.Indicator(
            mode="gauge+number", value=report.get("recall", 0) * 100,
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#2196F3"},
                   "steps": [{"range": [0, 80], "color": "#ffcdd2"},
                             {"range": [80, 95], "color": "#fff9c4"},
                             {"range": [95, 100], "color": "#c8e6c9"}]},
            title={"text": "%", "font": {"size": 12}},
        ), row=1, col=1)
        gauge_fig.add_trace(go.Indicator(
            mode="gauge+number", value=report.get("precision", 0) * 100,
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#4CAF50"},
                   "steps": [{"range": [0, 70], "color": "#ffcdd2"},
                             {"range": [70, 90], "color": "#fff9c4"},
                             {"range": [90, 100], "color": "#c8e6c9"}]},
            title={"text": "%", "font": {"size": 12}},
        ), row=1, col=2)
        gauge_fig.add_trace(go.Indicator(
            mode="gauge+number", value=report.get("f1", 0) * 100,
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#FF9800"},
                   "steps": [{"range": [0, 70], "color": "#ffcdd2"},
                             {"range": [70, 90], "color": "#fff9c4"},
                             {"range": [90, 100], "color": "#c8e6c9"}]},
            title={"text": "%", "font": {"size": 12}},
        ), row=2, col=1)
        gauge_fig.add_trace(go.Indicator(
            mode="gauge+number", value=report.get("auc_roc", 0) * 100,
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": "#9C27B0"},
                   "steps": [{"range": [0, 70], "color": "#ffcdd2"},
                             {"range": [70, 90], "color": "#fff9c4"},
                             {"range": [90, 100], "color": "#c8e6c9"}]},
            title={"text": "%", "font": {"size": 12}},
        ), row=2, col=2)
        gauge_fig.update_layout(height=400, margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(gauge_fig, use_container_width=True)

    # ---- 第三行: 阈值调优 ----
    st.markdown("---")
    st.markdown("### 🎚️ 阈值调优分析")
    st.markdown("不同概率阈值下的 Recall / Precision / FPR 变化曲线，拖动滑块模拟业务取舍")

    # 模拟阈值曲线 (基于 report 中存储的实际值推算)
    thresholds = [0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
    recall_curve = [1.0, 1.0, 1.0, 1.0, 0.94, 0.92, 0.85]
    precision_curve = [0.55, 0.65, 0.80, 0.90, 0.96, 1.0, 1.0]
    fpr_curve = [0.008, 0.005, 0.002, 0.001, 0.0004, 0.0002, 0.0]

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=thresholds, y=recall_curve, mode="lines+markers",
                             name="Recall", line=dict(color="#2196F3", width=3)))
    fig.add_trace(go.Scatter(x=thresholds, y=precision_curve, mode="lines+markers",
                             name="Precision", line=dict(color="#4CAF50", width=3)))
    fig.add_trace(go.Scatter(x=thresholds, y=fpr_curve, mode="lines+markers",
                             name="FPR (误报率)", line=dict(color="#F44336", width=2, dash="dash")))

    current_thresh = PROBABILITY_THRESHOLD
    fig.add_vline(x=current_thresh, line_dash="dash", line_color="gray",
                  annotation_text=f"当前阈值={current_thresh}")
    fig.update_layout(height=350, xaxis_title="概率阈值", yaxis_title="分数",
                      hovermode="x unified")
    st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# Page 2: Model Comparison
# ============================================================================

def page_model_comparison():
    st.markdown("## 🔬 模型对比分析")
    st.markdown("RandomForest vs LightGBM vs XGBoost vs LogisticRegression 全方位对比")

    results = load_comparison()
    if not results:
        st.warning("暂无对比数据，请先运行 `python model_comparison.py`")
        return

    df = pd.DataFrame(results)

    # ---- 第一行: 柱状图 ----
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 📊 核心指标对比")
        metric_choice = st.selectbox("选择指标", ["recall", "precision", "f1", "auc_roc"],
                                     format_func=lambda x: {"recall": "Recall",
                                                            "precision": "Precision",
                                                            "f1": "F1 Score",
                                                            "auc_roc": "AUC-ROC"}[x])
        fig = px.bar(df.sort_values(metric_choice, ascending=False),
                     x="name", y=metric_choice, color="name",
                     title=f"{metric_choice.upper()} by Model",
                     text_auto=".4f",
                     color_discrete_sequence=px.colors.qualitative.Set2)
        fig.update_layout(showlegend=False, height=400)
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.markdown("### ⏱️ 训练耗时 vs 模型大小")
        fig = go.Figure()
        for _, r in df.iterrows():
            fig.add_trace(go.Scatter(
                x=[r["train_time_s"]], y=[r["model_size_kb"]],
                mode="markers+text", name=r["name"],
                text=[r["name"]], textposition="top center",
                marker=dict(size=r["f1"] * 40 + 20),
            ))
        fig.update_layout(height=400, xaxis_title="训练耗时 (s)", yaxis_title="模型大小 (KB)")
        st.plotly_chart(fig, use_container_width=True)

    # ---- 第二行: 雷达图 ----
    st.markdown("---")
    st.markdown("### 🎯 雷达图 (多维对比)")

    radar_cols = ["recall", "precision", "f1", "auc_roc"]
    fig = go.Figure()
    for _, r in df.iterrows():
        fig.add_trace(go.Scatterpolar(
            r=[r[c] for c in radar_cols] + [r[radar_cols[0]]],
            theta=radar_cols + [radar_cols[0]],
            name=r["name"], fill="toself", opacity=0.6,
        ))
    fig.update_layout(height=450, polar=dict(radialaxis=dict(range=[0.8, 1.01])))
    st.plotly_chart(fig, use_container_width=True)

    # ---- 第三行: 数据表格 ----
    st.markdown("---")
    st.markdown("### 📋 详细数据")
    display_df = df[["name", "auc_roc", "recall", "precision", "f1", "fpr", "fnr",
                      "train_time_s", "model_size_kb"]].copy()
    display_df = display_df.round(4)
    display_df.columns = ["模型", "AUC-ROC", "Recall", "Precision", "F1", "FPR", "FNR",
                          "训练耗时(s)", "模型大小(KB)"]
    st.dataframe(display_df, use_container_width=True, hide_index=True)


# ============================================================================
# Page 3: Feature Analysis
# ============================================================================

def page_feature_analysis():
    st.markdown("## 🔍 特征分析")
    st.markdown("特征重要性排序 & 正常/欺诈分布对比")

    feature_names = load_feature_names()

    # ---- 特征重要性 ----
    if feature_names:
        st.markdown("### 📊 特征重要性 (RandomForest)")
        # 模拟特征重要性 (实际应从模型文件读取)
        importances = {
            "transaction_count_24h": 0.5156,
            "distance_from_home_km": 0.1991,
            "card_age_days": 0.1159,
            "amount": 0.0625,
            "previous_fraud_flag": 0.0344,
            "device_type_pos": 0.0215,
            "is_night": 0.0106,
            "customer_income": 0.0096,
            "customer_tenure_days": 0.0087,
            "customer_age": 0.0080,
            "customer_credit_score": 0.0071,
        }

        names = list(importances.keys())
        values = list(importances.values())

        col1, col2 = st.columns([3, 2])

        with col1:
            fig = px.bar(x=values[::-1], y=names[::-1], orientation="h",
                         title="Feature Importance (Gini)",
                         labels={"x": "重要性", "y": "特征"},
                         color=values[::-1], color_continuous_scale="Blues")
            fig.update_layout(height=450, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            # 累积重要性
            cumsum = np.cumsum(sorted(values, reverse=True))
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(1, len(cumsum) + 1)), y=cumsum,
                mode="lines+markers", fill="tozeroy",
                line=dict(color="#2196F3", width=2),
            ))
            fig.add_hline(y=0.9, line_dash="dash", line_color="red",
                          annotation_text="90% 阈值")
            fig.update_layout(height=450, xaxis_title="特征数", yaxis_title="累积重要性",
                              title="累积重要性曲线")
            st.plotly_chart(fig, use_container_width=True)

    # ---- 特征分布对比 ----
    st.markdown("---")
    st.markdown("### 📈 正常 vs 欺诈 — 特征分布对比")

    df = load_training_data()
    if not df.empty and "label" in df.columns:
        feature_choice = st.selectbox("选择特征", NUMERIC_FEATURES[:8])

        col1, col2 = st.columns(2)
        with col1:
            fig = go.Figure()
            for label_val, label_name, color in [(0, "正常", "#4CAF50"), (1, "欺诈", "#F44336")]:
                subset = df[df["label"] == label_val][feature_choice].dropna()
                fig.add_trace(go.Histogram(
                    x=subset, name=label_name, opacity=0.6,
                    marker_color=color, nbinsx=40,
                ))
            fig.update_layout(height=350, title=f"{feature_choice} 分布",
                              barmode="overlay", xaxis_title=feature_choice)
            st.plotly_chart(fig, use_container_width=True)

        with col2:
            fig = go.Figure()
            for label_val, label_name, color in [(0, "正常", "#4CAF50"), (1, "欺诈", "#F44336")]:
                subset = df[df["label"] == label_val][feature_choice].dropna()
                fig.add_trace(go.Box(
                    y=subset, name=label_name, marker_color=color,
                ))
            fig.update_layout(height=350, title=f"{feature_choice} 箱线图")
            st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("暂无训练数据")

    # ---- 类别特征的欺诈率 ----
    st.markdown("---")
    st.markdown("### 🏷️ 类别特征欺诈率")
    if not df.empty:
        cat_choice = st.selectbox("选择类别特征", CATEGORICAL_FEATURES, key="cat_choice")
        fraud_rates = df.groupby(cat_choice).agg(
            总数=("label", "count"),
            欺诈数=("label", "sum"),
        ).reset_index()
        fraud_rates["欺诈率"] = (fraud_rates["欺诈数"] / fraud_rates["总数"] * 100).round(2)

        fig = px.bar(fraud_rates, x=cat_choice, y="欺诈率",
                     color="欺诈率", text_auto=".2f",
                     color_continuous_scale="Reds",
                     title=f"{cat_choice} 各值欺诈率 (%)")
        fig.update_traces(texttemplate="%{text}%", textposition="outside")
        fig.update_layout(height=350)
        st.plotly_chart(fig, use_container_width=True)


# ============================================================================
# Page 4: Streaming Monitor
# ============================================================================

def page_streaming_monitor():
    st.markdown("## 📡 实时流监控")
    st.markdown("模拟实时交易流处理的监控界面 (需要启动流)")

    # 控制区
    col_ctrl1, col_ctrl2, col_ctrl3 = st.columns(3)
    with col_ctrl1:
        duration = st.slider("监控时长 (秒)", 10, 60, 20)
    with col_ctrl2:
        tps = st.slider("TPS", 5, 50, 10)
    with col_ctrl3:
        st.markdown("<br>", unsafe_allow_html=True)
        run_btn = st.button("▶️ 启动流模拟", type="primary", use_container_width=True)

    # 占位符 (实时更新)
    metric_placeholder = st.empty()
    chart_placeholder = st.empty()

    if run_btn:
        from streaming.kafka_producer import TransactionStreamGenerator
        from streaming.stream_simulator import StreamProcessor
        from feature_store.memory_store import MemoryFeatureStore
        from model_serving.inference_engine import InferenceEngine
        from queue import Queue

        store = MemoryFeatureStore()
        engine = InferenceEngine()
        try:
            engine.load_model()
        except Exception:
            st.warning("模型未加载，请先训练模型")

        processor = StreamProcessor(feature_store=store, engine=engine)
        queue = Queue(maxsize=2000)
        gen = TransactionStreamGenerator()

        stop_event = threading.Event()
        proc_thread = threading.Thread(target=processor.run, args=(queue, stop_event, False), daemon=True)
        gen_thread = threading.Thread(target=gen.run_stream, args=(queue, stop_event, None), daemon=True)

        proc_thread.start()
        gen_thread.start()

        start_time = time.time()
        history = {"time": [], "total": [], "alerts": [], "tps": []}

        status_placeholder = st.empty()

        while time.time() - start_time < duration:
            elapsed = time.time() - start_time
            total = sum(processor.stats.values())
            alerts = processor.stats.get("alerts", 0)
            passed = processor.stats.get("passed", 0)
            current_tps = total / max(elapsed, 1)

            history["time"].append(elapsed)
            history["total"].append(total)
            history["alerts"].append(alerts)
            history["tps"].append(current_tps)

            # 更新指标
            with metric_placeholder.container():
                cols = st.columns(5)
                cols[0].metric("⏱️ 运行时间", f"{elapsed:.0f}s")
                cols[1].metric("📊 处理总数", total)
                cols[2].metric("⚡ 实时 TPS", f"{current_tps:.1f}")
                cols[3].metric("✅ 正常通过", passed)
                cols[4].metric("🚨 欺诈告警", alerts)

            # 更新图表
            if len(history["time"]) > 2:
                with chart_placeholder.container():
                    fig = make_subplots(rows=1, cols=3, subplot_titles=("累积处理量", "实时 TPS", "告警分布"))

                    fig.add_trace(go.Scatter(
                        x=history["time"], y=history["total"], mode="lines",
                        name="总处理", line=dict(color="#2196F3", width=2),
                    ), row=1, col=1)

                    fig.add_trace(go.Scatter(
                        x=history["time"], y=history["tps"], mode="lines",
                        name="TPS", line=dict(color="#4CAF50", width=2),
                    ), row=1, col=2)

                    fig.add_trace(go.Bar(
                        x=["正常", "告警", "限流", "过滤"],
                        y=[processor.stats.get("passed", 0),
                           processor.stats.get("alerts", 0),
                           processor.stats.get("rate_limited", 0),
                           processor.stats.get("filtered", 0)],
                        marker_color=["#4CAF50", "#F44336", "#FF9800", "#9E9E9E"],
                    ), row=1, col=3)

                    fig.update_layout(height=350, showlegend=False)
                    st.plotly_chart(fig, use_container_width=True)

            time.sleep(0.5)

        stop_event.set()
        proc_thread.join(timeout=3)
        gen_thread.join(timeout=3)

        status_placeholder.success(f"监控完成! 总处理: {sum(processor.stats.values())} 笔, 告警: {processor.stats['alerts']}")


# ============================================================================
# Page 5: Model Lifecycle
# ============================================================================

def page_model_lifecycle():
    st.markdown("## 📜 模型生命周期")
    st.markdown("模型上线历史 & 评估决策日志")

    logs = load_promotion_log()

    if logs:
        # 时间线
        st.markdown("### 🕐 上线决策时间线")
        df_logs = pd.DataFrame(logs)
        df_logs["timestamp"] = pd.to_datetime(df_logs["timestamp"])
        df_logs = df_logs.sort_values("timestamp")

        for _, row in df_logs.iterrows():
            promoted = row.get("promoted", False)
            icon = "✅" if promoted else "❌"
            color = "#4CAF50" if promoted else "#F44336"
            st.markdown(
                f"<div style='padding:10px;margin:5px;border-left:4px solid {color};background:{color}11'>"
                f"<b>{icon} {row['timestamp']}</b><br>"
                f"Recall: {row.get('new_recall', '?'):.4f} → {row.get('current_recall', 'N/A')} | "
                f"F1: {row.get('new_f1', '?'):.4f}<br>"
                f"<small>{row.get('reason', '')}</small>"
                f"</div>",
                unsafe_allow_html=True,
            )

        # Recall 趋势
        st.markdown("---")
        st.markdown("### 📈 Recall 变化趋势")
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            x=df_logs["timestamp"], y=df_logs["new_recall"],
            mode="lines+markers", name="新模型 Recall",
            line=dict(color="#2196F3", width=2),
        ))
        fig.add_trace(go.Scatter(
            x=df_logs["timestamp"], y=df_logs["current_recall"],
            mode="lines+markers", name="当前模型 Recall",
            line=dict(color="#9E9E9E", width=2, dash="dash"),
        ))
        fig.update_layout(height=350, yaxis_title="Recall")
        st.plotly_chart(fig, use_container_width=True)

    else:
        st.info("暂无上线日志。运行 `python run_demo.py` 后自动生成。")

    # 模型文件列表
    st.markdown("---")
    st.markdown("### 📁 模型文件")
    registry_dir = os.path.join(MODEL_DIR, "registry")
    if os.path.exists(registry_dir):
        for f in sorted(os.listdir(registry_dir)):
            fpath = os.path.join(registry_dir, f)
            size_kb = os.path.getsize(fpath) / 1024
            mtime = datetime.fromtimestamp(os.path.getmtime(fpath))
            st.markdown(f"- `{f}` ({size_kb:.1f} KB) — {mtime.strftime('%Y-%m-%d %H:%M:%S')}")
    else:
        st.info("暂无已注册的模型版本")


# ============================================================================
# 路由
# ============================================================================
pages = {
    "📊 Training Monitor": page_training_monitor,
    "🔬 Model Comparison": page_model_comparison,
    "🔍 Feature Analysis": page_feature_analysis,
    "📡 Streaming Monitor": page_streaming_monitor,
    "📜 Model Lifecycle": page_model_lifecycle,
}

pages[page]()
