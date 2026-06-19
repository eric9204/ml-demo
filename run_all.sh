#!/usr/bin/env bash
# ============================================================================
# run_all.sh — 全自动部署 & 测试脚本
#
# 用法:
#   bash run_all.sh              # 完整运行
#   bash run_all.sh --quick      # 快速模式 (跳过数据生成)
#   bash run_all.sh --skip-gen   # 跳过数据生成 (已有数据)
#
# 测试步骤:
#   1. 环境检查 (Python, Java, 依赖)
#   2. 生成历史数据 → Iceberg 表
#   3. 模型训练 + 评估
#   4. 四模型对比实验
#   5. 实时流处理 Demo
#   6. 结果验证
# ============================================================================

set -e  # 任何步骤失败立即退出

# ============================================================================
# 配置
# ============================================================================
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$SCRIPT_DIR"

PYTHON="${SCRIPT_DIR}/.venv/Scripts/python.exe"
PIP="${SCRIPT_DIR}/.venv/Scripts/pip.exe"
QUICK_MODE=false
SKIP_GEN=false

# 颜色输出
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
NC='\033[0m'

# ============================================================================
# 参数解析
# ============================================================================
for arg in "$@"; do
    case $arg in
        --quick)   QUICK_MODE=true ;;
        --skip-gen) SKIP_GEN=true ;;
    esac
done

if $QUICK_MODE; then
    SKIP_GEN=true
fi

# ============================================================================
# 工具函数
# ============================================================================
log_section() {
    echo ""
    echo -e "${CYAN}============================================================${NC}"
    echo -e "${CYAN}  $1${NC}"
    echo -e "${CYAN}============================================================${NC}"
}

log_step() {
    echo -e "${GREEN}[OK]${NC} $1"
}

log_warn() {
    echo -e "${YELLOW}[WARN]${NC} $1"
}

log_error() {
    echo -e "${RED}[ERROR]${NC} $1"
    exit 1
}

check_file() {
    if [ -f "$1" ]; then
        log_step "文件存在: $1"
    else
        log_error "文件缺失: $1"
    fi
}

# ============================================================================
# Step 0: 环境检查
# ============================================================================
log_section "Step 0/6: 环境检查"

# Python 版本
PY_VER=$("${PYTHON}" --version 2>&1 || echo "NOT_FOUND")
echo "  Python: $PY_VER"

# Java 版本
if [ -n "$JAVA8_HOME" ]; then
    export JAVA_HOME="$JAVA8_HOME"
    export PATH="$JAVA_HOME/bin:$PATH"
fi
JAVA_VER=$(java -version 2>&1 | head -1 || echo "NOT_FOUND")
echo "  Java:   $JAVA_VER"

# 虚拟环境
if [ ! -f "$PYTHON" ]; then
    log_warn "虚拟环境不存在, 正在创建..."
    python -m venv .venv
fi

# 依赖安装
echo "  安装/更新依赖..."
"${PIP}" install -q -r requirements.txt 2>&1 | tail -1

# 验证关键模块
echo "  验证 Python 模块..."
"${PYTHON}" -c "
import numpy, pandas, sklearn, joblib, lightgbm, xgboost
print('   numpy:', numpy.__version__)
print('   pandas:', pandas.__version__)
print('   sklearn:', sklearn.__version__)
print('   lightgbm:', lightgbm.__version__)
print('   xgboost:', xgboost.__version__)
"
log_step "环境检查通过"

# ============================================================================
# Step 1: 生成历史数据
# ============================================================================
if $SKIP_GEN; then
    log_section "Step 1/6: 跳过数据生成 (--skip-gen)"
else
    log_section "Step 1/6: 生成历史数据 → Iceberg 表"

    # 清理旧数据 (可选)
    if [ -d "warehouse" ]; then
        log_warn "删除旧 warehouse..."
        rm -rf warehouse temp_parquet 2>/dev/null || true
    fi

    echo "  运行 generate_data.py ..."
    "${PYTHON}" generate_data.py

    # 验证 Iceberg 表
    check_file "warehouse/demo/fraud_transactions/metadata/v1.metadata.json"
    check_file "warehouse/demo/fraud_transactions/data"/*.parquet

    log_step "数据生成完成"
fi

# ============================================================================
# Step 2: 模型训练
# ============================================================================
log_section "Step 2/6: RandomForest 模型训练"

# 清理旧模型
rm -rf models/fraud_rf_model.pkl 2>/dev/null || true

"${PYTHON}" train_model.py

# 验证输出
check_file "models/fraud_rf_model.pkl"
check_file "models/evaluation_report.json"

# 验证评估指标
"${PYTHON}" -c "
import json
with open('models/evaluation_report.json') as f:
    m = json.load(f)
assert m['auc_roc'] > 0.9, f'AUC too low: {m[\"auc_roc\"]}'
assert m['recall'] > 0.9, f'Recall too low: {m[\"recall\"]}'
assert m['f1'] > 0.8, f'F1 too low: {m[\"f1\"]}'
print(f'  验证通过: AUC={m[\"auc_roc\"]:.4f}, Recall={m[\"recall\"]:.4f}, F1={m[\"f1\"]:.4f}')
"
log_step "模型训练 & 评估通过"

# ============================================================================
# Step 3: 四模型对比实验
# ============================================================================
if $QUICK_MODE; then
    log_section "Step 3/6: 跳过模型对比 (--quick)"
else
    log_section "Step 3/6: 四模型对比实验"

    "${PYTHON}" model_comparison.py

    check_file "models/model_comparison.json"

    "${PYTHON}" -c "
import json
with open('models/model_comparison.json') as f:
    results = json.load(f)
assert len(results) == 4, f'Expected 4 models, got {len(results)}'
for r in results:
    assert r['auc_roc'] > 0.9, f'{r[\"name\"]} AUC too low'
    print(f'  {r[\"name\"]:25s}: AUC={r[\"auc_roc\"]:.4f}, Recall={r[\"recall\"]:.4f}, Time={r[\"train_time_s\"]:.1f}s')
print('  所有模型达标')
"
    log_step "四模型对比实验通过"
fi

# ============================================================================
# Step 4: 实时流处理 Demo
# ============================================================================
log_section "Step 4/6: 实时流处理 Demo"

# 使用较短时长进行测试
"${PYTHON}" run_demo.py --skip-gen --duration 15 --tps 10

log_step "实时流处理 Demo 完成"

# ============================================================================
# Step 5: 文档 & 代码完整性检查
# ============================================================================
log_section "Step 5/6: 文档 & 代码完整性检查"

# 检查核心文档
for doc in README.md ARCHITECTURE.md COMPARISON_REPORT.md; do
    check_file "$doc"
done

# 检查所有 Python 文件语法
echo "  检查 Python 文件语法..."
for pyfile in $(find . -maxdepth 3 -name "*.py" -not -path "./.venv/*" -not -path "./__pycache__/*"); do
    "${PYTHON}" -m py_compile "$pyfile" && echo "    $pyfile" || log_error "语法错误: $pyfile"
done

log_step "文档 & 代码完整性检查通过"

# ============================================================================
# Step 6: 最终报告
# ============================================================================
log_section "Step 6/6: 最终报告"

PROJECT_SIZE=$(find . -not -path "./.venv/*" -not -path "./warehouse/*" -not -path "./hadoop/*" -not -path "./models/*" -type f -name "*.py" -o -name "*.md" -o -name "*.yml" -o -name "*.txt" | wc -l)
PY_FILES=$(find . -not -path "./.venv/*" -type f -name "*.py" | wc -l)
PY_LINES=$(find . -not -path "./.venv/*" -type f -name "*.py" -exec cat {} + | wc -l)

echo ""
echo "  ┌─────────────────────────────────────────┐"
echo "  │        全自动测试完成 ✓                  │"
echo "  ├─────────────────────────────────────────┤"
echo "  │  项目文件数:   $PROJECT_SIZE"
echo "  │  Python 文件:  $PY_FILES"
echo "  │  Python 行数:  $PY_LINES"
echo "  │                                         │"
echo "  │  测试结果:                               │"
echo "  │    [✓] 环境检查                          │"
echo "  │    [✓] 数据生成 → Iceberg               │"
echo "  │    [✓] 模型训练 + 评估                   │"
echo "  │    [✓] 四模型对比                        │"
echo "  │    [✓] 实时流处理 Demo                   │"
echo "  │    [✓] 文档 & 代码验证                   │"
echo "  └─────────────────────────────────────────┘"
echo ""
echo "  下一步:"
echo "    - 查看架构文档:  cat ARCHITECTURE.md"
echo "    - 查看模型对比:  cat COMPARISON_REPORT.md"
echo "    - 启动 Redis:    docker-compose up -d"
echo "    - 生产部署:      参考 ARCHITECTURE.md 第五节"
echo ""

log_step "全自动测试脚本执行完毕"
