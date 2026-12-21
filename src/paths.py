
from pathlib import Path

# ==========================================
# 1. 项目根目录
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ==========================================
# 2. 数据目录
# ==========================================

DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "raw"

PROCESSED_DIR = DATA_DIR / "processed"


# ==========================================
# 3. 自动识别XES3G5M数据集位置
# ==========================================

# 兼容两种目录结构：
# data/raw/XES3G5M/question_level/
# data/raw/question_level/

candidates = [
    RAW_DIR / "XES3G5M",
    RAW_DIR,
]

DATASET_ROOT = None

for candidate in candidates:
    if (candidate / "question_level").is_dir():
        DATASET_ROOT = candidate
        break

if DATASET_ROOT is None:
    raise FileNotFoundError(
        f"没有找到XES3G5M数据集！\n"
        f"请检查目录：{RAW_DIR}\n"
        f"需要包含question_level文件夹。"
    )


# ==========================================
# 4. 原始数据文件
# ==========================================

TRAIN_FILE = (
    DATASET_ROOT
    / "question_level"
    / "train_valid_sequences_quelevel.csv"
)

QUESTIONS_FILE = (
    DATASET_ROOT
    / "metadata"
    / "questions.json"
)

KC_ROUTES_FILE = (
    DATASET_ROOT
    / "metadata"
    / "kc_routes_map.json"
)


# ==========================================
# 5. 处理后数据文件
# ==========================================

PROCESSED_DIR.mkdir(
    parents=True,
    exist_ok=True
)

EVENTS_SAMPLE_FILE = (
    PROCESSED_DIR
    / "events_sample.jsonl"
)


# ==========================================
# 6. 检查关键文件
# ==========================================

if not TRAIN_FILE.exists():
    raise FileNotFoundError(
        f"训练数据文件不存在：{TRAIN_FILE}"
    )
