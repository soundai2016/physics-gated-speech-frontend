import os
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings

warnings.filterwarnings("ignore")

# --- Directory Setup ---
DATA_DIR = Path("data")
RESULTS_DIR = Path("results")
TABLES_DIR = RESULTS_DIR / "tables"
for d in [DATA_DIR, RESULTS_DIR, TABLES_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- High Contrast Color Palette ---
IEEE_COLORS = [
    '#0072BD', '#D95319', '#EDB120', '#7E2F8E', 
    '#77AC30', '#4DBEEE', '#A2142F', '#000000',
]

VAD_MAP = {
    'happiness': (0.8, 0.5, 0.5), 'anger': (-0.7, 0.6, 0.2),
    'fear': (-0.8, 0.6, -0.4), 'sadness': (-0.6, -0.4, -0.7),
    'disgust': (-0.9, 0.5, -0.4), 'surprise': (0.6, 0.7, 0.1),
    'neutral': (0.0, -0.6, -0.2),
}

EMO_ICONS = {
    'happiness': '😄', 'anger': '😠', 'fear': '😨', 
    'sadness': '😭', 'disgust': '🤢', 'surprise': '😲', 
    'neutral': '😐'
}

ROLES = ['CEO', 'CFO', 'CXO']

# 统一 A4 版面 IEEE Access 跨栏图表标准宽度为 181 毫米 (7.16 英寸)
PAGE_WIDTH_MM = 181

def mm2inch(mm: float) -> float: 
    return mm / 25.4

def set_ieee_style():
    """Apply Nature/Science/IEEE style font hierarchy and layout"""
    sns.set_theme(style='ticks')
    mpl.rcParams.update({
        "font.family": "sans-serif", 
        "font.sans-serif": ["Arial", "Helvetica", "Times New Roman", "DejaVu Sans"],
        "mathtext.fontset": "stixsans", 
        "font.size": 8,              
        "axes.titlesize": 10,         # 统一所有子图标题大小为 10pt
        "axes.titlelocation": "left", # 强制所有标题左对齐
        "axes.titleweight": "bold",   # 标题加粗以提升层级感 (可选)
        "axes.labelsize": 8,          # 坐标轴标签大小
        "legend.fontsize": 7,        
        "legend.frameon": False,     
        "xtick.labelsize": 8,        
        "ytick.labelsize": 8,
        "lines.linewidth": 1.5, 
        "lines.markersize": 5.0, 
        "axes.grid": True, 
        "grid.linestyle": "--", 
        "grid.linewidth": 0.5, 
        "grid.alpha": 0.5,
        "axes.spines.top": False, 
        "axes.spines.right": False, 
        "pdf.fonttype": 42, 
        "ps.fonttype": 42,
        "figure.autolayout": True,
    })
    mpl.rcParams['axes.prop_cycle'] = plt.cycler(color=IEEE_COLORS)
    sns.set_palette(IEEE_COLORS)

def save_fig(fig, filename: str):
    path = RESULTS_DIR / filename
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    # 按照 IEEE 要求，包含线条的图分辨率需至少 600dpi
    fig.savefig(path.with_suffix(".png"), dpi=600, bbox_inches="tight")
    plt.close(fig)

def export_static_system_tables():
    tables = {
        "Table_1_Streaming_Configuration": pd.DataFrame([
            {"Component": "STFT window length", "Setting": "32 ms"},
            {"Component": "STFT hop length", "Setting": "10 ms"},
            {"Component": "Look-ahead", "Setting": "20 ms (max)"},
            {"Component": "Smoothing factor alpha", "Setting": "0.96"},
            {"Component": "Processing mode", "Setting": "causal / streaming"},
            {"Component": "Sampling rate", "Setting": "8 kHz input, 16 kHz internal"}
        ]),
        "Table_2_Emotion_Prototypes": pd.DataFrame([
            {"Emotion": k.capitalize(), "Valence": v[0], "Arousal": v[1], "Dominance": v[2]} 
            for k, v in VAD_MAP.items()
        ]),
        "Table_3_Model_Size": pd.DataFrame([
            {"Component": "Shared streaming backbone", "Parameters (M)": "~30"},
            {"Component": "Speech enhancement head", "Parameters (M)": "~10"},
            {"Component": "Speech recognition head", "Parameters (M)": "~10"},
            {"Component": "Total", "Parameters (M)": "~52"}
        ]),
        "Table_4_Speech_Recognition_Setting": pd.DataFrame([
            {"Benchmark": "FLEURS (test)", "Language": "English/Mandarin", "Decoding": "streaming CTC (greedy)"},
            {"Benchmark": "AISHELL-1 (test)", "Language": "Mandarin", "Decoding": "streaming CTC (greedy)"}
        ])
    }
    for name, df in tables.items():
        df.to_csv(TABLES_DIR / f"{name}.csv", index=False)