from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.20
FS = 125.0  # Ornekleme frekansi (Hz) - PhysioNet BIDMC / ECG5000 standardi

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
FIG_DIR = ROOT / "reports" / "figures"
REPORT_DIR = ROOT / "reports"
