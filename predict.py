from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
TEST_CSV = ROOT / "test.csv"
MODEL_FILE = ROOT / "model.joblib"
PREDICTIONS_CSV = ROOT / "predictions.csv"

# Because this is run without installation, we have to add src manually
sys.path.insert(0, str(ROOT / "src"))

from geriatric.predict import run

if __name__ == "__main__":
    run(TEST_CSV, MODEL_FILE, PREDICTIONS_CSV)
    print(f"wrote {PREDICTIONS_CSV}")
