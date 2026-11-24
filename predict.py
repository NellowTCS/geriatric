from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
# Because this is run without installation, we have to add src manually
sys.path.insert(0, str(ROOT / "src"))

from geriatric.predict import main

if __name__ == "__main__":
    main()
