"""
Studio Runner Script
"""
import sys
import webbrowser
from pathlib import Path

# Add current directory to path
CUR_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CUR_DIR))

import app
import config

if __name__ == "__main__":
    print(f"\n=======================================================")
    print(f"🚀 Dual-Engine Anomaly Detection & Forecasting Studio")
    print(f"📍 URL: http://{config.HOST}:{config.PORT}")
    print(f"=======================================================\n")
    try:
        webbrowser.open(f"http://{config.HOST}:{config.PORT}")
    except Exception:
        pass
    app.app.run(host=config.HOST, port=config.PORT, debug=False)
