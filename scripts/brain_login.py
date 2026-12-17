"""單獨完成 BRAIN 登入(含生物驗證),把 session 存成 pickle 快取到
brain_infra/session_cache.pkl,4 小時內執行 run_ga_search*.py --live 都會直接複用,
不用每次都重新掃臉驗證。

用法:
    export WQ_BRAIN_USERNAME=...
    export WQ_BRAIN_PASSWORD=...
    python scripts/brain_login.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.worker import BrainSession  # noqa: E402

if __name__ == "__main__":
    BrainSession()
    print("Session 已認證並快取,4 小時內免重新驗證。")
