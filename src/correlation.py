"""跟既有 ACTIVE alpha 的日收益相關性工具。

從 scripts/run_candidates.py 移植過來的日期對齊版本——修過兩個 bug(見該檔案開發紀錄):
  1. 舊版要求兩條 PnL 序列長度完全相等才比對,兩次分開模擬的回測結束日期只要差一天就會
     靜默跳過、不出警告(這正是 H1/G2 明明「腳本顯示通過」卻被 BRAIN 官方 SELF_CORRELATION
     擋下來的根因之一)。這裡改成按日期交集對齊。
  2. 模擬剛完成時,PnL recordset 有時還在後端生成中,GET 會回 200 但內容是空的——
     不是限流(429),是另一種「還沒準備好」,需要單獨重試。
"""
import time

import numpy as np

API_BASE = "https://api.worldquantbrain.com"


def get_active_alphas(session, limit=100):
    all_alphas = []
    offset = 0
    while True:
        data = session.get(
            f"{API_BASE}/users/self/alphas",
            params={"limit": limit, "offset": offset, "status": "ACTIVE"},
        ).json()
        batch = data.get("results", data.get("alphas", []))
        if not batch:
            break
        all_alphas.extend(batch)
        if len(batch) < limit:
            break
        offset += limit
    return [a for a in all_alphas if a.get("status") == "ACTIVE"]


def fetch_pnl(session, alpha_id, retries=5):
    """回傳 [(date, cum_pnl), ...] 依日期排序;抓取失敗或PnL還沒生成好時回傳 None。"""
    r = None
    for attempt in range(retries):
        r = session.get(f"{API_BASE}/alphas/{alpha_id}/recordsets/pnl")
        if r.status_code == 200 and not r.text.strip():
            time.sleep(10 * (attempt + 1))  # recordset 還在後端生成中,不是限流
            continue
        break
    if r is None or r.status_code != 200 or not r.text.strip():
        return None
    data = r.json()
    props = data.get("schema", {}).get("properties", [])
    if isinstance(props, list):
        date_idx = next((i for i, p in enumerate(props) if p.get("name", "").lower() == "date"), 0)
        pnl_idx = next(
            (i for i, p in enumerate(props) if p.get("name", "").lower() in ("pnl", "cum_pnl", "returns", "ret")), 1
        )
    else:
        date_idx = next((v["index"] for k, v in props.items() if k.lower() == "date"), 0)
        pnl_idx = next(
            (v["index"] for k, v in props.items() if k.lower() in ("pnl", "cum_pnl", "returns", "ret")), 1
        )
    records = sorted(data.get("records", []), key=lambda row: row[date_idx])
    out = []
    for row in records:
        rec = row[0] if isinstance(row, list) and len(row) == 1 and isinstance(row[0], list) else row
        try:
            out.append((rec[date_idx], float(rec[pnl_idx])))
        except Exception:
            continue
    return out if out else None


def daily_returns(series):
    """series: [(date, cum_pnl), ...] -> [(date, daily_return), ...]"""
    return [(series[i + 1][0], series[i + 1][1] - series[i][1]) for i in range(len(series) - 1)]


def aligned_correlation(ret_a, ret_b, min_overlap=20):
    """按日期交集對齊兩條日收益序列再算相關性。重疊天數不足 min_overlap 時回傳 (None, overlap天數)。"""
    map_a = dict(ret_a)
    map_b = dict(ret_b)
    common = sorted(set(map_a) & set(map_b))
    if len(common) < min_overlap:
        return None, len(common)
    a_vals = [map_a[d] for d in common]
    b_vals = [map_b[d] for d in common]
    return float(np.corrcoef(a_vals, b_vals)[0, 1]), len(common)
