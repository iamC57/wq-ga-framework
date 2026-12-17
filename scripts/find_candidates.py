"""
找候選欄位的思路:
- 篩選類別 (fundamental / analyst / pv / ...)
- 篩掉覆蓋率太低的字段 (coverage < 0.5,太稀疏容易在 CONCENTRATED_WEIGHT / IS 檢查失敗)
- 依 alphaCount 由低到高排序,找還沒被大量使用過的字段
"""
import json
from pathlib import Path

field_dir = Path(__file__).resolve().parent.parent / "references"
data = json.loads((field_dir / "wq_usa_top3000_delay1_data_fields.json").read_text(encoding="utf-8"))

MIN_COVERAGE = 0.5
TOP_N = 15

def low_usage_candidates(category, keyword=None):
    fields = [
        f for f in data
        if f.get("category", {}).get("id") == category
        and f.get("coverage", 0) >= MIN_COVERAGE
        and f.get("type") == "MATRIX"  # VECTOR/EVENT 型欄位不支援四則運算,先排除
        and (keyword is None or keyword.lower() in f["id"].lower() or keyword.lower() in (f.get("description") or "").lower())
    ]
    fields.sort(key=lambda x: x.get("alphaCount", 0))
    return fields[:TOP_N]

if __name__ == "__main__":
    for category in ["fundamental", "analyst", "pv"]:
        print(f"\n=== {category} (coverage >= {MIN_COVERAGE}, alphaCount 由低到高) ===")
        for f in low_usage_candidates(category):
            print(f"  {f['id']:45s} | alphaCount={f.get('alphaCount'):4d} | coverage={f.get('coverage'):.2f} | {f.get('description','')[:50]}")
