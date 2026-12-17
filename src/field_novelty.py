"""用 alphaCount(這個欄位已經被多少個提交過的alpha用過)當 PROD_CORRELATION 風險的代理指標。

背景:今天實測到一支 alpha 跟自己既有 alpha 相關性只有 0.644(SELF_CORRELATION安全範圍),
結果送出時被 PROD_CORRELATION(跟全平台所有顧問已上線的alpha比,不是只比自己的)0.9223 擋下來。
這個池子沒有 API 可以查,alphaCount 是唯一公開能看到的「這個欄位有多少人已經用過」的代理指標——
用 est_eps(alphaCount 9850)、operating_income(alphaCount 61753)這種教科書等級的欄位當主力,
撞到其他顧問也在用的相似組合的機率本來就高。
"""
import json
import re
from typing import List

from .paths import FIELD_DATA_PATH

# 這些是「工具型」欄位(拿來正規化/當分母/當價量參照用),幾乎每個 alpha 都可能用到,
# alphaCount 天生就會很高(cap alphaCount=433998),不能代表「這個主意跟別人撞了」,要排除。
#
# industry/sector/subindustry/market 這幾個「分組關鍵字」本身也剛好是資料庫裡的真實欄位
# (alphaCount 17萬~41萬,因為幾乎每個alpha的group_rank都會用到它們當分組依據)——
# 一開始漏排除,導致新穎度分數完全被這幾個分組關鍵字蓋過,量到的是「有沒有用group_rank」
# 而不是「訊號本身冷不冷門」,已修正加進來。
UTILITY_FIELDS = {
    "cap", "close", "open", "high", "low", "vwap", "volume", "returns",
    "assets", "sales", "equity", "adv20", "adv60", "adv30",
    "industry", "sector", "subindustry", "market",
}

_field_alpha_counts = None  # 延遲載入的單例快取


def _load_field_alpha_counts():
    global _field_alpha_counts
    if _field_alpha_counts is None:
        data = json.loads(FIELD_DATA_PATH.read_text(encoding="utf-8"))
        _field_alpha_counts = {f["id"]: f.get("alphaCount", 0) for f in data}
    return _field_alpha_counts


def get_alpha_count(field_id: str) -> int:
    return _load_field_alpha_counts().get(field_id, 0)


def extract_idea_fields(expression: str) -> List[str]:
    """從表達式字串裡找出「承載主意」的已知欄位(排除UTILITY_FIELDS)。
    用 token 精確比對(不是子字串搜尋),避免像 close 剛好是別的欄位名稱一部分這種誤判。"""
    field_counts = _load_field_alpha_counts()
    tokens = set(re.split(r"[^A-Za-z0-9_]+", expression))
    return [t for t in tokens if t in field_counts and t not in UTILITY_FIELDS]
