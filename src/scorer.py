from abc import ABC, abstractmethod
from typing import List

import numpy as np


class ScorerBase(ABC):
    @abstractmethod
    def get_name(self) -> str:
        ...

    @abstractmethod
    def score(self, alpha) -> float:
        ...

    def score_list(self, alpha_list) -> List[float]:
        return [self.score(alpha) for alpha in alpha_list._alphas]


class SharpeScorer(ScorerBase):
    def get_name(self) -> str:
        return "sharpe"

    def score(self, alpha) -> float:
        return alpha.result.get("is", {}).get("sharpe", -100)


class FitnessScorer(ScorerBase):
    def get_name(self) -> str:
        return "fitness"

    def score(self, alpha) -> float:
        return alpha.result.get("is", {}).get("fitness", -100)


# ---- 移植自 WQ_open_machine_taiwan(顧問推薦的新工具) ----
# 動機:純用 SharpeScorer 選種,GA 會演化出「Sharpe很高但換手率爆炸」的基因
# (今天實測過的 G2 v1:Sharpe 2.4、Turnover 75%,連平台硬上限70%都超過),
# 因為 GA 選種階段根本沒看換手率這個維度。這裡加一個同時看 Sharpe 跟 Turnover
# 的分段線性複合分數,讓 GA 天生就會避開高換手陷阱,不用等模擬完才發現 Fitness 不過。
def _piecewise_score(x, low_threshold, high_threshold, low_score, mid_slope, low_slope, high_slope, abs_value=False):
    """三段線性函式:x<=low_threshold 用 low_slope,low_threshold~high_threshold 用 mid_slope,
    x>=high_threshold 用 high_slope。"""
    x = abs(x) if abs_value else x
    high_score = low_score + (high_threshold - low_threshold) * mid_slope
    if x <= low_threshold:
        return low_score + (x - low_threshold) * low_slope
    if x >= high_threshold:
        return high_score + (x - high_threshold) * high_slope
    return low_score + (x - low_threshold) * mid_slope


def _sharpe_piecewise(sharpe: float) -> float:
    # |sharpe|<=1.5 陡降(懲罰太弱的訊號)、1.5~5.0 正常線性給分、>5.0 幾乎不再加分
    # (現實中 Sharpe>5 通常代表有 lookahead bias/資料錯誤,不該無限加分鼓勵)
    return _piecewise_score(
        sharpe, low_threshold=1.5, high_threshold=5.0,
        low_score=0.0, mid_slope=1.0, low_slope=5.0, high_slope=0.05, abs_value=True,
    )


def _turnover_piecewise(turnover: float) -> float:
    # turnover<=0.3 幾乎不扣分、0.3~0.7 中度懲罰、>0.7(平台硬上限)重度懲罰
    return _piecewise_score(
        turnover, low_threshold=0.3, high_threshold=0.7,
        low_score=0.0, mid_slope=-6.0, low_slope=-1.0, high_slope=-50.0, abs_value=False,
    )


class PiecewiseSharpeScorer(ScorerBase):
    def get_name(self) -> str:
        return "piecewise_sharpe"

    def score(self, alpha) -> float:
        sharpe = alpha.result.get("is", {}).get("sharpe", -100)
        if abs(sharpe) > 6:  # 極端值直接重罰,避免GA被明顯異常的模擬結果誤導
            return -1000.0
        return _sharpe_piecewise(sharpe)


class PiecewiseTurnoverScorer(ScorerBase):
    def get_name(self) -> str:
        return "piecewise_turnover"

    def score(self, alpha) -> float:
        turnover = alpha.result.get("is", {}).get("turnover", 1.0)
        if turnover > 0.9:
            return -1000.0
        return _turnover_piecewise(turnover)


class CombinedPiecewiseScorer(ScorerBase):
    """GA 選種建議改用這個,同時看 Sharpe 強度跟 Turnover 是否合理,而不是只看 Sharpe。"""

    def get_name(self) -> str:
        return "combined_piecewise"

    def score(self, alpha) -> float:
        is_ = alpha.result.get("is", {})
        sharpe, turnover = is_.get("sharpe", -100), is_.get("turnover", 1.0)
        if abs(sharpe) > 6 or turnover > 0.9:
            return -1000.0
        return _sharpe_piecewise(sharpe) + _turnover_piecewise(turnover)


# ---- 相關性感知 scorer(2026-08-22 補上) ----
# 動機:H1 跟 D1 相關性 0.82、G2 跟既有 alpha 相關性 0.76,兩個都是「指標過關但 BRAIN 官方
# SELF_CORRELATION 擋下來」才被迫放棄。CombinedPiecewiseScorer 完全看不到這個維度——GA 選種
# 階段可能一直在演化「Sharpe 很高但注定會撞既有 alpha」的基因,白白浪費好幾代的搜尋跟 API 額度。
# 用裝飾器模式包住任何一個 base scorer,額外扣掉「跟既有 ACTIVE alpha 相關性過高」的分數。
class CorrelationPenaltyScorer(ScorerBase):
    """包住 base_scorer,加一項相關性懲罰。第一次呼叫 score() 時才抓一次既有 ACTIVE alpha 的
    日收益,整個 GA run 全程共用快取(不會每個候選都重打一次 API,避免浪費額度、拖慢GA)。

    session 需要是有登入態的 BrainSession(或介面相容的 requests.Session),
    直接傳 Worker.sess 就可以——兩者共用同一份磁碟快取的登入 session,不用重複登入。

    FakeWorker 乾跑時 alpha.result 沒有 "id" 欄位,會直接跳過相關性檢查、只回傳 base 分數,
    不會誤打真實 API。
    """

    def __init__(self, base_scorer: ScorerBase, session, corr_threshold: float = 0.7, penalty_weight: float = 30.0):
        self.base_scorer = base_scorer
        self.session = session
        self.corr_threshold = corr_threshold
        self.penalty_weight = penalty_weight
        self._active_returns_cache = None

    def get_name(self) -> str:
        return f"corr_penalty({self.base_scorer.get_name()})"

    def _active_returns(self):
        if self._active_returns_cache is None:
            from .correlation import daily_returns, fetch_pnl, get_active_alphas

            active = get_active_alphas(self.session)
            cache = {}
            for a in active:
                alpha_id = a.get("id")
                pnl = fetch_pnl(self.session, alpha_id)
                if pnl is not None:
                    cache[alpha_id] = daily_returns(pnl)
            self._active_returns_cache = cache
            print(f"  [相關性快取] 抓到 {len(cache)}/{len(active)} 支既有 ACTIVE alpha 的日收益,本次GA run全程共用")
        return self._active_returns_cache

    def score(self, alpha) -> float:
        base = self.base_scorer.score(alpha)
        alpha_id = alpha.result.get("id")
        if not alpha_id:
            return base  # 乾跑模式或這顆還沒有真正的BRAIN alpha id,無法算相關性

        from .correlation import aligned_correlation, daily_returns, fetch_pnl

        my_pnl = fetch_pnl(self.session, alpha_id)
        if my_pnl is None:
            return base
        my_ret = daily_returns(my_pnl)

        max_corr = 0.0
        for other_id, other_ret in self._active_returns().items():
            corr, overlap = aligned_correlation(my_ret, other_ret)
            if corr is not None:
                max_corr = max(max_corr, abs(corr))

        # 存回 alpha 結果,讓後續(如CSV輸出)不用重打API就能直接看到這顆的相關性風險——
        # 今天靠原始Fitness排序選出來的第一名(RR7k9RPb)實測相關性0.768超標,不能提交,
        # 這種「指標漂亮但相關性超標」的陷阱,寫進CSV才不會每次都要另外驗證才發現。
        alpha._json["result"]["max_corr_vs_active"] = max_corr

        if max_corr < self.corr_threshold:
            return base
        # 呼應今天 H1/G2 的教訓:指標再漂亮,相關性過門檻一樣不能提交,重罰讓GA天生避開這個方向
        penalty = self.penalty_weight * (max_corr - self.corr_threshold + 0.05)
        return base - penalty


class NoveltyPenaltyScorer(ScorerBase):
    """用 alphaCount 當 PROD_CORRELATION 風險的代理指標(見 field_novelty.py 說明)——
    這個池子沒有 API 能自己查,alphaCount 是唯一公開可得、跟「有多少人已經用過這個欄位」
    直接相關的數字。不需要 session/API 呼叫,純粹讀本地字段資料庫,免費、瞬間算完。"""

    def __init__(self, base_scorer: ScorerBase, penalty_weight: float = 3.0):
        self.base_scorer = base_scorer
        self.penalty_weight = penalty_weight

    def get_name(self) -> str:
        return f"novelty_penalty({self.base_scorer.get_name()})"

    def score(self, alpha) -> float:
        base = self.base_scorer.score(alpha)
        expr = alpha.payload.get("regular", "")

        from .field_novelty import extract_idea_fields, get_alpha_count

        idea_fields = extract_idea_fields(expr)
        if not idea_fields:
            return base

        import math

        max_count = max(get_alpha_count(f) for f in idea_fields)
        alpha._json["result"]["max_field_alpha_count"] = max_count
        # log10 縮放:alphaCount 從 0 到 40萬+ 橫跨好幾個數量級,線性懲罰會失衡
        penalty = self.penalty_weight * math.log10(max_count + 1)
        return base - penalty
