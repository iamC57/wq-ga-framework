import random
from abc import ABC, abstractmethod
from typing import Dict, List, Optional

import numpy as np

from .alpha import Alpha
from .alpha_list import AlphaList


class ResearchProcessBase(ABC):
    def __init__(self, process_name: str, scorer, additional_scorers: Optional[list] = None, on_stall=None):
        self.process_name = process_name
        self.scorer = scorer
        self.additional_scorers = additional_scorers or []
        self._alpha_lists: List[AlphaList] = []
        self._score_lists: List[Dict[str, float]] = []
        self.on_stall = on_stall

    def generate_alpha_name(self, gen: int, i: int) -> str:
        return f"{self.process_name}_{gen}_{i}"

    def sim_alphas(self, alphas: List[Alpha]):
        alpha_list = AlphaList(alphas, [a.name for a in alphas])
        self._alpha_lists.append(alpha_list)
        alpha_list.sim_and_wait(on_stall=self.on_stall)
        scores = {alpha.name: self.scorer.score(alpha) for alpha in alpha_list.get_alphas().values()}
        self._score_lists.append(scores)
        return alpha_list, scores

    @abstractmethod
    def run(self):
        ...


class GeneticAlgorithmProcess(ResearchProcessBase):
    DEFAULT_GA_CONFIG = {
        "generation": 15,
        "population": 50,
        "select_rate": 0.5,
        "mutation_prob": 0.05,
        # 2026-08-22 加:菁英保留數。之前完全沒有 elitism——每一代都是子代重新交配突變出來的,
        # 上一代找到的最佳個體沒有保證原封不動存活下去,理論上最佳分數不是單調上升的。
        # 現在每代開頭把分數最高的 elite_count 個基因原封不動搬進下一代,其餘用交配突變補滿。
        "elite_count": 2,
    }

    def __init__(
        self,
        name: str,
        scorer,
        alpha_template: str,
        alpha_space: Dict[str, List[str]],
        alpha_settings: dict,
        ga_config: Optional[dict] = None,
        on_generation=None,
        on_stall=None,
    ):
        super().__init__(name, scorer, on_stall=on_stall)
        self.template = alpha_template
        self.alpha_space = alpha_space
        self.alpha_settings = alpha_settings
        self.ga_config = ga_config or dict(self.DEFAULT_GA_CONFIG)
        self._generation_genes: List[Dict[str, Dict[str, str]]] = []
        # 2026-08-24 加:GLB平台壅塞或本地意外(誤刪DB_PATH)都可能讓run卡在中途永遠回不來,
        # 而CSV原本只在全部世代跑完才寫一次——中途卡死等於前面每一代真實花掉的模擬額度全部
        # 拿不回來。這個callback讓呼叫端(run script)可以每跑完一代就自己選擇寫一次增量CSV。
        self.on_generation = on_generation

    def _generate_expr(self, gene: Dict[str, str]) -> str:
        expr = self.template
        for placeholder, value in gene.items():
            expr = expr.replace(placeholder, str(value))
        return expr

    def _random_gene(self) -> Dict[str, str]:
        return {placeholder: random.choice(values) for placeholder, values in self.alpha_space.items()}

    def _generate_settings(self, gene: Dict[str, str]) -> dict:
        """Settings whose fixed value is itself one of the template placeholders
        (e.g. "decay": "<decay>") get evolved by the GA too, not just the expression."""
        settings = dict(self.alpha_settings)
        for key, value in settings.items():
            if isinstance(value, str) and value in self.alpha_space:
                gene_value = gene[value]
                try:
                    settings[key] = float(gene_value) if "." in gene_value else int(gene_value)
                except (TypeError, ValueError):
                    settings[key] = gene_value
        return settings

    def _init_population(self):
        self._generation_iter(gen_i=0, genes=[])

    def _generation_iter(self, gen_i: int, genes: List[Dict[str, str]]):
        if not genes:
            genes = [self._random_gene() for _ in range(self.ga_config["population"])]

        names = [self.generate_alpha_name(gen_i, i) for i in range(len(genes))]
        self._generation_genes.append(dict(zip(names, genes)))

        alphas = [
            Alpha(
                names[i],
                {
                    "type": "REGULAR",
                    "settings": self._generate_settings(gene),
                    "regular": self._generate_expr(gene),
                },
            )
            for i, gene in enumerate(genes)
        ]
        self.sim_alphas(alphas)
        if self.on_generation is not None:
            self.on_generation(gen_i)

    def _select(self, scores: Dict[str, float]) -> List[str]:
        threshold = np.quantile(list(scores.values()), self.ga_config["select_rate"])
        return [name for name, score in scores.items() if score >= threshold]

    def _crossover(self, parent_genes: List[Dict[str, str]]) -> Dict[str, str]:
        return {placeholder: random.choice(parent_genes)[placeholder] for placeholder in self.alpha_space}

    def _mutate(self, gene: Dict[str, str]) -> Dict[str, str]:
        mutated = dict(gene)
        for placeholder, values in self.alpha_space.items():
            if random.random() < self.ga_config["mutation_prob"]:
                mutated[placeholder] = random.choice(values)
        return mutated

    def gene_for(self, name: str) -> Dict[str, str]:
        """給定 alpha 名稱,回傳它的基因組合(給結果CSV記錄用,訓練surrogate model要靠這個)。"""
        for gen_genes in self._generation_genes:
            if name in gen_genes:
                return gen_genes[name]
        return {}

    def _elites(self, scores: Dict[str, float], gen_i: int) -> List[Dict[str, str]]:
        elite_count = self.ga_config.get("elite_count", 0)
        if elite_count <= 0:
            return []
        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        elite_names = [name for name, _ in ranked[:elite_count]]
        return [self._generation_genes[gen_i][name] for name in elite_names]

    def run(self):
        self._init_population()
        for gen_i in range(1, self.ga_config["generation"]):
            scores = self._score_lists[gen_i - 1]
            survivor_names = self._select(scores)
            survivor_genes = [self._generation_genes[gen_i - 1][name] for name in survivor_names]

            # 菁英原封不動搬進下一代,不經過交配突變,保證這一代的最佳分數不會比上一代差
            new_genes = self._elites(scores, gen_i - 1)
            while len(new_genes) < self.ga_config["population"]:
                if len(survivor_genes) >= 2:
                    parents = random.sample(survivor_genes, k=2)
                else:
                    parents = survivor_genes * 2
                child = self._mutate(self._crossover(parents))
                new_genes.append(child)

            self._generation_iter(gen_i, new_genes)
