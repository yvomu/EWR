# -*- coding: utf-8 -*-
from __future__ import annotations
from typing import Dict, Tuple, List, Optional
import numpy as np
import pandas as pd

class InterpNGramConditional:
    """
    插值式 n-gram：把不同歷史長度與不同情境粒度的分佈做加權平均。
    權重 = f(樣本數) × f(歷史長度) × f(情境粗細)
    """
    def __init__(
        self,
        y_states: List[int],
        n_hist: int = 999,
        alpha: float = 1.3,
        tau: float = 30.0,
        gamma: float = 0.7,
        hist_boost: float = 0.5,
        ctx_decay: float = 0.7,
        backoff_bys: Optional[List[Tuple[str,...]]] = None,
        use_br_bucket: bool = True,   
    ):
        self.y_states = sorted(list(y_states))
        self.y_idx = {s:i for i,s in enumerate(self.y_states)}
        self.n_hist = n_hist
        self.alpha = alpha
        self.tau = tau
        self.gamma = gamma
        self.hist_boost = hist_boost
        self.ctx_decay = ctx_decay
        self.use_br_bucket = use_br_bucket 

        # ---------- 動態建立 backoff_bys ----------
        if backoff_bys is not None:
            self.backoff_bys = backoff_bys
        else:
            if use_br_bucket:
                self.backoff_bys = [
                    ('next_player','br_bucket','spinId','pointId','strengthId'),
                    ('next_player','br_bucket','spinId','pointId'),
                    ('next_player','br_bucket','spinId'),
                    ('next_player','br_bucket'),
                    tuple()
                ]
            else:
                self.backoff_bys = [
                    ('next_player','spinId','pointId','strengthId'),
                    ('next_player','spinId','pointId'),
                    ('next_player','spinId'),
                    ('next_player',),
                    tuple()
                ]

        self.models_by = {}
        self.rowtot_by = {}
        self.global_counts = np.zeros(len(self.y_states), dtype=float)
        self.global_total = 0.0

    # ---------- utilities ----------
    @staticmethod
    def _ctx_key(row: pd.Series, by: Tuple[str,...]) -> Tuple:
        key = []
        for k in by:
            v = row.get(k, -1)
            if isinstance(v, float) and np.isnan(v): v = -1
            try: v = int(v)
            except Exception: pass
            key.append(v)
        return tuple(key)

    @staticmethod
    def _suffix(hist: Tuple[int,...], use_len: int) -> Tuple[int,...]:
        if use_len <= 0: return tuple()
        return tuple(hist[-use_len:])

    def _proba_from_counts(self, counts: np.ndarray, total: float) -> np.ndarray:
        S = len(self.y_states)
        return (counts + self.alpha) / (total + self.alpha*S) if total > 0 else np.ones(S)/S

    # ---------- fit / predict ----------
    def fit_from_pairs(self, pairs_k: pd.DataFrame):
        for by in self.backoff_bys:
            self.models_by[by] = {}
            self.rowtot_by[by] = {}

        for _, row in pairs_k.iterrows():
            hist_full = tuple(row['hist'])
            y = int(row['next_type'])
            j = self.y_idx.get(y, None)
            if j is None: 
                continue

            self.global_counts[j] += 1.0
            self.global_total += 1.0

            for by in self.backoff_bys:
                ctx = self._ctx_key(row, by)
                d_counts = self.models_by[by].setdefault(ctx, {})
                d_totals = self.rowtot_by[by].setdefault(ctx, {})

                Lmax = min(self.n_hist, len(hist_full))
                for L in range(Lmax, -1, -1):
                    h = self._suffix(hist_full, L)
                    v = d_counts.setdefault(h, np.zeros(len(self.y_states), dtype=float))
                    v[j] += 1.0
                    d_totals[h] = d_totals.get(h, 0.0) + 1.0

    def proba_row(self, hist: Tuple[int,...], context_row: pd.Series) -> np.ndarray:
        hist = tuple(hist)
        dists, weights = [], []

        for by_level, by in enumerate(self.backoff_bys):
            ctx = self._ctx_key(context_row, by)
            d_counts = self.models_by.get(by, {}).get(ctx, None)
            d_totals = self.rowtot_by.get(by, {}).get(ctx, None)
            if d_counts is None: 
                continue

            Lmax = min(self.n_hist, len(hist))
            for L in range(Lmax, -1, -1):
                h = self._suffix(hist, L)
                if h not in d_counts:
                    
                    continue
                total = d_totals.get(h, 0.0)
                pr = self._proba_from_counts(d_counts[h], total)

                # 權重：樣本數→權重（飽和），長歷史加分，情境越粗權重越小
                w_sample = (total / (total + self.tau)) ** self.gamma
                w_hist   = (1 + self.hist_boost * L) / (1 + self.hist_boost * self.n_hist)
                w_ctx    = (self.ctx_decay ** by_level)
                w = w_sample * w_hist * w_ctx

                dists.append(pr)
                weights.append(w)

        if not dists:
            return self._proba_from_counts(self.global_counts, self.global_total)

        weights = np.asarray(weights, dtype=float)
        if weights.sum() == 0:
            return self._proba_from_counts(self.global_counts, self.global_total)
        weights /= weights.sum()

        blend = np.zeros_like(dists[0])
        for w, p in zip(weights, dists):
            blend += w * p
        return blend

    def predict_next(self, hist: Tuple[int,...], context_row: pd.Series) -> int:
        pr = self.proba_row(hist, context_row)
        return self.y_states[int(np.argmax(pr))]

    def update_online(self, hist: Tuple[int,...], next_type: int, context_row: pd.Series):
        j = self.y_idx.get(next_type, None)
        if j is None: return
        self.global_counts[j] += 1.0
        self.global_total += 1.0

        for by in self.backoff_bys:
            ctx = self._ctx_key(context_row, by)
            d_counts = self.models_by.setdefault(by, {}).setdefault(ctx, {})
            d_totals = self.rowtot_by.setdefault(by, {}).setdefault(ctx, {})
            Lmax = min(self.n_hist, len(hist))
            for L in range(Lmax, -1, -1):
                h = self._suffix(hist, L)
                v = d_counts.setdefault(h, np.zeros(len(self.y_states), dtype=float))
                v[j] += 1.0
                d_totals[h] = d_totals.get(h, 0.0) + 1.0

    # ---------- evaluation / diagnostics ----------
    @staticmethod
    def _topk_hit(probs: np.ndarray, true_idx: int, k: int) -> bool:
        if k >= len(probs): return True
        idxs = np.argpartition(probs, -k)[-k:]
        return true_idx in idxs

    def evaluate( self, test_k: pd.DataFrame, topk: int = 3, ctx_cols: Optional[Tuple[str,...]] = None ) -> Dict[str, float]:
        if ctx_cols is None:
            ctx_cols = tuple(dict.fromkeys(k for by in self.backoff_bys for k in by))

        idx = {s:i for i,s in enumerate(self.y_states)}
        top1 = topk_hit = n = 0

        for _, row in test_k.iterrows():
            y = int(row['next_type'])
            if y not in idx:
                continue
            probs = self.proba_row(tuple(row['hist']), row[list(ctx_cols)])
            top1 += int(self.y_states[int(np.argmax(probs))] == y)
            topk_hit += int(self._topk_hit(probs, idx[y], k=topk))
            n += 1

        return {'top1_acc': top1/max(n,1), f'top{topk}_acc': topk_hit/max(n,1)}


    def table_size(self, nonzero_only: bool = True) -> int:
        if not nonzero_only:
            total = 0
            for by, ctx_dict in self.models_by.items():
                for _, hist_dict in ctx_dict.items():
                    total += len(hist_dict) * len(self.y_states)
            return int(total)
        else:
            nz = 0
            for by, ctx_dict in self.models_by.items():
                for _, hist_dict in ctx_dict.items():
                    for _, vec in hist_dict.items():
                        nz += int(np.sum(vec > 0))
            return int(nz)
