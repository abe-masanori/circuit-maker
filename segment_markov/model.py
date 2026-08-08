#!/usr/bin/env python3
"""
セグメント分解 ＋ マルコフ連鎖 — 統計モデル（学習・生成・保存・読み込み）

生成アルゴリズム（解析的閉ループ）:
  1. メインボディ: ヘディング予算の (1 - ε) を消費する。
     ε = π/3〜π/2 ほど残す（メインストレートの長さになる）。
  2. 閉ループ公式:
       R = (x·sin(θ+Δθ) − z·cos(θ+Δθ)) / (cos(Δθ) − 1)
     で Δθ = ε のコーナー半径 R を解析的に求め、
     コーナー + ストレートで厳密に原点に戻る。
  3. 位置誤差はセグメント離散化誤差のみ（通常 < 1 m）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from segment_markov.segment import (
    SEGMENT_TYPES, TYPE_INDEX,
    STRAIGHT, FAST, MID, SLOW, HAIRPIN,
    Segment,
    classify_segments,
)

# ============================================================
# 定数
# ============================================================
_N_TYPES = len(SEGMENT_TYPES)

_LAPLACE_ALPHA = 0.5

_ARC_MIN          = 15.0
_ARC_MAX_STRAIGHT = 800.0
_ARC_MAX_CORNER   = 350.0

_HC_HAIRPIN_MAX = np.pi + 0.2
_CORNER_TYPES   = {FAST, MID, SLOW, HAIRPIN}
_HAIRPIN_IDX    = TYPE_INDEX[HAIRPIN]

# ε: メインボディが消費後に残すヘディング（弧度）
# これが閉ループコーナーの角度 = メインストレートの長さを決める
_CLOSING_EPSILON_MIN = np.pi / 4    # 45°
_CLOSING_EPSILON_MAX = np.pi * 0.7  # 126°


# ============================================================
# 解析的な変位計算（O(1) 位置追跡）
# ============================================================
def _seg_disp(arc: float, heading: float, hc: float) -> tuple[float, float]:
    """
    セグメントの終点変位 (Δx, Δz)。
    等速円弧: ∑_{k=0}^{n-1} e^{i(θ+k·dh)} の実部・虚部。
    """
    n  = max(1, round(arc))
    dh = hc / n
    if abs(dh) < 1e-9:
        return float(n * np.cos(heading)), float(n * np.sin(heading))
    ratio = np.sin(n * dh / 2.0) / np.sin(dh / 2.0)
    tm    = heading + (n - 1) * dh / 2.0
    return float(ratio * np.cos(tm)), float(ratio * np.sin(tm))


def _classify_radius(R: float) -> str:
    if abs(R) >= 150.0: return FAST
    if abs(R) >= 50.0:  return MID
    if abs(R) >= 25.0:  return SLOW
    return HAIRPIN


# ============================================================
# 解析的閉ループパラメータの計算
# ============================================================
def _exact_closing_radius(
    x: float, z: float, theta: float, delta_theta: float
) -> float | None:
    """
    コーナー（角度 delta_theta）+ ストレートで (0,0) に厳密に戻るための
    符号付き半径 R を返す。

    導出:
      R_signed = (x·sin(θ+Δθ) − z·cos(θ+Δθ)) / (cos(Δθ) − 1)

    Returns None if cos(Δθ) ≈ 1 (|Δθ| → 0).
    """
    denom = np.cos(delta_theta) - 1.0
    if abs(denom) < 1e-9:
        return None
    numer = x * np.sin(theta + delta_theta) - z * np.cos(theta + delta_theta)
    return float(numer / denom)


def find_closing_params(
    x: float, z: float, theta: float, delta_theta: float
) -> tuple[float, float, float] | None:
    """
    コーナー + ストレートで原点に戻る (R, arc_corner, arc_straight) を返す。
    R は符号付き（正 = CCW、負 = CW）。
    不可能な場合は None を返す。

    物理的整合性: sign(R) = sign(delta_theta) であること。
    """
    R = _exact_closing_radius(x, z, theta, delta_theta)
    if R is None:
        return None

    # 物理的整合性チェック: 旋回方向が一致しない場合は棄却
    if R * delta_theta <= 0.0:
        return None

    abs_R = abs(R)
    if abs_R < 8.0 or abs_R > 1500.0:
        return None

    arc_corner = abs_R * abs(delta_theta)
    if arc_corner < _ARC_MIN:
        return None

    # コーナー後の位置（解析式）
    x_exit = x + R * (np.sin(theta + delta_theta) - np.sin(theta))
    z_exit = z + R * (np.cos(theta) - np.cos(theta + delta_theta))

    # 方向チェック: コーナー後のヘディングが原点を向いているか確認
    theta_exit = theta + delta_theta
    k = x_exit * np.cos(theta_exit) + z_exit * np.sin(theta_exit)
    if k >= 0.0:
        return None  # ヘディングが原点と逆方向

    arc_straight = -k  # = sqrt(x_exit² + z_exit²)、k < 0 なので正

    if arc_straight < 10.0:
        return None

    return float(R), float(arc_corner), float(arc_straight)


# ============================================================
# SegmentMarkovModel
# ============================================================
class SegmentMarkovModel:
    """セグメント分解 ＋ マルコフ連鎖モデル（解析的閉ループ生成）。"""

    def __init__(self) -> None:
        self.trans_: np.ndarray | None = None
        self.init_prob_: np.ndarray | None = None
        self.arc_lognorm_: np.ndarray | None = None
        self.hc_norm_: np.ndarray | None = None
        self.rad_lognorm_: np.ndarray | None = None
        self.length_norm_: np.ndarray | None = None

    # ------------------------------------------------------------------
    # 学習
    # ------------------------------------------------------------------
    def fit(self, circuits: list) -> "SegmentMarkovModel":
        trans_counts = np.zeros((_N_TYPES, _N_TYPES), dtype=float)
        init_counts  = np.zeros(_N_TYPES, dtype=float)
        arc_samples: list[list[float]] = [[] for _ in range(_N_TYPES)]
        hc_samples:  list[list[float]] = [[] for _ in range(_N_TYPES)]
        rad_samples: list[list[float]] = [[] for _ in range(_N_TYPES)]
        lengths: list[float] = []

        for df in circuits:
            kappa = df["curvature"].values.astype(float)
            segs  = classify_segments(kappa)
            if not segs:
                continue
            lengths.append(sum(s.arc_length for s in segs))
            init_counts[TYPE_INDEX[segs[0].seg_type]] += 1
            for i, seg in enumerate(segs):
                ti      = TYPE_INDEX[seg.seg_type]
                arc_max = _ARC_MAX_STRAIGHT if seg.seg_type == STRAIGHT else _ARC_MAX_CORNER
                arc_samples[ti].append(float(np.clip(seg.arc_length, _ARC_MIN, arc_max)))
                hc_samples[ti].append(seg.heading_change)
                if seg.seg_type in _CORNER_TYPES:
                    rad_samples[ti].append(seg.mean_radius)
                if i + 1 < len(segs):
                    trans_counts[ti, TYPE_INDEX[segs[i + 1].seg_type]] += 1

        trans_counts += _LAPLACE_ALPHA
        self.trans_     = trans_counts / trans_counts.sum(axis=1, keepdims=True)
        init_counts    += _LAPLACE_ALPHA
        self.init_prob_ = init_counts / init_counts.sum()

        self.arc_lognorm_ = np.zeros((_N_TYPES, 2))
        for ti in range(_N_TYPES):
            am   = _ARC_MAX_STRAIGHT if SEGMENT_TYPES[ti] == STRAIGHT else _ARC_MAX_CORNER
            vals = arc_samples[ti] if arc_samples[ti] else [100.0]
            lv   = np.log(np.clip(vals, _ARC_MIN, am))
            self.arc_lognorm_[ti] = [lv.mean(), max(lv.std(), 0.01)]

        self.hc_norm_ = np.zeros((_N_TYPES, 2))
        for ti in range(_N_TYPES):
            vals = hc_samples[ti] if hc_samples[ti] else [0.0]
            arr  = np.array(vals)
            self.hc_norm_[ti] = [arr.mean(), max(arr.std(), 0.01)]

        self.rad_lognorm_ = np.zeros((_N_TYPES, 2))
        for ti in range(_N_TYPES):
            vals = rad_samples[ti] if rad_samples[ti] else [50.0]
            lv   = np.log(np.clip(vals, 5.0, 1000.0))
            self.rad_lognorm_[ti] = [lv.mean(), max(lv.std(), 0.01)]

        lens              = np.array(lengths if lengths else [5000.0])
        self.length_norm_ = np.array([lens.mean(), max(lens.std(), 100.0)])
        return self

    # ------------------------------------------------------------------
    # メインボディ生成
    # ------------------------------------------------------------------
    def _generate_body(
        self,
        rng: np.random.Generator,
        direction: int,
        target_len: float,
        heading_budget: float,
        closing_epsilon: float,
    ) -> tuple[list[Segment], float, float, float, float]:
        """
        メインボディを生成する。heading_budget ≈ closing_epsilon になったら停止。

        Returns
        -------
        (segments, x_cur, z_cur, heading_cur, heading_budget_remaining)
        """
        segs: list[Segment] = []
        total_len  = 0.0
        n_corners  = 0
        has_hairpin = False
        x_cur, z_cur, heading_cur = 0.0, 0.0, 0.0

        cur_type_idx = int(rng.choice(_N_TYPES, p=self.init_prob_))

        for _ in range(250):
            rem_len  = target_len - total_len
            rem_head = abs(heading_budget)

            # 終了: ヘディング予算が ε 付近 かつ 長さが充足気味
            if rem_head <= closing_epsilon + 0.08 and total_len >= target_len * 0.6:
                break
            # 強制終了: 超過しすぎ
            if total_len >= target_len * 1.3:
                break

            # ヘアピン強制（未生成、長さ70%以上、コーナー5以上）
            force_hp = (not has_hairpin
                        and total_len >= target_len * 0.65
                        and n_corners >= 5)

            # 種別選択
            if force_hp:
                nxt = _HAIRPIN_IDX
            elif rem_head <= closing_epsilon + 0.3 or n_corners >= 20:
                nxt = TYPE_INDEX[STRAIGHT]
            elif rem_head <= closing_epsilon + 0.8:
                probs = self.trans_[cur_type_idx].copy()
                probs[TYPE_INDEX[STRAIGHT]] *= 2.5
                probs /= probs.sum()
                nxt = int(rng.choice(_N_TYPES, p=probs))
            else:
                probs = self.trans_[cur_type_idx].copy()
                if n_corners < 3:
                    probs[TYPE_INDEX[STRAIGHT]] *= 0.2
                    probs /= probs.sum()
                nxt = int(rng.choice(_N_TYPES, p=probs))

            seg_type = SEGMENT_TYPES[nxt]

            # arc_length
            am      = _ARC_MAX_STRAIGHT if seg_type == STRAIGHT else _ARC_MAX_CORNER
            lm, ls  = self.arc_lognorm_[nxt]
            arc     = float(np.exp(rng.normal(lm, ls)))
            arc_ub  = min(am, max(rem_len * 1.05, _ARC_MIN))
            arc     = float(np.clip(arc, _ARC_MIN, arc_ub))

            # heading_change
            if seg_type == STRAIGHT:
                hc = 0.0
            else:
                hm, hs = self.hc_norm_[nxt]
                hc = float(rng.normal(hm, hs))
                if np.sign(hc) != np.sign(heading_budget) and heading_budget != 0:
                    hc = -hc
                if seg_type == HAIRPIN:
                    hc = np.sign(hc) * float(np.clip(abs(hc), np.pi * 0.5, _HC_HAIRPIN_MAX))
                # 残り予算（closing_epsilon 除く）を超えないよう制限
                budget_for_corner = abs(heading_budget) - closing_epsilon
                if budget_for_corner > 0 and abs(hc) > budget_for_corner:
                    hc = np.sign(hc) * budget_for_corner * 0.85

            # mean_radius
            if seg_type in _CORNER_TYPES:
                lmr, lsr = self.rad_lognorm_[nxt]
                mr = float(np.clip(np.exp(rng.normal(lmr, lsr)), 8.0, 1000.0))
            else:
                mr = 0.0

            seg = Segment(seg_type, arc, hc, mr)
            segs.append(seg)
            dx, dz  = _seg_disp(arc, heading_cur, hc)
            x_cur      += dx; z_cur += dz
            heading_cur += hc
            heading_budget -= hc
            total_len  += arc
            cur_type_idx = nxt
            if seg_type != STRAIGHT: n_corners += 1
            if seg_type == HAIRPIN:  has_hairpin = True

        # ヘアピン未生成: 注入（予算から消費）
        if not has_hairpin and abs(heading_budget) - closing_epsilon > np.pi * 0.4:
            hc  = direction * float(np.clip(
                abs(rng.normal(np.pi * 0.8, 0.15)), np.pi * 0.5, _HC_HAIRPIN_MAX
            ))
            avail = abs(heading_budget) - closing_epsilon - 0.1
            if avail < abs(hc):
                hc = np.sign(hc) * avail
            if abs(hc) >= np.pi * 0.4:
                arc = float(np.clip(abs(hc) * 18.0, _ARC_MIN, 80.0))
                seg = Segment(HAIRPIN, arc, hc, 18.0)
                segs.append(seg)
                dx, dz  = _seg_disp(arc, heading_cur, hc)
                x_cur      += dx; z_cur += dz
                heading_cur += hc
                heading_budget -= hc
                total_len  += arc

        return segs, x_cur, z_cur, heading_cur, heading_budget

    # ------------------------------------------------------------------
    # 公開 API: セグメント列の生成
    # ------------------------------------------------------------------
    def generate_segments(
        self,
        rng: np.random.Generator | None = None,
        direction: int = 1,
        target_length_m: float | None = None,
        max_retries: int = 50,
    ) -> list[Segment] | None:
        """
        解析的閉ループ方式でセグメント列を生成する。

        メインボディを closing_epsilon のヘディング残量で止め、
        解析公式 R = (x·sin(θ+ε) − z·cos(θ+ε)) / (cos ε − 1) で
        コーナー + ストレートを追加して正確に閉ループする。

        成功した場合はセグメント列、失敗した場合は None を返す。
        """
        if rng is None:
            rng = np.random.default_rng()
        if target_length_m is None:
            mu, sigma = self.length_norm_
            target_length_m = float(np.clip(rng.normal(mu, sigma), 3500.0, 7000.0))

        heading_total = direction * 2.0 * np.pi

        for _ in range(max_retries):
            epsilon = float(rng.uniform(_CLOSING_EPSILON_MIN, _CLOSING_EPSILON_MAX))
            main_target = target_length_m * float(rng.uniform(0.70, 0.82))

            segs, x_cur, z_cur, heading_cur, heading_remaining = self._generate_body(
                rng, direction, main_target,
                heading_budget=heading_total,
                closing_epsilon=epsilon,
            )

            # 試すΔθ候補（sign(Δθ) = direction に統一して物理的整合性を保つ）
            _magnitudes = [
                np.pi / 8, np.pi / 6, np.pi / 5, np.pi / 4,
                np.pi / 3, np.pi * 0.4, np.pi / 2,
                np.pi * 0.6, np.pi * 0.7, np.pi * 0.8,
                np.pi * 0.9, np.pi, np.pi * 1.05,
            ]
            deltas: list[float] = [heading_remaining, direction * epsilon]
            for m in _magnitudes:
                deltas.append(direction * m)

            for trial_delta in deltas:
                result = find_closing_params(x_cur, z_cur, heading_cur, trial_delta)
                if result is None:
                    continue
                R, arc_corner, arc_straight = result
                if arc_straight < 10.0:
                    continue

                abs_R = abs(R)
                seg_corner = Segment(_classify_radius(abs_R), arc_corner, trial_delta, abs_R)
                seg_straight = Segment(STRAIGHT, arc_straight, 0.0)
                return segs + [seg_corner, seg_straight]

        return None  # 全リトライ失敗

    # ------------------------------------------------------------------
    # 保存・読み込み
    # ------------------------------------------------------------------
    def save(self, filepath: str | Path) -> None:
        np.savez(
            filepath,
            trans=self.trans_,
            init_prob=self.init_prob_,
            arc_lognorm=self.arc_lognorm_,
            hc_norm=self.hc_norm_,
            rad_lognorm=self.rad_lognorm_,
            length_norm=self.length_norm_,
        )

    @classmethod
    def load(cls, filepath: str | Path) -> "SegmentMarkovModel":
        data = np.load(filepath)
        obj = cls()
        obj.trans_        = data["trans"]
        obj.init_prob_    = data["init_prob"]
        obj.arc_lognorm_  = data["arc_lognorm"]
        obj.hc_norm_      = data["hc_norm"]
        obj.rad_lognorm_  = data["rad_lognorm"]
        obj.length_norm_  = data["length_norm"]
        return obj
