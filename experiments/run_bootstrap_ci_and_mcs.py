"""Calendar-Synchronized Panel Block-Bootstrap 95% CIs, Scale-Matched Baselines & 90% MCS.

v2 Major Revision upgrades (addressing Reviewers 1, 2, 3):
  - Calendar-date-synchronized PANEL block bootstrap (preserves cross-asset shock correlation)
  - Primary block length L=10, plus sensitivity checks at L in {5, 20}
  - Same-scale baselines included directly: CoinFlip x {0.8, 1.0} sigma & sgn(Pinball) x {0.8, 1.0} sigma
    (plus full kappa in {0.5, 0.8, 1.0, 1.2} sweep and paired 95% CIs vs TwoPillar_Conditional)
  - Four transparent 90% MCS lenses: CRPS, FZ0_common (all models), FZ0_native (native/CQR subset), -DV_cap_z

Outputs:
  - outputs/bootstrap_ci_and_mcs.json
  - outputs/table11_bootstrap_ci_and_mcs.md / .tex
"""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
OUT_DIR = ROOT / "outputs"
RAW_DIR = OUT_DIR / "tsfm_raw"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from anti_tiny_eval import ASSET_PANEL, pointwise_decomposition  # noqa: E402

BASE_MODELS = (
    "Chronos2_Safe",
    "Chronos3_Small_Safe",
    "Chronos3_Small_CQR",
    "Chronos3_Base_Safe",
    "TimesFM25_Safe",
    "TimesFM25_CQR",
    "LGBM_MAE",
    "LGBM_Pinball",
    "LGBM_CZAR",
    "TwoPillar_Conditional",
)
BASELINE_MODELS = (
    "CoinFlip_0.8sig",
    "CoinFlip_1.0sig",
    "sgn(Pinball)_0.8sig",
    "sgn(Pinball)_1.0sig",
)
ALL_MODELS = BASE_MODELS + BASELINE_MODELS
NATIVE_TAIL_SUBSET = (
    "Chronos2_Safe",
    "Chronos3_Small_Safe",
    "Chronos3_Small_CQR",
    "Chronos3_Base_Safe",
    "TimesFM25_CQR",
    "LGBM_Pinball",
)
QUANTILES = (0.10, 0.25, 0.50, 0.75, 0.90)
KAPPA_GRID = (0.5, 0.8, 1.0, 1.2)
B_REPS = 1000
PRIMARY_BLOCK_LEN = 10
SENS_BLOCK_LENS = (5, 10, 20)
ALPHA_MCS = 0.10
SEED = 42


def _safe_key(tk: str) -> str:
    return tk.replace("=", "_").replace("-", "_")


def _pointwise_crps(y: np.ndarray, q5: np.ndarray) -> np.ndarray:
    total = np.zeros_like(y, dtype=np.float64)
    for k, qv in enumerate(QUANTILES):
        err = y - q5[:, k]
        total += np.maximum(qv * err, (qv - 1.0) * err)
    return 2.0 * (total / len(QUANTILES))


def _pointwise_fz0(y: np.ndarray, v05: np.ndarray, e05: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    hit = (y <= v05).astype(np.float64)
    return -(1.0 / (alpha * e05)) * hit * (v05 - y) + (v05 / e05) + np.log(-e05) - 1.0


def _normal_tail_from_q5(q5: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    low_hw = np.maximum(q5[:, 2] - q5[:, 0], 1e-5)
    v05 = q5[:, 2] - 1.2835 * low_hw
    e05 = q5[:, 2] - 1.6095 * low_hw
    return v05, np.minimum(e05, v05)


def _circular_block_indices(n: int, block_len: int, rng: np.random.Generator) -> np.ndarray:
    n_blk = int(math.ceil(n / block_len))
    starts = rng.integers(0, n, size=n_blk)
    offsets = np.arange(block_len, dtype=np.int64)
    return ((starts[:, None] + offsets[None, :]) % n).ravel()[:n]


def panel_hln_mcs_tmax(
    daily_loss_sum: np.ndarray,
    daily_obs_cnt: np.ndarray,
    model_names: list[str],
    *,
    b_reps: int = B_REPS,
    block_len: int = PRIMARY_BLOCK_LEN,
    seed: int = SEED,
    alpha: float = ALPHA_MCS,
) -> dict[str, Any]:
    """Calendar-date-synchronized panel Hansen-Lunde-Nason 90% MCS (T_max)."""
    t_cal, m_tot = daily_loss_sum.shape
    rng = np.random.default_rng(seed)
    boot_means_all = np.empty((b_reps, m_tot), dtype=np.float64)
    for b in range(b_reps):
        idx = _circular_block_indices(t_cal, block_len, rng)
        denom = max(float(np.sum(daily_obs_cnt[idx])), 1.0)
        boot_means_all[b] = np.sum(daily_loss_sum[idx], axis=0) / denom

    tot_denom = max(float(np.sum(daily_obs_cnt)), 1.0)
    sample_means_all = np.sum(daily_loss_sum, axis=0) / tot_denom

    alive = list(range(m_tot))
    p_vals: dict[str, float] = {}
    elim_order: list[str] = []
    max_p_so_far = 0.0

    while len(alive) > 1:
        bm = boot_means_all[:, alive]
        sm = sample_means_all[alive]
        d_bar = sm - float(np.mean(sm))
        d_boot_centered = (bm - np.mean(bm, axis=1, keepdims=True)) - d_bar[None, :]
        var_hat = np.maximum(np.mean(d_boot_centered ** 2, axis=0), 1e-18)
        se_hat = np.sqrt(var_hat)

        t_stat = d_bar / se_hat
        t_max_obs = float(np.max(t_stat))
        t_max_boot = np.max(d_boot_centered / se_hat[None, :], axis=1)
        p_step = float(np.mean(t_max_boot >= t_max_obs))
        max_p_so_far = max(max_p_so_far, p_step)

        worst_local = int(np.argmax(t_stat))
        worst_global = alive.pop(worst_local)
        mname = model_names[worst_global]
        p_vals[mname] = round(max_p_so_far, 4)
        elim_order.append(mname)

    survivor = model_names[alive[0]]
    p_vals[survivor] = 1.0
    elim_order.append(survivor)
    return {
        "p_values": p_vals,
        "in_mcs": {nm: (p_vals[nm] >= alpha) for nm in model_names},
        "elimination_order": elim_order,
    }


def _single_asset_hln_mcs(
    loss_mat: np.ndarray,
    model_names: list[str],
    *,
    b_reps: int = B_REPS,
    block_len: int = PRIMARY_BLOCK_LEN,
    seed: int = SEED,
    alpha: float = ALPHA_MCS,
) -> dict[str, Any]:
    cnt = np.ones(len(loss_mat), dtype=np.float64)
    return panel_hln_mcs_tmax(loss_mat, cnt, model_names, b_reps=b_reps, block_len=block_len, seed=seed, alpha=alpha)


def main() -> int:
    t0 = time.perf_counter()
    npz = np.load(RAW_DIR / "aligned_multi_tsfm_ml.npz", allow_pickle=True)
    tickers = list(ASSET_PANEL.keys())
    m_list = list(ALL_MODELS)
    n_m = len(m_list)
    nat_idx = [m_list.index(m) for m in NATIVE_TAIL_SUBSET]

    # Build sorted calendar date union for synchronized panel bootstrap
    all_dates_set: set[str] = set()
    for tk in tickers:
        sk = _safe_key(tk)
        all_dates_set.update(str(x) for x in npz[f"{sk}__dates"])
    all_dates = sorted(all_dates_set)
    date_to_t = {d: i for i, d in enumerate(all_dates)}
    t_cal = len(all_dates)

    # Pre-allocate daily calendar-aggregated sums across all active assets on date t
    crps_sum = np.zeros((t_cal, n_m), dtype=np.float64)
    crps_cnt = np.zeros(t_cal, dtype=np.float64)
    fz0_com_sum = np.zeros((t_cal, n_m), dtype=np.float64)
    fz0_com_cnt = np.zeros(t_cal, dtype=np.float64)
    fz0_nat_sum = np.zeros((t_cal, len(nat_idx)), dtype=np.float64)
    fz0_nat_cnt = np.zeros(t_cal, dtype=np.float64)

    # Full-sample & event-level DV arrays
    cap_z_evt_sum = np.zeros((t_cal, n_m), dtype=np.float64)
    cap_z_all_sum = np.zeros((t_cal, n_m), dtype=np.float64)
    evt_dv_cap_sum = np.zeros((t_cal, n_m), dtype=np.float64)
    evt_dv_tot_sum = np.zeros((t_cal, n_m), dtype=np.float64)
    evt_xcap_sum = np.zeros((t_cal, n_m), dtype=np.float64)
    evt_cnt = np.zeros(t_cal, dtype=np.float64)
    all_cnt = np.zeros(t_cal, dtype=np.float64)

    # Also store kappa sweep arrays for CoinFlip & sgn(Pinball)
    rng_coin = np.random.default_rng(SEED + 777)
    kappa_cap_sh: dict[str, list[float]] = {f"{fam}_{k:g}": [] for fam in ("CoinFlip", "sgnPinball") for k in KAPPA_GRID}
    kappa_dv_cap_z_evt: dict[str, list[float]] = {f"{fam}_{k:g}": [] for fam in ("CoinFlip", "sgnPinball") for k in KAPPA_GRID}
    kappa_tot_evt: dict[str, list[float]] = {f"{fam}_{k:g}": [] for fam in ("CoinFlip", "sgnPinball") for k in KAPPA_GRID}
    kappa_n_evt = 0

    per_asset_mcs: dict[str, dict[str, Any]] = {
        "CRPS": {},
        "FZ0_common": {},
        "FZ0_native": {},
        "neg_DV_cap_z": {},
        "neg_DV_cap_z_evt": {},
    }
    asset_y_sig_evt: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

    for tk in tickers:
        sk = _safe_key(tk)
        dates = np.array([str(x) for x in npz[f"{sk}__dates"]])
        t_idx = np.array([date_to_t[d] for d in dates], dtype=np.int64)
        y = np.asarray(npz[f"{sk}__y_h"], dtype=np.float64)
        sig = np.asarray(npz[f"{sk}__sigma_h"], dtype=np.float64)
        q_ref = np.asarray(npz[f"{sk}__q_ref"], dtype=np.float64)
        q5_pb = np.asarray(npz[f"{sk}__LGBM_Pinball__q5"], dtype=np.float64)
        yh_pb = np.asarray(npz[f"{sk}__LGBM_Pinball__yhat"], dtype=np.float64)
        sgn_pb = np.where(yh_pb >= 0.0, 1.0, -1.0)
        sgn_coin = rng_coin.choice([-1.0, 1.0], size=len(y))
        v05_ref, e05_ref = _normal_tail_from_q5(q_ref)
        v05_pb_com, e05_pb_com = _normal_tail_from_q5(q5_pb)

        evt_mask = np.isfinite(y) & np.isfinite(sig) & (sig > 0.0) & ((np.abs(y) / np.maximum(sig, 1e-6)) >= 1.0)
        kappa_n_evt += int(np.sum(evt_mask))
        asset_y_sig_evt.append((y, sig, evt_mask))

        # Populate kappa grid sums
        for k in KAPPA_GRID:
            pw_c = pointwise_decomposition(y, sgn_coin * k * sig, sigma=sig)
            pw_p = pointwise_decomposition(y, sgn_pb * k * sig, sigma=sig)
            for fam, pw in (("CoinFlip", pw_c), ("sgnPinball", pw_p)):
                key = f"{fam}_{k:g}"
                kappa_cap_sh[key].append(float(np.sum(pw["dv_cap"][evt_mask])))
                kappa_tot_evt[key].append(float(np.sum(pw["dv_total"][evt_mask])))
                kappa_dv_cap_z_evt[key].append(float(np.sum(pw["dv_cap_z"][evt_mask])))

        n_t = len(y)
        l_crps = np.empty((n_t, n_m), dtype=np.float64)
        l_fz0_com = np.empty((n_t, n_m), dtype=np.float64)
        l_fz0_nat = np.empty((n_t, len(nat_idx)), dtype=np.float64)
        l_cap_all = np.empty((n_t, n_m), dtype=np.float64)
        l_cap_evt = np.empty((n_t, n_m), dtype=np.float64)
        valid_com = np.isfinite(y)
        valid_nat = np.isfinite(y)

        for j, mn in enumerate(m_list):
            if mn == "CoinFlip_0.8sig":
                yh, q5 = sgn_coin * 0.8 * sig, q_ref
                v_com, e_com = v05_ref, e05_ref
            elif mn == "CoinFlip_1.0sig":
                yh, q5 = sgn_coin * 1.0 * sig, q_ref
                v_com, e_com = v05_ref, e05_ref
            elif mn == "sgn(Pinball)_0.8sig":
                yh, q5 = sgn_pb * 0.8 * sig, q5_pb
                v_com, e_com = v05_pb_com, e05_pb_com
            elif mn == "sgn(Pinball)_1.0sig":
                yh, q5 = sgn_pb * 1.0 * sig, q5_pb
                v_com, e_com = v05_pb_com, e05_pb_com
            else:
                yh = np.asarray(npz[f"{sk}__{mn}__yhat"], dtype=np.float64)
                q5 = np.asarray(npz[f"{sk}__{mn}__q5"], dtype=np.float64)
                v_com = np.asarray(npz[f"{sk}__{mn}__var05_com"], dtype=np.float64)
                e_com = np.asarray(npz[f"{sk}__{mn}__es05_com"], dtype=np.float64)

            pw = pointwise_decomposition(y, yh, sigma=sig)
            l_crps[:, j] = _pointwise_crps(y, q5) / np.maximum(sig, 1e-6)
            valid_com &= np.isfinite(v_com) & np.isfinite(e_com) & (e_com < -1e-3)
            l_fz0_com[:, j] = _pointwise_fz0(y, v_com, np.minimum(e_com, -1e-3), alpha=0.05)
            l_cap_all[:, j] = -pw["dv_cap_z"]
            l_cap_evt[:, j] = -pw["dv_cap_z"]

            np.add.at(cap_z_all_sum[:, j], t_idx, pw["dv_cap_z"])
            np.add.at(cap_z_evt_sum[:, j], t_idx[evt_mask], pw["dv_cap_z"][evt_mask])
            np.add.at(evt_dv_cap_sum[:, j], t_idx[evt_mask], pw["dv_cap"][evt_mask])
            np.add.at(evt_dv_tot_sum[:, j], t_idx[evt_mask], pw["dv_total"][evt_mask])
            np.add.at(evt_xcap_sum[:, j], t_idx[evt_mask], pw["x_cap"][evt_mask])

        for jj, mn in enumerate(NATIVE_TAIL_SUBSET):
            v_nat = np.asarray(npz[f"{sk}__{mn}__var05"], dtype=np.float64)
            e_nat = np.asarray(npz[f"{sk}__{mn}__es05"], dtype=np.float64)
            valid_nat &= np.isfinite(v_nat) & np.isfinite(e_nat) & (e_nat < -1e-3)
            l_fz0_nat[:, jj] = _pointwise_fz0(y, v_nat, np.minimum(e_nat, -1e-3), alpha=0.05)

        np.add.at(all_cnt, t_idx, 1.0)
        np.add.at(evt_cnt, t_idx[evt_mask], 1.0)
        np.add.at(crps_cnt, t_idx, 1.0)
        np.add.at(fz0_com_cnt, t_idx[valid_com], 1.0)
        np.add.at(fz0_nat_cnt, t_idx[valid_nat], 1.0)
        for j in range(n_m):
            np.add.at(crps_sum[:, j], t_idx, l_crps[:, j])
            np.add.at(fz0_com_sum[:, j], t_idx[valid_com], l_fz0_com[valid_com, j])
        for jj in range(len(nat_idx)):
            np.add.at(fz0_nat_sum[:, jj], t_idx[valid_nat], l_fz0_nat[valid_nat, jj])

        per_asset_mcs["CRPS"][tk] = _single_asset_hln_mcs(l_crps, m_list, seed=SEED)
        per_asset_mcs["FZ0_common"][tk] = _single_asset_hln_mcs(l_fz0_com[valid_com], m_list, seed=SEED + 1)
        per_asset_mcs["FZ0_native"][tk] = _single_asset_hln_mcs(l_fz0_nat[valid_nat], list(NATIVE_TAIL_SUBSET), seed=SEED + 2)
        per_asset_mcs["neg_DV_cap_z"][tk] = _single_asset_hln_mcs(l_cap_all, m_list, seed=SEED + 3)
        per_asset_mcs["neg_DV_cap_z_evt"][tk] = _single_asset_hln_mcs(l_cap_evt[evt_mask], m_list, seed=SEED + 4)

    # Panel-synchronized 90% MCS at primary L=10 + sensitivity at L in {5, 20}
    mcs_by_L: dict[str, Any] = {}
    for bl in SENS_BLOCK_LENS:
        mcs_all_cap = panel_hln_mcs_tmax(-cap_z_all_sum, all_cnt, m_list, block_len=bl, seed=SEED + 13)
        mcs_evt_cap = panel_hln_mcs_tmax(-cap_z_evt_sum, evt_cnt, m_list, block_len=bl, seed=SEED + 14)
        mcs_by_L[f"L{bl}"] = {
            "CRPS": panel_hln_mcs_tmax(crps_sum, crps_cnt, m_list, block_len=bl, seed=SEED + 10),
            "FZ0_common": panel_hln_mcs_tmax(fz0_com_sum, fz0_com_cnt, m_list, block_len=bl, seed=SEED + 11),
            "FZ0_native": panel_hln_mcs_tmax(fz0_nat_sum, fz0_nat_cnt, list(NATIVE_TAIL_SUBSET), block_len=bl, seed=SEED + 12),
            "neg_DV_cap_z": mcs_all_cap,
            "neg_DV_cap_z_all": mcs_all_cap,
            "neg_DV_cap_z_evt": mcs_evt_cap,
        }
    mcs_pooled = mcs_by_L[f"L{PRIMARY_BLOCK_LEN}"]

    # Calendar-synchronized panel block bootstrap for 95% CIs on Cap Sh, AUC_cap, DV_cap_z (evt & all) & paired diffs
    rng_b = np.random.default_rng(SEED + 99)
    boot_cap_sh = np.empty((B_REPS, n_m), dtype=np.float64)
    boot_auc = np.empty((B_REPS, n_m), dtype=np.float64)
    boot_cap_z_evt = np.empty((B_REPS, n_m), dtype=np.float64)
    boot_cap_z_all = np.empty((B_REPS, n_m), dtype=np.float64)
    for b in range(B_REPS):
        idx = _circular_block_indices(t_cal, PRIMARY_BLOCK_LEN, rng_b)
        tot_b = np.maximum(np.sum(evt_dv_tot_sum[idx], axis=0), 1e-12)
        n_ev_b = max(float(np.sum(evt_cnt[idx])), 1.0)
        n_al_b = max(float(np.sum(all_cnt[idx])), 1.0)
        boot_cap_sh[b] = np.sum(evt_dv_cap_sum[idx], axis=0) / tot_b
        boot_auc[b] = np.sum(evt_xcap_sum[idx], axis=0) / n_ev_b
        boot_cap_z_evt[b] = np.sum(cap_z_evt_sum[idx], axis=0) / n_ev_b
        boot_cap_z_all[b] = np.sum(cap_z_all_sum[idx], axis=0) / n_al_b

    pt_tot = np.maximum(np.sum(evt_dv_tot_sum, axis=0), 1e-12)
    n_tot_evt = int(np.sum(evt_cnt))
    n_tot_all = int(np.sum(all_cnt))
    pt_cap_sh = np.sum(evt_dv_cap_sum, axis=0) / pt_tot
    pt_auc = np.sum(evt_xcap_sum, axis=0) / max(n_tot_evt, 1)
    pt_cap_z_evt = np.sum(cap_z_evt_sum, axis=0) / max(n_tot_evt, 1)
    pt_cap_z_all = np.sum(cap_z_all_sum, axis=0) / max(n_tot_all, 1)

    tp_i = m_list.index("TwoPillar_Conditional")
    mae_i = m_list.index("LGBM_MAE")
    c08_i = m_list.index("CoinFlip_0.8sig")
    p08_i = m_list.index("sgn(Pinball)_0.8sig")
    c10_i = m_list.index("CoinFlip_1.0sig")
    boot_diff_mae = boot_cap_sh - boot_cap_sh[:, mae_i : mae_i + 1]
    pt_diff_mae = pt_cap_sh - pt_cap_sh[mae_i]

    def _pair_ci(arr_b: np.ndarray, pt_v: float) -> dict[str, Any]:
        lo, hi = np.quantile(arr_b, [0.025, 0.975])
        return {"diff": round(float(pt_v), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}

    paired_scale_diffs = {
        "TwoPillar_minus_CoinFlip_0.8sig_DV_cap_z_evt": _pair_ci(
            boot_cap_z_evt[:, tp_i] - boot_cap_z_evt[:, c08_i], pt_cap_z_evt[tp_i] - pt_cap_z_evt[c08_i]
        ),
        "TwoPillar_minus_sgnPinball_0.8sig_DV_cap_z_evt": _pair_ci(
            boot_cap_z_evt[:, tp_i] - boot_cap_z_evt[:, p08_i], pt_cap_z_evt[tp_i] - pt_cap_z_evt[p08_i]
        ),
        "TwoPillar_minus_CoinFlip_1.0sig_DV_cap_z_evt": _pair_ci(
            boot_cap_z_evt[:, tp_i] - boot_cap_z_evt[:, c10_i], pt_cap_z_evt[tp_i] - pt_cap_z_evt[c10_i]
        ),
        "TwoPillar_minus_CoinFlip_0.8sig_DV_cap_z_all": _pair_ci(
            boot_cap_z_all[:, tp_i] - boot_cap_z_all[:, c08_i], pt_cap_z_all[tp_i] - pt_cap_z_all[c08_i]
        ),
        "TwoPillar_minus_sgnPinball_0.8sig_DV_cap_z_all": _pair_ci(
            boot_cap_z_all[:, tp_i] - boot_cap_z_all[:, p08_i], pt_cap_z_all[tp_i] - pt_cap_z_all[p08_i]
        ),
        "TwoPillar_minus_CoinFlip_1.0sig_DV_cap_z_all": _pair_ci(
            boot_cap_z_all[:, tp_i] - boot_cap_z_all[:, c10_i], pt_cap_z_all[tp_i] - pt_cap_z_all[c10_i]
        ),
        "TwoPillar_minus_CoinFlip_0.8sig_CapSh": _pair_ci(
            boot_cap_sh[:, tp_i] - boot_cap_sh[:, c08_i], pt_cap_sh[tp_i] - pt_cap_sh[c08_i]
        ),
        "TwoPillar_minus_sgnPinball_0.8sig_CapSh": _pair_ci(
            boot_cap_sh[:, tp_i] - boot_cap_sh[:, p08_i], pt_cap_sh[tp_i] - pt_cap_sh[p08_i]
        ),
    }

    # 200-seed Monte Carlo sweep for CoinFlip_0.8sig and CoinFlip_1.0sig
    n_coin_seeds = 200
    tp_cz_evt_val = float(pt_cap_z_evt[tp_i])
    tp_cz_all_val = float(pt_cap_z_all[tp_i])
    coinflip_multiseed: dict[str, Any] = {}
    for k_val, label_cf in ((0.8, "CoinFlip_0.8sig"), (1.0, "CoinFlip_1.0sig")):
        shs = np.empty(n_coin_seeds, dtype=np.float64)
        aucs = np.empty(n_coin_seeds, dtype=np.float64)
        cz_evts = np.empty(n_coin_seeds, dtype=np.float64)
        cz_alls = np.empty(n_coin_seeds, dtype=np.float64)
        for sd_i in range(n_coin_seeds):
            rc = np.random.default_rng(1000 + sd_i)
            ce = te = xe = cze = cza = 0.0
            for y_a, s_a, em_a in asset_y_sig_evt:
                sgn_a = rc.choice([-1.0, 1.0], size=len(y_a))
                pw_a = pointwise_decomposition(y_a, sgn_a * k_val * s_a, sigma=s_a)
                ce += float(np.sum(pw_a["dv_cap"][em_a]))
                te += float(np.sum(pw_a["dv_total"][em_a]))
                xe += float(np.sum(pw_a["x_cap"][em_a]))
                cze += float(np.sum(pw_a["dv_cap_z"][em_a]))
                cza += float(np.sum(pw_a["dv_cap_z"]))
            shs[sd_i] = ce / max(te, 1e-12)
            aucs[sd_i] = xe / max(n_tot_evt, 1)
            cz_evts[sd_i] = cze / max(n_tot_evt, 1)
            cz_alls[sd_i] = cza / max(n_tot_all, 1)
        coinflip_multiseed[label_cf] = {
            "n_seeds": n_coin_seeds,
            "cap_sh_mean": round(float(np.mean(shs)), 4),
            "cap_sh_q025_q975": [round(float(v), 4) for v in np.quantile(shs, [0.025, 0.975])],
            "auc_cap_mean": round(float(np.mean(aucs)), 4),
            "auc_cap_q025_q975": [round(float(v), 4) for v in np.quantile(aucs, [0.025, 0.975])],
            "dv_cap_z_evt_mean": round(float(np.mean(cz_evts)), 4),
            "dv_cap_z_evt_q025_q975": [round(float(v), 4) for v in np.quantile(cz_evts, [0.025, 0.975])],
            "dv_cap_z_all_mean": round(float(np.mean(cz_alls)), 4),
            "dv_cap_z_all_q025_q975": [round(float(v), 4) for v in np.quantile(cz_alls, [0.025, 0.975])],
            "tp_beats_pct_evt": round(float(np.mean(tp_cz_evt_val > cz_evts) * 100.0), 1),
            "tp_beats_pct_all": round(float(np.mean(tp_cz_all_val > cz_alls) * 100.0), 1),
        }

    kappa_sweep_summary = []
    for k in KAPPA_GRID:
        sh_cf = np.empty(n_coin_seeds, dtype=np.float64)
        cz_cf = np.empty(n_coin_seeds, dtype=np.float64)
        for sd_i in range(n_coin_seeds):
            rc = np.random.default_rng(1000 + sd_i)
            ce = te = cze = 0.0
            for y_a, s_a, em_a in asset_y_sig_evt:
                sgn_a = rc.choice([-1.0, 1.0], size=len(y_a))
                pw_a = pointwise_decomposition(y_a, sgn_a * k * s_a, sigma=s_a)
                ce += float(np.sum(pw_a["dv_cap"][em_a]))
                te += float(np.sum(pw_a["dv_total"][em_a]))
                cze += float(np.sum(pw_a["dv_cap_z"][em_a]))
            sh_cf[sd_i] = ce / max(te, 1e-12)
            cz_cf[sd_i] = cze / max(kappa_n_evt, 1)
        key_pb = f"sgnPinball_{k:g}"
        kappa_sweep_summary.append(
            {
                "kappa": k,
                "CoinFlip_cap_sh": round(float(np.mean(sh_cf)), 4),
                "CoinFlip_dv_cap_z_evt": round(float(np.mean(cz_cf)), 4),
                "sgnPinball_cap_sh": round(sum(kappa_cap_sh[key_pb]) / max(sum(kappa_tot_evt[key_pb]), 1e-12), 4),
                "sgnPinball_dv_cap_z_evt": round(sum(kappa_dv_cap_z_evt[key_pb]) / max(kappa_n_evt, 1), 4),
            }
        )

    summary_rows: list[dict[str, Any]] = []
    for j, mn in enumerate(m_list):
        c_lo, c_hi = np.quantile(boot_cap_sh[:, j], [0.025, 0.975])
        a_lo, a_hi = np.quantile(boot_auc[:, j], [0.025, 0.975])
        d_lo, d_hi = np.quantile(boot_diff_mae[:, j], [0.025, 0.975])
        has_nat = mn in NATIVE_TAIL_SUBSET
        is_cf = mn in coinflip_multiseed
        cap_pt = coinflip_multiseed[mn]["cap_sh_mean"] if is_cf else round(float(pt_cap_sh[j]), 4)
        auc_pt = coinflip_multiseed[mn]["auc_cap_mean"] if is_cf else round(float(pt_auc[j]), 4)
        cz_evt_pt = coinflip_multiseed[mn]["dv_cap_z_evt_mean"] if is_cf else round(float(pt_cap_z_evt[j]), 4)
        cz_all_pt = coinflip_multiseed[mn]["dv_cap_z_all_mean"] if is_cf else round(float(pt_cap_z_all[j]), 4)
        summary_rows.append(
            {
                "model": mn,
                "is_scale_baseline": mn in BASELINE_MODELS,
                "is_multiseed_coinflip": is_cf,
                "dv_cap_share": cap_pt,
                "dv_cap_ci95": [round(float(c_lo), 4), round(float(c_hi), 4)],
                "auc_cap": auc_pt,
                "auc_cap_ci95": [round(float(a_lo), 4), round(float(a_hi), 4)],
                "dv_cap_z_evt": cz_evt_pt,
                "dv_cap_z_all": cz_all_pt,
                "delta_cap_vs_mae": round(float(pt_diff_mae[j]), 4),
                "delta_cap_ci95": [round(float(d_lo), 4), round(float(d_hi), 4)],
                "mcs90_crps_pooled": bool(mcs_pooled["CRPS"]["in_mcs"][mn]),
                "mcs90_crps_p": float(mcs_pooled["CRPS"]["p_values"][mn]),
                "mcs90_crps_assets": int(sum(1 for tk in tickers if per_asset_mcs["CRPS"][tk]["in_mcs"][mn])),
                "mcs90_fz0_com_pooled": bool(mcs_pooled["FZ0_common"]["in_mcs"][mn]),
                "mcs90_fz0_com_p": float(mcs_pooled["FZ0_common"]["p_values"][mn]),
                "mcs90_fz0_com_assets": int(sum(1 for tk in tickers if per_asset_mcs["FZ0_common"][tk]["in_mcs"][mn])),
                "mcs90_fz0_nat_pooled": bool(mcs_pooled["FZ0_native"]["in_mcs"][mn]) if has_nat else None,
                "mcs90_fz0_nat_p": float(mcs_pooled["FZ0_native"]["p_values"][mn]) if has_nat else None,
                "mcs90_cap_pooled": bool(mcs_pooled["neg_DV_cap_z_all"]["in_mcs"][mn]),
                "mcs90_cap_p": float(mcs_pooled["neg_DV_cap_z_all"]["p_values"][mn]),
                "mcs90_cap_assets": int(sum(1 for tk in tickers if per_asset_mcs["neg_DV_cap_z"][tk]["in_mcs"][mn])),
                "mcs90_cap_evt_pooled": bool(mcs_pooled["neg_DV_cap_z_evt"]["in_mcs"][mn]),
                "mcs90_cap_evt_p": float(mcs_pooled["neg_DV_cap_z_evt"]["p_values"][mn]),
                "mcs90_cap_evt_assets": int(sum(1 for tk in tickers if per_asset_mcs["neg_DV_cap_z_evt"][tk]["in_mcs"][mn])),
            }
        )

    payload = {
        "metadata": {
            "bootstrap_type": "calendar_date_synchronized_panel_circular_block",
            "b_reps": B_REPS,
            "primary_block_len": PRIMARY_BLOCK_LEN,
            "sensitivity_block_lens": list(SENS_BLOCK_LENS),
            "alpha_mcs": ALPHA_MCS,
            "seed": SEED,
            "n_coinflip_seeds": n_coin_seeds,
            "n_assets": len(tickers),
            "n_calendar_dates": t_cal,
            "n_all_pooled": n_tot_all,
            "n_events_pooled": n_tot_evt,
            "n_fz0_com_valid_pooled": int(np.sum(fz0_com_cnt)),
            "n_fz0_nat_valid_pooled": int(np.sum(fz0_nat_cnt)),
            "runtime_sec": round(time.perf_counter() - t0, 2),
        },
        "summary_rows": summary_rows,
        "paired_scale_diffs": paired_scale_diffs,
        "coinflip_multiseed_200": coinflip_multiseed,
        "kappa_sweep": kappa_sweep_summary,
        "mcs_pooled_by_L": mcs_by_L,
        "per_asset_mcs": per_asset_mcs,
    }
    (OUT_DIR / "bootstrap_ci_and_mcs.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write Table 11 Markdown + LaTeX
    evt_c10_p = mcs_pooled["neg_DV_cap_z_evt"]["p_values"]["CoinFlip_1.0sig"]
    evt_p10_p = mcs_pooled["neg_DV_cap_z_evt"]["p_values"]["sgn(Pinball)_1.0sig"]
    evt_tp_p = mcs_pooled["neg_DV_cap_z_evt"]["p_values"]["TwoPillar_Conditional"]
    md_lines = [
        f"# Table 11 — Calendar-Synchronized Panel Block-Bootstrap 95% CIs & 90% MCS (`B=1,000, L={PRIMARY_BLOCK_LEN}`, `7` Assets, `H=5D`)",
        "",
        f"Calendar union: `{t_cal}` dates (`{all_dates[0]} -> {all_dates[-1]}`). Pooled all observations: **`{n_tot_all}`**; $|z_t| \\ge 1.0\\sigma$ events: **`{n_tot_evt}`**. "
        f"Valid common-tail `FZ0` rows: **`{int(np.sum(fz0_com_cnt))}`**.",
        "",
        "| Model | Cap Sh [95% CI] | AUC_cap [95% CI] | DV_cap,z (evt / all) | MCS90 CRPS | MCS90 FZ0 (com) | MCS90 FZ0 (nat) | MCS90 −DV_cap,z |",
        "|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|",
    ]
    tex_lines = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\small",
        r"\caption{Calendar-Synchronized Panel Block-Bootstrap 95\% CIs ($B=1{,}000, L=10$ over the union of calendar dates; pooled events $n=" + str(n_tot_evt) + r"$, full sample $n=" + str(n_tot_all) + r"$, vs.\ 7-asset macro means in Table~\ref{tab:multi_tsfm_family}) and Hansen--Lunde--Nason 90\% \texttt{MCS} across 4 lenses, including same-scale baselines. Column 4 reports both event-conditioned (\texttt{evt}) and full-sample (\texttt{all}) $\mathrm{DV}_{\mathrm{cap},z}$. $\text{MCS}_{90}\ -\mathrm{DV}_{\mathrm{cap},z}$ uses full-sample observations ($n=" + str(n_tot_all) + r"$) and yields the identical \{\texttt{CoinFlip\_1.0sig}, \texttt{sgn(Pinball)\_1.0sig}\} survivor set when restricted to $|z_t|\ge 1.0\sigma$ events ($p=" + f"{evt_c10_p:.2f} / {evt_p10_p:.2f}" + r"$; \texttt{TwoPillar} out, $p=" + f"{evt_tp_p:.2f}" + r"$). $^\dagger$\texttt{CoinFlip} point estimates report 200-seed Monte Carlo means (with single-realization panel-bootstrap 95\% CIs and MCS). \texttt{CoinFlip} pairs random signs with empirical $q_{\mathrm{ref}}$; \texttt{sgn(Pinball)} pairs \texttt{LGBM\_Pinball} signs with its $q$-cone.}",
        r"\label{tab:bootstrap_ci_mcs}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Model & Cap Sh [95\% CI] & AUC$_{\text{cap}}$ [95\% CI] & $\text{DV}_{\text{cap},z}$ (evt / all) & MCS$_{90}$ CRPS & MCS$_{90}$ FZ0 (com) & MCS$_{90}$ FZ0 (nat) & MCS$_{90}$ $-\text{DV}_{\text{cap},z}$ \\",
        r"\midrule",
    ]
    inserted_sep = False
    for r in summary_rows:
        if r["is_scale_baseline"] and not inserted_sep:
            inserted_sep = True
            tex_lines.append(r"\midrule")
            md_lines.append("| *Same-Scale Baselines* | | | | | | | |")

        def _fm(fl: bool | None, pv: float | None, cnt: int | None = None) -> str:
            if fl is None:
                return "--"
            lbl = r"\textbf{IN}" if fl else "out"
            return f"{lbl} ({pv:.2f}; {cnt}/7)" if cnt is not None else f"{lbl} ({pv:.2f})"

        def _fmm(fl: bool | None, pv: float | None, cnt: int | None = None) -> str:
            if fl is None:
                return "—"
            lbl = "**IN**" if fl else "out"
            return f"{lbl} ({pv:.2f}; {cnt}/7)" if cnt is not None else f"{lbl} ({pv:.2f})"

        m_tex = r["model"].replace("_", r"\_")
        dag = r"$^\dagger$" if r["is_multiseed_coinflip"] else ""
        dag_md = "†" if r["is_multiseed_coinflip"] else ""
        tex_lines.append(
            f"\\texttt{{{m_tex}}}{dag} & {r['dv_cap_share']:.3f} [{r['dv_cap_ci95'][0]:.3f}, {r['dv_cap_ci95'][1]:.3f}] & "
            f"{r['auc_cap']:.3f} [{r['auc_cap_ci95'][0]:.3f}, {r['auc_cap_ci95'][1]:.3f}] & "
            f"{r['dv_cap_z_evt']:.3f} / {r['dv_cap_z_all']:.3f} & "
            f"{_fm(r['mcs90_crps_pooled'], r['mcs90_crps_p'], r['mcs90_crps_assets'])} & "
            f"{_fm(r['mcs90_fz0_com_pooled'], r['mcs90_fz0_com_p'], r['mcs90_fz0_com_assets'])} & "
            f"{_fm(r['mcs90_fz0_nat_pooled'], r['mcs90_fz0_nat_p'])} & "
            f"{_fm(r['mcs90_cap_pooled'], r['mcs90_cap_p'], r['mcs90_cap_assets'])} \\\\"
        )
        md_lines.append(
            f"| `{r['model']}`{dag_md} | {r['dv_cap_share']:.3f} [{r['dv_cap_ci95'][0]:.3f}, {r['dv_cap_ci95'][1]:.3f}] | "
            f"{r['auc_cap']:.3f} [{r['auc_cap_ci95'][0]:.3f}, {r['auc_cap_ci95'][1]:.3f}] | "
            f"{r['dv_cap_z_evt']:.3f} / {r['dv_cap_z_all']:.3f} | "
            f"{_fmm(r['mcs90_crps_pooled'], r['mcs90_crps_p'], r['mcs90_crps_assets'])} | "
            f"{_fmm(r['mcs90_fz0_com_pooled'], r['mcs90_fz0_com_p'], r['mcs90_fz0_com_assets'])} | "
            f"{_fmm(r['mcs90_fz0_nat_pooled'], r['mcs90_fz0_nat_p'])} | "
            f"{_fmm(r['mcs90_cap_pooled'], r['mcs90_cap_p'], r['mcs90_cap_assets'])} |"
        )
    tex_lines.extend([r"\bottomrule", r"\end{tabular}%", r"}", r"\end{table}"])
    (OUT_DIR / "table11_bootstrap_ci_and_mcs.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    (OUT_DIR / "table11_bootstrap_ci_and_mcs.tex").write_text("\n".join(tex_lines) + "\n", encoding="utf-8")
    print(f"Completed panel bootstrap & 4-lens 90% MCS in {time.perf_counter() - t0:.2f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
