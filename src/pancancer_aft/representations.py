from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from scipy import optimize, special, stats
from sklearn.decomposition import KernelPCA, PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score


def _raw_rcs_nonlinear(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    t_m1, t_m = knots[-2], knots[-1]
    scale = (t_m - knots[0]) ** 2
    cols = []
    for j in range(len(knots) - 2):
        t_j = knots[j]
        cols.append(
            (
                np.maximum(x - t_j, 0.0) ** 3
                - np.maximum(x - t_m1, 0.0) ** 3 * ((t_m - t_j) / (t_m - t_m1))
                + np.maximum(x - t_m, 0.0) ** 3 * ((t_m1 - t_j) / (t_m - t_m1))
            )
            / scale
        )
    return np.column_stack(cols)


class OrthogonalRCS:
    def __init__(self, knot_probs: tuple[float, ...]):
        self.knot_probs = knot_probs
        self.knots: Optional[np.ndarray] = None
        self.mean_x, self.sd_x = 0.0, 1.0
        self.proj_coefs: list[np.ndarray] = []
        self.nl_sds: list[float] = []

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        self.mean_x, self.sd_x = float(np.mean(x)), float(np.std(x)) or 1.0
        x_lin = (x - self.mean_x) / self.sd_x
        knots = np.quantile(x, self.knot_probs)
        if len(np.unique(knots)) < len(self.knot_probs):
            self.knots = None
            return np.column_stack([x_lin, np.zeros((len(x), len(self.knot_probs) - 2))])

        self.knots = knots
        raw_nl = _raw_rcs_nonlinear(x, knots)
        basis, nl_cols, self.proj_coefs, self.nl_sds = [np.ones(len(x)), x_lin], [], [], []
        for j in range(raw_nl.shape[1]):
            A = np.column_stack(basis)
            coef, *_ = np.linalg.lstsq(A, raw_nl[:, j], rcond=None)
            resid = raw_nl[:, j] - A @ coef
            sd_r = float(np.std(resid))
            self.proj_coefs.append(coef)
            self.nl_sds.append(0.0 if sd_r < 1e-6 else sd_r)
            col = np.zeros(len(x)) if sd_r < 1e-6 else resid / sd_r
            nl_cols.append(col)
            basis.append(col)
        return np.column_stack([x_lin] + nl_cols)

    def transform(self, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        x_lin = (x - self.mean_x) / self.sd_x
        if self.knots is None:
            return np.column_stack([x_lin, np.zeros((len(x), len(self.knot_probs) - 2))])
        raw_nl = _raw_rcs_nonlinear(x, self.knots)
        basis, nl_cols = [np.ones(len(x)), x_lin], []
        for j in range(raw_nl.shape[1]):
            resid = raw_nl[:, j] - np.column_stack(basis) @ self.proj_coefs[j]
            col = np.zeros(len(x)) if self.nl_sds[j] == 0.0 else resid / self.nl_sds[j]
            nl_cols.append(col)
            basis.append(col)
        return np.column_stack([x_lin] + nl_cols)


@dataclass
class FeatureSpec:
    name: str
    X: np.ndarray
    feature_names: list[str]
    prior_scale_mult: np.ndarray
    inter_prior: int  # 1=Ridge, 2=Cauchy HS, 3=Student-t4, 4=Skeptical N(0, inter_prior_sd)
    p0: float
    rcs_map: dict[str, OrthogonalRCS]
    base_names: list[str]


def build_all_representations(
    df: pd.DataFrame,
    genes: list[str],
    pathway_map: dict[str, str],
    n_pcs: int = 10,
    n_kpcs: int = 10,
    p0_hs: float = 15.0,
    seed: int = 42,
) -> tuple[dict[str, FeatureSpec], pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    X_genes = df[genes].to_numpy(dtype=np.float64)
    K = len(genes)
    ones_g = np.ones(K, dtype=np.float64)
    p0_eff = float(min(p0_hs, K - 1.0))

    specs: dict[str, FeatureSpec] = {
        "genes_skeptical": FeatureSpec("genes_skeptical", X_genes, list(genes), ones_g, 4, p0_eff, {}, list(genes)),
        "genes_student_t": FeatureSpec("genes_student_t", X_genes, list(genes), ones_g, 3, p0_eff, {}, list(genes)),
        "genes_ridge": FeatureSpec("genes_ridge", X_genes, list(genes), ones_g, 1, p0_eff, {}, list(genes)),
        "genes_horseshoe": FeatureSpec("genes_horseshoe", X_genes, list(genes), ones_g, 2, p0_eff, {}, list(genes)),
    }

    pathways = sorted({pathway_map.get(g, "Other") for g in genes})
    pw_cols, pw_names, pw_mults, pw_rcs_map, pw_info_rows = [], [], [], {}, []
    for pw in pathways:
        pw_genes = [g for g in genes if pathway_map.get(g, "Other") == pw]
        sub = df[pw_genes].to_numpy(dtype=np.float64)
        if sub.shape[1] == 1:
            score, var_exp, top_genes = sub[:, 0], 1.0, pw_genes
        else:
            pca_pw = PCA(n_components=1, random_state=seed)
            score = pca_pw.fit_transform(sub)[:, 0]
            loadings = pca_pw.components_[0]
            if np.corrcoef(score, sub.mean(axis=1))[0, 1] < 0:
                score, loadings = -score, -loadings
            var_exp = float(pca_pw.explained_variance_ratio_[0])
            top_idx = np.argsort(np.abs(loadings))[::-1][:6]
            top_genes = [f"{pw_genes[i]} ({loadings[i]:+.2f})" for i in top_idx]

        rcs = OrthogonalRCS(knot_probs=(0.10, 0.50, 0.90))
        B = rcs.fit_transform(score)
        pw_cols.extend([B[:, 0], B[:, 1]])
        pw_names.extend([f"{pw} [lin]", f"{pw} [nl]"])
        pw_mults.extend([1.0, 0.5])
        pw_rcs_map[pw] = rcs
        pw_info_rows.append({
            "pathway": pw, "n_genes": len(pw_genes),
            "pc1_var_explained": round(var_exp, 3), "top_loading_genes": ", ".join(top_genes),
        })

    specs["pathways_rcs"] = FeatureSpec(
        "pathways_rcs", np.column_stack(pw_cols), pw_names, np.array(pw_mults, float), 4, 3.0, pw_rcs_map, pathways
    )
    pathway_info_df = pd.DataFrame(pw_info_rows)

    n_pcs_eff = min(n_pcs, K)
    pca = PCA(n_components=n_pcs_eff, random_state=seed)
    Z_pca = pca.fit_transform(X_genes)
    pca_cols, pca_names, pca_mults, pca_rcs_map, pca_load_rows = [], [], [], {}, []
    pca_bases = [f"PC{i + 1}" for i in range(n_pcs_eff)]
    for i, pc_name in enumerate(pca_bases):
        rcs = OrthogonalRCS(knot_probs=(0.10, 0.50, 0.90))
        B = rcs.fit_transform(Z_pca[:, i])
        pca_cols.extend([B[:, 0], B[:, 1]])
        pca_names.extend([f"{pc_name} [lin]", f"{pc_name} [nl]"])
        pca_mults.extend([1.0, 0.5])
        pca_rcs_map[pc_name] = rcs

        ld = pca.components_[i]
        pos_idx, neg_idx = np.argsort(ld)[::-1][:5], np.argsort(ld)[:5]
        pca_load_rows.append({
            "component": pc_name,
            "var_explained": round(float(pca.explained_variance_ratio_[i]), 4),
            "cum_var_explained": round(float(np.sum(pca.explained_variance_ratio_[: i + 1])), 4),
            "top_positive_genes": ", ".join(f"{genes[j]} ({ld[j]:+.2f})" for j in pos_idx),
            "top_negative_genes": ", ".join(f"{genes[j]} ({ld[j]:+.2f})" for j in neg_idx),
        })

    specs["pca_rcs"] = FeatureSpec(
        "pca_rcs", np.column_stack(pca_cols), pca_names, np.array(pca_mults, float), 4, 3.0, pca_rcs_map, pca_bases
    )
    pca_loadings_df = pd.DataFrame(pca_load_rows)

    n_kpcs_eff = min(n_kpcs, K)
    kpca = KernelPCA(n_components=n_kpcs_eff, kernel="rbf", gamma=1.0 / float(K), eigen_solver="randomized", random_state=seed)
    Z_kpca = kpca.fit_transform(X_genes)
    Z_kpca = np.clip((Z_kpca - Z_kpca.mean(axis=0)) / (Z_kpca.std(axis=0) + 1e-8), -5.0, 5.0)
    kpca_names = [f"kPC{i + 1}" for i in range(n_kpcs_eff)]

    kpca_corr_rows = []
    kpca_loading_mat = np.zeros((K, n_kpcs_eff), dtype=np.float64)
    ridge_probe = Ridge(alpha=10.0)
    for i, kname in enumerate(kpca_names):
        corrs = np.array([stats.spearmanr(Z_kpca[:, i], X_genes[:, j]).statistic for j in range(K)])
        kpca_loading_mat[:, i] = corrs
        cv_r2 = float(np.clip(np.mean(cross_val_score(ridge_probe, X_genes, Z_kpca[:, i], cv=3, scoring="r2")), 0.0, 1.0))
        pos_idx, neg_idx = np.argsort(corrs)[::-1][:6], np.argsort(corrs)[:6]
        kpca_corr_rows.append({
            "component": kname,
            "linear_R2": round(cv_r2, 3),
            "nonlinearity_index": round(1.0 - cv_r2, 3),
            "top_pos_loadings": ", ".join(f"{genes[j]} ({corrs[j]:+.2f})" for j in pos_idx),
            "top_neg_loadings": ", ".join(f"{genes[j]} ({corrs[j]:+.2f})" for j in neg_idx),
        })

    kpca_loadings_matrix_df = pd.DataFrame(kpca_loading_mat, columns=kpca_names)
    kpca_loadings_matrix_df.insert(0, "pathway", [pathway_map.get(g, "Other") for g in genes])
    kpca_loadings_matrix_df.insert(0, "gene", genes)

    specs["kpca_rbf"] = FeatureSpec(
        "kpca_rbf", Z_kpca, kpca_names, np.ones(n_kpcs_eff, float), 4, 3.0, {}, kpca_names
    )
    return specs, pathway_info_df, pca_loadings_df, pd.DataFrame(kpca_corr_rows), kpca_loadings_matrix_df


def _fit_lognormal_aft_map(
    X: np.ndarray, y: np.ndarray, event: np.ndarray, prior_prec: np.ndarray, init_theta: Optional[np.ndarray] = None
) -> tuple[np.ndarray, np.ndarray]:
    N, P = X.shape
    obs = event == 1
    cens = ~obs
    log_sqrt_2pi = 0.5 * np.log(2.0 * np.pi)
    if init_theta is None:
        init_theta = np.zeros(P + 1, dtype=np.float64)
        init_theta[0] = float(np.median(y))
        init_theta[-1] = float(np.log(max(np.std(y), 0.3)))

    def neg_log_post_and_grad(theta: np.ndarray):
        beta, log_sig = theta[:-1], float(np.clip(theta[-1], -4.0, 4.0))
        sig = np.exp(log_sig)
        z = (y - X @ beta) / sig
        ll_obs = -log_sqrt_2pi - log_sig - 0.5 * z[obs] ** 2
        log_sf = special.log_ndtr(-z[cens])
        nlp = -(np.sum(ll_obs) + np.sum(log_sf)) + 0.5 * np.sum(prior_prec * (beta ** 2)) + 0.5 * (log_sig / 0.75) ** 2
        d_mu = np.empty(N, dtype=np.float64)
        d_mu[obs] = z[obs] / sig
        mills = np.exp(-log_sqrt_2pi - 0.5 * z[cens] ** 2 - log_sf)
        d_mu[cens] = mills / sig
        grad_beta = -(X.T @ d_mu) + prior_prec * beta
        grad_ls = -(np.sum(-1.0 + z[obs] ** 2) + np.sum(z[cens] * mills)) + log_sig / (0.75 ** 2)
        return float(nlp), np.append(grad_beta, grad_ls)

    res = optimize.minimize(neg_log_post_and_grad, init_theta, method="BFGS", jac=True, options={"gtol": 1e-5, "maxiter": 200})
    beta, sig = res.x[:-1], float(np.exp(np.clip(res.x[-1], -4.0, 4.0)))
    z = (y - X @ beta) / sig
    w = np.empty(N, dtype=np.float64)
    w[obs] = 1.0 / (sig * sig)
    log_sf = special.log_ndtr(-z[cens])
    mills = np.exp(-log_sqrt_2pi - 0.5 * z[cens] ** 2 - log_sf)
    w[cens] = np.maximum(mills * (mills - z[cens]), 0.0) / (sig * sig)
    hess_post = (X.T * w) @ X + np.diag(prior_prec)
    post_sd = np.sqrt(np.maximum(np.diag(np.linalg.pinv(hess_post)), 1e-12))
    return res.x, post_sd


def run_single_gene_aft_screen(
    df: pd.DataFrame, genes: list[str], pathway_map: dict[str, str], X_age: np.ndarray, X_cov: np.ndarray,
    inter_prior_sd: float = 0.10, rope: float = 0.05,
) -> pd.DataFrame:
    y = df["y"].to_numpy(dtype=np.float64)
    event = df["event"].to_numpy(dtype=np.int64)
    rad = df["radiation"].to_numpy(dtype=np.float64)
    c_dum = pd.get_dummies(df["type"], drop_first=True, dtype=float).to_numpy()
    stg_num = ((df["stage"].fillna(df["stage"].median()) - 2.5) / 3.0).to_numpy(dtype=np.float64)
    stg_miss = (df["stage_cat"] == 2).to_numpy(dtype=np.float64)
    X_base = np.column_stack([np.ones(len(df)), rad, stg_num, stg_num * rad, stg_miss, X_age, X_cov, c_dum])

    prec_base = np.full(X_base.shape[1], 1.0 / (0.75 ** 2), dtype=np.float64)
    prec_base[0] = 1.0 / (2.0 ** 2)
    theta_base, _ = _fit_lognormal_aft_map(X_base, y, event, prec_base)
    prec_g = np.concatenate([prec_base, [1.0 / (0.50 ** 2), 1.0 / (inter_prior_sd ** 2)]])

    rows = []
    for g in genes:
        xg = df[g].to_numpy(dtype=np.float64)
        X_g = np.column_stack([X_base, xg, xg * rad])
        init = np.concatenate([theta_base[:-1], [0.0, 0.0], [theta_base[-1]]])
        theta, post_sd = _fit_lognormal_aft_map(X_g, y, event, prec_g, init_theta=init)

        mu_main = float(theta[-3])
        mu_int, sd_int = float(theta[-2]), float(post_sd[-1])
        pd_val = float(stats.norm.cdf(abs(mu_int) / sd_int))
        rope_p = float(stats.norm.cdf((rope - mu_int) / sd_int) - stats.norm.cdf((-rope - mu_int) / sd_int))
        log_bf10 = np.log(sd_int / inter_prior_sd) + 0.5 * (mu_int / sd_int) ** 2
        bf10 = float(np.exp(np.clip(log_bf10, -20.0, 20.0)))

        rows.append({
            "gene": g, "pathway": pathway_map.get(g, "Other"),
            "single_main_logTR": mu_main,
            "single_post_mean": mu_int, "single_post_sd": sd_int,
            "single_q025": mu_int - 1.96 * sd_int, "single_q975": mu_int + 1.96 * sd_int,
            "single_TR": float(np.exp(mu_int)),
            "single_pd": pd_val, "single_lfsr": 1.0 - pd_val,
            "single_rope_prob": rope_p, "single_bf10": bf10,
        })

    return pd.DataFrame(rows).sort_values(by=["single_lfsr", "single_bf10"], ascending=[True, False]).reset_index(drop=True)
