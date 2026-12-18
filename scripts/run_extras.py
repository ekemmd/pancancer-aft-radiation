#!/usr/bin/env python
import argparse, gc, inspect
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import nutpie
import pandas as pd
from scipy import stats
from sklearn.decomposition import KernelPCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score

from pancancer_aft.arviz_compat import compute_loo, move_var_to_group
from pancancer_aft.pipeline import PanCancerRadiationAnalysis


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--endpoint", default="PFI", choices=["PFI", "OS", "DSS"])
    p.add_argument("--sds", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--tune", type=int, default=1000)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--smoke-test", action="store_true")
    args = p.parse_args()
    if args.smoke_test:
        args.chains, args.tune, args.draws = 2, 250, 250

    out = Path("results")
    an = PanCancerRadiationAnalysis(output_dir=out, seed=42)
    df, genes, _ = an.fetch_and_process(endpoint=args.endpoint)
    an.genes = list(genes)
    base = an._build_clinical_matrices(df)
    X_g = df[genes].to_numpy(float)

    n_k = min(10, len(genes))
    kpca = KernelPCA(n_components=n_k, kernel="rbf", gamma=1.0 / len(genes), eigen_solver="randomized", random_state=42)
    Z = kpca.fit_transform(X_g)
    Z = np.clip((Z - Z.mean(0)) / (Z.std(0) + 1e-8), -5, 5)
    knames = [f"kPC{i+1}" for i in range(n_k)]
    lmat = np.column_stack([[stats.spearmanr(Z[:, i], X_g[:, j]).statistic for j in range(len(genes))] for i in range(n_k)])
    ldf = pd.DataFrame(lmat, columns=knames, index=genes)
    ldf.insert(0, "pathway", [an.pathway_map.get(g, "Other") for g in genes])
    ldf.to_csv(out / "kpca_gene_loadings_full.csv")

    meta_rows = []
    probe = Ridge(alpha=10.0)
    for i, kn in enumerate(knames):
        r2 = float(np.clip(cross_val_score(probe, X_g, Z[:, i], cv=3, scoring="r2").mean(), 0, 1))
        s = ldf[kn]
        meta_rows.append({
            "component": kn, "linear_R2": round(r2, 3), "nonlinearity_index": round(1 - r2, 3),
            "top_pos_loadings": ", ".join(f"{g} ({v:+.2f})" for g, v in s.nlargest(6).items()),
            "top_neg_loadings": ", ".join(f"{g} ({v:+.2f})" for g, v in s.nsmallest(6).items()),
        })
    kmeta = pd.DataFrame(meta_rows)
    kmeta.to_csv(out / "kpca_gene_correlations.csv", index=False)

    ksum_path = out / "summary_kpca_rbf.csv"
    if ksum_path.exists():
        ksum = pd.read_csv(ksum_path).drop(columns=["component", "linear_R2", "nonlinearity_index", "top_pos_loadings", "top_neg_loadings"], errors="ignore")
        ksum = ksum.merge(kmeta, left_on="feature", right_on="component", how="left")
        ksum.to_csv(ksum_path, index=False)
        top4 = ksum.head(4)["feature"].tolist()
        fig, axes = plt.subplots(2, 2, figsize=(13, 9), dpi=120)
        for ax, kn in zip(axes.ravel(), top4):
            r = ksum[ksum["feature"] == kn].iloc[0]
            comb = pd.concat([ldf[kn].nsmallest(6), ldf[kn].nlargest(6)]).sort_values()
            ax.barh(range(len(comb)), comb.values, color=["#1e8449" if v > 0 else "#b03a2e" for v in comb.values], alpha=0.85)
            ax.axvline(0, color="black", lw=1); ax.set_yticks(range(len(comb)))
            ax.set_yticklabels([f"{g} [{ldf.loc[g,'pathway']}]" for g in comb.index], fontsize=8)
            ax.set_title(f"{kn} × RT: log-TR={r['median_logTR']:+.3f} (lfsr={r['lfsr']:.3f}) | NL={r['nonlinearity_index']:.2f}", fontsize=9.8, fontweight="bold")
            ax.set_xlabel("Spearman Loading"); ax.grid(axis="x", alpha=0.25)
        plt.tight_layout(); plt.savefig(out / "plot_kpca_loadings.png", dpi=150); plt.close()

        top30 = ldf[knames].abs().max(1).nlargest(30).index.tolist()
        fig, ax = plt.subplots(figsize=(10, 9), dpi=120)
        im = ax.imshow(ldf.loc[top30, knames].values, cmap="RdBu_r", vmin=-0.85, vmax=0.85, aspect="auto")
        ax.set_xticks(range(n_k)); ax.set_xticklabels(knames, fontweight="bold")
        ax.set_yticks(range(len(top30))); ax.set_yticklabels([f"{g} [{ldf.loc[g,'pathway']}]" for g in top30], fontsize=8.2)
        plt.colorbar(im, ax=ax, shrink=0.75, label="Spearman Loading (ρ)")
        ax.set_title("RBF Kernel PCA Gene-Loading Heatmap (Top 30 Genes)", fontweight="bold")
        plt.tight_layout(); plt.savefig(out / "plot_kpca_heatmap.png", dpi=150); plt.close()

    compiled = nutpie.compile_stan_model(code=an.stan_file.read_text(), extra_stanc_args=["--O1"])
    kw = {"low_rank_modified_mass_matrix": True} if "low_rank_modified_mass_matrix" in inspect.signature(nutpie.sample).parameters else {}
    per_prior, sum_rows = {}, []

    for s in args.sds:
        lbl = f"Skeptical N(0, {s:.2f})"
        data = {**base, "family": 1, "inter_prior": 4, "M": len(genes), "X_feat": X_g, "prior_scale_mult": np.ones(len(genes)), "p0": 15.0, "inter_prior_sd": float(s)}
        idt = nutpie.sample(compiled.with_data(**data), chains=args.chains, tune=args.tune, draws=args.draws, target_accept=0.95, maxdepth=10 if args.smoke_test else 12, seed=42, **kw)
        move_var_to_group(idt, "log_lik", "log_likelihood", "y")
        sdf = an._summarize_interactions(idt, genes, is_gene_model=True)
        per_prior[lbl] = sdf
        elpd, se, p_eff, _ = compute_loo(idt, var_name="y", pointwise=False)
        del idt; gc.collect()
        sum_rows.append({"prior_regime": lbl, "elpd_loo": round(elpd, 2), "elpd_se": round(se, 2), "p_loo": round(p_eff, 2), "mean_kappa": round(float(sdf["mean_shrinkage_kappa"].mean()), 3), "n_pd_ge_90": int((sdf["pd"] >= 0.90).sum()), "top_3_genes": ", ".join(sdf.head(3)["gene"])})

    for fname, lbl in [("summary_genes_student_t.csv", "Hierarchical Student-t4"), ("summary_genes_ridge.csv", "Hierarchical Ridge"), ("summary_genes_horseshoe.csv", "Cauchy Horseshoe")]:
        fp = out / fname
        if fp.exists():
            sdf = pd.read_csv(fp)
            per_prior[lbl] = sdf
            sum_rows.append({"prior_regime": lbl, "elpd_loo": np.nan, "elpd_se": np.nan, "p_loo": np.nan, "mean_kappa": round(float(sdf["mean_shrinkage_kappa"].mean()), 3), "n_pd_ge_90": int((sdf["pd"] >= 0.90).sum()), "top_3_genes": ", ".join(sdf.head(3)["gene"])})

    pd.DataFrame(sum_rows).to_csv(out / "prior_sensitivity_summary.csv", index=False)
    ref = per_prior.get("Skeptical N(0, 0.10)", next(iter(per_prior.values())))
    top15 = ref.head(15)["gene"].tolist()[::-1]
    bench = ["AREG", "ADAM17", "FGL1", "VTCN1", "TNFSF9", "SIGLEC15", "CD276", "CD274", "PDCD1", "CTLA4", "TIGIT", "LAG3", "STING1", "TGFB1", "NT5E", "CD47"]
    chosen = list(dict.fromkeys(ref.head(20)["gene"].tolist() + [g for g in bench if g in genes]))
    pd.DataFrame([
        {"gene": g, "pathway": an.pathway_map.get(g, ""), "prior_regime": pl, **{k: float(d[d["gene"] == g].iloc[0][k]) for k in ["median_logTR", "q025", "q975", "pd", "lfsr"]}}
        for g in chosen for pl, d in per_prior.items() if (d["gene"] == g).any()
    ]).to_csv(out / "prior_sensitivity_genes.csv", index=False)

    priors = sorted(per_prior.keys())
    cols = ["#1b4f72", "#2e86c1", "#5dade2", "#1e8449", "#d68910", "#c0392b"]
    offs = np.linspace(0.28, -0.28, len(priors))
    fig, ax = plt.subplots(figsize=(11, 8.8), dpi=120)
    ax.axvline(0, color="black", ls="--", lw=1.1)
    for pi, pl in enumerate(priors):
        d = per_prior[pl].set_index("gene")
        labeled = False
        for gi, g in enumerate(top15):
            if g not in d.index:
                continue
            r = d.loc[g]
            ax.errorbar(r["median_logTR"], gi + offs[pi], xerr=[[r["median_logTR"] - r["q025"]], [r["q975"] - r["median_logTR"]]], fmt="o", color=cols[pi % len(cols)], ms=4.5, lw=1.3, capsize=1.5, label=pl if not labeled else "")
            labeled = True
    ax.set_yticks(range(len(top15))); ax.set_yticklabels([f"{g} [{an.pathway_map.get(g,'')}]" for g in top15], fontsize=8.6)
    ax.set_xlabel(f"Gene × Radiation Interaction (Log {args.endpoint} TR, 95% CrI)"); ax.set_title("Prior Sensitivity Across Top 15 Candidate Targets", fontweight="bold")
    ax.legend(loc="lower right", fontsize=8.2); ax.grid(axis="x", alpha=0.25)
    plt.tight_layout(); plt.savefig(out / "plot_prior_sensitivity.png", dpi=150); plt.close()
    print("Done: Prior sensitivity & kPCA gene loadings generated!")

if __name__ == "__main__":
    main()
