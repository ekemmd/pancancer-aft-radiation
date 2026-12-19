#!/usr/bin/env python
import gc, inspect, json, shutil
from pathlib import Path
import arviz as az
import numpy as np
import nutpie

from pancancer_aft.arviz_compat import move_var_to_group
from pancancer_aft.pipeline import AFT_FAMILIES, PanCancerRadiationAnalysis
from pancancer_aft.representations import build_all_representations


def main():
    out = Path("results")
    old_diag = json.loads((out / "diagnostics_report.json").read_text())
    meta = json.loads((out / "run_metadata.json").read_text())

    ep = meta.get("endpoint", "PFI")
    best_label = old_diag.get("selected_model", "lognormal__genes_ridge")
    best_fam = old_diag.get("selected_family", "lognormal")
    best_rep = old_diag.get("selected_representation", "genes_ridge")
    inter_prior_sd = float(meta.get("inter_prior_sd", 0.10))

    print(f"Resampling winning model [{best_label}] with 4 chains x 1500 warmup / 2000 draws (target_accept=0.98)...")
    an = PanCancerRadiationAnalysis(output_dir=out, seed=42)
    df, genes, _ = an.fetch_and_process(endpoint=ep)
    an.genes = list(genes)
    base_data = an._build_clinical_matrices(df)

    res_rep = build_all_representations(df, genes, an.pathway_map, n_pcs=10, n_kpcs=10, p0_hs=15.0, seed=42)
    an.specs = res_rep[0]
    spec = an.specs[best_rep]

    compiled = nutpie.compile_stan_model(code=an.stan_file.read_text(), extra_stanc_args=["--O1"])
    kw = {"low_rank_modified_mass_matrix": True} if "low_rank_modified_mass_matrix" in inspect.signature(nutpie.sample).parameters else {}

    stan_data = {
        **base_data,
        "family": int(AFT_FAMILIES[best_fam]),
        "inter_prior": int(spec.inter_prior),
        "M": int(spec.X.shape[1]),
        "X_feat": spec.X,
        "prior_scale_mult": spec.prior_scale_mult,
        "p0": float(spec.p0),
        "inter_prior_sd": inter_prior_sd,
    }
    idata = nutpie.sample(
        compiled.with_data(**stan_data),
        chains=4, tune=1500, draws=2000,
        target_accept=0.98, maxdepth=13, seed=42, **kw,
    )
    move_var_to_group(idata, "log_lik", "log_likelihood", "y")
    move_var_to_group(idata, "y_rep", "posterior_predictive", "y")

    loo_obj = az.loo(idata, var_name="y", pointwise=True)
    ckpt = out / "cache" / "models" / f"polished_{best_label}"
    sum_df, new_diag = an._export_single_model(best_label, best_fam, best_rep, idata, loo_obj, df, ckpt, maxdepth=13)
    del idata
    gc.collect()

    # Preserve Cox-AFT concordance rho from full suite
    if "cox_aft_spearman_rho" in old_diag:
        new_diag["cox_aft_spearman_rho"] = old_diag["cox_aft_spearman_rho"]
    (ckpt / "diagnostics_report.json").write_text(json.dumps(new_diag, indent=2))

    # Promote polished winner artifacts to results/
    for fn in (
        "diagnostics_report.json", "summary_global.csv", "diag_rank_plots.png",
        "diag_energy.png", "diag_trace_global.png", "diag_trace_top_features.png",
        "ppc_survival.png", "plot_clinical_effects.png", "plot_age_spline.png",
        "plot_cancer_radiation_slopes.png",
    ):
        src = ckpt / fn
        if src.exists():
            shutil.copy2(src, out / fn)
    sum_df.to_csv(out / f"summary_{best_rep}.csv", index=False)

    print("\n=== UPDATED STRICT CONVERGENCE GATES ===")
    print(json.dumps(new_diag, indent=2))


if __name__ == "__main__":
    main()
