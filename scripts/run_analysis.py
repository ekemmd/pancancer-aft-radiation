#!/usr/bin/env python
"""CLI runner for Pan-Cancer Radio-Immunobiology AFT & Stratified Bayesian Cox PH Suite."""

import argparse
import json
from pathlib import Path

from pancancer_aft.pipeline import PanCancerRadiationAnalysis


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run Stan + nutpie Pan-Cancer AFT & Cox PH suite.")
    p.add_argument("--endpoint", choices=["PFI", "OS", "DSS"], default="PFI")
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--expr-mode", choices=["xena", "file", "synthetic_null"], default="xena")
    p.add_argument("--expr-path", type=Path, default=None)
    p.add_argument(
        "--models",
        nargs="+",
        default=["genes_skeptical", "genes_student_t", "genes_ridge", "genes_horseshoe", "pathways_rcs", "pca_rcs", "kpca_rbf"],
        choices=["genes_skeptical", "genes_student_t", "genes_ridge", "genes_horseshoe", "pathways_rcs", "pca_rcs", "kpca_rbf"],
    )
    p.add_argument(
        "--families",
        nargs="+",
        default=["lognormal", "cox_ph"],
        choices=["lognormal", "weibull", "loglogistic", "cox_ph"],
    )
    p.add_argument("--curative-rt-only", action="store_true")
    p.add_argument("--landmark-days", type=float, default=30.0)
    p.add_argument("--chains", type=int, default=4)
    p.add_argument("--tune", type=int, default=1000)
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--target-accept", type=float, default=0.95)
    p.add_argument("--maxdepth", type=int, default=12)
    p.add_argument("--p0-hs", type=float, default=15.0)
    p.add_argument("--inter-prior-sd", type=float, default=0.10, help="Skeptical prior SD per Gene x RT interaction (default 0.10).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke_test:
        args.families = ["lognormal", "cox_ph"]
        args.chains, args.tune, args.draws, args.maxdepth = 2, 250, 250, 10

    analysis = PanCancerRadiationAnalysis(output_dir=args.output_dir, seed=args.seed)
    df, genes, _ = analysis.fetch_and_process(
        endpoint=args.endpoint,
        expr_mode=args.expr_mode,
        expr_path=args.expr_path,
        landmark_days=args.landmark_days,
        curative_rt_only=args.curative_rt_only,
    )
    analysis.run_eda(df)
    best_label, best_fam, best_rep, idatas, _, single_df = analysis.run_suite(
        df=df,
        genes=genes,
        representations=tuple(args.models),
        families=tuple(args.families),
        chains=args.chains,
        tune=args.tune,
        draws=args.draws,
        target_accept=args.target_accept,
        maxdepth=args.maxdepth,
        p0_hs=args.p0_hs,
        inter_prior_sd=args.inter_prior_sd,
    )
    diagnostics = analysis.run_diagnostics_and_reports(
        best_label, best_fam, best_rep, idatas, single_df, df, maxdepth=args.maxdepth
    )

    run_meta = {
        "endpoint": args.endpoint,
        "curative_rt_only": bool(args.curative_rt_only),
        "inter_prior_sd": float(args.inter_prior_sd),
        "n_patients": int(len(df)),
        "n_events": int(df["event"].sum()),
        "n_irradiated": int(df["radiation"].sum()),
        "n_cancer_types": int(df["type"].nunique()),
        "n_genes": int(len(genes)),
        "expr_mode": args.expr_mode,
        "models_tested": list(args.models),
        "families_tested": list(args.families),
        "selected_model": best_label,
        "selected_family": best_fam,
        "selected_representation": best_rep,
        "chains": args.chains, "tune": args.tune, "draws": args.draws,
        "smoke_test": args.smoke_test,
        "passed_strict_gates": diagnostics["passed_strict_gates"],
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(run_meta, indent=2))


if __name__ == "__main__":
    main()
