from __future__ import annotations

import inspect
from pathlib import Path

import arviz as az
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr


def move_var_to_group(
    idata, var_name: str, group_name: str, new_var_name: str = "y"
) -> None:
    if var_name not in idata.posterior:
        return
    ds = xr.Dataset({new_var_name: idata.posterior[var_name]})
    if hasattr(idata, "add_groups"):
        idata.add_groups(**{group_name: ds})
        idata.posterior = idata.posterior.drop_vars(var_name)
    else:
        idata[group_name] = ds
        idata["posterior"] = idata["posterior"].to_dataset().drop_vars(var_name)


def extract_metric_arrays(res) -> list[np.ndarray]:
    if isinstance(res, xr.DataTree):
        node = res["posterior"] if "posterior" in res else res
        ds = node.to_dataset()
    else:
        ds = res
    return [np.asarray(da.values) for da in ds.data_vars.values()]


def compute_loo(
    idata, var_name: str = "y", pointwise: bool = True
) -> tuple[float, float, float, int]:
    loo = az.loo(idata, var_name=var_name, pointwise=pointwise)
    elpd = float(getattr(loo, "elpd_loo", getattr(loo, "elpd")))
    p_eff = float(getattr(loo, "p_loo", getattr(loo, "p")))
    se = float(loo.se)
    n_high_k = 0
    if pointwise and getattr(loo, "pareto_k", None) is not None:
        n_high_k = int((np.asarray(loo.pareto_k.values) > 0.7).sum())
    return elpd, se, p_eff, n_high_k


def compare_models(idatas: dict, var_name: str = "y") -> pd.DataFrame:
    valid = {}
    for name, obj in idatas.items():
        if hasattr(obj, "elpd") or hasattr(obj, "elpd_loo"):
            valid[name] = obj
        else:
            try:
                valid[name] = az.loo(obj, var_name=var_name, pointwise=True)
            except Exception as exc:
                print(f"[WARN] Skipping {name} from PSIS-LOO comparison ({exc})")
    if not valid:
        raise RuntimeError("No valid models available for PSIS-LOO comparison.")
    if len(valid) == 1:
        fam, loo = next(iter(valid.items()))
        elpd = float(getattr(loo, "elpd_loo", getattr(loo, "elpd")))
        p_eff = float(getattr(loo, "p_loo", getattr(loo, "p")))
        return pd.DataFrame(
            [{"rank": 0, "elpd_loo": elpd, "p_loo": p_eff, "elpd_diff": 0.0, "weight": 1.0, "se": float(loo.se), "dse": 0.0}],
            index=[fam],
        )
    sig = inspect.signature(az.compare).parameters
    kwargs = {}
    if "ic" in sig:
        kwargs["ic"] = "loo"
    if "round_to" in sig:
        kwargs["round_to"] = None
    comp = az.compare(valid, **kwargs).rename(columns={"elpd": "elpd_loo", "p": "p_loo"})
    for col in ("rank", "elpd_loo", "p_loo", "elpd_diff", "weight", "se", "dse"):
        if col in comp.columns:
            comp[col] = pd.to_numeric(comp[col], errors="coerce")
    return comp


def compute_bfmi(idata) -> list[float]:
    if not (hasattr(idata, "sample_stats") and "energy" in idata.sample_stats):
        return []
    vals = az.bfmi(idata)
    if isinstance(vals, xr.DataArray):
        arr = vals.to_numpy()
    elif isinstance(vals, (xr.Dataset, xr.DataTree)):
        arr = np.concatenate([a.ravel() for a in extract_metric_arrays(vals)])
    else:
        arr = np.asarray(vals)
    return [float(x) for x in arr.ravel()]


def summary_95(idata, var_names: list[str]) -> pd.DataFrame:
    sig = inspect.signature(az.summary).parameters
    if "ci_prob" in sig:
        kwargs = {"ci_prob": 0.95, "ci_kind": "eti"}
        if "round_to" in sig:
            kwargs["round_to"] = None
        df = az.summary(idata, var_names=var_names, **kwargs)
    else:
        df = az.summary(idata, var_names=var_names, hdi_prob=0.95)
    rename_map = {}
    for col in df.columns:
        if col in {"hdi_2.5%", "eti95_lb", "hdi95_lb"} or col.endswith("_lb"):
            rename_map[col] = "ci_2.5%"
        elif col in {"hdi_97.5%", "eti95_ub", "hdi95_ub"} or col.endswith("_ub"):
            rename_map[col] = "ci_97.5%"
    df = df.rename(columns=rename_map)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def save_az_plot(plot_obj, path: Path) -> None:
    if hasattr(plot_obj, "savefig"):
        try:
            plot_obj.savefig(str(path), dpi=150)
        except TypeError:
            plot_obj.savefig(str(path))
    elif hasattr(plot_obj, "viz") and "figure" in plot_obj.viz:
        fig = plot_obj.viz["figure"].item()
        fig.savefig(str(path), dpi=150, bbox_inches="tight")
    else:
        plt.gcf().savefig(str(path), dpi=150, bbox_inches="tight")
    plt.close("all")


def save_chain_trace_plot(
    items: list[tuple[str, np.ndarray, float, float]], title: str, path: Path
) -> None:
    """Publication-grade MCMC mixing figure: overlaid per-chain KDEs (left) + chain traces (right)."""
    from scipy.stats import gaussian_kde

    n = len(items)
    if n == 0:
        return
    palette = ["#1f77b4", "#d62728", "#2ca02c", "#9467bd", "#ff7f0e", "#17becf", "#8c564b", "#e377c2"]
    fig, axes = plt.subplots(n, 2, figsize=(13, 2.35 * n), gridspec_kw={"width_ratios": [1.0, 2.2]}, dpi=120)
    if n == 1:
        axes = np.array([axes])

    for i, (label, arr, rhat_v, ess_v) in enumerate(items):
        ax_kde, ax_tr = axes[i, 0], axes[i, 1]
        n_chains, n_draws = arr.shape
        x_lo, x_hi = float(np.percentile(arr, 0.5)), float(np.percentile(arr, 99.5))
        pad = max((x_hi - x_lo) * 0.15, 1e-4)
        grid = np.linspace(x_lo - pad, x_hi + pad, 200)
        iters = np.arange(1, n_draws + 1)

        for c in range(n_chains):
            ch = arr[c]
            col = palette[c % len(palette)]
            ax_tr.plot(iters, ch, color=col, alpha=0.65, lw=0.85, label=f"Chain {c+1}" if i == 0 else "")
            if np.std(ch) > 1e-8:
                kde = gaussian_kde(ch)
                ax_kde.plot(grid, kde(grid), color=col, lw=1.6, alpha=0.85)
        ax_kde.set_ylabel(label, fontsize=8.5, fontweight="bold")
        ax_kde.set_yticks([])
        ax_kde.grid(alpha=0.2)
        ax_tr.set_title(f"{label}   (R-hat = {rhat_v:.4f}, Bulk-ESS = {ess_v:.0f})", fontsize=9.2, fontweight="bold")
        ax_tr.grid(alpha=0.2)
        if i == 0:
            ax_tr.legend(loc="upper right", ncol=min(n_chains, 4), fontsize=7.8, frameon=True)
        if i == n - 1:
            ax_kde.set_xlabel("Posterior Value", fontsize=9)
            ax_tr.set_xlabel("Post-Warmup Draw", fontsize=9)

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.002)
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
