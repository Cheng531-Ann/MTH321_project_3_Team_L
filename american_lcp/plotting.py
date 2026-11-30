"""Report figures, with diagnostics shown in their physical units."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _save(fig, path):
    """Save and close each figure, including when the output operation fails."""
    try:
        fig.tight_layout()
        fig.savefig(path, dpi=200)
    finally:
        plt.close(fig)


def _order_guide(ax, scales, errors, order, label):
    """Anchor a guide to the first positive, finite measured error."""
    scales, errors = np.asarray(scales), np.asarray(errors)
    valid = np.isfinite(errors) & (errors > 0.0) & (scales > 0.0)
    if np.count_nonzero(valid) < 2:
        return
    x, y = scales[valid], errors[valid]
    ax.loglog(x, y[0] * (x / x[0]) ** order, "--", lw=1, label=label)


def plot_european(res, path):
    fig, (ax, err_ax) = plt.subplots(2, 1, figsize=(6.4, 5.8), sharex=True,
                                   gridspec_kw={"height_ratios": (2, 1)})
    S = res["S"]
    ax.plot(S, res["V"], lw=2, label="numerical (obstacle-free)")
    ax.plot(S, res["exact"], ls="--", lw=1.5, label="closed-form European")
    ax.set_ylabel(r"$V$")
    ax.set_title("European benchmark")
    ax.legend()
    err_ax.plot(S, np.asarray(res["V"]) - res["exact"], lw=1.5)
    err_ax.axhline(0.0, color="gray", ls=":", lw=1)
    err_ax.set_xlabel(r"$S$")
    err_ax.set_ylabel("signed error")
    _save(fig, path)


def plot_spatial_refinement(rows, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    h = np.array([r["h"] for r in rows])
    e0 = np.array([r["e0"] for r in rows])
    ax.loglog(h, e0, "o-", label="spot error at $S_0$")
    ax.loglog(h, [r["e_smooth"] for r in rows], "s-", label="continuation-region max error")
    _order_guide(ax, h, e0, 2, r"$\mathcal{O}(h^2)$ guide")
    ax.set_xlabel(r"$h$")
    ax.set_ylabel("absolute error against computed reference")
    ax.set_title("Spatial refinement (fixed $\\Delta\\tau$)")
    ax.legend()
    ax.invert_xaxis()
    _save(fig, path)


def plot_temporal_refinement(results, path):
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for scheme, rows in results.items():
        dt = np.array([r["dt"] for r in rows])
        e0 = np.array([r["e0"] for r in rows])
        ax.loglog(dt, e0, "o-", label=scheme)
    for scheme, order in (("BE", 1), ("CN", 2)):
        if scheme in results:
            rows = results[scheme]
            _order_guide(ax, [r["dt"] for r in rows], [r["e0"] for r in rows], order,
                         fr"$\mathcal{{O}}(\Delta\tau^{order})$ guide")
    ax.set_xlabel(r"$\Delta\tau$")
    ax.set_ylabel("absolute error at $S_0$")
    ax.set_title("Temporal refinement (fixed $h$)")
    ax.legend()
    ax.invert_xaxis()
    _save(fig, path)


def plot_boundary(history, path):
    tau = np.array([entry["tau"] for entry in history])
    B = np.array([entry["B"] for entry in history])
    lo = np.array([entry["bracket"][0] for entry in history])
    hi = np.array([entry["bracket"][1] for entry in history])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.plot(tau, B, "-", lw=1.8, label=r"$B(\tau)$ estimate")
    ax.fill_between(tau, lo, hi, alpha=0.25, label="spatial bracket")
    ax.set_xlabel(r"$\tau$ (remaining maturity)")
    ax.set_ylabel(r"$B$")
    ax.set_title("Exercise boundary")
    ax.legend()
    _save(fig, path)


def plot_stress_cn(stress, path):
    """Show prices and normalized discrete gamma around the supplied strike."""
    K = stress["market"]["K"]
    fig, (ax, gamma_ax) = plt.subplots(2, 1, figsize=(6.4, 6.0), sharex=True)
    for label in ("CN no start-up", "CN + Rannacher", "TRBDF2 (no start-up)"):
        if label not in stress:
            continue
        result = stress[label]
        S, V = np.asarray(result["S"]), np.asarray(result["V"])
        mask = (S >= 0.8 * K) & (S <= 1.2 * K)
        display_label = "TR-BDF2" if label.startswith("TRBDF2") else label
        line, = ax.plot(S[mask], V[mask], label=display_label)
        h = float(S[1] - S[0])
        gamma = np.diff(V, 2) / h**2
        gamma_mask = (S[1:-1] >= 0.8 * K) & (S[1:-1] <= 1.2 * K)
        gamma_ax.plot(S[1:-1][gamma_mask], gamma[gamma_mask], color=line.get_color())
    ax.set_ylabel(r"$V$")
    ax.set_title("Near-expiry ATM: startup and convexity")
    ax.legend(fontsize=8)
    gamma_ax.axhline(0.0, color="gray", ls=":", lw=1)
    for panel in (ax, gamma_ax):
        panel.axvline(K, color="gray", ls=":", lw=1)
    gamma_ax.set_xlabel(r"$S$")
    gamma_ax.set_ylabel(r"discrete $\Gamma=\Delta^2 V/h^2$")
    _save(fig, path)


def plot_value_profiles(S, V_by_tau, path):
    """V(S) at several remaining maturities."""
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for tau, V in V_by_tau:
        ax.plot(S, V, label=fr"$\tau={tau:.2f}$")
    ax.set_xlabel(r"$S$")
    ax.set_ylabel(r"$V$")
    ax.set_title("Value profiles")
    ax.legend(fontsize=8)
    _save(fig, path)


def plot_peclet(rows, threshold, path):
    """Inspect both off-diagonal signs; Pe=2 marks the central sign limit."""
    pe = np.array([r["Pe_max"] for r in rows])
    central = np.array([r["central_max_offdiag"] for r in rows])
    fitted = np.array([r["fitted_max_offdiag"] for r in rows])
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    draw = ax.semilogx if np.all(pe > 0.0) else ax.plot
    draw(pe, central, "o-", label="central differencing")
    draw(pe, fitted, "s-", label="exponential fitting")
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.axvline(2.0, color="gray", ls="--", lw=1)
    ax.annotate(
        r"Pe = 2, $\sigma_*=\sqrt{|r-q|}=$" + f"{threshold:.3f}",
        xy=(2.0, 0.96), xycoords=("data", "axes fraction"),
        xytext=(5, 0), textcoords="offset points", va="top", fontsize=8,
    )
    ax.set_xlabel("maximum absolute cell Peclet number")
    ax.set_ylabel("maximum spatial off-diagonal coefficient")
    ax.set_title("Convection-diffusion: spatial sign condition")
    ax.legend(loc="lower right")
    _save(fig, path)
