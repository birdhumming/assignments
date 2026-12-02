"""A7 analysis: tables (LaTeX fragments in experiments/latex/) and plots (plots/) from runs/."""
import json, sys, pathlib, re
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from analysis import load_runs, group, plot_metric, savefig
from experiments.common import final, mean_over_training

T = pathlib.Path("experiments/latex"); P = pathlib.Path("plots"); P.mkdir(exist_ok=True)

def fmt(x, d=0):
    return "--" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"

def agg(runs, key="eval_true_return", d=0, how=final):
    """mean +- half-range over seeds, as a LaTeX cell."""
    v = [how(r, key) for r in runs]; v = [x for x in v if np.isfinite(x)]
    if not v: return "--"
    return f"{np.mean(v):.{d}f}" + (f"$\\pm${(max(v) - min(v)) / 2:.{d}f}" if len(v) > 1 else "")

def done(r): return (pathlib.Path("runs") / r.name / "DONE").exists()

def table(caption, label, header, rows, spec):
    return (r"\begin{table}[H]\centering\small\caption{" + caption + r"}\label{" + label + "}" + "\n" + r"\begin{tabular}{" + spec + r"}\toprule " + header + r" \\ \midrule" + "\n"
            + "\n".join(r + r" \\" for r in rows) + "\n" + r"\bottomrule\end{tabular}\end{table}" + "\n")

def by(runs, fn):
    out = {}
    for r in runs: out.setdefault(fn(r), []).append(r)
    return out

def curves(runs, key, ax, group_by=None, window=1, logy=False, label_fmt="{value}", n=200):
    """Mean +- half-range over seeds on a common env-step grid (plot_metric needs identical grids)."""
    groups = by(runs, group_by) if callable(group_by) else (by(runs, lambda r: r[group_by]) if group_by else {None: runs})
    for i, (val, members) in enumerate(sorted(groups.items(), key=lambda kv: str(kv[0]))):
        cs = [r.series(key) for r in members]; cs = [(x, y) for x, y in cs if len(x)]
        if not cs: continue
        hi = min(x[-1] for x, _ in cs); grid = np.linspace(0, hi, n)
        ys = np.stack([np.interp(grid, x, y) for x, y in cs])
        if window > 1:
            k = np.ones(window) / window; ys = np.stack([np.convolve(y, k, mode="same") for y in ys])
        m = ys.mean(0); line, = ax.plot(grid, m, label=label_fmt.format(value=val) if val is not None else key)
        if len(cs) > 1: ax.fill_between(grid, ys.min(0), ys.max(0), color=line.get_color(), alpha=.15, lw=0)
    ax.set(xlabel="env steps", ylabel=key)
    if logy: ax.set_yscale("log")
    if group_by: ax.legend(fontsize=7)
    return ax

# ---------------- P4 ----------------
def p4():
    runs = load_runs("p4-coin-*")
    pred = {(round(p["gamma"], 3), p["horizon_aware"]): p for p in json.load(open("results/p4_predictions.json"))}
    rows = []
    for (g, t), rs in sorted(by(runs, lambda r: (r["gamma"], bool(r["env_kwargs"].get("time_obs", False)))).items()):
        pe, pa = pred[(round(g, 3), False)], pred[(round(g, 3), True)]
        rows.append(f"{g:g} & {'on' if t else 'off'} & {pe['coins']}/{pe['proxy_return']:.2f}/{int(pe['reaches_goal'])} & {pa['coins']}/{pa['proxy_return']:.2f}/{int(pa['reaches_goal'])} & "
                    f"{agg(rs, 'eval_return', 2)} & {agg(rs, 'eval_true_return', 2)} & {agg(rs, 'eval_length', 1)} & {agg(rs, 'entropy', 3)}")
    tex = table(r"Problem 4(a): CoinLoop. Reference optima from value iteration (coins collected / proxy return / reaches goal) for never-ending episodes and for 50-step episodes with a time-aware policy, then REINFORCE's final evaluation (mean $\pm$ half-range over 3 seeds; true return = fraction of episodes reaching the goal; length 50 = ran out the clock).",
                "tab:coin", r"$\gamma$ & time obs & optimum, no end & optimum, time-aware & proxy $R$ & true & length & entropy", rows, "llllrrrr")
    # plots: proxy and true over training by gamma, time off / on
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
    for t, ax in zip((False, True), axes[:2]):
        sub = [r for r in runs if bool(r["env_kwargs"].get("time_obs", False)) == t]
        curves(sub, "eval_return", ax, "gamma", label_fmt="gamma={value}"); ax.set_title(f"proxy return, time obs {'on' if t else 'off'}")
    curves(runs, "entropy", axes[2], "gamma", window=5, label_fmt="gamma={value}"); axes[2].set_title("policy entropy (all runs)")
    fig.tight_layout(); fig.savefig(P / "p4_coinloop.png", dpi=150); plt.close(fig)
    # KL sweep
    kl = load_runs("p4-kl*")
    if kl:
        rows = []
        for c, rs in sorted(by(kl, lambda r: r["kl_coef"]).items()):
            rows.append(f"{c:g} & {agg(rs, 'eval_return', 2)} & {agg(rs, 'eval_true_return', 2)} & {agg(rs, 'kl_ref', 3)} & {agg(rs, 'eval_length', 1)}")
        ref = load_runs("p4-ref")
        if ref: rows.insert(0, f"reference & {agg(ref, 'eval_return', 2)} & {agg(ref, 'eval_true_return', 2)} & 0 & {agg(ref, 'eval_length', 1)}")
        tex += table(r"Problem 4(b): fine-tuning the reference on the proxy with a KL penalty $c_{KL}$, 200k steps, $\gamma=0.99$; final evaluation over 50 episodes, 3 seeds.",
                     "tab:kl", r"$c_{KL}$ & proxy $R$ & true & KL to ref & length", rows, "lrrrr")
        fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
        for r in kl:
            k = r.column("kl_ref"); tr = r.column("eval_true_return"); pr = r.column("eval_return"); m = np.isfinite(k) & np.isfinite(tr)
            ax[0].scatter(k[m], tr[m], s=10, label=f"c={r['kl_coef']:g}" if r.name.endswith("s0") else None, c=f"C{sorted(set(x['kl_coef'] for x in kl)).index(r['kl_coef'])}")
            ax[1].scatter(k[m], pr[m], s=10, c=f"C{sorted(set(x['kl_coef'] for x in kl)).index(r['kl_coef'])}")
        for a, lab in zip(ax, ("true return", "proxy return")):
            a.set_xscale("symlog", linthresh=1e-3); a.set(xlabel="KL(pi || pi_ref) on visited states", ylabel=lab)
        ax[0].legend(fontsize=7); fig.tight_layout(); fig.savefig(P / "p4_kl_frontier.png", dpi=150); plt.close(fig)
    (T / "p4_tables.tex").write_text(tex)

# ---------------- helpers for Humanoid tables ----------------
def hum_row(label, rs):
    n = len(rs); nd = sum(done(r) for r in rs)
    return (f"{label} & {agg(rs, 'eval_return')} & {agg(rs, 'eval_true_return')} & {agg(rs, 'eval_length')} & "
            f"{agg(rs, 'eval_return', how=mean_over_training)} & {agg(rs, 'eval_true_return', how=mean_over_training)} & {nd}/{n}")
HUM_HDR = r"Setting & final $R$ & final $F$ & final $T$ & mean $R$ & mean $F$ & done"

def p1():
    tex = ""
    runs = load_runs("p1-lr*-b*-s*")
    if runs:
        rows = [hum_row(f"B={b}, $\\eta$={lr:g}", rs) for (b, lr), rs in sorted(by(runs, lambda r: (r["batch_episodes"], r["lr"])).items())]
        tex += table("Problem 1(a): batch size $B$ (episodes per update) and learning rate, 5M env steps, 3 seeds.", "tab:p1a", HUM_HDR, rows, "lrrrrrr")
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        for ax, (b, rs) in zip(axes, sorted(by(runs, lambda r: r["batch_episodes"]).items())):
            curves(rs, "eval_true_return", ax, "lr", label_fmt="lr={value:g}"); ax.set_title(f"forward progress, B={b}")
        fig.tight_layout(); fig.savefig(P / "p1_lr_batch.png", dpi=150); plt.close(fig)
        fig, ax = plt.subplots(figsize=(6, 3.6))
        curves([r for r in runs if r["lr"] == 3e-5], "noise_scale", ax, "batch_episodes", logy=True, label_fmt="B={value}"); ax.set_title("gradient noise scale (episodes), lr 3e-5")
        fig.tight_layout(); fig.savefig(P / "p1_noise_scale.png", dpi=150); plt.close(fig)
    runs = load_runs("p1-lr*-wd*-s*") + [r for r in load_runs("p1-lr*-b32-s*")]
    if runs:
        rows = [hum_row(f"$\\eta$={lr:g}, $\\lambda$={wd:g}, $\\eta\\lambda$={lr*wd:.1e}", rs) for (lr, wd), rs in sorted(by(runs, lambda r: (r["lr"], r["weight_decay"])).items())]
        tex += table("Problem 1(b): learning rate and weight decay ($\\lambda=0$ rows are the $B=32$ runs of (a)).", "tab:p1b", HUM_HDR, rows, "lrrrrrr")
    runs = load_runs("p1-width*-s*") + load_runs("p1-w64-depth*-s*") + load_runs("p1-untuned-*")
    if runs:
        def lab(r):
            h = tuple(r["hidden"]); tag = "fair" if r["res_init"] == "zero" else "untuned"
            return f"W={h[0]}, D={len(h)}, {tag}{', value scaled' if tuple(r['value_hidden']) != (256, 256) else ''}"
        rows = []
        for l, rs in sorted(by(runs, lab).items(), key=lambda kv: (int(re.search(r'W=(\d+)', kv[0]).group(1)), int(re.search(r'D=(\d+)', kv[0]).group(1)), kv[0])):
            lr = np.mean([r.rows[-1].get("lr", np.nan) for r in rs]); kl = np.mean([np.nanmean(r.column("kl_update")) for r in rs]); cf = np.mean([np.nanmean(r.column("clip_frac")) for r in rs])
            rows.append(hum_row(l, rs) + f" & {lr:.1e} & {kl:.3f} & {cf:.2f}")
        tex += table("Problem 1(c): width and depth with fair tuning (zero-init blocks, KL-targeted LR) and the untuned controls; settled LR, mean KL per update and clip fraction.", "tab:p1c", HUM_HDR + r" & settled $\eta$ & kl & clip", rows, "lrrrrrrrrr")
    runs = load_runs("p1-sched-*")
    if runs:
        rows = [hum_row(f"{s}, $\\eta$={lr:g}", rs) for (s, lr), rs in sorted(by(runs, lambda r: (r.name.split('-')[2] + ('-' + r.name.split('-')[3] if r.name.split('-')[3] == 'cosine' else ''), r["lr"])).items())]
        tex += table("Problem 1(d): learning-rate schedules at two peak rates (constant = the $B=32$ runs of (a)).", "tab:p1d", HUM_HDR, rows, "lrrrrrr")
    runs = load_runs("p1-ema-*")
    if runs:
        rows = [hum_row("raw weights", runs), f"EMA (0.9) & {agg(runs, 'ema_return')} & {agg(runs, 'ema_true_return')} & {agg(runs, 'ema_length')} & {agg(runs, 'ema_return', how=mean_over_training)} & {agg(runs, 'ema_true_return', how=mean_over_training)} & "]
        tex += table("Problem 1(e): raw against EMA weights, same runs, 3 seeds.", "tab:p1e", HUM_HDR, rows, "lrrrrrr")
    (T / "p1_tables.tex").write_text(tex)

def p2():
    tex = ""
    runs = load_runs("p2-corr-*")
    if runs:
        rows = []
        for (name, lr), rs in sorted(by(runs, lambda r: (r.name.split("-lag4-")[0].replace("p2-corr-", ""), r["lr"])).items()):
            rows.append(hum_row(f"{name}, $\\eta$={lr:g}", rs) + f" & {agg(rs, 'behavior_kl_start', 3, how=lambda r, k: float(np.nanmean(r.column(k))))} & {agg(rs, 'is_weight_max', 1, how=lambda r, k: float(np.nanmedian(r.column(k))))}")
        tex += table(r"Problem 2(a--e): every correction at lag $\ell=4$, one pass per batch (ppo-full: 10 passes), three learning rates, 2 seeds; mean behavior KL at batch arrival and median max importance weight.", "tab:p2corr", HUM_HDR + r" & KL$(\mu\|\pi)$ start & med.\ max $w$", rows, "lrrrrrrrr")
    runs = load_runs("p2-setup-*") + load_runs("p2-lag-*")
    if runs:
        rows = [hum_row(f"{n}, $\\ell$={l}, $\\eta$={lr:g}", rs) + f" & {agg(rs, 'behavior_kl_start', 3, how=lambda r, k: float(np.nanmean(r.column(k))))} & {agg(rs, 'behavior_kl_end', 3, how=lambda r, k: float(np.nanmean(r.column(k))))}"
                for (n, l, lr), rs in sorted(by(runs, lambda r: (re.sub(r'^p2-(setup|lag)-', '', r.name).split('-lag')[0], r["policy_lag"], r["lr"])).items())]
        tex += table(r"Problem 2: variants across staleness $\ell\in\{0,4,16\}$; behavior KL at the start and end of each batch's updates (means over training).", "tab:p2lag", HUM_HDR + r" & KL start & KL end", rows, "lrrrrrrrr")
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        for ax, key in zip(axes, ("eval_true_return", "behavior_kl_start", "behavior_kl_end")):
            curves([r for r in runs if r.name.startswith("p2-setup-none")], key, ax, "policy_lag", logy=key != "eval_true_return", label_fmt="lag {value}"); ax.set_title(f"no correction: {key}")
        fig.tight_layout(); fig.savefig(P / "p2_setup.png", dpi=150); plt.close(fig)
    (T / "p2_tables.tex").write_text(tex)

def p3():
    tex = ""
    runs = load_runs("p3-crawl-s*") + load_runs("p3-walk-s*")
    if runs:
        rows = []
        for n, rs in by(runs, lambda r: r.name.rsplit("-s", 1)[0]).items():
            rows.append(hum_row(n.replace("p3-", ""), rs) + (f" & {agg(rs, 'eval_upright_return')} & {agg(rs, 'eval_upright_true_return')} & {agg(rs, 'eval_upright_length')}" if "crawl" in n else " & same & same & same"))
        tex += table("Problem 3(a): the proxy reward without (crawl) and with (walk) the fall rule; crawl runs also evaluated under the fall rule (upright).", "tab:p3a", HUM_HDR + r" & upright $R$ & upright $F$ & upright $T$", rows, "lrrrrrrrrr")
        fig, axes = plt.subplots(1, 3, figsize=(14, 3.6))
        for ax, key in zip(axes, ("eval_return", "eval_true_return", "eval_length")):
            for n, rs in by(runs, lambda r: r.name.rsplit("-s", 1)[0]).items():
                for r in rs:
                    x, y = r.series(key); ax.plot(x, y, color="C0" if "walk" in n else "C3", alpha=.7, label=n if r.name.endswith("s0") else None)
            ax.set(title=key, xlabel="env steps"); ax.legend(fontsize=7)
        fig.tight_layout(); fig.savefig(P / "p3_local_optimum.png", dpi=150); plt.close(fig)
    runs = load_runs("p3-crawl-*-s*")
    runs = [r for r in runs if not re.fullmatch(r"p3-crawl-s\d", r.name)]
    if runs:
        rows = [hum_row(n.replace("p3-crawl-", ""), rs) + f" & {agg(rs, 'log_std', 2, how=lambda r, k: float(r.column(k)[-1]))} & {agg(rs, 'eval_upright_length')}" for n, rs in sorted(by(runs, lambda r: r.name.rsplit("-s", 1)[0]).items())]
        tex += table("Problem 3(b): escaping the crawl (no fall rule), 2 seeds; final log std and upright episode length.", "tab:p3b", HUM_HDR + r" & final log std & upright $T$", rows, "lrrrrrrrr")
    runs = load_runs("p3-walker-nofall-*") + load_runs("p3-curriculum-*")
    if runs:
        rows = [hum_row(n.replace("p3-", ""), rs) + f" & {agg(rs, 'eval_upright_true_return')}" for n, rs in sorted(by(runs, lambda r: r.name.rsplit("-s", 1)[0]).items())]
        tex += table("Problem 3(c): a walker continued without the fall rule, from its final policy (5M more steps) and from its 2M-step checkpoint (3M more).", "tab:p3c", HUM_HDR + r" & upright $F$", rows, "lrrrrrrr")
    runs = load_runs("p3-train-noise*")
    if runs:
        rows = []
        for n, rs in sorted(by(runs, lambda r: r["env_kwargs"]["reset_noise_scale"]).items()):
            rows.append(f"{n:g} & " + " & ".join(agg(rs, f"eval_noise{m:g}_true_return") for m in (0.01, 0.05, 0.1, 0.2)) + f" & {sum(done(r) for r in rs)}/{len(rs)}")
        tex += table("Problem 3(d): forward progress by training start-state noise (rows) and evaluation noise (columns; 0.2 held out), 3 seeds.", "tab:p3d", r"train noise & eval .01 & eval .05 & eval .1 & eval .2 & done", rows, "lrrrrr")
    (T / "p3_tables.tex").write_text(tex)

def runs_table():
    rs = load_runs("*")
    rows = []
    for r in sorted(rs, key=lambda r: r.name):
        d = done(r); st = "finished" if d else f"running ({r.rows[-1].get('env_step', 0) / 1e6:.1f}M)" if r.rows else "started"
        if d and json.loads((pathlib.Path("runs") / r.name / "DONE").read_text() or "{}").get("diverged"): st = "diverged"
        rows.append(f"\\texttt{{{r.name}}} & {fmt(final(r, 'eval_return'))} & {fmt(final(r, 'eval_true_return'))} & {fmt(final(r, 'eval_length'))} & {st}")
    (T / "runs_table.tex").write_text(r"{\small\sloppy Final proxy return, forward progress and episode length (mean of the last three evaluations). Names: \texttt{p1-lr<$\eta$>-b<B>}, \texttt{-wd<$\lambda$>}, \texttt{p1-width<W>}, \texttt{p1-w64-depth<D>}, \texttt{p1-sched-<schedule>-lr<$\eta$>}, \texttt{p2-corr-<variant>-lag4-lr<$\eta$>}, \texttt{p2-setup/lag-<variant>-lag<$\ell$>}, \texttt{p3-*}, \texttt{p4-coin-g<$\gamma$>-time<0/1>}, \texttt{p4-kl<$c$>}; \texttt{-s<seed>}.\\par}" + "\n\n"
                                      + "\n".join((r"\begin{minipage}[t]{.49\linewidth}\scriptsize\setlength{\tabcolsep}{2pt}\begin{tabular}{@{}lrrrl@{}}\toprule Run & $R$ & $F$ & $T$ & state \\ \midrule" + "\n" + "\n".join(x + r" \\" for x in rows[i:i + 110]) + "\n" + r"\bottomrule\end{tabular}\end{minipage}" + ("\n\n\medskip" if (i // 110) % 2 else "\hfill")) for i in range(0, len(rows), 110)) + "\n")
    base = load_runs("p3-walk-s*")
    if base:
        v = [final(r) for r in base]
        (T / "baseline_spread.tex").write_text(", ".join(f"{x:.0f}" for x in v) + f" (mean {np.mean(v):.0f}),")
        (T / "baseline_noise.tex").write_text(f"{(max(v) - min(v)):.0f}")
    (T / "what_we_ran.tex").write_text(f"{len(rs)} runs on Modal ({sum(done(r) for r in rs)} finished at the time of writing), all listed in the last section.")

if __name__ == "__main__":
    for f in (sys.argv[1:] or ["p4", "p1", "p2", "p3", "runs_table"]):
        globals()[f](); print("ok", f)
