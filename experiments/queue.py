"""A7 prioritized run queue. One detached Modal app per stage; list order = priority.

    uv run python -m experiments.queue dry [stage]      # print names
    uv run python -m experiments.queue launch <stage>   # spawn a stage (A, B, C, D) detached
    uv run python -m experiments.queue fetch            # copy finished runs' metrics into runs/
    uv run python -m experiments.queue status           # count finished / running

Stage A: everything with no dependencies, in priority order. Stage B: runs that
read checkpoints from stage A (forks, continuations, KL sweep). CoinLoop runs are
minutes each and go first so Problem 4 is answered early.
"""
import sys, json, subprocess
from dataclasses import replace
from experiments.common import DEFAULT, fair, grid
from experiments import p1_pretraining_intuitions as p1, p2_off_policy as p2, p3_exploration as p3, p4_reward_hacking as p4

S3, S2 = range(3), range(2)

def dedupe(configs):
    seen, out = set(), []
    for c in configs:
        if c.name() not in seen:
            seen.add(c.name()); out.append(c)
    return out

# --- Stage A -----------------------------------------------------------------
A = []
A += p4.coinloop(seeds=S3) + [p4.REFERENCE]                          # P4(a) + the reference for (b)
A += p3.local_optimum_runs(S3)                                       # P3(a): default agent (walk) with checkpoints, crawl
A += p1.lr_batch_grid(S3)                                            # P1(a) 27
A += p2.correction_runs(S2, lag=4)                                   # P2(a-e) at lag 4, 3 LRs, 2 seeds: 42
A += p3.escape_runs(S2)                                              # P3(b) 14
A += p3.coverage_runs(S3)                                            # P3(d) 9
A += [c for c in p1.lr_wd_grid(S2) if c.weight_decay in (0.01, 0.1, 0.3)]   # P1(b) 18 (wd 0 from P1(a))
A += p1.width_runs(seeds=S2) + p1.width_runs(widths=(1024,), seeds=S2, scale_value=True)   # P1(c) 10
A += p1.depth_runs(depths=(2, 4, 8), seeds=S2) + p1.untuned_size_controls(S2)             # P1(c) 10
A += [c for c in p1.schedules(S2) if c.lr_schedule != "constant"]    # P1(d) 16 (constant = P1(a) runs)
A += [replace(p1.BASE, run_name=f"p1-ema-s{s}", seed=s, ema_decay=0.9) for s in S3]       # P1(e) 3
A += [replace(p1.BASE, run_name="p1-parent", seed=0, save_checkpoints=(1_000_000, 2_500_000))]
A += p2.setup_runs(S3)                                               # P2(a,b) none/is at lags 0,4,16: 18
A = dedupe(A)

# --- Stage B (depends on A) ----------------------------------------------------
def stage_b(best_lr=None):
    B = p4.kl_sweep(seeds=S3)[1:]                                    # P4(b) 18, needs p4-ref
    B += p3.continuation_runs(S3)                                    # P3(c) 6, needs p3-walk
    B += [replace(p1.BASE, run_name=f"p1-fork{k}-d{d}", init_from=f"p1-parent/pi_{k}.pt", data_seed=100 + d,
                  total_env_steps=p1.BASE.total_env_steps - k) for k in (1_000_000, 2_500_000) for d in range(2)]
    if best_lr:                                                       # P2(c-e) lags 0 and 16 at tuned LRs
        B += [c for c in p2.lag_runs(best_lr, S2) if c.policy_lag != 4]
    return dedupe(B)

STAGES = {"A": lambda: A, "B1": lambda: p4.kl_sweep(seeds=S3)[1:], "B": lambda: stage_b(json.load(open("results/p2_best_lr.json")) if __import__("os").path.exists("results/p2_best_lr.json") else None)}

def status():
    from utils import runs_dir
    out = subprocess.run([sys.executable, "-m", "modal", "volume", "ls", "volume-rl-alchemy", "--env", "cs312-aleyang", "--json"],
                         capture_output=True, text=True).stdout
    names = [e["filename"].split("/")[-1] for e in json.loads(out)]
    done = [n for n in names if subprocess.run([sys.executable, "-m", "modal", "volume", "ls", "volume-rl-alchemy", n, "--env", "cs312-aleyang"],
                                                capture_output=True, text=True).stdout.count("DONE")]
    print(f"{len(names)} run dirs, {len(done)} DONE"); return names, done

if __name__ == "__main__":
    cmd = sys.argv[1] if sys.argv[1:] else "dry"
    if cmd == "dry":
        for st in (sys.argv[2:] or ["A", "B"]):
            cs = STAGES[st](); print(f"stage {st}: {len(cs)} runs, {sum(c.device != 'cpu' for c in cs)} on GPU")
            for c in cs: print("  ", c.name(), f"[{c.total_env_steps//1000}k]" if c.env_id != "Humanoid-v5" or c.total_env_steps != 5_000_000 else "")
    elif cmd == "launch":
        from launch import launch
        cs = STAGES[sys.argv[2]]()
        launch(cs, modal=True, detach=True)
    elif cmd == "status":
        status()
    elif cmd == "fetch":  # one recursive copy of the whole Volume (policies are small)
        subprocess.run([sys.executable, "-m", "modal", "volume", "get", "volume-rl-alchemy", "/", "runs/", "--env", "cs312-aleyang", "--force"], check=True)
        import pathlib; rs = [p for p in pathlib.Path("runs").iterdir() if p.is_dir()]
        print(f"{len(rs)} runs, {sum((p / 'DONE').exists() for p in rs)} DONE, {sum((p / 'metrics.jsonl').exists() for p in rs)} with metrics")
