"""Copy every run's small files (config.json, metrics.jsonl, summary.json, DONE) from the Modal Volume
into runs/ in one remote call (a tar built inside a container), instead of one CLI call per file.
    uv run python -m experiments.fetch_all"""
import io, tarfile, modal
from modal_launch import app, image, volume, REMOTE_RUNS, MODAL_ENVIRONMENT
from utils import runs_dir

@app.function(image=image, volumes={str(REMOTE_RUNS): volume}, timeout=1800, cpu=2.0)
def pack():
    import os
    volume.reload()
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name in sorted(os.listdir(REMOTE_RUNS)):
            for f in ("config.json", "metrics.jsonl", "summary.json", "DONE"):
                p = REMOTE_RUNS / name / f
                if p.exists():
                    tar.add(str(p), arcname=f"{name}/{f}")
    return buf.getvalue()

if __name__ == "__main__":
    with modal.enable_output(), app.run(environment_name=MODAL_ENVIRONMENT):
        data = pack.remote()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(runs_dir())
        names = {m.name.split("/")[0] for m in tar.getmembers()}
    done = sum((runs_dir() / n / "DONE").exists() for n in names)
    print(f"{len(names)} runs copied, {done} DONE, {len(data)/1e6:.1f} MB")
