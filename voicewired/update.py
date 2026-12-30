"""`python main.py --update`: pull the latest code from GitHub into this checkout."""
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent


def _git(repo, *args):
    r = subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"git {args[0]} failed: {r.stderr.strip() or r.stdout.strip()}")
    return r.stdout.strip()


def update(repo=REPO, log=print, install=None):
    """Fast-forward to the newest pushed code. Returns True if anything changed."""
    if not (Path(repo) / ".git").exists():
        raise RuntimeError(f"{repo} is not a git clone, so there is nothing to pull. "
                           "Install with: git clone ... && pip install -e .")
    before = _git(repo, "rev-parse", "HEAD")
    _git(repo, "pull", "--ff-only", "--quiet")
    after = _git(repo, "rev-parse", "HEAD")
    if before == after:
        log("already up to date.")
        return False
    log("updated:\n" + _git(repo, "log", "--oneline", f"{before}..{after}"))
    if "pyproject.toml" in _git(repo, "diff", "--name-only", before, after).splitlines():
        log("dependencies changed, reinstalling...")
        (install or _pip_install)(repo)
    return True


def _pip_install(repo):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-e", str(repo)], check=True)
