from __future__ import annotations

import subprocess
from pathlib import Path

from tqdm import tqdm

from build_dataset.common.config import OFFICIAL_CVE_REPO_URL, PROJECT_ROOT
from build_dataset.common.errors import DatasetError

def run_git(repo: Path, *args: str, check: bool = True) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        ["git", "-C", str(repo), *args],
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if check and result.returncode:
        detail = result.stderr.strip() or result.stdout.strip()
        raise DatasetError(f"git {' '.join(args)} failed in {repo}: {detail}")
    return result

def ensure_repository_is_current(repo: Path) -> None:
    """Fetch the configured upstream and fast-forward the CVE repository."""
    with tqdm(
        total=5,
        desc="Updating CVE list",
        unit="step",
        dynamic_ncols=True,
    ) as progress:
        progress.set_postfix_str("validating checkout")
        if not repo.is_dir():
            raise DatasetError(f"CVE repository directory does not exist: {repo}")

        valid_repo = run_git(repo, "rev-parse", "--is-inside-work-tree", check=False)
        if valid_repo.returncode or valid_repo.stdout.strip() != "true":
            raise DatasetError(
                f"{repo} is not a working Git checkout. Point --cve-repo to a cloned "
                "cvelistV5 repository with an upstream remote."
            )
        progress.update()

        progress.set_postfix_str("checking upstream")
        upstream_result = run_git(
            repo, "rev-parse", "--abbrev-ref", "--symbolic-full-name", "@{u}", check=False
        )
        if upstream_result.returncode:
            raise DatasetError(
                f"The current branch in {repo} has no upstream branch configured; "
                "configure one before building the dataset."
            )
        progress.update()

        progress.set_postfix_str("fetching remote changes")
        run_git(repo, "fetch", "--quiet")
        progress.update()

        progress.set_postfix_str("comparing revisions")
        local = run_git(repo, "rev-parse", "HEAD").stdout.strip()
        upstream = run_git(repo, "rev-parse", "@{u}").stdout.strip()
        progress.update()
        if local == upstream:
            progress.set_postfix_str("already up to date")
            progress.update()
            print(f"CVE repository is up to date: {repo}")
            return

        local_is_ancestor = run_git(
            repo, "merge-base", "--is-ancestor", "HEAD", "@{u}", check=False
        )
        if local_is_ancestor.returncode == 0:
            progress.set_postfix_str("fast-forwarding checkout")
            run_git(repo, "pull", "--ff-only")
            progress.update()
            print(f"Updated CVE repository: {repo}")
            return

        upstream_is_ancestor = run_git(
            repo, "merge-base", "--is-ancestor", "@{u}", "HEAD", check=False
        )
        if upstream_is_ancestor.returncode == 0:
            progress.set_postfix_str("local checkout is ahead")
            progress.update()
            print(f"CVE repository already contains the latest upstream commit: {repo}")
            return

        raise DatasetError(
            f"The local branch in {repo} has diverged from its upstream. "
            "Resolve the checkout before building the dataset."
        )

def clone_official_cve_repo(target: Path) -> Path:
    """Ask before cloning the official CVE List into the requested location."""
    try:
        answer = input(
            f"No local cvelistV5 directory was found. Clone the official repository "
            f"into {target}? [y/N]: "
        )
    except EOFError as exc:
        raise DatasetError(
            "No local cvelistV5 directory was found and interactive input is unavailable. "
            "Run the command interactively or pass --cve-repo."
        ) from exc

    if answer.strip().lower() not in {"y", "yes"}:
        raise DatasetError("Repository cloning declined; stopping.")

    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise DatasetError(
            f"Cannot clone into {target} because it already exists and is not empty. "
            "Choose an empty destination with --cve-repo."
        )

    target.parent.mkdir(parents=True, exist_ok=True)
    print(f"Cloning official CVE List repository from {OFFICIAL_CVE_REPO_URL} ...")
    result = subprocess.run(
        ["git", "clone", OFFICIAL_CVE_REPO_URL, str(target)],
        check=False,
    )
    if result.returncode:
        raise DatasetError(f"git clone failed with exit code {result.returncode}.")
    if not (target / "cves").is_dir():
        raise DatasetError(f"Clone completed, but the expected directory is missing: {target / 'cves'}")
    return target

def find_local_cve_repo(repo_option: Path | None) -> Path:
    """Find a local CVE List V5-shaped directory without requiring Git metadata."""
    if repo_option is not None:
        candidates = [repo_option.expanduser().resolve()]
    else:
        bases = []
        for base in (PROJECT_ROOT, Path.cwd()):
            resolved_base = base.resolve()
            if resolved_base not in bases:
                bases.append(resolved_base)

        named_candidates = [base / "cvelistV5" for base in bases]
        direct_candidates = bases
        candidates = named_candidates + direct_candidates

    seen: set[Path] = set()
    for candidate in candidates:
        if candidate in seen:
            continue
        seen.add(candidate)
        if (candidate / "cves").is_dir():
            return candidate

    locations = ", ".join(str(path) for path in candidates)
    print(f"Could not find a local cvelistV5 directory. Searched: {locations}.")
    target = (
        repo_option.expanduser().resolve()
        if repo_option is not None
        else (PROJECT_ROOT / "cvelistV5").resolve()
    )
    return clone_official_cve_repo(target)
