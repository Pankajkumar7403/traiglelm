"""Which commit produced an artifact: recorded in eval runs and dataset manifests."""

from __future__ import annotations

import subprocess
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field


class GitError(RuntimeError):
    """The git commit of a directory could not be read."""


class CodeVersion(BaseModel):
    """The commit a run's code came from, and whether the working tree had local changes."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    git_sha: str = Field(pattern=r"^[0-9a-f]{40}$")
    dirty: bool


def read_code_version(repo: Path) -> CodeVersion:
    """The HEAD commit of `repo` and whether it has uncommitted changes. Raises `GitError`."""
    try:
        sha = _git(repo, "rev-parse", "HEAD").strip()
        dirty = bool(_git(repo, "status", "--porcelain").strip())
    except (OSError, subprocess.CalledProcessError) as err:
        raise GitError(f"{repo}: cannot read the git commit ({err})") from err
    return CodeVersion(git_sha=sha, dirty=dirty)


def _git(repo: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
    )
    return result.stdout
