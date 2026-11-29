"""
ReForge – Audit bundle generator (scripts/make_bundle.py).

Writes ../audit_bundle.txt (UTF-8) containing:
  - REFORGE_AUDIT.md
  - all handwritten backend and frontend source, tests, and configs
  - data JSON (backend/data/**/*.json)
  - frontend/package.json and backend/pyproject.toml
  - .env.example and .gitignore
  - real captured output + exit code of pytest -v, npm run build, npm run lint
  - with --include-latest-live: newest sanitized LIVE or MIXED transcript in
    backend/runs/ (if one exists) and its replay output

Excludes:
  - .env* (except .env.example)
  - .venv, node_modules, dist (build output), caches (__pycache__, .pytest_cache, *.egg-info)
  - lock files (package-lock.json), binaries (*.png, *.jpg, etc.), old bundles (*_bundle.txt)

Prints the list of included files and the bundle size.
Always writes the bundle even if a command fails, and exits non-zero if any command failed.

Usage (from backend/):
    python scripts/make_bundle.py [--include-latest-live]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

from reforge import ensure_utf8_stdio
from reforge.llm import redact_secret

EXCLUDED_DIRS = {
    ".venv",
    "venv",
    "node_modules",
    "dist",
    "__pycache__",
    ".pytest_cache",
    "runs",
    ".git",
}

ALLOWED_EXTS = {
    ".py",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".css",
    ".html",
    ".json",
    ".toml",
    ".md",
}

EXCLUDED_FILES = {
    "package-lock.json",
}


def _is_excluded(path: Path, repo_root: Path, include_holdout: bool = False) -> bool:
    rel = path.relative_to(repo_root)
    name = path.name
    if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in rel.parts):
        return True
    if not include_holdout and name == "intake_holdout.json":
        return True
    if name.startswith(".env") and name != ".env.example":
        return True
    if name in EXCLUDED_FILES or name.endswith("_bundle.txt"):
        return True
    if name in {".gitignore", ".env.example"}:
        return False
    return path.suffix.lower() not in ALLOWED_EXTS


def _run_cmd(cmd: list[str], cwd: Path, secret: str = "") -> tuple[int, str]:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        cmd,
        cwd=str(cwd),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        shell=(os.name == "nt" and cmd[0] == "npm"),
    )
    combined = proc.stdout
    if proc.stderr:
        combined += "\n[STDERR]\n" + proc.stderr
    if secret:
        combined = redact_secret(combined, secret)
    return proc.returncode, combined


def main() -> None:
    ensure_utf8_stdio()
    parser = argparse.ArgumentParser(description="ReForge audit bundle generator")
    parser.add_argument(
        "--include-latest-live",
        action="store_true",
        help="Include newest sanitized LIVE/MIXED transcript and its replay output",
    )
    parser.add_argument(
        "--include-holdout",
        action="store_true",
        help="Include backend/data/intake_holdout.json if present",
    )
    args = parser.parse_args()

    backend_dir = Path(__file__).resolve().parent.parent
    repo_root = backend_dir.parent
    frontend_dir = repo_root / "frontend"
    out_path = repo_root / "audit_bundle.txt"
    python_exe = sys.executable

    file_paths: list[Path] = []
    for p in sorted(repo_root.rglob("*")):
        if not p.is_file():
            continue
        if _is_excluded(p, repo_root, include_holdout=args.include_holdout):
            continue
        file_paths.append(p)

    sections: list[str] = []
    sections.append("=" * 80)
    sections.append("REFORGE - AUDIT BUNDLE")
    sections.append("=" * 80)
    sections.append("\nINCLUDED FILES:")
    for p in file_paths:
        sections.append(f"  - {p.relative_to(repo_root).as_posix()}")

    for p in file_paths:
        rel = p.relative_to(repo_root).as_posix()
        sections.append(f"\n{'─' * 80}\nFILE: {rel}\n{'─' * 80}")
        sections.append(p.read_text(encoding="utf-8"))

    commands: list[tuple[str, list[str], Path]] = [
        ("pytest -v", [python_exe, "-m", "pytest", "-v"], backend_dir),
        ("npm run build", ["npm", "run", "build"], frontend_dir),
        ("npm run lint", ["npm", "run", "lint"], frontend_dir),
    ]

    secret = os.environ.get("LLM_API_KEY", "")
    if args.include_latest_live:
        runs_dir = backend_dir / "runs"
        live_candidates = sorted(
            list(runs_dir.glob("*_live_*.json")) + list(runs_dir.glob("*_mixed_*.json")),
            key=lambda p: p.stat().st_mtime,
        )
        if live_candidates:
            latest = live_candidates[-1]
            scenario_prefix = latest.name.split("_")[0]
            scenario_file = backend_dir / "data" / "events" / f"{scenario_prefix}.json"
            sections.append(f"\n{'─' * 80}\nLATEST LIVE/MIXED TRANSCRIPT: {latest.name}\n{'─' * 80}")
            sections.append(redact_secret(latest.read_text(encoding="utf-8"), secret))
            if scenario_file.exists():
                commands.append((
                    f"python -m reforge.agents --scenario data/events/{scenario_file.name} --mode replay --transcript runs/{latest.name}",
                    [python_exe, "-m", "reforge.agents", "--scenario", f"data/events/{scenario_file.name}", "--mode", "replay", "--transcript", str(latest)],
                    backend_dir,
                ))
        else:
            sections.append(f"\n{'=' * 80}\n--include-latest-live: No *_live_*.json or *_mixed_*.json transcript found in runs/\n{'=' * 80}")

    any_failed = False
    for label, cmd, cwd in commands:
        code, output = _run_cmd(cmd, cwd, secret=secret)
        if code != 0:
            any_failed = True
        sections.append(f"\n{'=' * 80}\nCOMMAND: {label}\nEXIT CODE: {code}\n{'=' * 80}")
        sections.append(output.rstrip())

    out_path.write_text("\n".join(sections) + "\n", encoding="utf-8")

    print("Included files:")
    for p in file_paths:
        print(f"  {p.relative_to(repo_root).as_posix()}")
    print(f"Wrote bundle to {out_path} ({out_path.stat().st_size} bytes)")
    if any_failed:
        print("ERROR: One or more commands failed.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
