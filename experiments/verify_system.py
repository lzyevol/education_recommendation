"""Run isolated system regressions and publish a fresh JSON/log pair.

The audit hook guards discovery and execution in this Python process. CLI
subprocess tests must use development-only adapters and temporary databases.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.feasibility.verify_demo import PROJECT_ROOT, _run_verified_suites


SYSTEM_ROOT = PROJECT_ROOT / "experiments" / "results" / "system"


def run_verification(out: Path) -> dict:
    out = Path(out).resolve()
    if not out.is_relative_to(SYSTEM_ROOT) or out.suffix.lower() != ".json":
        raise ValueError("choose a new .json file under experiments/results/system")
    log_path = out.with_suffix(".log")
    for path in (out, log_path):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f"existing verification output preserved: {path}")

    # No results directory is writable while tests are executing. Publish only
    # after the audit hook has finished, with exclusive creation on both paths.
    report, log = _run_verified_suites(log_path, protect_demo=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("x", encoding="utf-8") as stream:
        stream.write(log)
    with out.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = run_verification(args.out)
    except (ValueError, FileExistsError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    raise SystemExit(0 if report["success"] else 1)


if __name__ == "__main__":
    main()
