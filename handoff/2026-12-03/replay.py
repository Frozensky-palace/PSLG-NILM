"""Check assets or replay the three registered training-only experiments."""
import argparse
import json
import subprocess
import sys
from pathlib import Path

from verify import ROOT, HERE, digest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Execute in an isolated restored Windows checkout, with empty output directories")
    args = parser.parse_args()
    required = json.loads((HERE/"restore_files.json").read_text(encoding="utf8"))
    missing = [name for name in required if not (ROOT/name).is_file()]
    if missing:
        print("Missing local replay assets. Restore each path using handoff/2026-12-03/RESTORE.md and restore_files.json:")
        print("\n".join(missing))
        return 2
    for name, expected in required.items():
        if (ROOT/name).stat().st_size != expected["bytes"] or digest(ROOT/name) != expected["sha256"]:
            print("Asset identity mismatch:", name, "See handoff/2026-12-03/RESTORE.md")
            return 2
    if not args.run:
        print("Asset hashes verified. Use --run in your independent replay workspace.")
        return 0
    for name in ("dw_window_replication_dec03", "dw_valley_preference_dec03"):
        if (ROOT/"runs/dsr1"/name).exists():
            print("Existing output directory:", name, "See RESTORE.md step 3.")
            return 2
    for name in ("dw_window_replication_dec03", "dw_window_replication_report_dec03", "dw_valley_preference_dec03"):
        subprocess.run([sys.executable, str(ROOT/"scripts/dsr1"/(name+".py"))], cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
