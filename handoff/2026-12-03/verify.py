"""Check the published handoff in a clone or extracted branch ZIP, offline."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def digest(path):
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(block)
    return sha.hexdigest()


def require(ok, message):
    if not ok:
        raise SystemExit(message)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--assets", type=Path, help="Verify separately supplied replay inputs under this root")
    args = cli.parse_args()
    manifest = json.loads((HERE/"manifest.json").read_text(encoding="utf8"))
    links = 0
    for name, expected in manifest.items():
        p = ROOT / name
        require(p.is_file() and digest(p) == expected, "File missing or changed: " + name)
        if p.suffix == ".md" and name != "README.md":
            for target in re.findall(r"\]\(([^)\n]+)\)", p.read_text(encoding="utf8")):
                if target.startswith(("https://", "http://", "#")):
                    continue
                dest = (p.parent / target.split("#")[0]).resolve()
                require(ROOT in dest.parents and dest.is_file(), f"Broken link: {name} -> {target}")
                links += 1
    folder = ROOT/"runs/dsr1/dw_window_replication_dec03"
    rows = list(csv.DictReader((folder/"paired.csv").open(encoding="utf8", newline="")))
    pairs = [row for row in rows if row["status"] == "ok"]
    require(len({r["activity"] for r in rows}) == len(rows) == 156 and len(pairs) == 154, "Request census mismatch")
    known = {"R2": (32, 24, 776.8), "R3": (44, 26, 1649.2), "R4": (78, 52, 3277.7)}
    for home, expected in known.items():
        g = [r for r in pairs if r["home"] == home]
        saved = [float(r["old_wh"]) - float(r["new_wh"]) for r in g]
        result = len(g), sum(x > 1e-6 for x in saved), round(sum(saved), 1)
        require(result == expected, f"House result mismatch: {home} {result}")
        print(home, *result)
    print(f"Verified {len(manifest)} files, {links} local links and all {len(rows)} starts")
    if args.assets:
        for name, item in json.loads((HERE/"restore_files.json").read_text(encoding="utf8")).items():
            p = args.assets / name
            require(p.is_file() and p.stat().st_size == item["bytes"] and digest(p) == item["sha256"], "Restore: " + name)
        print("Replay inputs verified")


if __name__ == "__main__":
    main()
