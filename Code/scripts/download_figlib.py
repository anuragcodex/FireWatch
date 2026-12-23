"""Download and extract FIgLib (HPWREN Fire Ignition images Library) from the official HPWREN server.

Source: https://www.hpwren.ucsd.edu/FIgLib/   (tar directory: https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Tar/)
Terms:  https://www.hpwren.ucsd.edu/cc.html  -- attribution required; reference https://www.hpwren.ucsd.edu/ in
        derived work and please report your use to HPWREN.

The library keeps growing (529 sequences as of Nov 2026, >100 GB). The published papers (SmokeyNet 2022,
Multimodal SmokeyNet 2023, SmokeBench 2025) used the 2016-2021 portion; use --until 20211231 to match them.

    python scripts/download_figlib.py --out /project2/$USER/figlib --until 20211231 --workers 4
    python scripts/download_figlib.py --out data/figlib_small --max 20          # quick start
"""
import argparse
import concurrent.futures as cf
import re
import tarfile
import urllib.request
from pathlib import Path

TAR_INDEX = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Tar/index.html"
TAR_BASE = "https://cdn.hpwren.ucsd.edu/HPWREN-FIgLib-Data/Tar/"


def list_sequences() -> list[str]:
    html = urllib.request.urlopen(TAR_INDEX, timeout=60).read().decode("utf-8", "ignore")
    names = sorted(set(re.findall(r"(\d{8}_[^/\"'<>\s]+?)\.tgz", html)))
    return names


def fetch(name: str, out: Path, keep_tgz: bool) -> str:
    seq_dir = out / name
    if seq_dir.is_dir() and any(seq_dir.glob("*.jpg")):
        return f"skip {name}"
    tgz = out / "_tgz" / f"{name}.tgz"
    tgz.parent.mkdir(parents=True, exist_ok=True)
    if not tgz.exists():
        tmp = tgz.with_suffix(".part")
        urllib.request.urlretrieve(TAR_BASE + f"{name}.tgz", tmp)
        tmp.rename(tgz)
    with tarfile.open(tgz) as tf:
        members = [m for m in tf.getmembers() if m.isfile() and not m.name.startswith("/") and ".." not in m.name]
        for m in members:  # flatten: put every file directly in <out>/<name>/
            m.name = Path(m.name).name
            tf.extract(m, seq_dir)
    if not keep_tgz:
        tgz.unlink()
    return f"ok   {name}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--since", default="00000000", help="YYYYMMDD, inclusive")
    ap.add_argument("--until", default="99999999", help="YYYYMMDD, inclusive")
    ap.add_argument("--max", type=int, default=0, help="download at most N sequences (0 = all)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep-tgz", action="store_true")
    ap.add_argument("--list-only", action="store_true")
    ap.add_argument("--names", default="", help="download only these sequences: comma list, or @file with one per line")
    a = ap.parse_args()

    if a.names:  # explicit list (used to resume after a disconnect without re-listing everything)
        raw = Path(a.names[1:]).read_text() if a.names.startswith("@") else a.names
        names = [n.strip() for n in re.split(r"[,\n]", raw) if n.strip()]
    else:
        names = [n for n in list_sequences() if a.since <= n[:8] <= a.until]
        if a.max:
            names = names[: a.max]
    print(f"{len(names)} sequences selected")
    if a.list_only:
        print("\n".join(names))
        return
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    with cf.ThreadPoolExecutor(a.workers) as ex:
        futs = {ex.submit(fetch, n, out, a.keep_tgz): n for n in names}
        for i, f in enumerate(cf.as_completed(futs), 1):
            try:
                print(f"[{i}/{len(names)}] {f.result()}", flush=True)
            except Exception as e:  # keep going; rerun the script to retry failures
                print(f"[{i}/{len(names)}] FAIL {futs[f]}: {e}", flush=True)


if __name__ == "__main__":
    main()
