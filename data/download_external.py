"""Download the external evaluation data into data/external/ (plan steps 0.4 and 3.4).

Fetches 11 files from their official sources, checks each against a pinned
SHA-256 fingerprint, and unpacks them:

- BIRD dev (the original package): questions, gold SQL, and the 11 SQLite
  databases, from the BIRD site.
- BIRD dev 2025-11-06: the BIRD team's cleaned questions, hints, and gold SQL
  for the same databases, from Hugging Face.
- TrustSQL: questions and SQLite databases for ATIS, Advising, EHRSQL, and
  Spider, from the authors' Google Drive link. Its EHRSQL portion runs on a
  94-patient MIMIC-IV demo database, which is open access (ODbL v1.0), so no
  PhysioNet credentialed account is needed.
- EHRSQL 2024 (step 3.4): the shared task's test questions, gold SQL, and its
  own preprocessed MIMIC-IV demo database (37 MB), from the organizers'
  GitHub repo. Also open access: no PhysioNet account.
- ABISS (step 3.4): the ABISS-BIRD, Qwen-only ABISS-BIRD, and ABISS-Spider
  question files, from the authors' Hugging Face repos. They ship no
  databases. ABISS-BIRD runs on BIRD dev's 11 databases; ABISS-Spider runs on
  11 Spider databases, so the script also fetches Spider 1.0 (206 MB) and
  unpacks only those 11 from its test_database folder.

data/external/ is gitignored, so none of this data is republished from the
repo. A fingerprint mismatch stops the script: it means the upstream file
changed, and results would no longer be comparable.

Run from the repo root (about 725 MB):

    uv run python data/download_external.py
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "external"
DOWNLOADS = ROOT / "_downloads"

EHRSQL_2024 = (
    "https://raw.githubusercontent.com/glee4810/ehrsql-2024/f9e1aa02160d39e3f8df52bf5c69c5cf2e472499/data/mimic_iv"
)
ABISS_BIRD = "https://huggingface.co/datasets/giosullutrone/ABISS-BIRD/resolve/f3dcbe4221a30ecfb254877effbf988eaa07376d"
ABISS_SPIDER = (
    "https://huggingface.co/datasets/giosullutrone/ABISS-Spider/resolve/fe708582aad66808d764174e9f44b4160100aa79"
)

# ABISS-Spider's databases: 9 from Spider's training split and 2 (customers_and_orders,
# e_commerce) from its test split, all read from Spider's test_database folder.
ABISS_SPIDER_DBS = [
    "company_1",
    "company_employee",
    "company_office",
    "customer_complaints",
    "customer_deliveries",
    "customers_and_orders",
    "customers_card_transactions",
    "department_store",
    "e_commerce",
    "hr_1",
    "store_product",
]

SOURCES = [
    {
        "name": "BIRD dev",
        "url": "https://bird-bench.oss-cn-beijing.aliyuncs.com/dev.zip",
        "file": "bird_dev.zip",
        "sha256": "cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630",
        "unpack_to": "bird",
    },
    {
        "name": "BIRD dev 2025-11-06 (cleaned)",
        "url": "https://huggingface.co/datasets/birdsql/bird_sql_dev_20251106"
        "/resolve/main/data/dev_20251106-00000-of-00001.json",
        "file": "bird_dev_20251106.json",
        "sha256": "ffd8018378ddb1a8794753e0a31cfc81862ff7318a5184c22f3dc4ce03a03feb",
        "unpack_to": "bird",
    },
    {
        "name": "TrustSQL",
        "url": "https://drive.usercontent.google.com/download"
        "?id=19IpLSc2QncO2273E8z-lvU2ME9wEHIan&export=download&confirm=t",
        "file": "trustsql.zip",
        "sha256": "d5ab772244bba13247669d19039258b0e68d6870ea6996c11ccf6463627d2aff",
        "unpack_to": "trustsql",
    },
    # EHRSQL 2024 shared task (plan step 3.4), pinned to one commit of the organizers' repo.
    # The repo ships its preprocessed MIMIC-IV demo database, so nothing comes from PhysioNet.
    *(
        {
            "name": f"EHRSQL 2024 {part}",
            "url": f"{EHRSQL_2024}/{part}",
            "file": f"ehrsql2024_{part.replace('/', '_')}",
            "sha256": sha,
            "unpack_to": "ehrsql2024",
        }
        for part, sha in [
            ("test/data.json", "b141da1fd5fa7e7ba8179ce87528653daa8eaa68d5510662e7a65b51cc626b42"),
            ("test/label.json", "307d8666440e45d35aa7852e19d32160844025592352f47a2aa0325178005450"),
            ("tables.json", "8f6db5cd6a19ab1b343a9e46d073057877b841abae4f53a1e0c9b9d1021c826d"),
            ("mimic_iv.sqlite", "a26a60261d7e3bbf1869ffd92efe1803abdbce3eb256a2883fc0439c63427796"),
        ]
    ),
    # ABISS (plan step 3.4), pinned to one revision of each Hugging Face repo. The question
    # files hold no databases: ABISS-BIRD runs on BIRD dev's databases (above), and
    # ABISS-Spider on 11 Spider databases, 2 of them only in Spider's test_database folder.
    {
        "name": "ABISS-BIRD",
        "url": f"{ABISS_BIRD}/runs/generation_v1.0.0/questions/bird_dev_three_models.json",
        "file": "abiss_bird_dev_three_models.json",
        "sha256": "283b69c1654a2542d298013a32dfe1fe9fa0c35663181426462f277a6931b5f4",
        "unpack_to": "abiss",
    },
    {
        "name": "ABISS-BIRD, Qwen-only variant",
        "url": f"{ABISS_BIRD}/qwen_only/bird_dev_qwen_only.json",
        "file": "abiss_bird_dev_qwen_only.json",
        "sha256": "826512cb749acdb588424e06359a322f472365aed325832df00903732b4a3894",
        "unpack_to": "abiss",
    },
    {
        "name": "ABISS-Spider",
        "url": f"{ABISS_SPIDER}/runs/generation_v1.0.0/questions/spider_test_three_models.json",
        "file": "abiss_spider_test_three_models.json",
        "sha256": "ff5e5668410b99e53758595003f62e0c1dd1aea900d3f80426d5bcabc4b9b9a5",
        "unpack_to": "abiss",
    },
    {
        # The link on yale-lily.github.io/spider. Unpacked whole it takes 1.8 GB, so only
        # the README and the 11 databases ABISS-Spider uses come out of the zip.
        "name": "Spider 1.0 (databases for ABISS-Spider)",
        "url": "https://drive.usercontent.google.com/download"
        "?id=1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J&export=download&confirm=t",
        "file": "spider_data.zip",
        "sha256": "00636695dabed6b5f4b8328a16b13e069a2f16591d5efcce57660669c85b121b",
        "unpack_to": "spider",
        "only": ["spider_data/README.txt", *(f"spider_data/test_database/{db}/" for db in ABISS_SPIDER_DBS)],
    },
]

CHUNK = 1 << 20  # 1 MiB


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(CHUNK):
            h.update(block)
    return h.hexdigest()


def fetch(url: str, dest: Path) -> None:
    """Stream a URL to disk, writing to a temp file first so a failed download leaves nothing behind."""
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "abstain-sql-downloader"})
    with urllib.request.urlopen(req, timeout=60) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length") or 0)
        done = 0
        next_report = 0
        while block := resp.read(CHUNK):
            out.write(block)
            done += len(block)
            if done >= next_report:
                pct = f" ({100 * done / total:.0f}%)" if total else ""
                print(f"    {done / 1e6:.0f} MB{pct}", flush=True)
                next_report += 50 * 1_000_000
    tmp.replace(dest)


def safe_extract(zip_path: Path, dest: Path, only: list[str] | None = None) -> None:
    """Unzip, refusing any entry that would land outside dest, and skipping macOS metadata.

    With `only`, extract just the entries whose path starts with one of its prefixes.
    """
    dest.mkdir(parents=True, exist_ok=True)
    root = dest.resolve()
    with zipfile.ZipFile(zip_path) as z:
        for member in z.infolist():
            name = member.filename
            if name.startswith("__MACOSX/") or "/__MACOSX/" in name or name.endswith(".DS_Store"):
                continue
            if only is not None and not name.startswith(tuple(only)):
                continue
            target = (dest / name).resolve()
            if root != target and root not in target.parents:
                raise RuntimeError(f"{zip_path.name}: entry escapes target folder: {name}")
            z.extract(member, dest)


def unpack_nested(dest: Path) -> None:
    """Some packages ship their databases as a zip inside the zip; unpack those beside themselves."""
    for inner in sorted(dest.rglob("*.zip")):
        marker = inner.with_suffix(".unpacked")
        if marker.exists():
            continue
        print(f"  unpacking nested {inner.relative_to(ROOT)}")
        safe_extract(inner, inner.parent)
        marker.touch()


def main() -> int:
    DOWNLOADS.mkdir(parents=True, exist_ok=True)
    unpinned = []
    for src in SOURCES:
        path = DOWNLOADS / src["file"]
        print(f"{src['name']}: {src['url']}")
        if path.exists() and src["sha256"] and sha256_of(path) == src["sha256"]:
            print("  already downloaded, fingerprint matches")
        else:
            fetch(src["url"], path)

        digest = sha256_of(path)
        if src["sha256"] is None:
            unpinned.append((src["name"], digest))
            print(f"  sha256 {digest} (NOT PINNED YET)")
        elif digest != src["sha256"]:
            print(f"  FINGERPRINT MISMATCH: expected {src['sha256']}, got {digest}", file=sys.stderr)
            print("  The upstream file changed. Stopping.", file=sys.stderr)
            return 1
        else:
            print(f"  sha256 {digest} (matches)")

        dest = ROOT / src["unpack_to"]
        if path.suffix == ".zip":
            print(f"  unpacking to {dest.relative_to(ROOT.parent)}")
            safe_extract(path, dest, src.get("only"))
            unpack_nested(dest)
        else:
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, dest / path.name)

    if unpinned:
        print("\nPin these fingerprints in SOURCES:", file=sys.stderr)
        for name, digest in unpinned:
            print(f"  {name}: {digest}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
