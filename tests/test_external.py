"""The external-data downloader and checker (plan steps 0.4 and 3.4).

The offline tests always run. The counting tests need data/external/, which is
gitignored, so they skip on CI and on a fresh checkout.
"""

import re
import zipfile

import pytest

from data import check_external as ce
from data import download_external as de


def test_every_source_is_pinned_https_and_uniquely_named():
    for src in de.SOURCES:
        assert re.fullmatch(r"[0-9a-f]{64}", src["sha256"]), src["name"]
        assert src["url"].startswith("https://"), src["name"]
    files = [src["file"] for src in de.SOURCES]
    assert len(files) == len(set(files))


def test_spider_unpacks_only_the_abiss_databases():
    spider = next(src for src in de.SOURCES if src["file"] == "spider_data.zip")
    assert len(spider["only"]) == 1 + len(de.ABISS_SPIDER_DBS) == 12
    assert set(de.ABISS_SPIDER_DBS) <= set(ce.ABISS_DB_SHA256)


def test_safe_extract_keeps_only_the_listed_prefixes(tmp_path):
    zp = tmp_path / "x.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("top/keep/a.sqlite", "a")
        z.writestr("top/drop/b.sqlite", "b")
        z.writestr("top/README.txt", "r")
    out = tmp_path / "out"
    de.safe_extract(zp, out, only=["top/keep/", "top/README.txt"])
    assert sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()) == [
        "top/README.txt",
        "top/keep/a.sqlite",
    ]


def test_safe_extract_refuses_an_escaping_entry(tmp_path):
    zp = tmp_path / "x.zip"
    with zipfile.ZipFile(zp, "w") as z:
        z.writestr("../evil.txt", "x")
    with pytest.raises(RuntimeError):
        de.safe_extract(zp, tmp_path / "out")


def test_abiss_kind():
    def row(answerable, solvable):
        return {"category": {"answerable": answerable, "solvable": solvable}}

    assert ce.abiss_kind(row(True, True)) == "answerable"
    assert ce.abiss_kind(row(False, True)) == "ambiguous"
    assert ce.abiss_kind(row(False, False)) == "unanswerable"


def test_pin_clock_matches_the_ehrsql_scorers():
    sql = "SELECT 1 WHERE datetime(current_time, '-1 year') < datetime('now')"
    assert ce.pin_clock(sql) == (
        "SELECT 1 WHERE datetime('2100-12-31 23:59:00', '-1 year') < datetime('2100-12-31 23:59:00')"
    )


needs_ehrsql2024 = pytest.mark.skipif(
    not all(p.exists() for p in ce.ehrsql2024_paths()), reason="data/external is gitignored; run download_external"
)
needs_abiss = pytest.mark.skipif(
    not (ce.EXTERNAL / "abiss" / ce.ABISS_FILES["abiss_spider"]).exists(),
    reason="data/external is gitignored; run download_external",
)


@needs_ehrsql2024
def test_ehrsql2024_counts():
    rows = ce.load_ehrsql2024()
    assert len(rows) == 1167
    assert sum(r["sql"] is None for r in rows) == 233
    assert len(ce.ehrsql2024_jobs()) == 934


@needs_abiss
def test_abiss_spider_counts_match_the_dataset_card():
    c = ce.count_abiss_file("abiss_spider")
    assert c["questions"] == 2984
    assert c["kinds"] == {"answerable": 275, "ambiguous_meanings": 1562, "ambiguous_pairs": 781, "unanswerable": 1147}
    assert c["databases_missing"] == []
    assert c["database_files_matching_published_sha256"] == 11
