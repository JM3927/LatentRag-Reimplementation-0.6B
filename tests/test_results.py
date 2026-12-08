"""results/*.csv are internally consistent, and the README and port notes show exactly those numbers."""
import os
import re

import pytest

import make_figures
from make_figures import DATASET_COLS, num, read_csv

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DOCS = [os.path.join(REPO, "README.md"), os.path.join(REPO, "docs", "port-notes.md")]


def _tables_in(path):
    """{name: markdown} for every '<!-- table: name -->' block in a Markdown file."""
    text = open(path, encoding="utf-8").read()
    out = {}
    for m in re.finditer(r"<!-- table: (\w+) -->\n((?:\|.*\n)+)", text):
        out[m.group(1)] = m.group(2).rstrip("\n")
    return out


def test_every_marked_table_matches_results():
    expected = make_figures.tables()
    seen = set()
    for path in DOCS:
        for name, md in _tables_in(path).items():
            assert name in expected, f"{path}: unknown table {name}"
            assert md == expected[name], (f"{os.path.basename(path)} table {name} differs from results/; "
                                          f"run `python tools/make_figures.py --tables` and paste it")
            seen.add(name)
    assert seen == set(expected), f"tables not shown anywhere: {set(expected) - seen}"


@pytest.mark.parametrize("prefix,total_col", [("full_eval", "em"), ("latency", "total")])
def test_macro_average_is_the_mean_of_the_datasets(prefix, total_col):
    macro = {r["system"]: r for r in read_csv(f"{prefix}_macro.csv")}
    per = read_csv(f"{prefix}_em_by_dataset.csv" if prefix == "full_eval" else f"{prefix}_total_by_dataset.csv")
    assert {r["system"] for r in per} == set(macro)
    for r in per:
        mean = sum(num(r[d]) for d in DATASET_COLS) / len(DATASET_COLS)
        # both the cells and the average are rounded to 3 decimals: up to 0.0005 each
        assert abs(mean - num(macro[r["system"]][total_col])) <= 0.001 + 1e-9, r["system"]


def test_latency_stages_fit_inside_the_total():
    for r in read_csv("latency_macro.csv"):
        stages = sum(num(r[c]) or 0 for c, _, _ in make_figures.STAGES)
        assert 0 <= num(r["total"]) - stages <= 0.01, r["system"]   # wall clock covers a little more


def test_headline_numbers_in_the_readme():
    """The percentages quoted in prose follow from results/."""
    macro = {r["system"]: r for r in read_csv("full_eval_macro.csv")}
    lat = {r["system"]: r for r in read_csv("latency_macro.csv")}
    lr, ct = num(macro["LatentRAG, final"]["em"]), num(macro["Control, final"]["em"])
    t_lr, t_ct = num(lat["LatentRAG"]["total"]), num(lat["Control"]["total"])
    c = lat["Control"]
    readme = open(DOCS[0], encoding="utf-8").read()
    assert f"{lr / ct:.0%}" == "93%" and "93% of the control's exact match" in readme
    assert f"{t_ct / t_lr:.1f}" == "4.5" and "4.5× faster" in readme
    assert round(1 - num(macro["LatentRAG, final"]["seconds_per_question"])
                 / num(macro["Control, final"]["seconds_per_question"]), 2) == 0.78
    assert f"{(num(c['thoughts']) + num(c['queries'])) / t_ct:.0%}" == "87%"
    assert f"{num(lat['LatentRAG']['thoughts']) + num(lat['LatentRAG']['queries']):.2f}" == "0.18"
    assert f"{lr / num(macro['Teacher (Search-R1 7B)']['em']):.0%}" == "80%"


def test_figures_exist_and_are_shown():
    readme = open(DOCS[0], encoding="utf-8").read()
    for name in make_figures.FIGURES:
        path = f"assets/port/{name}.png"
        assert os.path.isfile(os.path.join(REPO, path)), path
        assert f"]({path})" in readme, f"README doesn't show {path}"


def test_figures_draw(tmp_path):
    pytest.importorskip("matplotlib")
    made = make_figures.draw(out_dir=str(tmp_path))
    assert sorted(made) == sorted(make_figures.FIGURES)
    assert all(os.path.getsize(p) > 10_000 for _, p in made.values())
