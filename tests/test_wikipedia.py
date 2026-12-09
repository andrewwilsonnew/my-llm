import pyarrow as pa
import pyarrow.parquet as pq
import pytest
from tools import wikipedia
from tools.wikipedia import build, clean, connect, cut, lead, lookup, paragraphs

# 11. The Wikipedia lookup: a local full-text index, the start of a named article or the best-matching paragraph.

PROSE = "This sentence is long enough to count as prose in an article, which needs sixty characters."
ARTICLES = [
    ("Albedo", f"Albedo (; ) is the fraction of sunlight that is diffusely reflected by a body. {PROSE}\n\n"
               f"Surface albedo is the ratio of radiosity to irradiance received by a surface. {PROSE}\n\nTerrestrial\n\n"
               f"Snow has a high albedo, and forests a low one, which matters for the climate. {PROSE}\n\nReferences\n"),
    ("Alan Turing", f"Alan Mathison Turing  (; 23 June 1912 – 7 June 1954) was an English mathematician [1]. {PROSE}"),
    ("albedo", f"A second article with the same title in another case is ignored. {PROSE}"),
    ("Stub", "Too short."),
]

@pytest.fixture
def db(tmp_path):
    assert build(ARTICLES, tmp_path / "w.db") == 2  # the duplicate title and the article with no prose are left out
    return connect(tmp_path / "w.db")

def test_clean_removes_pronunciation_gaps_and_square_brackets():
    assert clean("Albedo (; ) is") == "Albedo is"
    assert clean("Turing  (; 23 June 1912)") == "Turing (23 June 1912)"
    assert clean("a ( , 1900) b [1]") == "a (1900) b (1)"

def test_cut_ends_at_a_sentence_or_a_word():
    assert cut("short", 10) == "short"
    assert cut("One two three four. Five six seven.", 30) == "One two three four."
    assert cut("onetwothree four five six seven eight", 20) == "onetwothree four…"

def test_paragraphs_and_lead():
    text = ARTICLES[0][1]
    assert [p[:7] for p in paragraphs(text)] == ["Albedo ", "Surface", "Snow ha"]  # no heading, no back matter
    assert lead(["a" * 400, "b" * 100, "c" * 200]) == "a" * 400 + "\n\n" + "b" * 100  # up to ~600 characters
    assert lead(["a" * 700, "b"]) == "a" * 700  # the first paragraph whatever its length

def test_a_title_gets_the_start_of_its_article(db):
    assert lookup(db, "Albedo").startswith("Albedo: Albedo is the fraction")
    assert lookup(db, " alan turing ") == f"Alan Turing: Alan Mathison Turing (23 June 1912 – 7 June 1954) was an English mathematician (1). {PROSE}"
    assert lookup(db, '"Alan Turing"').startswith("Alan Turing:")

def test_other_queries_get_the_best_matching_paragraph(db):
    assert lookup(db, "snow forests").startswith("Albedo: Snow has a high albedo")
    assert lookup(db, "radiosity zebra").startswith("Albedo: Surface albedo")  # not all words match: any may
    assert lookup(db, "mathematician 1912").startswith("Alan Turing:")
    assert lookup(db, 'snow" OR NEAR(*') .startswith("Albedo: Snow")  # FTS5 syntax is quoted away, not run
    assert lookup(db, "zebra") == "no Wikipedia article found for zebra"
    assert lookup(db, "?!") == "no Wikipedia article found for ?!"

def test_results_are_at_most_max_chars(tmp_path, monkeypatch):
    monkeypatch.setattr(wikipedia, "MAX_CHARS", 80)
    build([("Long", ("Word " * 30).strip() + ". " + PROSE)], tmp_path / "w.db")
    assert len(lookup(connect(tmp_path / "w.db"), "Long")) <= 80

def shard(tmp_path, articles):
    pq.write_table(pa.table({"title": [a[0] for a in articles], "text": [a[1] for a in articles]}),
                   tmp_path / "data" / "wikipedia-00000.parquet")

def test_get_wiki_index_builds_from_the_shard(run_script, tmp_path):
    shard(tmp_path, ARTICLES)
    (tmp_path / "data" / "wikipedia.db.part").write_text("left by a killed run")
    assert "wikipedia.db: 2 articles from 1 shard(s)" in run_script("get_wiki_index.py")
    assert not (tmp_path / "data" / "wikipedia.db.part").exists()
    assert lookup(connect(tmp_path / "data" / "wikipedia.db"), "Albedo").startswith("Albedo: Albedo is")
    assert "1 articles" in run_script("get_wiki_index.py", "--max-articles", 1, "--out", tmp_path / "one.db")
