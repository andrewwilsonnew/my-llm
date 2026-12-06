import json
from array import array
import torch
from common import Windows
from tokenizer import EOT, from_checkpoint
from wikiclean import strip_tail

# 4. The training-window sampler.

def test_windows_cover_each_window_once_per_pass():
    N, T, batch = 10_000, 64, 8
    w = Windows(N, T, seed=0)
    seen = torch.cat([w.next(batch) for _ in range(w.n // batch)])
    assert seen.unique().numel() == len(seen) == (w.n // batch) * batch  # no repeats within a pass
    assert seen.min() >= 0 and (seen.max() + T + 1) <= N - 1             # every window and its target fit
    w.next(batch)  # starts the next pass
    assert w.epoch == 1 and (w.order % T == w.order[0] % T).all()        # one grid offset per pass

def test_windows_resume_reproduces_order():
    w = Windows(10_000, 64, seed=3)
    for _ in range(5):
        w.next(8)
    resumed = Windows(10_000, 64, **w.state())
    assert torch.equal(resumed.next(8), w.next(8))

# 6. Wikipedia back-matter stripping.

PROSE = "The bridge was completed in 1932 and remains one of the longest single spans in the region today."

def test_strips_back_matter_and_categories():
    text = f"{PROSE}\n\nSee also\n Other bridges\n\nReferences\n\nExternal links\n Official site\n\n1932 establishments in Wales\nLiving people\n"
    assert strip_tail(text) == PROSE

def test_keeps_ambiguous_sections_and_final_prose():
    works = f"{PROSE}\n\nBibliography\n The Long Bridge (1950)\n Rivers of Stone (1962)"
    assert strip_tail(works) == works            # an author's works are content
    assert strip_tail(PROSE + "\n") == PROSE

def test_keeps_list_only_articles_whole():
    listing = "Acme Corp\nBeta Industries\nGamma Holdings\nDelta Group"
    assert strip_tail(listing) == listing        # no prose at all: the rules must not empty it

def test_strips_at_most_two_empty_headings():
    text = f"{PROSE}\n\nCharts\n\nCertifications\n"
    assert strip_tail(text) == PROSE

# 7. Document-level validation split, end to end through train.py's token cache.

def test_val_holds_out_every_nth_document(run_script, tmp_path):
    docs = [f"Article {i}\n\nThis is article number {i}, about topic {i % 7}.\n{EOT}\n" for i in range(400)]
    (tmp_path / "docs.txt").write_text("".join(docs))
    run_script("train.py", "docs.txt", "--bpe", 300, "--val-frac", 0.01, "--tokenize-only")
    meta = json.loads((tmp_path / "docs.bpe300.tokens.json").read_text())
    assert meta["source"]["val_docs"] == 100
    ids = array("H", (tmp_path / "docs.bpe300.tokens.bin").read_bytes())  # uint16 token ids
    tok = from_checkpoint({"tokenizer": meta["tokenizer"]})
    val = tok.decode(ids[meta["train_tokens"]:].tolist())
    assert [line for line in val.splitlines() if line.startswith("Article")] == [f"Article {i}" for i in (99, 199, 299, 399)]
    assert ids[:meta["train_tokens"]].count(tok.eot) == 396

def test_keeps_closing_prose_that_mentions_category_words():
    # CATEGORY's patterns also match sentences; only short, unpunctuated tag lines may be stripped (review finding 4).
    for end in ["Its notable alumni include the senator John Doe and the physicist Jane Roe, both of whom graduated.",
                "The festival attracts thousands of people from across the country and abroad each year.",
                "It was one of several 1880s establishments in the county."]:
        assert strip_tail(f"{PROSE}\n\n{end}") == f"{PROSE}\n\n{end}"
    assert strip_tail(f"{PROSE}\n\nPeople from Bristol\nAlumni of Trinity College, Cambridge") == PROSE

# 8. --bpe-chars samples pieces spread through the text, not its start (Wikipedia's start is its oldest articles).

def test_bpe_sample_is_spread_through_the_text(run_script, tmp_path):
    # Two halves with no letters in common, ~10MB so a 4M+1-char sample takes two 4M-char pieces (one per half).
    # Taking the first 4M chars would see only the first half, and learn no merges from the second.
    first, second = "the cat sat on a mat\n", "quv kyz jwq zox yuk\n"
    (tmp_path / "t.txt").write_text(first * (4_400_000 // len(first)) + second * (5_600_000 // len(second)))
    run_script("train.py", "t.txt", "--bpe", 300, "--bpe-chars", (1 << 22) + 1, "--tokenize-only")
    [meta] = [json.loads(p.read_text()) for p in tmp_path.glob("*.tokens.json")]
    merged = [t.lstrip("Ġ") for t in from_checkpoint({"tokenizer": meta["tokenizer"]}).tok.get_vocab() if len(t) > 1]
    learned = lambda letters: [t for t in merged if t and set(t) <= set(letters)]
    assert learned("thecasonm") and learned("quvkyzjwox")

# 9. train.py's Corpus, called directly: a plain text holds out its tail, and the cache is reused.

def test_corpus_holds_out_the_tail_of_plain_text(tmp_path, capsys):
    from train import Corpus
    text = "".join(f"line {i}\n" for i in range(1000))
    (tmp_path / "t.txt").write_text(text)
    corpus = Corpus(str(tmp_path / "t.txt"), val_frac=0.1)
    tok, meta, train, val = corpus.load()
    assert tok.decode(train.tolist()) + tok.decode(val.tolist()) == text
    assert tok.decode(val.tolist()) == text[int(0.9 * len(text)):]
    assert "tokenizing" in capsys.readouterr().out
    assert Corpus(str(tmp_path / "t.txt"), val_frac=0.1).load()[1] == meta
    assert "tokens from" in capsys.readouterr().out  # the second load reads the cache
