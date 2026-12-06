import io, json, math, os
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import get_chat_data, get_wikipedia
from tokenizer import EOT

# The data-building scripts, through run_script on tiny parquet files and text, with no network: download() is
# replaced by a fake that writes the small file the URL would have served, and urlopen() by one that fails or answers
# on cue.

# Fakes download(): records each URL and writes the rows serve(url) gives as the parquet file the script asked for.
@pytest.fixture
def fake_download(monkeypatch):
    urls = []
    def install(serve):
        def download(url, path, **kw):
            if os.path.exists(path):  # as the real one: an existing file is never fetched again
                return path
            urls.append(url)
            pq.write_table(pa.Table.from_pylist(serve(url)), path)
            return path
        for script in (get_chat_data, get_wikipedia):
            monkeypatch.setattr(script, "download", download)
        return urls
    return install

# get_wikipedia.py

PROSE = "The bridge was built in 1932 and carried the main road over the river until it was replaced."
TEXT = f"{PROSE}\n\nReferences\n\nExternal links\n Official site\n\nLiving people\n"  # back matter to strip
shard_rows = lambda i, n: [{"title": f"Article {i:02d}-{j:02d}", "text": TEXT} for j in range(n)]
entry = lambda row: f"{row['title']}\n\n{PROSE}\n{EOT}\n"

def test_wikipedia_takes_a_percentage_across_shards(run_script, fake_download, tmp_path):
    urls = fake_download(lambda url: shard_rows(int(url.split("train-")[1][:5]), 10))
    out = run_script("get_wikipedia.py", 3.6, "--delete-shards")
    # The whole is estimated as 41 copies of the first shard; 3.6% of that is ~1.5 shards here, so it reads two and
    # stops at the first article that reaches the target.
    target = int(10 * len(TEXT) * 41 * 3.6 / 100)
    rows = shard_rows(0, 10) + shard_rows(1, 10)
    kept = math.ceil(target / len(entry(rows[0])))
    assert 10 < kept < 20
    assert (tmp_path / "data" / "wikipedia_3.6pct.txt").read_text() == "".join(map(entry, rows[:kept]))
    assert [u.split("/")[-1] for u in urls] == ["train-00000-of-00041.parquet", "train-00001-of-00041.parquet"]
    assert "downloading shard 1/41" in out and f"{kept} articles from 2 shard(s)" in out
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["wikipedia_3.6pct.txt"]  # shards deleted, no .part left

def test_wikipedia_100_percent_takes_every_article_of_every_shard(run_script, tmp_path, monkeypatch):
    for i in range(41):  # already downloaded: no URL is fetched
        pq.write_table(pa.Table.from_pylist(shard_rows(i, 2)), tmp_path / "data" / f"wikipedia-{i:05d}.parquet")
    monkeypatch.setattr(get_wikipedia, "download", lambda url, path, **kw: path)
    out = run_script("get_wikipedia.py", 100)
    assert (tmp_path / "data" / "wikipedia_100pct.txt").read_text() == "".join(entry(r) for i in range(41) for r in shard_rows(i, 2))
    assert "82 articles from 41 shard(s)" in out and "downloading" not in out
    assert (tmp_path / "data" / "wikipedia-00040.parquet").exists()  # kept without --delete-shards

# get_chat_data.py

def chat(i):
    return {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": f"Question {i} ☃"},
                         {"role": "assistant", "content": f"Answer {i}."}]}

def test_chat_data_writes_val_and_the_requested_train_shards(run_script, fake_download, tmp_path):
    split = lambda url: url.split("/")[-1].removesuffix(".parquet")
    urls = fake_download(lambda url: [chat(f"{split(url)}-{j}") for j in range(3)])
    out = run_script("get_chat_data.py", 2)
    assert [split(u) for u in urls] == ["test-00000-of-00001", "train-00000-of-00004", "train-00001-of-00004"]
    read = lambda name: [json.loads(l) for l in (tmp_path / "data" / name).read_text(encoding="utf-8").splitlines()]
    assert read("chat_val.jsonl") == [chat(f"test-00000-of-00001-{j}") for j in range(3)]
    assert read("chat_train.jsonl") == [chat(f"train-0000{s}-of-00004-{j}") for s in range(2) for j in range(3)]
    assert "☃" in (tmp_path / "data" / "chat_val.jsonl").read_text(encoding="utf-8")  # written as UTF-8, not \u escapes
    assert "chat_val.jsonl: 3 conversations" in out and "chat_train.jsonl: 6 conversations" in out

# get_complete_works.py

GUTENBERG = ("The Project Gutenberg eBook of The Complete Works\r\n*** START OF THE PROJECT GUTENBERG EBOOK 100 ***\r\n"
             "\r\nTHE SONNETS\r\n\r\n“From fairest creatures” we desire increase—\r\n"
             "That thereby beauty’s rose might never die…\r\n\r\n"
             "*** END OF THE PROJECT GUTENBERG EBOOK 100 ***\r\nLicense text\r\n")
EXPECTED = ('THE SONNETS\n\n"From fairest creatures" we desire increase--\n'
            "That thereby beauty's rose might never die...\n")

def test_complete_works_from_a_local_file(run_script, tmp_path):
    (tmp_path / "pg100.txt").write_bytes(GUTENBERG.encode())
    out = run_script("get_complete_works.py", "pg100.txt")
    text = (tmp_path / "data" / "shakespeare_complete.txt").read_text()
    assert text == EXPECTED and text.isascii()  # header, footer, curly quotes, dashes and CRLFs all gone
    assert f"{len(EXPECTED):,} chars" in out

def test_complete_works_falls_back_to_the_mirror(run_script, tmp_path, monkeypatch):
    tried = []
    def urlopen(req, timeout):
        tried.append(req.full_url)
        if "gutenberg.org" in req.full_url:
            raise OSError("HTTP Error 503: Service Unavailable")
        return io.BytesIO(GUTENBERG.encode())
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    out = run_script("get_complete_works.py")
    assert len(tried) == 2 and "503" in out
    assert (tmp_path / "data" / "shakespeare_complete.txt").read_text() == EXPECTED

def test_complete_works_exits_when_every_mirror_fails(run_script, tmp_path, monkeypatch):
    def urlopen(req, timeout):
        raise OSError("unreachable")
    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    with pytest.raises(SystemExit, match="all mirrors failed"):
        run_script("get_complete_works.py")
    assert not (tmp_path / "data" / "shakespeare_complete.txt").exists()

# Every script still works as a command: run as __main__, its guard calls main(), which parses the command line.
@pytest.mark.parametrize("script", ["train", "finetune", "sample", "serve", "export", "get_models", "get_wikipedia", "get_chat_data",
                                    "get_complete_works"])
def test_scripts_run_from_the_command_line(script, monkeypatch, capsys):
    import runpy, sys
    from conftest import SRC
    monkeypatch.setattr(sys, "argv", [f"{script}.py", "--help"])
    with pytest.raises(SystemExit) as e:
        runpy.run_path(str(SRC / f"{script}.py"), run_name="__main__")
    assert e.value.code == 0 and capsys.readouterr().out.startswith(f"usage: {script}.py")
