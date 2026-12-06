import pytest
import torch
import common, get_models, serve
from chat import add_chat_tokens
from common import load_checkpoint, read_checkpoint
from conftest import save_ckpt

# .safetensors checkpoints: export.py's conversion, loading either format, and get_models.py's download.


@pytest.mark.parametrize("kind", ["bpe_chat", "old_char"])
def test_export_round_trips_weights_tokenizer_and_fields(run_script, tmp_path, tiny_model, bpe, tiny_text, kind):
    import copy
    from tokenizer import CharTokenizer
    if kind == "bpe_chat":
        model, tok = tiny_model(vocab=bpe.vocab_size), copy.deepcopy(bpe)
        add_chat_tokens(model, tok)  # grows the tied embedding: the case finetune.py saves
        save_ckpt(model, tmp_path / "m.pt", tok, step=7, chat=True, base="base.pt")
    else:  # a checkpoint from before tokenizer.py, which stored only the characters
        tok = CharTokenizer.train(tiny_text)
        model = tiny_model(vocab=tok.vocab_size)
        save_ckpt(model, tmp_path / "m.pt", step=7, chars=tok.chars)
    out = run_script("export.py", "m.pt")
    assert "m.safetensors" in out
    (a, ta, ca), (b, tb, cb) = (load_checkpoint(str(tmp_path / f)) for f in ("m.pt", "m.safetensors"))
    ids = torch.tensor([ta.encode("the cat sat")])
    assert torch.equal(a(ids)[0], b(ids)[0]) and b.head.weight is b.embed.weight
    assert ta.state() == tb.state()
    assert {k: cb.get(k) for k in ("step", "val", "cfg", "chat", "base")} == \
           {k: ca.get(k) for k in ("step", "val", "cfg", "chat", "base")}

def test_a_safetensors_checkpoint_cannot_be_resumed(run_script, tmp_path, tiny_model, bpe, tiny_text):
    (tmp_path / "t.txt").write_text(tiny_text)
    save_ckpt(tiny_model(vocab=bpe.vocab_size), tmp_path / "m.pt", bpe)
    run_script("export.py", "m.pt")
    assert "opt" not in read_checkpoint(str(tmp_path / "m.safetensors"))
    with pytest.raises(SystemExit, match="resume from the <out>.last.pt"):
        run_script("train.py", "t.txt", 5, "--resume", "m.safetensors")

def test_serve_lists_both_formats_from_data_but_not_last_pt(tmp_path, monkeypatch):
    for name in ("a.pt", "b.safetensors", "b.last.pt", "notes.txt"):
        (tmp_path / name).touch()
    monkeypatch.setattr(common, "DATA", str(tmp_path))
    monkeypatch.setattr(serve, "CKPTS", {})
    monkeypatch.setattr(serve, "ThreadingHTTPServer", lambda *a: type("NoServer", (), {"serve_forever": lambda s: None})())
    serve.main([])
    assert list(serve.CKPTS) == ["a.pt", "b.safetensors"]
    monkeypatch.setattr(serve, "CKPTS", {})
    serve.main([str(tmp_path / "b.last.pt")])  # still offered when named
    assert list(serve.CKPTS) == ["b.last.pt"]

# get_models.py against fake releases: each URL serves FILES[name], and MODELS holds those bytes' hashes.
FILES = {"wiki_long": b"w" * 1000, "chat_long": b"c" * 1000, "shakespeare_complete_bpe1024": b"s" * 1000}

@pytest.fixture
def fake_release(monkeypatch):
    import hashlib
    urls = []
    def download(url, path, **kw):
        urls.append(url)
        open(path, "wb").write(FILES[url.rsplit("/", 1)[1].removesuffix(".safetensors")])
        return path
    monkeypatch.setattr(get_models, "download", download)
    monkeypatch.setattr(get_models, "MODELS", {n: (get_models.MODELS[n][0], hashlib.sha256(b).hexdigest())
                                              for n, b in FILES.items()})
    return urls

def test_get_models_downloads_the_release_files_into_data(run_script, tmp_path, fake_release):
    urls = fake_release
    out = run_script("get_models.py")
    assert [u.rsplit("/", 2)[1:] for u in urls] == [["models-v2", "wiki_long.safetensors"], ["models-v2", "chat_long.safetensors"]]
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["chat_long.safetensors", "wiki_long.safetensors"]
    assert "downloading wiki_long" in out and "verified" in out
    assert "downloading" not in run_script("get_models.py") and len(urls) == 2  # already there and matching
    run_script("get_models.py", "shakespeare_complete_bpe1024")
    assert urls[-1].endswith("/models-v1/shakespeare_complete_bpe1024.safetensors")
    with pytest.raises(SystemExit):
        run_script("get_models.py", "nope")

def test_get_models_refetches_a_local_file_that_does_not_match(run_script, tmp_path, fake_release):
    (tmp_path / "data" / "chat_long.safetensors").write_bytes(b"an older upload")
    out = run_script("get_models.py", "chat_long")
    assert "doesn't match the release" in out and fake_release == [get_models.url("chat_long")]
    assert (tmp_path / "data" / "chat_long.safetensors").read_bytes() == FILES["chat_long"]

def test_get_models_deletes_a_corrupt_download(run_script, tmp_path, fake_release, monkeypatch):
    monkeypatch.setitem(FILES, "chat_long", b"truncated")  # not what MODELS says
    with pytest.raises(SystemExit, match="doesn't match the release's SHA-256"):
        run_script("get_models.py", "chat_long")
    assert not (tmp_path / "data" / "chat_long.safetensors").exists()

def test_finetune_writes_safetensors_by_default(run_script, tmp_path, tiny_model, bpe):
    import json
    save_ckpt(tiny_model(vocab=bpe.vocab_size, seq_len=64), tmp_path / "base.pt", bpe)
    rows = [{"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "a dog ran"}]}] * 16
    (tmp_path / "d.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    run_script("finetune.py", "base.pt", "--data", "d.jsonl", "--val", "d.jsonl", "--batch", 8)
    model, tok, ckpt = load_checkpoint(str(tmp_path / "data" / "chat.safetensors"))
    assert ckpt["chat"] and ckpt["base"] == "base.pt" and model.head.weight is model.embed.weight

def test_a_foreign_safetensors_file_is_a_clear_error(tmp_path):
    from safetensors.torch import save_file
    save_file({"w": torch.zeros(2)}, str(tmp_path / "other.safetensors"))  # no my-llm header
    with pytest.raises(SystemExit, match="not a my-llm checkpoint"):
        read_checkpoint(str(tmp_path / "other.safetensors"))
