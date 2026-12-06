from dataclasses import asdict
import pytest
import torch
import common, get_models, serve
from chat import add_chat_tokens
from common import load_checkpoint, read_checkpoint

# .safetensors checkpoints: export.py's conversion, loading either format, and get_models.py's download.

def save_pt(model, tok_state, path, **fields):
    torch.save({"model": model.state_dict(), "cfg": asdict(model.cfg), "step": 7, "val": 3.5, **tok_state, **fields},
               path)

@pytest.mark.parametrize("kind", ["bpe_chat", "old_char"])
def test_export_round_trips_weights_tokenizer_and_fields(run_script, tmp_path, tiny_model, bpe, tiny_text, kind):
    import copy
    from tokenizer import CharTokenizer
    if kind == "bpe_chat":
        model, tok = tiny_model(vocab=bpe.vocab_size), copy.deepcopy(bpe)
        add_chat_tokens(model, tok)  # grows the tied embedding: the case finetune.py saves
        save_pt(model, {"tokenizer": tok.state()}, tmp_path / "m.pt", chat=True, base="base.pt")
    else:  # a checkpoint from before tokenizer.py, which stored only the characters
        tok = CharTokenizer.train(tiny_text)
        model = tiny_model(vocab=tok.vocab_size)
        save_pt(model, {"chars": tok.chars}, tmp_path / "m.pt")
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
    save_pt(tiny_model(vocab=bpe.vocab_size), {"tokenizer": bpe.state()}, tmp_path / "m.pt")
    run_script("export.py", "m.pt")
    assert "opt" not in read_checkpoint(str(tmp_path / "m.safetensors"))
    with pytest.raises(SystemExit, match="resume from the <out>.last.pt"):
        run_script("train.py", "t.txt", 5, "--resume", "m.safetensors")

def test_serve_lists_both_formats_from_data(tmp_path, monkeypatch):
    for name in ("a.pt", "b.safetensors", "notes.txt"):
        (tmp_path / name).touch()
    monkeypatch.setattr(common, "DATA", str(tmp_path))
    monkeypatch.setattr(serve, "CKPTS", {})
    monkeypatch.setattr(serve, "ThreadingHTTPServer", lambda *a: type("NoServer", (), {"serve_forever": lambda s: None})())
    serve.main([])
    assert list(serve.CKPTS) == ["a.pt", "b.safetensors"]

def test_get_models_downloads_the_release_files_into_data(run_script, tmp_path, monkeypatch):
    urls = []
    def download(url, path, **kw):
        urls.append(url)
        open(path, "wb").write(b"x" * 1000)
        return path
    monkeypatch.setattr(get_models, "download", download)
    out = run_script("get_models.py")
    assert [u.rsplit("/", 2)[1:] for u in urls] == [["models-v1", "wiki_full.safetensors"], ["models-v1", "chat.safetensors"]]
    assert sorted(p.name for p in (tmp_path / "data").iterdir()) == ["chat.safetensors", "wiki_full.safetensors"]
    assert "downloading wiki_full" in out
    run_script("get_models.py", "shakespeare_complete_bpe1024")
    assert urls[-1].endswith("/models-v1/shakespeare_complete_bpe1024.safetensors")
    with pytest.raises(SystemExit):
        run_script("get_models.py", "nope")
