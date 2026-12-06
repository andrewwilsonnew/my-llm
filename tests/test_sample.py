from dataclasses import asdict
import pytest
import torch
from tokenizer import CharTokenizer

# sample.py run as the user would, on tiny random checkpoints: it prints the checkpoint's step and val loss, then the
# prompt followed by exactly --tokens generated tokens.

def save(model, tok, path):
    torch.save({"model": model.state_dict(), "cfg": asdict(model.cfg), "tokenizer": tok.state(), "step": 7,
                "val": 4.25}, path)

def run_sample(run_script, *args):
    out = run_script("sample.py", *args)
    header, text = out.split("\n\n", 1)
    assert text.endswith("\n")
    return header, text[:-1]  # print()'s newline

def test_char_model_continues_prompt_by_exact_length(run_script, tmp_path, tiny_model, tiny_text):
    tok = CharTokenizer.train(tiny_text)
    save(tiny_model(vocab=tok.vocab_size), tok, tmp_path / "c.pt")
    header, text = run_sample(run_script, "c.pt", "--prompt", "the cat", "--tokens", 20)
    assert header == "step 7, val loss 4.250"
    assert text.startswith("the cat") and len(text) == len("the cat") + 20  # a char model's tokens are characters
    assert set(text) <= set(tok.chars)

@pytest.mark.parametrize("flags", [[], ["--temperature", 0.5, "--repetition-penalty", 1.2]])
def test_bpe_model_continues_prompt(run_script, tmp_path, tiny_model, bpe, flags):
    save(tiny_model(vocab=bpe.vocab_size), bpe, tmp_path / "b.pt")
    header, text = run_sample(run_script, "b.pt", "--prompt", "my dog", "--tokens", 10, *flags)
    assert header == "step 7, val loss 4.250"
    assert text.startswith("my dog") and len(text) > len("my dog")

def test_defaults_read_data_ckpt_pt_and_start_from_newline(run_script, tmp_path, tiny_model, tiny_text):
    tok = CharTokenizer.train(tiny_text)
    save(tiny_model(vocab=tok.vocab_size), tok, tmp_path / "data" / "ckpt.pt")
    _, text = run_sample(run_script, "--tokens", 5)
    assert text.startswith("\n") and len(text) == 1 + 5
