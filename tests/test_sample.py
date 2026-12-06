import pytest
from conftest import save_ckpt
from tokenizer import CharTokenizer

# sample.py run as the user would, on tiny random checkpoints: it prints the checkpoint's step and val loss, then the
# prompt followed by exactly --tokens generated tokens.

def save(model, tok, path):
    save_ckpt(model, path, tok, step=7, val=4.25)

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

def test_defaults_read_data_ckpt_safetensors_and_start_from_newline(run_script, tmp_path, tiny_model, tiny_text):
    from common import read_checkpoint, save_safetensors
    tok = CharTokenizer.train(tiny_text)
    save(tiny_model(vocab=tok.vocab_size), tok, tmp_path / "c.pt")
    save_safetensors(read_checkpoint(str(tmp_path / "c.pt")), str(tmp_path / "data" / "ckpt.safetensors"))
    _, text = run_sample(run_script, "--tokens", 5)
    assert text.startswith("\n") and len(text) == 1 + 5

def test_top_k_1_always_picks_the_likeliest_token(run_script, tmp_path, tiny_model, bpe):
    save(tiny_model(vocab=bpe.vocab_size), bpe, tmp_path / "b.pt")
    runs = {run_sample(run_script, "b.pt", "--prompt", "the cat", "--tokens", 10, "--top-k", 1)[1] for _ in range(3)}
    assert len(runs) == 1  # greedy: the same text every time, where top-k 50 samples differently

def test_a_char_model_skips_prompt_characters_it_never_saw(run_script, tmp_path, tiny_model, tiny_text):
    tok = CharTokenizer.train(tiny_text)  # no "é" or "!" in its vocabulary
    save(tiny_model(vocab=tok.vocab_size), tok, tmp_path / "c.pt")
    _, text = run_sample(run_script, "c.pt", "--prompt", "the café!", "--tokens", 5)
    assert text.startswith("the caf") and len(text) == len("the caf") + 5
