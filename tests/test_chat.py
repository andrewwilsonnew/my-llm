import pytest
import torch
from chat import ROLES, add_chat_tokens, encode_chat, fit_chat
from tokenizer import EOT, CharTokenizer

# 3. The chat template, loss mask, truncation and vocab growth.

CONVO = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "What is 2+2?"},
         {"role": "assistant", "content": "4."}, {"role": "user", "content": "And 3+3?"},
         {"role": "assistant", "content": "6."}]

@pytest.fixture
def chat_tok(bpe):
    import copy
    tok = copy.deepcopy(bpe)
    tok.add_special([EOT, *ROLES.values()])
    return tok

def decode(tok, ids):
    return tok.tok.decode(ids, skip_special_tokens=False)

def test_template_and_mask(chat_tok):
    ids, mask = encode_chat(chat_tok, CONVO)
    assert decode(chat_tok, ids) == ("<|system|>\nBe brief.\n<|user|>\nWhat is 2+2?\n<|assistant|>\n4.<|endoftext|>"
                                     "<|user|>\nAnd 3+3?\n<|assistant|>\n6.<|endoftext|>")
    # Only the assistant's words and its closing EOT are trained on; never the user, system or role markers.
    assert decode(chat_tok, [i for i, k in zip(ids, mask) if k]) == "4.<|endoftext|>6.<|endoftext|>"

def test_generation_prompt_ends_with_assistant_cue(chat_tok):
    ids, mask = encode_chat(chat_tok, CONVO[:4], generation_prompt=True)
    assert decode(chat_tok, ids).endswith("And 3+3?\n<|assistant|>\n")
    assert not any(mask[-2:])

def test_fit_chat_cuts_at_a_reply_boundary(chat_tok):
    full = encode_chat(chat_tok, CONVO)[0]
    first_reply = encode_chat(chat_tok, CONVO[:3])[0]
    assert fit_chat(chat_tok, CONVO, len(full))[0] == full
    assert fit_chat(chat_tok, CONVO, len(full) - 1)[0] == first_reply  # second reply doesn't fit: keep the first whole
    assert fit_chat(chat_tok, CONVO, len(first_reply) - 1) is None     # not even the first reply fits

def test_add_chat_tokens_grows_vocab_and_keeps_weights(tiny_model, bpe):
    import copy
    tok, m = copy.deepcopy(bpe), tiny_model(vocab=bpe.vocab_size)
    old = m.embed.weight.detach().clone()
    add_chat_tokens(m, tok)
    assert tok.vocab_size == bpe.vocab_size + len(ROLES)  # EOT was already there
    assert m.cfg.vocab_size == tok.vocab_size == m.embed.weight.shape[0]
    assert torch.equal(m.embed.weight[:old.shape[0]], old)
    assert m.head.weight is m.embed.weight  # still tied
    assert m(torch.tensor([[tok.vocab_size - 1]]))[0].shape[-1] == tok.vocab_size

def test_char_model_cannot_be_chat_tuned(tiny_model):
    with pytest.raises(SystemExit):
        add_chat_tokens(tiny_model(vocab=5), CharTokenizer(list("abcde")))
