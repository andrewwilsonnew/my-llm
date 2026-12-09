from itertools import islice
import torch
import torch.nn as nn
from tokenizer import BPETokenizer, EOT

# The chat template. Each message is a role token, a newline, then the content; an assistant message ends with EOT,
# which is how the model learns to stop talking. A conversation is these concatenated:
#
#   <|system|>\nYou are helpful.\n<|user|>\nWhat is 2+2?\n<|assistant|>\n4<|endoftext|><|user|>\n...
#
# The role markers are special tokens, so they are always one id each and can't be confused with text.
#
# Tools (tools/): an assistant message may end in a call instead of EOT, written as CALL, then name(argument) and a
# newline. The runtime stops the model there, runs the tool and adds its result as a "tool" message; the model then
# writes a new assistant message that can use it. In the message list the call is the assistant message's "tool_call":
#
#   <|user|>\nWhat is 17 * 23?\n<|assistant|>\n<|tool_call|>calculator(17 * 23)\n<|tool|>\n391\n<|assistant|>\n391.<|endoftext|>
ROLES = {"system": "<|system|>", "user": "<|user|>", "assistant": "<|assistant|>", "tool": "<|tool|>"}
CALL = "<|tool_call|>"
CHAT_TOKENS = [EOT, *ROLES.values(), CALL]

# Gives a base model's tokenizer the role and call tokens (and EOT, if it predates it), growing the tied embedding/output
# matrix to match. New rows start at the mean of the existing ones plus a little noise: an average token, so the new
# ids don't start with extreme logits, and not quite identical, so their gradients separate them.
def add_chat_tokens(model, tok):
    if not isinstance(tok, BPETokenizer):
        raise SystemExit("chat fine-tuning needs a BPE model (train.py --bpe); a char model can't add role tokens")
    tok.add_special(CHAT_TOKENS)
    old = model.embed.weight.data
    if tok.vocab_size > old.shape[0]:
        extra = old.mean(0) + 0.01 * old.std() * torch.randn(tok.vocab_size - old.shape[0], old.shape[1], device=old.device)
        model.embed = nn.Embedding.from_pretrained(torch.cat([old, extra]), freeze=False)
        model.head = nn.Linear(old.shape[1], tok.vocab_size, bias=False, device=old.device)
        model.head.weight = model.embed.weight  # keep the weights tied
        model.cfg.vocab_size = tok.vocab_size

def role_ids(tok):
    return {tok.tok.token_to_id(t) for t in ROLES.values()}

# The text pieces of a message's body, each encoded on its own so text never merges with a marker: the content, and
# for an assistant message that calls a tool, the call (which follows the CALL token, in place of EOT).
def body_texts(m):
    if m["role"] != "assistant":
        return [m["content"].strip() + "\n"]
    return [m["content"].strip()] + ([m["tool_call"].strip() + "\n"] if m.get("tool_call") else [])

def join_body(tok, m, pieces):
    if m["role"] != "assistant":
        return pieces[0]
    return pieces[0] + ([tok.tok.token_to_id(CALL)] + pieces[1] if m.get("tool_call") else [tok.eot])

# Encodes one message to ids, and a mask that is True for the tokens the model should learn to produce: the
# assistant's content and its closing EOT, or its tool call. Everything the user or system wrote, tool results, and
# the role markers are context only.
def encode_message(tok, m):
    head = tok.encode(ROLES[m["role"]] + "\n")
    body = join_body(tok, m, [tok.encode(t) for t in body_texts(m)])
    return head + body, [False] * len(head) + [m["role"] == "assistant"] * len(body)

# A conversation (a list of {"role", "content"} dicts) is its messages' encodings concatenated. serve.py builds prompts
# with this same function, so inference sees exactly the tokens training did. generation_prompt appends
# "<|assistant|>\n", the cue for the model to reply.
def encode_chat(tok, messages, generation_prompt=False):
    ids, mask = [], []
    for m in messages:
        i, k = encode_message(tok, m)
        ids, mask = ids + i, mask + k
    if generation_prompt:
        head = tok.encode(ROLES["assistant"] + "\n")
        ids, mask = ids + head, mask + [False] * len(head)
    return ids, mask

# The prompt for the model's next reply, in at most max_len tokens. A conversation longer than that loses its oldest
# turns whole, starting again at a user turn, and keeps its system prompt: cutting it to the model's last max_len
# tokens instead would drop the instructions and start mid-message. The latest message is always kept.
def chat_prompt(tok, messages, max_len):
    system = [m for m in messages[:1] if m["role"] == "system"]
    turns = messages[len(system):]
    while True:
        ids = encode_chat(tok, system + turns, generation_prompt=True)[0]
        if len(ids) <= max_len or len(turns) <= 1:
            return ids
        turns = turns[1:]
        while len(turns) > 1 and turns[0]["role"] != "user":
            turns = turns[1:]

# Cuts a conversation to fit max_len tokens by keeping whole turns from the start, up to the last assistant reply that
# fits, so no example ends mid-answer. None if not even the first reply fits.
def fit_chat(tok, messages, max_len):
    ids, mask, best = [], [], None
    for m in messages:
        i, k = encode_message(tok, m)
        ids, mask = ids + i, mask + k
        if len(ids) > max_len:
            break
        if m["role"] == "assistant":
            best = (ids, mask)
    return best

# fit_chat for many conversations at once, with identical results. Encoding message by message makes millions of tiny
# tokenizer calls (on 460K conversations that took ~20 minutes on a pod's CPU). Here every message line of the batch
# goes to the Rust tokenizer in one encode_batch call, which spreads them over all cores. Lines are split exactly as
# BPETokenizer.encode splits them, so the ids match; the role markers are encoded once and reused.
def fit_chats(tok, conversations, max_len):
    heads = {r: tok.encode(marker + "\n") for r, marker in ROLES.items()}
    lines, counts = [], []
    for messages in conversations:
        for m in messages:
            for text in body_texts(m):
                split = text.splitlines(keepends=True)
                lines += split
                counts.append(len(split))
    encoded = iter(tok.tok.encode_batch(lines))
    pieces = iter([[i for e in islice(encoded, n) for i in e.ids] for n in counts])
    out = []
    for messages in conversations:
        ids, mask, fits = [], [], 0  # fits: length up to the end of the last assistant reply within max_len
        for m in messages:
            body = join_body(tok, m, [next(pieces) for _ in body_texts(m)])
            if len(ids) > max_len:  # already past the window: skip the rest of this conversation's messages
                continue
            head, reply = heads[m["role"]], m["role"] == "assistant"
            ids += head + body
            mask += [False] * len(head) + [reply] * len(body)
            if reply and len(ids) <= max_len:
                fits = len(ids)
        out.append((ids[:fits], mask[:fits]) if fits else None)
    return out
