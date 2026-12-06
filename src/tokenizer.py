from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

EOT = "<|endoftext|>"  # marks the end of a document (get_wikipedia.py puts one after each article), as in GPT-2

# One id per distinct character: tiny vocab, but every word costs one token per letter.
class CharTokenizer:
    def __init__(self, chars):
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}
        self.vocab_size = len(chars)
        self.eot = None  # a char model has no document-end token

    @classmethod
    def train(cls, text):
        return cls(sorted(set(text)))

    def encode(self, text):
        return [self.stoi[c] for c in text]

    def decode(self, ids):
        return "".join(self.chars[i] for i in ids)

    def state(self):
        return {"kind": "char", "chars": self.chars}

# Byte-level BPE: starts from the 256 byte values and repeatedly merges the most frequent adjacent pair,
# so common words and suffixes ("thou", "ing", "MENENIUS:") become single tokens. Any text is encodable.
class BPETokenizer:
    def __init__(self, tok):
        self.tok = tok
        self.vocab_size = tok.get_vocab_size()
        self.eot = tok.token_to_id(EOT)  # None for tokenizers trained before EOT existed

    # texts: the training text as one string, or an iterable of chunks so a big corpus never sits in memory whole.
    @classmethod
    def train(cls, texts, vocab_size):
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)  # merges never cross word boundaries
        tok.decoder = decoders.ByteLevel()
        # A special token is matched whole in the input before BPE runs, so EOT is always one id, never merged into text.
        trainer = trainers.BpeTrainer(vocab_size=vocab_size, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
                                      special_tokens=[EOT])
        texts = [texts] if isinstance(texts, str) else texts
        tok.train_from_iterator((t.splitlines(keepends=True) for t in texts), trainer)  # one list of lines per chunk
        return cls(tok)

    # Line by line, so the Rust tokenizer spreads a big corpus over every core; whole-text encode is single-threaded.
    def encode(self, text):
        return [i for e in self.tok.encode_batch(text.splitlines(keepends=True)) for i in e.ids]

    def decode(self, ids):
        return self.tok.decode(ids)

    # Adds tokens (e.g. chat role markers) a trained tokenizer lacks; new ids go at the end of the vocab, so the model's
    # embedding must grow to match (chat.add_chat_tokens does both).
    def add_special(self, tokens):
        self.tok.add_special_tokens(tokens)
        self.vocab_size = self.tok.get_vocab_size()
        self.eot = self.tok.token_to_id(EOT)
        return [self.tok.token_to_id(t) for t in tokens]

    def state(self):
        return {"kind": "bpe", "json": self.tok.to_str()}

# Encodes a prompt to generate from. A char tokenizer can't encode characters it never saw in training, so those are
# dropped rather than failing; an empty prompt becomes a newline, so there is always something to continue.
def encode_prompt(tok, text):
    if isinstance(tok, CharTokenizer):
        text = "".join(c for c in text if c in tok.stoi)
    return tok.encode(text) or tok.encode("\n")

# Rebuilds the tokenizer stored in a checkpoint; checkpoints from before tokenizer.py only stored "chars".
def from_checkpoint(ckpt):
    s = ckpt.get("tokenizer") or {"kind": "char", "chars": ckpt["chars"]}
    return CharTokenizer(s["chars"]) if s["kind"] == "char" else BPETokenizer(Tokenizer.from_str(s["json"]))
