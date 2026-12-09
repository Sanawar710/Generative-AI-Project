"""Word-level tokenizer written from scratch (no HuggingFace tokenizers).

Text is lower-cased and split into words, numbers and single punctuation marks.
The vocabulary is the most frequent tokens of the TRAINING split only, so the
validation/test text can contain unseen words that map to <unk>.
"""
import json
import re
from collections import Counter


class WordTokenizer:
    PAD, UNK, BOS, EOS, CLS = "<pad>", "<unk>", "<bos>", "<eos>", "<cls>"
    SPECIALS = [PAD, UNK, BOS, EOS, CLS]          # ids 0..4, in this order
    PATTERN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?|[^\sa-z0-9]")

    def __init__(self, itos):
        self.itos = list(itos)                     # id -> token
        self.stoi = {t: i for i, t in enumerate(self.itos)}   # token -> id
        self.pad_id, self.unk_id, self.bos_id, self.eos_id, self.cls_id = range(5)

    def __len__(self):
        return len(self.itos)

    @classmethod
    def tokenize(cls, text):
        return cls.PATTERN.findall(text.lower())

    @classmethod
    def build(cls, texts, max_vocab=8000, min_freq=2):
        counts = Counter(tok for text in texts for tok in cls.tokenize(text))
        words = [w for w, c in counts.most_common() if c >= min_freq]
        return cls(cls.SPECIALS + words[: max_vocab - len(cls.SPECIALS)])

    def encode(self, text, max_len=None, bos=False, eos=False, cls_token=False):
        ids = [self.stoi.get(t, self.unk_id) for t in self.tokenize(text)]
        prefix = ([self.cls_id] if cls_token else []) + ([self.bos_id] if bos else [])
        suffix = [self.eos_id] if eos else []
        if max_len is not None:                    # truncate the body, keep special tokens
            ids = ids[: max_len - len(prefix) - len(suffix)]
        return prefix + ids + suffix

    def decode(self, ids):
        words = []
        for i in ids:
            if i == self.eos_id:
                break
            if i in (self.pad_id, self.bos_id, self.cls_id):
                continue
            words.append(self.itos[i])
        text = " ".join(words)
        text = re.sub(r" ([.,;:!?)\]%])", r"\1", text)   # no space before closing punctuation
        return re.sub(r"([(\[$]) ", r"\1", text)          # no space after opening punctuation

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.itos, f)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))
