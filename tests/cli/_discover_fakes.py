from types import SimpleNamespace

import numpy as np


class FakeAdmissionEmbedder:
    def __init__(self):
        self.model = SimpleNamespace(tokenizer=FakeTokenizer())

    def embed(self, texts, batch_size=None, parallel=None):
        return [np.ones(768, dtype=np.float32) for _ in texts]


class FakeTokenizer:
    def __init__(self):
        self.truncation = None

    def enable_truncation(self, *, max_length):
        self.truncation = {"max_length": max_length}
