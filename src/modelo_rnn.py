"""Red neuronal recurrente (Embedding + BiGRU + pooling + MLP) en PyTorch para
clasificación de sentimiento, con su tokenizador/vocabulario propio."""
from collections import Counter

import numpy as np
import torch
import torch.nn as nn

PAD, UNK = 0, 1


class Vocabulario:
    def __init__(self, max_tokens=30000, min_freq=3, max_len=160):
        self.max_tokens, self.min_freq, self.max_len = max_tokens, min_freq, max_len
        self.stoi = {}

    def fit(self, textos):
        cnt = Counter(tok for t in textos for tok in t.split())
        comunes = [w for w, c in cnt.most_common(self.max_tokens - 2) if c >= self.min_freq]
        self.stoi = {w: i + 2 for i, w in enumerate(comunes)}
        return self

    def __len__(self):
        return len(self.stoi) + 2

    def codificar(self, textos):
        """Tokeniza, mapea a índices y aplica padding/truncado (se conserva el
        inicio y el final del texto, donde suele estar la opinión)."""
        X = np.zeros((len(textos), self.max_len), dtype=np.int64)
        mitad = self.max_len // 2
        for i, t in enumerate(textos):
            ids = [self.stoi.get(w, UNK) for w in t.split()]
            if len(ids) > self.max_len:
                ids = ids[:mitad] + ids[-(self.max_len - mitad):]
            X[i, :len(ids)] = ids
        return X


class BiGRUSentimiento(nn.Module):
    def __init__(self, vocab_size, emb_dim=96, hidden=96, n_num=0, n_clases=3, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=PAD)
        self.gru = nn.GRU(emb_dim, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(dropout)
        self.n_num = n_num
        self.head = nn.Sequential(
            nn.Linear(4 * hidden + n_num, 128), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(128, n_clases))

    def forward(self, x, num=None):
        mask = (x != PAD).unsqueeze(-1).float()
        h, _ = self.gru(self.drop(self.emb(x)))
        h_mean = (h * mask).sum(1) / mask.sum(1).clamp(min=1)          # mean pooling
        h_max = (h - (1 - mask) * 1e4).max(1).values                    # max pooling
        z = torch.cat([h_mean, h_max] + ([num] if self.n_num else []), dim=1)
        return self.head(z)


@torch.no_grad()
def predecir_proba(modelo, X, num=None, batch=1024):
    modelo.eval()
    out = []
    for i in range(0, len(X), batch):
        xb = torch.from_numpy(X[i:i + batch])
        nb = torch.from_numpy(num[i:i + batch]) if num is not None else None
        out.append(torch.softmax(modelo(xb, nb), dim=1).numpy())
    return np.vstack(out)
