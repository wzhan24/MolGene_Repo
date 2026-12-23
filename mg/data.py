"""Token dataset. Right padding, PAD/BOS/EOS = 0/1/2, matching the vocabulary
the backbone was pretrained with.

Trimmed from MolGene_v1/1106/data.py: the conditional dataset and the loader
helper are gone. Conditions here travel as a separate tensor indexed by the
same batch indices (see finetune.py), because the condition vector is dense
and small and keeping it out of the collate path makes the pairing between a
molecule and its condition explicit at the call site.
"""
import torch
import torch.utils.data as tud

from .model import PAD_IDX


class SmilesDataset(tud.Dataset):
    def __init__(self, smiles, vocab, tokenizer, max_len=None):
        self.smiles = list(smiles)
        self.vocab = vocab
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, i):
        toks = self.tokenizer.tokenize(self.smiles[i])
        if self.max_len is not None:
            toks = toks[: self.max_len]
        return torch.tensor(self.vocab.encode(toks), dtype=torch.long)

    @staticmethod
    def collate(batch):
        T = max(x.size(0) for x in batch)
        out = torch.full((len(batch), T), PAD_IDX, dtype=torch.long)
        for i, x in enumerate(batch):
            out[i, : x.size(0)] = x
        return out
