"""The HOF + density surrogate: a GNN over molecular graphs.

This is the evaluation oracle. The generator is asked for a molecule with a
given (HOF, density); the surrogate says what the molecule it produced
actually has; the gap between the two is what the final table reports.

Architecture and featurization come from `intern/surrogate/surrogate.ipynb`:
5 node features, 3 edge features, two GINEConv layers, mean pooling with the
graph size appended, a 3-layer MLP head predicting both targets jointly.
Targets are z-scored, and the scaler statistics travel inside the checkpoint
so a saved surrogate is usable without its training data.

Read the error figures in `--surrogate_metrics` before reading any number
this thing produces. On a 425-molecule held-out split it has MAE 157 kJ/mol
on HOF and 0.059 g/cm^3 on density, against target standard deviations of 508
and 0.258. Density is well predicted (r = 0.94); HOF is not nearly as good
(r = 0.89, with the error around 31% of a standard deviation). A generated
molecule's measured HOF error is therefore substantially the surrogate's own
error, and the two cannot be separated from one side of the comparison.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdchem
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

RDLogger.DisableLog("rdApp.*")

HYBRIDIZATION = {
    rdchem.HybridizationType.SP: 1,
    rdchem.HybridizationType.SP2: 2,
    rdchem.HybridizationType.SP3: 3,
    rdchem.HybridizationType.SP3D: 4,
    rdchem.HybridizationType.SP3D2: 5,
    rdchem.HybridizationType.OTHER: 0,
}
BOND_TYPE = {
    rdchem.BondType.SINGLE: 0,
    rdchem.BondType.DOUBLE: 1,
    rdchem.BondType.TRIPLE: 2,
    rdchem.BondType.AROMATIC: 3,
}
TARGET_NAMES = ["hof", "density"]


def smiles_to_pyg(smiles, y=None):
    """SMILES -> PyG Data. `y` is [hof, density], or None at inference.

    Returns None for anything with no atoms, which includes the empty string.
    RDKit parses "" into a real Mol with zero atoms rather than returning
    None, and a generator that emits EOS as its first token produces exactly
    that. Such a graph has no nodes, PyG's collation silently drops it from
    the batch, and the prediction array then comes back shorter than the
    input list -- which surfaces far away as a shape mismatch while writing
    results. Rejecting it here makes it a NaN row, the same as a SMILES that
    does not parse at all.
    """
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None

    x = torch.tensor(
        [[atom.GetAtomicNum(),
          atom.GetFormalCharge(),
          HYBRIDIZATION.get(atom.GetHybridization(), 0),
          int(atom.GetIsAromatic()),
          atom.GetTotalNumHs()] for atom in mol.GetAtoms()],
        dtype=torch.float,
    )

    src, dst, edge_attrs = [], [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        feat = [BOND_TYPE.get(bond.GetBondType(), 0),
                int(bond.GetIsConjugated()),
                int(bond.IsInRing())]
        src += [i, j]
        dst += [j, i]
        edge_attrs += [feat, feat]

    if not src:  # single atom, or no bonds
        edge_index = torch.zeros((2, 0), dtype=torch.long)
        edge_attr = torch.zeros((0, 3), dtype=torch.float)
    else:
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float)

    data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr, smiles=smiles)
    if y is not None:
        data.y = torch.tensor([y], dtype=torch.float)
    return data


class PropertyPredictorGNN(nn.Module):
    def __init__(self, node_feat_dim=5, edge_feat_dim=3, hidden_dim=32,
                 output_dim=2, conv_type="gine", dropout=0.2):
        super().__init__()
        from torch_geometric.nn import GINEConv, NNConv, global_mean_pool
        self._pool = global_mean_pool
        self.conv_type = conv_type.lower()
        self.dropout = dropout
        self.node_encoder = nn.Linear(node_feat_dim, hidden_dim)
        self.edge_encoder = nn.Linear(edge_feat_dim, hidden_dim)

        if self.conv_type == "gine":
            def make_mlp():
                return nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
            self.conv1 = GINEConv(make_mlp(), edge_dim=hidden_dim)
            self.conv2 = GINEConv(make_mlp(), edge_dim=hidden_dim)
        elif self.conv_type == "nn":
            def make_edge_nn():
                return nn.Sequential(
                    nn.Linear(hidden_dim, hidden_dim),
                    nn.ReLU(),
                    nn.Linear(hidden_dim, hidden_dim * hidden_dim),
                )
            self.conv1 = NNConv(hidden_dim, hidden_dim, make_edge_nn(), aggr="mean")
            self.conv2 = NNConv(hidden_dim, hidden_dim, make_edge_nn(), aggr="mean")
        else:
            raise ValueError("conv_type must be 'gine' or 'nn'")

        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

    def forward(self, data):
        x, edge_index = data.x, data.edge_index
        edge_attr, batch = data.edge_attr, data.batch

        x = self.node_encoder(x)
        edge_attr = self.edge_encoder(edge_attr)

        x = F.dropout(F.relu(self.conv1(x, edge_index, edge_attr)),
                      p=self.dropout, training=self.training)
        x = F.dropout(F.relu(self.conv2(x, edge_index, edge_attr)),
                      p=self.dropout, training=self.training)

        x = self._pool(x, batch)
        graph_size = torch.bincount(batch, minlength=x.size(0)).float().unsqueeze(1)
        return self.mlp(torch.cat([x, graph_size], dim=-1))


class Surrogate:
    """A loaded surrogate plus its target scaler.

    `predict(smiles_list)` returns an (n, 2) array in physical units -- kJ/mol
    and g/cm^3 -- with a row of NaN for any SMILES RDKit refuses. Rows line up
    with the input list, so the caller can keep generation i paired with the
    condition that asked for it.
    """

    def __init__(self, model, scaler_mean, scaler_scale, device,
                 target_names=TARGET_NAMES, metrics=None):
        self.model = model.to(device).eval()
        self.mean = np.asarray(scaler_mean, dtype=np.float64)
        self.scale = np.asarray(scaler_scale, dtype=np.float64)
        self.device = device
        self.target_names = list(target_names)
        self.metrics = metrics or {}

    @classmethod
    def load(cls, path, device="cpu"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        model = PropertyPredictorGNN(**ck["config"])
        model.load_state_dict(ck["state_dict"])
        return cls(model, ck["scaler_mean"], ck["scaler_scale"], device,
                   ck.get("target_names", TARGET_NAMES), ck.get("metrics"))

    @torch.no_grad()
    def predict(self, smiles_list, batch_size=256, progress_desc=None):
        n = len(smiles_list)
        out = np.full((n, len(self.target_names)), np.nan, dtype=np.float64)

        graphs, keep = [], []
        for i, smi in enumerate(smiles_list):
            g = smiles_to_pyg(smi)
            if g is not None:
                graphs.append(g)
                keep.append(i)
        if not graphs:
            return out

        loader = DataLoader(graphs, batch_size=batch_size, shuffle=False)
        if progress_desc:
            from .progress import progress
            loader = progress(loader, desc=progress_desc)

        preds = []
        for batch in loader:
            preds.append(self.model(batch.to(self.device)).cpu().numpy())
        preds = np.concatenate(preds, axis=0)

        out[np.asarray(keep)] = preds * self.scale + self.mean
        return out
