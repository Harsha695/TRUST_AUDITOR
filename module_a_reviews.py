"""
Module A - Coordinated fake-review detector (YelpChi fraud graph)

Compares:
  1) Baseline  : classifier on per-review features only (no graph)  -> "existing approach"
  2) GraphSAGE : same features + reviewer/product/time connections  -> "our approach"

Data: YelpChi.mat (from the CARE-GNN repo, data/YelpChi.zip). Unzip it and put the
.mat file next to this script (or pass --mat path). Expected keys:
  features, label, homo, net_rur, net_rtr, net_rsr
Relations: R-U-R (same user), R-T-R (same product + same month), R-S-R (same product + same rating)

Run:  python module_a_reviews.py --mat YelpChi.mat
"""
import argparse
import os
import joblib
import numpy as np
import pandas as pd
import scipy.io as sio
import scipy.sparse as sp
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, f1_score, average_precision_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import subgraph


def load_data(path):
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    m = sio.loadmat(path)
    keys = [k for k in m.keys() if not k.startswith("__")]
    print("Keys in file:", keys)
    for req in ("features", "label", "homo"):
        if req not in m:
            raise KeyError(f"Missing required key '{req}' in {path}. Found: {keys}")

    X = m["features"]
    X = X.toarray() if sp.issparse(X) else np.asarray(X)
    y = np.asarray(m["label"]).flatten().astype(int)
    if X.ndim != 2 or len(y) != X.shape[0]:
        raise ValueError(f"Shape mismatch: features {X.shape}, label {y.shape}")
    if not set(np.unique(y)).issubset({0, 1}) or len(np.unique(y)) < 2:
        raise ValueError(f"Expected binary labels {{0, 1}} with both classes present; found {np.unique(y)}")

    A = m["homo"]
    A = A.tocoo() if sp.issparse(A) else sp.coo_matrix(A)
    if A.shape != (len(y), len(y)):
        raise ValueError(f"Adjacency shape {A.shape} does not match node count {len(y)}")
    edge_index = torch.tensor(np.vstack([A.row, A.col]), dtype=torch.long)
    return X.astype(np.float32), y, edge_index


class FarmGNN(torch.nn.Module):
    def __init__(self, in_dim, hidden=64, dropout=0.3):
        super().__init__()
        self.c1 = SAGEConv(in_dim, hidden)
        self.c2 = SAGEConv(hidden, hidden)
        self.out = torch.nn.Linear(hidden, 2)
        self.dropout = dropout

    def forward(self, x, edge_index):
        x = F.relu(self.c1(x, edge_index))
        x = F.dropout(x, self.dropout, self.training)
        x = F.relu(self.c2(x, edge_index))
        return self.out(x)


def best_f1(y_true, prob):
    """F1 of the fake class at the best threshold (chosen on the data passed in)."""
    best, thr = -1.0, 0.5
    for t in np.linspace(0.05, 0.95, 19):
        f = f1_score(y_true, prob >= t, zero_division=0)
        if f > best:
            best, thr = f, float(t)
    return best, thr


def main(args):
    if args.epochs < 1:
        raise ValueError(f"--epochs must be >= 1, got {args.epochs}")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    X, y, edge_index = load_data(args.mat)
    n = len(y)
    print(f"Nodes (reviews): {n}, edges: {edge_index.shape[1]}, fake rate: {y.mean():.3f}")

    idx = np.arange(n)
    # Reviews 0..3304 in YelpChi are unlabeled-ish in some versions; we simply split stratified
    train_idx, rest = train_test_split(idx, train_size=0.4, stratify=y, random_state=args.seed)
    val_idx, test_idx = train_test_split(rest, test_size=2 / 3, stratify=y[rest], random_state=args.seed)
    train_idx = np.sort(train_idx)
    val_idx = np.sort(val_idx)
    test_idx = np.sort(test_idx)

    if len(np.unique(y[train_idx])) < 2 or len(np.unique(y[val_idx])) < 2 or len(np.unique(y[test_idx])) < 2:
        raise ValueError("Train/validation/test splits must each contain both classes.")

    scaler = StandardScaler().fit(X[train_idx])
    Xs = scaler.transform(X).astype(np.float32)

    # ---------- 1) Baseline: features only, no graph ----------
    base = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=args.seed)
    base.fit(Xs[train_idx], y[train_idx])
    pb_val = base.predict_proba(Xs[val_idx])[:, 1]
    pb_test = base.predict_proba(Xs[test_idx])[:, 1]
    _, thr_b = best_f1(y[val_idx], pb_val)
    res = {
        "Baseline (features only)": (
            roc_auc_score(y[test_idx], pb_test),
            average_precision_score(y[test_idx], pb_test),
            f1_score(y[test_idx], pb_test >= thr_b, zero_division=0),
        )
    }

    # ---------- 2) GraphSAGE (leak-free induced subgraphs for train and val) ----------
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x_t = torch.tensor(Xs, device=dev)
    y_t = torch.tensor(y, dtype=torch.long, device=dev)
    ei = edge_index.to(dev)

    train_mask = torch.zeros(n, dtype=torch.bool, device=dev)
    train_mask[torch.tensor(train_idx, dtype=torch.long, device=dev)] = True
    val_mask = torch.zeros(n, dtype=torch.bool, device=dev)
    val_mask[torch.tensor(val_idx, dtype=torch.long, device=dev)] = True
    train_val_mask = train_mask | val_mask

    # Training sees ONLY training nodes and intra-train edges (zero val/test feature, edge, or label leakage)
    train_ei, _ = subgraph(train_mask, ei, relabel_nodes=True, num_nodes=n)
    x_train = x_t[train_mask]
    y_train = y_t[train_mask]

    # Validation sees train+val subgraph (zero test feature, edge, or label leakage)
    tv_ei, _ = subgraph(train_val_mask, ei, relabel_nodes=True, num_nodes=n)
    x_tv = x_t[train_val_mask]
    val_in_tv = val_mask[train_val_mask].cpu().numpy()

    hidden = 64
    dropout = 0.3
    model = FarmGNN(Xs.shape[1], hidden=hidden, dropout=dropout).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    pos_rate = float(y[train_idx].mean())
    w = torch.tensor([1.0, (1.0 - pos_rate) / pos_rate], dtype=torch.float32, device=dev)

    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    for epoch in range(1, args.epochs + 1):
        model.train()
        opt.zero_grad()
        out = model(x_train, train_ei)
        loss = F.cross_entropy(out, y_train, weight=w)
        loss.backward()
        opt.step()

        if epoch % 10 == 0 or epoch == args.epochs:
            model.eval()
            with torch.no_grad():
                p_tv = F.softmax(model(x_tv, tv_ei), dim=1)[:, 1].cpu().numpy()
            v_auc = roc_auc_score(y[val_idx], p_tv[val_in_tv])
            print(f"epoch {epoch:3d} | loss {loss.item():.4f} | val AUC {v_auc:.4f}")
            if v_auc > best_val:
                best_val = float(v_auc)
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()
    with torch.no_grad():
        p_tv_best = F.softmax(model(x_tv, tv_ei), dim=1)[:, 1].cpu().numpy()
        p_all = F.softmax(model(x_t, ei), dim=1)[:, 1].cpu().numpy()

    _, thr_g = best_f1(y[val_idx], p_tv_best[val_in_tv])
    res["GraphSAGE (features + graph)"] = (
        roc_auc_score(y[test_idx], p_all[test_idx]),
        average_precision_score(y[test_idx], p_all[test_idx]),
        f1_score(y[test_idx], p_all[test_idx] >= thr_g, zero_division=0),
    )

    table = pd.DataFrame(res, index=["AUC", "Avg Precision", "F1 (fake class)"]).T.round(4)
    print("\n=== Test-set results (thresholds tuned on validation set) ===")
    print(table)
    table.to_csv("results_module_a.csv")

    # Save reproducible checkpoint and fitted scaler for downstream inference
    joblib.dump(scaler, "module_a_scaler.joblib")
    torch.save(
        {
            "model_state_dict": best_state,
            "in_dim": int(Xs.shape[1]),
            "hidden": hidden,
            "dropout": dropout,
            "seed": int(args.seed),
            "best_val_auc": best_val,
            "threshold": thr_g,
            "torch_version": str(torch.__version__),
        },
        "module_a_graphsage.pt",
    )

    # Save per-review fake probability for the fusion step / demo
    pd.DataFrame({"review_id": idx, "fake_prob": p_all, "label": y}).to_csv("review_scores.csv", index=False)
    print("\nSaved: results_module_a.csv, review_scores.csv, module_a_graphsage.pt, module_a_scaler.joblib")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mat", default="YelpChi.mat")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    main(ap.parse_args())
