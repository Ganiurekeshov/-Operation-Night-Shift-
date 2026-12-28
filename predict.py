import argparse
import os
import re
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class CharCNN(nn.Module):
    def __init__(self, vocab_size, emb_dim=32, num_filters=128, kernel_size=5, dropout=0.3):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.conv = nn.Conv1d(emb_dim, num_filters, kernel_size=kernel_size)
        self.relu = nn.ReLU()
        self.drop = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters, 1)

    def forward(self, x):
        e = self.emb(x).transpose(1, 2)
        h = self.relu(self.conv(e))
        p = h.max(dim=2).values
        return self.fc(self.drop(p)).squeeze(1)


class LogGRU(nn.Module):
    def __init__(self, vocab_size, emb_dim=16, hidden_dim=64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.gru = nn.GRU(emb_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, 1)

    def forward(self, x, lengths):
        e = self.emb(x)
        packed = pack_padded_sequence(e, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, h = self.gru(packed)
        return self.fc(h[-1]).squeeze(1)


@torch.no_grad()
def score_urls(urls, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = CharCNN(ckpt["vocab_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    c2i, L, thr = ckpt["char2idx"], ckpt["max_len"], float(ckpt["threshold"])
    arr = np.zeros((len(urls), L), dtype=np.int64)
    for i, u in enumerate(urls):
        for j, ch in enumerate(str(u)[:L]):
            arr[i, j] = c2i.get(ch, 1)
    scores = torch.sigmoid(model(torch.from_numpy(arr))).numpy()
    alerts = (scores >= thr).astype(int)
    return scores, alerts, thr


@torch.no_grad()
def score_logs(events_col, ckpt_path):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = LogGRU(ckpt["vocab_size"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    e2i, L, thr = ckpt["event2idx"], ckpt["max_len"], float(ckpt["threshold"])
    arr = np.zeros((len(events_col), L), dtype=np.int64)
    lens = np.zeros(len(events_col), dtype=np.int64)
    for i, s in enumerate(events_col):
        toks = re.findall(r"E\d+", str(s))[:L]
        lens[i] = max(len(toks), 1)
        for j, ev in enumerate(toks):
            arr[i, j] = e2i.get(ev, 1)
    scores = torch.sigmoid(model(torch.from_numpy(arr), torch.from_numpy(lens))).numpy()
    alerts = (scores >= thr).astype(int)
    return scores, alerts, thr


def main():
    parser = argparse.ArgumentParser(description="SOC detector CLI for phishing URLs or HDFS log sequences.")
    parser.add_argument("input_csv", help="Input CSV with a 'url' or 'events' column")
    parser.add_argument("-o", "--output", default=None, help="Output CSV path")
    parser.add_argument("--models-dir", default="models", help="Directory containing cnn_url.pt and gru_hdfs.pt")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    cols_lower = {c.lower(): c for c in df.columns}

    if "url" in cols_lower:
        col = cols_lower["url"]
        ckpt_path = os.path.join(args.models_dir, "cnn_url.pt")
        scores, alerts, thr = score_urls(df[col].tolist(), ckpt_path)
        mode = "URL (CharCNN)"
    elif "events" in cols_lower:
        col = cols_lower["events"]
        ckpt_path = os.path.join(args.models_dir, "gru_hdfs.pt")
        scores, alerts, thr = score_logs(df[col].tolist(), ckpt_path)
        mode = "Logs (LogGRU)"
    else:
        raise ValueError(f"CSV must contain a 'url' or 'events' column. Found: {list(df.columns)}")

    df["score"] = np.round(scores, 6)
    df["alert"] = alerts

    out_path = args.output or (os.path.splitext(args.input_csv)[0] + "_scored.csv")
    df.to_csv(out_path, index=False)
    print(f"[{mode}] Scored {len(df)} rows | threshold={thr:.6f} | alerts={int(alerts.sum())} -> {out_path}")


if __name__ == "__main__":
    main()
