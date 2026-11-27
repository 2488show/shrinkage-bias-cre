"""Chapter 3 fair ablation: fine-tune Malinois on compose (per-cell) vs direct (MinGap).

Both arms initialize from the same pretrained Malinois checkpoint, fine-tune with
identical budget, only the training target differs.

Architecture extracted from boda2 (MIT license, github.com/sjgosai/boda2).
"""
import argparse
import json
import logging
import math
import os
import random
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from torch.utils.data import Dataset, DataLoader

logging.basicConfig(
    format="%(asctime)s %(message)s", datefmt="%H:%M:%S", level=logging.INFO
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Architecture (from boda2, MIT license)
# ---------------------------------------------------------------------------

def get_padding(kernel_size):
    left = (kernel_size - 1) // 2
    right = kernel_size - 1 - left
    return [max(0, x) for x in [left, right]]


class Conv1dNorm(nn.Module):
    def __init__(self, in_ch, out_ch, ks, batch_norm=True, weight_norm=False):
        super().__init__()
        self.conv = nn.Conv1d(in_ch, out_ch, ks, stride=1, padding=0)
        if weight_norm:
            self.conv = nn.utils.weight_norm(self.conv)
        if batch_norm:
            self.bn_layer = nn.BatchNorm1d(out_ch)

    def forward(self, x):
        try:
            return self.bn_layer(self.conv(x))
        except AttributeError:
            return self.conv(x)


class LinearNorm(nn.Module):
    def __init__(self, in_f, out_f, batch_norm=True, weight_norm=False):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f)
        if weight_norm:
            self.linear = nn.utils.weight_norm(self.linear)
        if batch_norm:
            self.bn_layer = nn.BatchNorm1d(out_f)

    def forward(self, x):
        try:
            return self.bn_layer(self.linear(x))
        except AttributeError:
            return self.linear(x)


class GroupedLinear(nn.Module):
    def __init__(self, in_gs, out_gs, groups):
        super().__init__()
        self.in_gs, self.out_gs, self.groups = in_gs, out_gs, groups
        self.weight = nn.Parameter(torch.zeros(groups, in_gs, out_gs))
        self.bias = nn.Parameter(torch.zeros(groups, 1, out_gs))
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(3))
        fan_in, _ = nn.init._calculate_fan_in_and_fan_out(self.weight)
        bound = 1 / math.sqrt(fan_in)
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        r = x.permute(1, 0).reshape(self.groups, self.in_gs, -1).permute(0, 2, 1)
        h = torch.bmm(r, self.weight) + self.bias
        return h.permute(0, 2, 1).reshape(self.out_gs * self.groups, -1).permute(1, 0)


class BranchedLinear(nn.Module):
    def __init__(self, in_f, hidden_gs, out_gs, n_branches, n_layers,
                 activation='ReLU', dropout_p=0.5):
        super().__init__()
        self.n_layers = n_layers
        self.n_branches = n_branches
        self.nonlin = getattr(nn, activation)()
        self.dropout = nn.Dropout(p=dropout_p)
        cur = in_f
        for i in range(n_layers):
            o = out_gs if i + 1 == n_layers else hidden_gs
            setattr(self, f'branched_layer_{i+1}', GroupedLinear(cur, o, n_branches))
            cur = hidden_gs

    def forward(self, x):
        hook = x.repeat(1, self.n_branches)
        i = -1
        for i in range(self.n_layers - 1):
            hook = self.dropout(self.nonlin(
                getattr(self, f'branched_layer_{i+1}')(hook)))
        hook = getattr(self, f'branched_layer_{i+2}')(hook)
        return hook


class BassetBranched(nn.Module):
    def __init__(self, input_len=600,
                 conv1_channels=300, conv1_kernel_size=19,
                 conv2_channels=200, conv2_kernel_size=11,
                 conv3_channels=200, conv3_kernel_size=7,
                 n_linear_layers=1, linear_channels=1000,
                 linear_activation='ReLU', linear_dropout_p=0.3,
                 n_branched_layers=3, branched_channels=140,
                 branched_activation='ReLU', branched_dropout_p=0.5,
                 n_outputs=3,
                 use_batch_norm=True, use_weight_norm=False):
        super().__init__()
        self.n_linear_layers = n_linear_layers
        p1 = get_padding(conv1_kernel_size)
        p2 = get_padding(conv2_kernel_size)
        p3 = get_padding(conv3_kernel_size)

        self.pad1 = nn.ConstantPad1d(p1, 0.)
        self.conv1 = Conv1dNorm(4, conv1_channels, conv1_kernel_size,
                                batch_norm=use_batch_norm, weight_norm=use_weight_norm)
        self.pad2 = nn.ConstantPad1d(p2, 0.)
        self.conv2 = Conv1dNorm(conv1_channels, conv2_channels, conv2_kernel_size,
                                batch_norm=use_batch_norm, weight_norm=use_weight_norm)
        self.pad3 = nn.ConstantPad1d(p3, 0.)
        self.conv3 = Conv1dNorm(conv2_channels, conv3_channels, conv3_kernel_size,
                                batch_norm=use_batch_norm, weight_norm=use_weight_norm)
        self.pad4 = nn.ConstantPad1d((1, 1), 0.)
        self.maxpool_3 = nn.MaxPool1d(3)
        self.maxpool_4 = nn.MaxPool1d(4)

        ff = self._get_flatten_factor(input_len)
        flatten_dim = conv3_channels * ff
        for i in range(n_linear_layers):
            in_ch = flatten_dim if i == 0 else linear_channels
            setattr(self, f'linear{i+1}',
                    LinearNorm(in_ch, linear_channels,
                               batch_norm=use_batch_norm, weight_norm=use_weight_norm))
        last_ch = linear_channels if n_linear_layers > 0 else flatten_dim
        self.branched = BranchedLinear(last_ch, branched_channels, branched_channels,
                                       n_outputs, n_branched_layers,
                                       branched_activation, branched_dropout_p)
        self.output = GroupedLinear(branched_channels, 1, n_outputs)
        self.nonlin = getattr(nn, linear_activation)()
        self.dropout = nn.Dropout(p=linear_dropout_p)

    @staticmethod
    def _get_flatten_factor(input_len):
        h = input_len
        assert h % 3 == 0; h //= 3
        assert h % 4 == 0; h //= 4
        assert (h + 2) % 4 == 0
        return (h + 2) // 4

    def encode(self, x):
        h = self.nonlin(self.conv1(self.pad1(x)))
        h = self.maxpool_3(h)
        h = self.nonlin(self.conv2(self.pad2(h)))
        h = self.maxpool_4(h)
        h = self.nonlin(self.conv3(self.pad3(h)))
        h = self.maxpool_4(self.pad4(h))
        return torch.flatten(h, start_dim=1)

    def decode(self, x):
        h = x
        for i in range(self.n_linear_layers):
            h = self.dropout(self.nonlin(getattr(self, f'linear{i+1}')(h)))
        return self.branched(h)

    def forward(self, x):
        return self.output(self.decode(self.encode(x)))


MALINOIS_HPARAMS = dict(
    input_len=600, conv1_channels=300, conv1_kernel_size=19,
    conv2_channels=200, conv2_kernel_size=11,
    conv3_channels=200, conv3_kernel_size=7,
    n_linear_layers=1, linear_channels=1000,
    linear_activation='ReLU', linear_dropout_p=0.11625456877954289,
    n_branched_layers=3, branched_channels=140,
    branched_activation='ReLU', branched_dropout_p=0.5757068086404574,
    n_outputs=3, use_batch_norm=True, use_weight_norm=False,
)

# ---------------------------------------------------------------------------
# Loss (from boda2)
# ---------------------------------------------------------------------------

class PlainL1(nn.Module):
    def __init__(self):
        super().__init__()
        self.l1 = nn.L1Loss()

    def forward(self, preds, targets):
        return self.l1(preds, targets)


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

MPRA_UPSTREAM = 'ACGAAAATGTTGGATGCTCATACTCGTCCTTTTTCAATATTATTGAAGCATTTATCAGGGTTACTAGTACGTCTCTCAAGGATAAGTAAGTAATATTAAGGTACGGGAGGTATTGGACAGGCCGCAATAAAATATCTTTATTTTCATTACATCTGTGTGTTGGTTTTTTGTGTGAATCGATAGTACTAACATACGCTCTCCATCAAAACAAAACGAAACAAAACAAACTAGCAAAATAGGCTGTCCCCAGTGCAAGTGCAGGTGCCAGAACATTTCTCTGGCCTAACTGGCCGCTTGACG'
MPRA_DOWNSTREAM = 'CACTGCGGCTCCTGCGATCTAACTGGCCGGTACCTGAGCTCGCTAGCCTCGAGGATATCAAGATCTGGCCTCGGCGGCCAAGCTTAGACACTAGAGGGTATATAATGGAAGCTCGACTTCCAGCTTGGCAATCCGGTACTGTTGGTAAAGCCACCATGGTGAGCAAGGGCGAGGAGCTGTTCACCGGGGTGGTGCCCATCCTGGTCGAGCTGGACGGCGACGTAAACGGCCACAAGTTCAGCGTGTCCGGCGAGGGCGAGGGCGATGCCACCTACGGCAAGCTGACCCTGAAGTTCATCT'
NUC_MAP = {'A': 0, 'C': 1, 'G': 2, 'T': 3}


def _encode_flank(seq_str):
    t = torch.zeros(4, len(seq_str))
    for i, c in enumerate(seq_str):
        t[NUC_MAP[c], i] = 1.0
    return t


UP_PAD = _encode_flank(MPRA_UPSTREAM[-200:])
DOWN_PAD = _encode_flank(MPRA_DOWNSTREAM[:200])


class MPRADataset(Dataset):
    def __init__(self, X_path, Y_path, mode='compose', rc_augment=False):
        self.X = np.load(X_path)
        Y_raw = np.load(Y_path)
        self.mode = mode
        self.rc_augment = rc_augment
        if mode == 'compose':
            self.Y = Y_raw
        elif mode == 'direct':
            self.Y = self._make_mingap(Y_raw)
        else:
            raise ValueError(f"Unknown mode: {mode}")

    @staticmethod
    def _make_mingap(Y):
        mingap = np.zeros_like(Y)
        for i in range(3):
            others = np.delete(Y, i, axis=1)
            mingap[:, i] = Y[:, i] - others.max(axis=1)
        return mingap

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        seq_uint8 = self.X[idx]
        x = F.one_hot(torch.from_numpy(seq_uint8).long(), num_classes=4).T.float()
        x = torch.cat([UP_PAD, x, DOWN_PAD], dim=1)
        if self.rc_augment and random.random() < 0.5:
            x = x.flip(0).flip(1)
        y = torch.from_numpy(self.Y[idx])
        return x, y


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

@torch.no_grad()
def _predict(model, loader, device, tta=False):
    model.eval()
    all_preds, all_labels = [], []
    for x, y in loader:
        x = x.to(device)
        if tta:
            preds = (model(x) + model(x.flip(1).flip(2))).div(2.0)
        else:
            preds = model(x)
        all_preds.append(preds.cpu())
        all_labels.append(y)
    return torch.cat(all_preds).numpy(), torch.cat(all_labels).numpy()


def _pearson_dict(preds, labels):
    cell_names = ['K562', 'HepG2', 'SKNSH']
    return {name: float(stats.pearsonr(preds[:, i], labels[:, i])[0])
            for i, name in enumerate(cell_names)}


def _mingap_pearson_dict(preds, labels):
    cell_names = ['K562', 'HepG2', 'SKNSH']
    mg_p = np.zeros_like(preds)
    mg_t = np.zeros_like(labels)
    for i in range(3):
        mg_p[:, i] = preds[:, i] - np.delete(preds, i, axis=1).max(axis=1)
        mg_t[:, i] = labels[:, i] - np.delete(labels, i, axis=1).max(axis=1)
    return {name: float(stats.pearsonr(mg_p[:, i], mg_t[:, i])[0])
            for i, name in enumerate(cell_names)}


def evaluate(model, loader, device, tta=False):
    preds, labels = _predict(model, loader, device, tta=tta)
    return _pearson_dict(preds, labels), _mingap_pearson_dict(preds, labels)


def evaluate_direct(model, loader, device, tta=False):
    preds, labels = _predict(model, loader, device, tta=tta)
    return _pearson_dict(preds, labels)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------

def train_one_epoch(model, loader, criterion, optimizer, scheduler, device):
    model.train()
    total_loss = 0.0
    n_batches = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        pred = model(x)
        loss = criterion(pred, y)
        loss.backward()
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / n_batches


def run(args):
    set_seed(args.seed)
    device = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    logger.info(f"Device: {device}")

    model = BassetBranched(**MALINOIS_HPARAMS)
    ckpt = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    missing, unexpected = model.load_state_dict(ckpt['model_state_dict'], strict=False)
    assert not missing and not unexpected, f"Checkpoint mismatch: {missing}, {unexpected}"
    logger.info(f"Loaded pretrained checkpoint ({sum(p.numel() for p in model.parameters()):,} params)")
    model = model.to(device)

    train_ds = MPRADataset(args.X_train, args.Y_train, mode=args.mode, rc_augment=True)
    val_ds = MPRADataset(args.X_val, args.Y_val, mode=args.mode, rc_augment=False)
    test_ds = MPRADataset(args.X_test, args.Y_test, mode=args.mode, rc_augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=False, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    criterion = PlainL1()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.lr, betas=(0.866, 0.879),
        weight_decay=3.44e-4, amsgrad=True,
    )
    steps_per_epoch = len(train_loader)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=4096, T_mult=1, eta_min=0.0,
    )

    # Pre-FT evaluation with TTA on test (reference checkpoint)
    if args.mode == 'compose':
        pc_r, mg_r = evaluate(model, test_loader, device, tta=True)
        logger.info(f"Pre-FT (TTA) per-cell: {pc_r}  MinGap: {mg_r}")
    else:
        mg_r = evaluate_direct(model, test_loader, device, tta=True)
        logger.info(f"Pre-FT (TTA) MinGap: {mg_r}")

    best_val_metric = -1.0
    best_epoch = 0
    patience_counter = 0
    best_state = None
    history = []

    for epoch in range(1, args.max_epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, scheduler, device)
        elapsed = time.time() - t0

        # Single-pass validation (no TTA) for fast stopping
        if args.mode == 'compose':
            val_pc, val_mg = evaluate(model, val_loader, device, tta=False)
            metric = np.mean(list(val_pc.values()))
            metric_str = f"per-cell: {val_pc}  MinGap: {val_mg}"
        else:
            val_mg = evaluate_direct(model, val_loader, device, tta=False)
            metric = np.mean(list(val_mg.values()))
            metric_str = f"MinGap: {val_mg}"

        logger.info(f"Epoch {epoch:3d}  loss={train_loss:.4f}  val {metric_str}  "
                     f"mean_metric={metric:.4f}  ({elapsed:.0f}s)")

        entry = {'epoch': epoch, 'train_loss': train_loss, 'val_mean_metric': metric,
                 'elapsed_s': elapsed}
        if args.mode == 'compose':
            entry['val_per_cell'] = val_pc
            entry['val_mingap'] = val_mg
        else:
            entry['val_mingap'] = val_mg
        history.append(entry)

        if metric > best_val_metric:
            best_val_metric = metric
            best_epoch = epoch
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            logger.info(f"  ** New best: {best_val_metric:.4f} (epoch {epoch})")
        else:
            patience_counter += 1
            if patience_counter >= args.patience:
                logger.info(f"Early stopping at epoch {epoch} (best was epoch {best_epoch})")
                break

    model.load_state_dict(best_state)
    model = model.to(device)

    # Final test evaluation WITH TTA
    if args.mode == 'compose':
        test_pc, test_mg = evaluate(model, test_loader, device, tta=True)
        logger.info(f"FINAL TEST (TTA)  per-cell: {test_pc}  MinGap: {test_mg}")
        results = {'mode': args.mode, 'seed': args.seed, 'best_epoch': best_epoch,
                   'total_epochs': len(history),
                   'test_per_cell': test_pc, 'test_mingap': test_mg,
                   'best_val_metric': best_val_metric, 'history': history}
    else:
        test_mg = evaluate_direct(model, test_loader, device, tta=True)
        logger.info(f"FINAL TEST (TTA)  MinGap: {test_mg}")
        results = {'mode': args.mode, 'seed': args.seed, 'best_epoch': best_epoch,
                   'total_epochs': len(history),
                   'test_mingap': test_mg,
                   'best_val_metric': best_val_metric, 'history': history}

    out_path = Path(args.out_dir) / f"{args.mode}_seed{args.seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, 'w') as f:
        json.dump(results, f, indent=2, default=str)
    logger.info(f"Results saved to {out_path}")

    ckpt_path = Path(args.out_dir) / f"{args.mode}_seed{args.seed}_best.pt"
    torch.save(best_state, ckpt_path)
    logger.info(f"Best model saved to {ckpt_path}")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(seed)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=['compose', 'direct'], required=True)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max_epochs', type=int, default=50)
    p.add_argument('--patience', type=int, default=20)
    p.add_argument('--batch_size', type=int, default=1076)
    p.add_argument('--lr', type=float, default=3e-4)
    p.add_argument('--checkpoint', type=str,
                   default='proto_home/proto_model_cache/malinois/malinois_artifacts/artifacts/torch_checkpoint.pt')
    p.add_argument('--X_train', default='X_train.npy')
    p.add_argument('--Y_train', default='Y_train.npy')
    p.add_argument('--X_val', default='X_validation.npy')
    p.add_argument('--Y_val', default='Y_validation.npy')
    p.add_argument('--X_test', default='X_test.npy')
    p.add_argument('--Y_test', default='Y_test.npy')
    p.add_argument('--out_dir', default='malinois_ft_results')
    args = p.parse_args()
    run(args)


if __name__ == '__main__':
    main()
