import argparse
import os.path as osp
import time

import torch
import torch.nn.functional as F
import torch.nn as nn

from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.logging import init_wandb, log
from custom_gnn_layers import SimpleMPNN_f, SimpleMPNN_g
from torch_geometric.nn import global_add_pool

def train():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default="PROTEINS")
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--hidden_channels', type=int, default=32)
    parser.add_argument('--num_layers', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--wandb', action='store_true', help='Track experiment')
    parser.add_argument('--mode', type=str, choices=['f','g'], default="f")
    args = parser.parse_args()

    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device('cpu')

    init_wandb(
        name=f'GIN-{args.dataset}',
        batch_size=args.batch_size,
        lr=args.lr,
        epochs=args.epochs,
        hidden_channels=args.hidden_channels,
        num_layers=args.num_layers,
        device=device,
    )

    path = osp.join(osp.dirname(osp.realpath(__file__)), 'data', 'TU')
    dataset = TUDataset(path, name=args.dataset).shuffle()
    print(dataset)

    n = len(dataset)
    train_end = int(0.8 * n)
    val_end = int(0.9 * n)

    train_loader = DataLoader(dataset[:train_end], args.batch_size, shuffle=True)
    val_loader = DataLoader(dataset[train_end:val_end], args.batch_size)
    test_loader = DataLoader(dataset[val_end:], args.batch_size)

    class GNNModel(torch.nn.Module):
        def __init__(self, in_channels, hidden_channels, num_classes, num_layers, mode='f'):
            super().__init__()
            self.mode = mode
            self.in_lin = nn.Linear(in_channels, hidden_channels)
            self.f_layers = nn.ModuleList([SimpleMPNN_f(hidden_channels, hidden_channels) for _ in range(num_layers)])
            self.g_layers = nn.ModuleList([SimpleMPNN_g(hidden_channels, hidden_channels) for _ in range(num_layers)])
            self.pool = global_add_pool
            self.out_lin = nn.Linear(hidden_channels, num_classes)

        def forward(self, x, edge_index, batch):
            x = self.in_lin(x)
            if self.mode == 'f':
                for f in self.f_layers:
                    x = F.relu(f(x, edge_index))
            elif self.mode == 'g':
                for g in self.g_layers:
                    x = F.relu(g(x, edge_index))
            else:
                x = F.relu(x)
            x = self.pool(x, batch)
            return self.out_lin(x)


train()