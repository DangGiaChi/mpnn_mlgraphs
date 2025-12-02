import argparse
import os.path as osp
import itertools
import time
import random
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from torch_geometric.datasets import TUDataset
from torch_geometric.loader import DataLoader
from torch_geometric.logging import log
from torch_geometric.nn import global_add_pool
from torch_geometric.utils import degree
from typing import Any

from custom_gnn_layers import SimpleMPNN_f, SimpleMPNN_g

class GNNModel(nn.Module):
    def __init__(self, in_channels, hidden_channels, num_classes, num_layers, mode='f', activation='relu'):
        super().__init__()
        self.mode = mode
        self.in_lin = nn.Linear(in_channels, hidden_channels)
        if mode == 'f':
            self.layers = nn.ModuleList([SimpleMPNN_f(hidden_channels, hidden_channels) for _ in range(num_layers)])
        else:
            self.layers = nn.ModuleList([SimpleMPNN_g(hidden_channels, hidden_channels) for _ in range(num_layers)])
        # Activation selection
        if activation == 'relu':
            self.act = F.relu
        else:
            self.act = lambda x: x
        self.pool = global_add_pool
        self.out_lin = nn.Linear(hidden_channels, num_classes)

    def forward(self, x, edge_index, batch):
        x = self.in_lin(x)
        for layer in self.layers:
            x = self.act(layer(x, edge_index))
        x = self.pool(x, batch)
        return self.out_lin(x)

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def prepare_dataset_loaders(dataset_name, train_ratio, val_ratio, batch_size):
    path = osp.join(osp.dirname(osp.realpath(__file__)), 'data', 'TU')
    dataset = TUDataset(path, name=dataset_name).shuffle()
    n = len(dataset)
    train_end = int(train_ratio * n)
    val_end = train_end + int(val_ratio * n)
    train_loader = DataLoader(dataset[:train_end], batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(dataset[train_end:val_end], batch_size=batch_size)
    test_loader = DataLoader(dataset[val_end:], batch_size=batch_size)
    return dataset, train_loader, val_loader, test_loader

def ensure_node_features(data, device):
    if data.x is None:
        deg = degree(data.edge_index[1], data.num_nodes, dtype=torch.float)
        data.x = deg.view(-1, 1)
    data.x = data.x.to(device)

def evaluate(model, loader, device):
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    with torch.no_grad():
        for data in loader:
            ensure_node_features(data, device)
            data = data.to(device)
            out = model(data.x, data.edge_index, data.batch)
            loss = F.cross_entropy(out, data.y.view(-1))
            total_loss += float(loss) * data.num_graphs
            pred = out.argmax(dim=-1)
            correct += int((pred == data.y.view(-1)).sum())
            total += data.num_graphs
    return total_loss / max(1, total), correct / max(1, total)

def run_single(dataset_name, args, mode, device):
    dataset, train_loader, val_loader, test_loader = prepare_dataset_loaders(dataset_name, 0.8, 0.1, args.batch_size)

    in_channels = dataset.num_node_features if dataset.num_node_features > 0 else 1
    num_classes = dataset.num_classes

    model = GNNModel(in_channels, args.hidden_channels, num_classes, args.num_layers,
                     mode=mode, activation=args.activation).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=5e-4)

    best_val_acc = -1.0
    best_test_acc = -1.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        train_loss_acc = 0.0
        for data in train_loader:
            ensure_node_features(data, device)
            data = data.to(device)
            optimizer.zero_grad()
            out = model(data.x, data.edge_index, data.batch)
            loss = F.cross_entropy(out, data.y.view(-1))
            loss.backward()
            optimizer.step()
            train_loss_acc += float(loss) * data.num_graphs

        train_loss = train_loss_acc / len(train_loader.dataset)
        val_loss, val_acc = evaluate(model, val_loader, device)
        test_loss, test_acc = evaluate(model, test_loader, device)

        # if args.wandb:
        #     log(
        #         epoch=epoch,
        #         dataset=dataset_name,
        #         mode=mode,
        #         activation=args.activation,
        #         train_loss=train_loss,
        #         val_loss=val_loss,
        #         val_acc=val_acc,
        #         test_loss=test_loss,
        #         test_acc=test_acc,
        #     )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_test_acc = test_acc

        if epoch % max(1, args.epochs // 10) == 0 or epoch == 1 or epoch == args.epochs:
            print(f"[{dataset_name} | {mode}] Epoch {epoch:03d} Train {train_loss:.4f} Val {val_loss:.4f} ValAcc {val_acc:.4f} TestAcc {test_acc:.4f}")

    return best_val_acc, best_test_acc

def sweep_for_dataset(dataset_name, args, mode, device):
    grid = {
        'hidden_channels': [8, 16, 32],
        'num_layers': [1, 3, 5],
        'lr': [0.01, 0.001, 0.005],
        'batch_size': [32, 64, 128],
        'activation': ['relu', 'linear'],
    }
    best_config = None
    best_val = -1.0
    results = []
    for hidden_channels, num_layers, lr, batch_size, activation in itertools.product(
        grid['hidden_channels'], grid['num_layers'], grid['lr'], grid['batch_size'], grid['activation']
    ):
        args.hidden_channels = hidden_channels
        args.num_layers = num_layers
        args.lr = lr
        args.batch_size = batch_size
        args.activation = activation
        print(f"Run config: dataset={dataset_name} mode={mode} hid={hidden_channels} layers={num_layers} lr={lr} batch={batch_size} act={activation}")
        val_acc, test_acc = run_single(dataset_name, args, mode, device)
        results.append({'dataset': dataset_name, 'mode': mode, 'hidden_channels': hidden_channels,
                        'num_layers': num_layers, 'lr': lr, 'batch_size': batch_size,
                        'val_acc': val_acc, 'test_acc': test_acc, 'activation': activation})
        if val_acc > best_val:
            best_val = val_acc
            best_config = results[-1]
            print("New best:", best_config)
    print("Sweep finished for", dataset_name, mode, "best:", best_config)
    return best_config, results

# # Redefining init_wandb cuz the one from torch_geometric is Buggy
# def init_wandb(name: str, entity: str, **kwargs: Any) -> None:
#     if '--wandb' not in sys.argv:
#         return

#     from datetime import datetime

#     import wandb

#     wandb.init(
#         project=name,
#         entity=entity,
#         name=datetime.now().strftime('%Y-%m-%d_%H:%M'),
#         config=kwargs,
#     )

#     global _wandb_initialized
#     _wandb_initialized = True

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, default='PROTEINS')
    # Option to run for multiple datasets, overrides --dataset
    parser.add_argument('--datasets', type=str, default=None)
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--hidden_channels', type=int, default=32)
    parser.add_argument('--num_layers', type=int, default=5)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--epochs', type=int, default=20)
    # parser.add_argument('--wandb', action='store_true', help='Track experiment')
    parser.add_argument('--mode', type=str, choices=['f', 'g', 'all'], default='all', help='Which mode to run: f, g, or all (both).')
    parser.add_argument('--sweep', action='store_true', help='Run local hyperparameter grid sweep')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--activation', type=str, choices=['relu','linear','tanh'], default='relu')
    args = parser.parse_args()

    set_seed(args.seed)
    if torch.cuda.is_available():
        device = torch.device('cuda')
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device('mps')
    else:
        device = torch.device('cpu')

    # if args.wandb:
    #     init_wandb(name='f_vs_g_sweep', entity = 'danggiachi-dev', project='mlgraphs_ha', batch_size=args.batch_size, lr=args.lr, epochs=args.epochs, device=device)

    datasets = [args.dataset] if args.datasets is None else [ds.strip() for ds in args.datasets.split(',') if ds.strip()]

    all_best = []
    for dataset_name in datasets:
        modes_to_run = ['f', 'g'] if args.mode == 'all' else [args.mode]
        for mode in modes_to_run:
            if args.sweep:
                best_config, results = sweep_for_dataset(dataset_name, args, mode, device)
                all_best.append(best_config)
            else:
                val_acc, test_acc = run_single(dataset_name, args, mode, device)
                all_best.append({'dataset': dataset_name, 'mode': mode, 'activation': args.activation, 'val_acc': val_acc, 'test_acc': test_acc})

    print("All results (best per run):")
    for entry in all_best:
        print(entry)

if __name__ == '__main__':
    main()