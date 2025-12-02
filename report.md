# Problem 6 - report

Please install `requirements.txt` to run the code

    pip install -r requirements.txt

## Files
- `train.py` — main training and sweep script.
- `custom_gnn_layers.py` — SimpleMPNN_f and SimpleMPNN_g implementations.
- `train.ipynb` - used to run train.py and save log files in `/logs`

## Datasets (TUDataset)
- PROTEINS
- IMDB-BINARY
- Split ratio: 80% train, 10% validation, 10% test

## Models and Baseline
- We evaluate only the `f` model (multiple stacked SimpleMPNN_f layers) and the `g` model (multiple stacked SimpleMPNN_g layers).
- Each model uses:
  - Input linear layer to map node features to `hidden_channels`.
  - `num_layers` repeated message-passing layers (of either f or g).
  - Global add pooling and a final linear classification head.
- Activation functions supported: `relu`, and `linear` (identity).

## Evaluation protocol (step 2):
__Hyperparameters__:
- 'hidden_channels': [8, 16, 32],
- 'num_layers': [1, 3, 5],
- 'lr': [0.01, 0.001, 0.005],
- 'batch_size': [32, 64, 128],
- 'activation': ['relu', 'linear'],

__Metrics__: Entropy loss and accuracy are employed for evaluation. The best model is chosen based on validation accuracy

## Random Seed (`set_seed()`)
- To run each chosen (dataset, mode, hyperparam config) across multiple seeds

## Running experiments — commands
Single run (example for all args):
```
python train.py --dataset PROTEINS --mode f --epochs 50 --activation relu --lr 0.01 --hidden_channels 32 --num_layers 3 --batch_size 128 --seed 42
```

Local sweep across the grid for 1 dataset:
```
python train.py --dataset PROTEINS --sweep
```

Sweep for several datasets:
```
python train.py --datasets "PROTEINS,IMDB-BINARY" --sweep
```

This is the command that is run for this particular experiment. See `train.ipynb`

Note:
- `--datasets` is comma-separated and overrides `--dataset`.
- `--mode` chooses `f` or `g`. The code loops both by default in the top-level; pass `--mode` and edit `train.py` to only run that mode or run both and discard the unwanted runs.

## Results

The following table reports the result after running the hyperparameter sweep for 5 seeds (log files for these runs can be found in `/logs`)

| Dataset | Mode | Best hyperparameters (hid, layers, lr, bs, act) | Val Acc (mean±std) | Test Acc (mean±std) |
|---------|------|-----------------------------------------------|-------------------------|----------------------|
| IMDB-BINARY | f | (16,3,0.01,32,linear) | 0.7180 ± 0.0172 | 0.6280 ± 0.0714 |
| IMDB-BINARY | g | (32,5,0.01,64,relu) | 0.7820 ± 0.0098 | 0.6660 ± 0.0307 |
| PROTEINS | f | (32,1,0.005,32,relu) | 0.8144 ± 0.0146 | 0.6929 ± 0.0695 |
| PROTEINS | g | (8,1,0.005,64,linear) | 0.8108 ± 0.0099 | 0.7000 ± 0.0346 |

For each dataset and mode, every hyperparameter in the best hyperparameters tuples (for example learning rate or batch size) is chosen by taking the most frequently occuring values in the best runs across seeds, then concatenated into one tuple.

Looking at the results, we can see that the mean-aggreation MPNN layer generally gives better performance than the sum-aggregation MPNN layer.

