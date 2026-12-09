# Spike-FL

<p align="center"> <img src="docs/logo.png" alt="Spike-FL" width="620"> </p>

**Open-Source Federated Learning Framework for Spiking Neural Networks**

Spike-FL runs federated learning (FL) experiments with Spiking Neural Networks (SNNs) from a single command line. It covers basic, hierarchical, asynchronous, heterogeneous and vertical FL and their combinations, with clients trained by surrogate-gradient backpropagation in snnTorch or Lava/SLAYER, by ANN-to-SNN conversion (Sinabs or QCFS), or by STDP in Brian 2. Clients of different backends or training algorithms can take part in the same federation.

Spike-FL is intended for research and education: it offers a single entry point for exploring SNN-based FL, an extensible code base for trying new FL methods, and pre-trained SNN models that serve as reference baselines for evaluating FL experiments. **If you use Spike-FL in your work, please cite our [paper](https://arxiv.org/abs/2612.08151) (see [Citation](#citation)).**

![Configuration options in Spike-FL](docs/configuration.png)

## Installation

Spike-FL is used on Linux (also Ubuntu under WSL 2 on Windows) with an NVIDIA GPU. All libraries are installed in one conda environment.

### What you need

- **An NVIDIA GPU for CUDA**, with NVIDIA driver 570 or newer. With WSL 2 the driver is installed on Windows, and `nvidia-smi` must work inside WSL. The CUDA libraries and the CUDA compiler come with the conda environment, so nothing else has to be installed on the system. Without a GPU the same installation runs on the CPU, which is enough for small tests but too slow for the experiments of the paper. It's best to use with a GPU with 8GB+ VRAM, but for smaller cards you can reduce the batch size.
- **conda** 23.10 or newer (Miniconda, Miniforge or Anaconda).
- **Disk space**: about 12 GB for the environment, plus all the datasets about 56 GB, which are downloaded to `data/` the first time they are used. Their frames are then cached in `cache/`; `--clean` deletes the cache of the dataset.

### Steps

```bash
# 1. code
git clone https://github.com/iKaskampas/Spike-FL.git
cd Spike-FL

# 2. environment with all libraries
conda env create -f environment.yml
conda activate spikefl
```

`environment.yml` installs everything from conda-forge in one step: Python 3.10, PyTorch, the SNN frameworks, and the C++ and CUDA compilers. Lava-DL compiles its CUDA kernels the first time a Lava/SLAYER model runs on the GPU, so it needs the compilers.

The environment also sets the variable `OPENCV_FOR_OPENMP_DYNAMIC_DISABLE=1` when it is activated. Without it, training on the CPU can stop in the first backward pass (Lava-DL imports OpenCV, which changes the thread settings that PyTorch relies on). Training on the GPU is not affected.

conda installs the GPU build of PyTorch when it finds an NVIDIA driver, and the CPU build otherwise. Do not also install `torch` with `pip` in this environment; it would overwrite the conda build.

### Check

Always activate the environment first (`conda activate spikefl`).

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, '| CUDA available:', torch.cuda.is_available())"
python main.py --dataset nmnist --num_clients 4 --clients_per_round 2 --global_rounds 1 --local_epochs 1
python main.py --dataset nmnist --lava --num_clients 4 --clients_per_round 2 --global_rounds 1 --local_epochs 1
```

The second command should print `2.6.0 | CUDA available: True`. The third one downloads N-MNIST, trains one round with snnTorch clients and prints `Using device: CUDA` at the start. The fourth one does the same with Lava/SLAYER clients; on its first run Lava-DL compiles its CUDA kernel, which takes about a minute and is then kept in `~/.cache/torch_extensions`.

### Versions

| Library | Version | Used for |
|---------|---------|----------|
| Python | 3.10 | |
| PyTorch, torchvision | 2.6.0, 0.21.0 | all models and training loops |
| NumPy | 1.26.4 | |
| snnTorch | 0.9.4 | backpropagation clients (default backend) |
| Lava-DL, Lava | 0.6.0, 0.10.0 | Lava/SLAYER clients (`--lava`, `--hetero`) |
| Sinabs | 3.1.2 | ANN-to-SNN conversion (`--ANN`, `--hetero2`) |
| Brian 2 | 2.6.0 | STDP training (`--stdp`) |
| Tonic | 1.6.0 | neuromorphic datasets |
| CUDA libraries and compiler | 12.8 | GPU training|

These are the versions used for the experiments of the paper. Other versions are untested, but feel free to try them on your own setup.

### If something does not work

- **`CUDA available: False`**: check `nvidia-smi`. Under WSL 2, update the NVIDIA driver on Windows and run `wsl --update`. Then run `conda list pytorch`: the build name must start with `cuda`. If it starts with `cpu`, conda did not find the driver when the environment was created; remove the environment (`conda env remove -n spikefl`) and create it again.
- **A Lava/SLAYER run stops with `CUDA_HOME environment variable is not set` or cannot find `nvcc`**: the environment is not activated.
- **Training on the CPU stays in the first batch, with one core at 100 %**: the variable above is not set. Activate the environment with `conda activate spikefl`, or run `export OPENCV_FOR_OPENMP_DYNAMIC_DISABLE=1` first.
- **An STDP run prints `Cannot use Cython` and `falling back to the numpy code generation target`**: this is expected with these versions. Brian 2 2.6.0 cannot use the Cython release of the environment and runs with its NumPy code generation.
- **Several GPUs**: Spike-FL uses the first one. Select another with `CUDA_VISIBLE_DEVICES=1 python main.py ...`.
- **Out of GPU memory**: use a smaller `--batch_size`.
- **Slow data loading under WSL**: keep the repository and `data/` in the Linux file system (for example `~/Spike-FL`), not under `/mnt/c`.
- **A data-loader worker stops**: run with `--num_workers 0`.
- **A dataset download was interrupted**: delete the incomplete files in `data/` and run again.

## Quick start

```bash
# Basic FL, snnTorch clients, N-MNIST (100 clients, 10 per round, non-IID)
python main.py --dataset nmnist

# The same with Lava/SLAYER clients
python main.py --dataset nmnist --lava

# Hierarchical FL with 3 edge servers
python main.py --dataset nmnist --hfl --num_edge_servers 3 --edge_rounds 8

# Asynchronous FL
python main.py --dataset nmnist --async --async_batch_size 5

# Heterogeneous FL: snnTorch and Lava/SLAYER clients in one federation
python main.py --dataset nmnist --hetero

# Vertical FL, split mode, 2 clients
python main.py --dataset nmnist --vfl_split --num_clients 2

# STDP training with Brian 2
python main.py --dataset mnist --stdp
```

The datasets are downloaded on first use into `data/` (`--data_path`). The frames of N-MNIST, IBM DVS Gesture and CIFAR10-DVS are cached in `cache/`; `--clean` clears the cache of the selected dataset.

## FL architectures

The flags of the single variants are combined to select a combined architecture.

| FL architecture | Flags |
|-----------------|-------|
| Basic (default) | none |
| Hierarchical | `--hfl` |
| Asynchronous | `--async` |
| Hierarchical/asynchronous | `--hfl --async` |
| Heterogeneous, snnTorch + Lava/SLAYER clients | `--hetero` |
| Heterogeneous, snnTorch + ANN-to-SNN clients | `--hetero2` |
| Hierarchical/heterogeneous | `--hfl --hetero` or `--hfl --hetero2` |
| Asynchronous/heterogeneous | `--async --hetero` or `--async --hetero2` |
| Hierarchical/asynchronous/heterogeneous | `--hfl --async --hetero` or `--hfl --async --hetero2` |
| Vertical | `--vfl_split` or `--vfl_no_split` |
| Heterogeneous/vertical | `--vfl_split --hetero` or `--vfl_no_split --hetero` |
| Client-level centralized learning (no FL) | `--local` |

With homogeneous clients the backend and the training algorithm are chosen as follows:

| Clients | Flags | Also with |
|---------|-------|-----------|
| snnTorch, backpropagation (default) | none | every architecture above |
| Lava/SLAYER, backpropagation | `--lava` | `--hfl`, `--async`, vertical FL, `--local` |
| ANN-to-SNN, Sinabs conversion | `--ANN` | `--hfl` |
| ANN-to-SNN, QCFS conversion | `--ANN --qcfs` | `--hfl` |
| STDP, Brian 2 | `--stdp` | basic FL only |

A combination that is not implemented stops with an error message.

In the heterogeneous modes the clients are split by their ID, counted from 0: clients with an even ID use snnTorch, clients with an odd ID use Lava/SLAYER (`--hetero`) or ANN-to-SNN training (`--hetero2`). The server keeps the global model in snnTorch format. `--hetero2` uses SNN-domain aggregation with QCFS conversion by default; `hetero2_qcfs = False` in `config.py` selects ANN-domain aggregation with Sinabs conversion.

## Datasets and models

| `--dataset` | Dataset | Built-in models |
|-------------|---------|-----------------|
| `nmnist` | N-MNIST | snnTorch, Lava/SLAYER, ANN-to-SNN; all FL architectures |
| `gesture` | IBM DVS Gesture | snnTorch; basic, hierarchical and asynchronous FL |
| `cifar10dvs` | CIFAR10-DVS | snnTorch; basic, hierarchical, asynchronous and vertical FL |
| `shd` | Spiking Heidelberg Digits | Lava/SLAYER (`--lava`) |
| `mnist` | MNIST | ANN-to-SNN (`--ANN`) and STDP (`--stdp`) |

The models are in `models.py` (the STDP network is in `stdp.py`). They are described in Section V of the paper together with their training settings.

### Your own models and datasets

A model is selected by its class name with `--model file.py:Class`. A run that needs several models takes all of them after `--model`, from one or several files:

```bash
# one model
python main.py --dataset nmnist --model my_models.py:MyNet

# heterogeneous FL: an snnTorch and a Lava/SLAYER model
python main.py --dataset nmnist --hetero --model my_models.py:MyNet,MyLavaNet

# vertical FL: a client model and a server model
python main.py --dataset nmnist --vfl_split --model my_models.py:MyBottom,MyTop

# the built-in models are named in the same way
python main.py --dataset nmnist --hetero --model models.py:NMNIST_Hetero_Net,SlayerConvSNN
```

`--dataset` also takes a Python file that defines `load_dataset(data_path, timesteps)`:

```bash
python main.py --dataset my_data.py --model my_models.py:MyNet
```

[USER_MODELS.md](docs/USER_MODELS.md) explains what a model and a dataset file must provide. Three templates are included in the [templates](templates) folder: [`user_models_template.py`](templates/user_models_template.py), [`user_stdp_template.py`](templates/user_stdp_template.py) and [`user_dataset_template.py`](templates/user_dataset_template.py).

## Configuration

All settings are given on the command line. The defaults are in `config.py`.

**Common**

| Flag | Default | Meaning |
|------|---------|---------|
| `--dataset` | required | `nmnist`, `gesture`, `cifar10dvs`, `shd`, `mnist`, or a Python file with your own dataset |
| `--model` | built-in | Model(s) by name, `file.py:Class` |
| `--num_clients` | `10` | Number of clients N |
| `--clients_per_round` | `2` | Clients selected per round P |
| `--global_rounds` | `100` | Number of global rounds R |
| `--local_epochs` | `5` | Local epochs per round E |
| `--iid` / `--non_iid` | IID | Data partitioning |
| `--dirichlet_alpha` | `0.5` | Concentration of the Dirichlet distribution (non-IID) |
| `--timesteps` | `16` | Number of timesteps T. The built-in SHD model is tuned for 1000 |
| `--batch_size` | `32` | Mini-batch size |
| `--seed` | `42` | Random seed |
| `--no_delta` | off | Clients send their model instead of the model update |
| `--lr`, `--weight_decay` | per dataset (Table V of the paper) | Learning rate and weight decay of the clients |

**Backend and training algorithm**

| Flag | Default | Meaning |
|------|---------|---------|
| `--lava` | off | Lava/SLAYER clients |
| `--lava_defaults` | off | Lava/SLAYER blocks with 8-bit weights and a one-step delay per block; otherwise floating-point weights and no delay |
| `--lava_clip` | `0` | Gradient-norm clipping of the Lava/SLAYER clients (0 = off) |
| `--ANN` | off | ANN clients, converted to an SNN with Sinabs |
| `--qcfs` | off | With `--ANN`: QCFS conversion |
| `--stdp` | off | STDP training with Brian 2 |
| `--stdp_budget` | `200000` | STDP: image presentations over the whole run |
| `--stdp_steps` | budget / (P·R) | STDP: images per selected client per round |
| `--stdp_test` | all | STDP: number of test images |

**FL architecture**

| Flag | Default | Meaning |
|------|---------|---------|
| `--hfl` | off | Hierarchical FL |
| `--num_edge_servers` | `3` | Number of edge servers |
| `--edge_rounds` | `8` | Edge rounds per global round |
| `--edge_client_fraction` | `0.1` | Fraction of the clients of an edge server selected per edge round |
| `--async` | off | Asynchronous FL |
| `--async_batch_size` | `5` | Client updates before an aggregation |
| `--async_kappa` | `0.5` | Scaling constant of the utility function |
| `--min_train_time`, `--max_train_time` | `1`, `5` | Bounds of the training duration of a client |
| `--hetero` | off | snnTorch and Lava/SLAYER clients |
| `--hetero2` | off | snnTorch and ANN-to-SNN clients |
| `--hetero_snn_lr` | `1e-2` | `--hetero`: learning rate of the snnTorch clients |
| `--hetero_lava_lr` | `1e-4` | `--hetero`: learning rate of the Lava/SLAYER clients |
| `--eval_global_lava` | off | `--hetero`: also evaluates the global model on Lava/SLAYER |
| `--vfl_split` | off | Vertical FL, split mode |
| `--vfl_no_split` | off | Vertical FL, no-split mode |
| `--local` | off | Client-level centralized learning: no server, each client trains its own model on its local dataset |
| `--local_budget` | E·R | `--local`: number of local epochs |

**Auxiliary**

| Flag | Default | Meaning |
|------|---------|---------|
| `--inference` | off | Evaluates a saved model instead of training |
| `--model_path` | none | Path of the saved model |
| `--skip_local_eval` | off | Skips the evaluation of the client models |
| `--limit_samples` | all | `--stdp`: number of training images used |
| `--data_path` | `data/` | Dataset directory |
| `--num_workers` | `4` | Data-loader workers |
| `--clean` | off | Clears the dataset cache |

Flags that a mode does not use:

- Vertical FL does not use `--local_epochs`, `--iid`, `--non_iid`, `--dirichlet_alpha`, `--clients_per_round` or `--no_delta`: every client holds a slice of every sample and takes part in every round.
- STDP does not use `--local_epochs`, `--timesteps`, `--batch_size` or `--no_delta`, and stops if `--lr` or `--weight_decay` is given.
- The asynchronous modes do not use `--clients_per_round` and always exchange full models.
- Hierarchical FL selects the clients with `--edge_client_fraction` instead of `--clients_per_round`.

## Results

Everything is written to `Trained/`:

| File | Contents |
|------|----------|
| `training_log_*.txt` | copy of the console output |
| `federated_metrics_*.csv` | accuracy and loss of the global model and of the clients per round; the last row gives the communication volume of the run |
| `*async*_metrics_*.csv` | asynchronous modes: one row per client update with its staleness, spike rate, and the factors of the utility function |
| `vfl_metrics_*.csv` | vertical FL: accuracy and loss per round |
| `fed_model_*.pt`, `best_*.pt` | final global model and the one with the best test accuracy |
| `vfl_bottom_*.pt`, `vfl_top_*.pt` | vertical FL: client and server models |
| `federated_accuracy_*.png`, `federated_loss_*.png` | accuracy and loss curves |
| `stdp_logs/<run>/` | STDP: weights, thresholds, neuron labels, confusion matrix and settings of the run |

At the end of a run Spike-FL also prints the communication cost and, for the snnTorch models, an estimate of the energy per inference.

A saved model is evaluated with `--inference`, with the flags of the run that produced it:

```bash
python main.py --dataset nmnist --inference --model_path Trained/fed_model_nmnist_snnTorch_<timestamp>.pt
```

## Experiments of the paper

One run per experiment of Section VI, as in Table IV of the paper. The other runs of the same experiment change only the dataset, `--num_clients`, `--clients_per_round`, or the data distribution (`--iid`).

```bash
# Client-level centralized learning
python main.py --dataset nmnist --local --model models.py:NMNIST_Hetero_Net --num_clients 100 --local_budget 50 --non_iid --dirichlet_alpha 0.5

# Basic FL, snnTorch
python main.py --dataset nmnist --model models.py:NMNIST_Hetero_Net --num_clients 100 --clients_per_round 10 --global_rounds 100 --local_epochs 5 --non_iid --dirichlet_alpha 0.5

# Basic FL, Lava/SLAYER
python main.py --dataset shd --lava --model models.py:SlayerDenseSNN --num_clients 100 --clients_per_round 10 --global_rounds 100 --local_epochs 5 --non_iid --dirichlet_alpha 0.5

# Basic FL, STDP
python main.py --dataset mnist --stdp --model stdp.py:build_stdp_network --num_clients 100 --clients_per_round 10 --global_rounds 100 --stdp_budget 200000 --stdp_test 1000 --non_iid --dirichlet_alpha 0.5

# Hierarchical FL
python main.py --dataset nmnist --hfl --model models.py:NMNIST_Hetero_Net --num_clients 100 --global_rounds 50 --num_edge_servers 3 --edge_rounds 8 --edge_client_fraction 0.1 --local_epochs 5 --non_iid --dirichlet_alpha 0.5

# Heterogeneous FL, snnTorch + Lava/SLAYER
python main.py --dataset nmnist --hetero --model models.py:NMNIST_Hetero_Net,SlayerConvSNN --hetero_snn_lr 1e-2 --hetero_lava_lr 1e-4 --num_clients 100 --clients_per_round 10 --global_rounds 100 --local_epochs 5 --non_iid --dirichlet_alpha 0.5

# Basic FL, ANN-to-SNN (Sinabs)
python main.py --dataset nmnist --ANN --model models.py:NMNIST_Hetero_ANN --num_clients 100 --clients_per_round 10 --global_rounds 100 --local_epochs 5 --non_iid --dirichlet_alpha 0.5

# Basic FL, ANN-to-SNN (QCFS)
python main.py --dataset nmnist --ANN --qcfs --model models.py:NMNIST_Hetero_ANN,NMNIST_Hetero_Net --num_clients 100 --clients_per_round 10 --global_rounds 100 --local_epochs 5 --non_iid --dirichlet_alpha 0.5

# Heterogeneous FL, snnTorch + ANN-to-SNN
python main.py --dataset nmnist --hetero2 --model models.py:NMNIST_Hetero_Net,NMNIST_Hetero_ANN --num_clients 100 --clients_per_round 10 --global_rounds 100 --local_epochs 5 --non_iid --dirichlet_alpha 0.5

# Asynchronous FL
python main.py --dataset nmnist --async --model models.py:NMNIST_Hetero_Net --num_clients 100 --global_rounds 100 --async_batch_size 5 --async_kappa 0.5 --min_train_time 1 --max_train_time 5 --local_epochs 5 --non_iid --dirichlet_alpha 0.5

# Vertical FL, split mode
python main.py --dataset nmnist --vfl_split --model models.py:VFLBottomModel,VFLTopModel --num_clients 2 --global_rounds 100

# Vertical FL, no-split mode
python main.py --dataset nmnist --vfl_no_split --model models.py:VFLNoSplitClientModel --num_clients 2 --global_rounds 100

# Hierarchical/asynchronous/heterogeneous FL
python main.py --dataset nmnist --hfl --async --hetero --model models.py:NMNIST_Hetero_Net,SlayerConvSNN --num_clients 100 --global_rounds 100 --num_edge_servers 3 --edge_rounds 8 --async_batch_size 5 --async_kappa 0.5 --min_train_time 1 --max_train_time 5 --hetero_snn_lr 1e-2 --hetero_lava_lr 1e-4 --local_epochs 5 --non_iid --dirichlet_alpha 0.5

# Heterogeneous/vertical FL
python main.py --dataset nmnist --vfl_split --hetero --model models.py:VFLBottomModel,LavaVFLBottomModel,VFLTopModel --num_clients 2 --global_rounds 100
```

The SHD runs and the vertical FL runs with Lava/SLAYER clients were made with `--lava_defaults` (8-bit weights, one-step delay per block). Add this flag to the SHD command and to the heterogeneous/vertical command to reproduce their results.

## Repository layout

| Path | Contents |
|------|----------|
| `main.py` | command line, datasets, synchronous FL loop, vertical FL, inference |
| `fl_core.py` | client training, aggregation, evaluation, asynchronous and vertical FL |
| `models.py` | SNN and ANN models, and the loading of models given with `--model` |
| `stdp.py` | STDP training with Brian 2 |
| `hasync.py` | hierarchical/asynchronous FL |
| `async_hetero.py` | asynchronous/heterogeneous FL |
| `hasync_hetero.py` | hierarchical/asynchronous/heterogeneous FL |
| `utils.py` | data partitioning, dataset wrappers, CSV output, communication and energy estimates |
| `config.py` | default settings |
| `templates/` | templates for your own models and dataset: [`user_models_template.py`](templates/user_models_template.py), [`user_stdp_template.py`](templates/user_stdp_template.py), [`user_dataset_template.py`](templates/user_dataset_template.py) |
| [`docs/USER_MODELS.md`](docs/USER_MODELS.md) | guide to `--model` and to your own dataset |
| `environment.yml` | conda environment with all libraries (see Installation) |
| `docs/` | figure used in this README |

Generated at run time: `data/` (datasets), `cache/` (cached frames), `Trained/` (models, metrics, logs). They are listed in `.gitignore`.

## Publication

### Citation

To cite our work, please use the following citation:

> I. Kaskampas, Z. Jouni, S. Raptis, I. Alouani and H.-G. Stratigopoulos, _"Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks,"_ arXiv:2612.08151, 2026. [https://arxiv.org/abs/2612.08151](https://arxiv.org/abs/2612.08151)

```bibtex
@misc{kaskampas2026spikeflopensourcefederatedlearning,
      title={Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks}, 
      author={Ioannis Kaskampas and Zalfa Jouni and Spyridon Raptis and Ihsen Alouani and Haralampos-G. Stratigopoulos},
      year={2026},
      eprint={2612.08151},
      archivePrefix={arXiv},
      primaryClass={cs.NE},
      url={https://arxiv.org/abs/2612.08151}, 
}
```
## Acknowledgments

This work was supported by the French National Research Agency (ANR) through the European CHIST-ERA program under the project TruBrain (Grant No ANR-23-CHR4-0004-01).

## License & Copyright

Ioannis Kaskampas is the Author of the Software <br>
Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique

*Spike-FL* is free software: you can redistribute it and/or modify it under the terms of GNU General Public License version 3 as published by the Free Software Foundation.

*Spike-FL* is distributed in the hope that it will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the GNU General Public License for more details.

You will find in the LICENSE file a copy of the GNU General Public License version 3.
