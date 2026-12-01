# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Entry point: reads the flags of Table III of the paper, loads the dataset and runs the selected FL mode.
#
#   python main.py --dataset nmnist                 basic FL with snnTorch clients
#   python main.py --dataset nmnist --hfl           hierarchical FL
#   python main.py --dataset nmnist --async         asynchronous FL
#   python main.py --dataset nmnist --hetero        snnTorch and Lava/SLAYER clients
#   python main.py --dataset nmnist --hfl --async   hierarchical asynchronous FL (the flags of the modes combine)
#   python main.py --dataset nmnist --vfl_split     vertical FL, split mode
#   python main.py --dataset mnist --stdp           STDP training with Brian 2
import torch
import numpy as np
import random
import os
import copy
import argparse
import sys
import tonic
from datetime import datetime
from torch.utils.data import DataLoader, Subset, random_split
from sinabs.from_torch import from_model
from config import cfg
import fl_core as core
import utils
import models
import stdp
import snntorch as snn
import gc
# Lava/SLAYER is optional: models.slayer is None if lava-dl is not installed
LAVA_AVAILABLE = models.slayer is not None


class ConstantCurrentDataset(torch.utils.data.Dataset):
    """A static frame (2, 34, 34) repeated over T time steps, i.e. a constant input current
    (Diehl et al., 2015). With --ANN --dataset mnist the converted SNN is tested on MNIST
    presented in this way."""
    def __init__(self, base_ds, timesteps):
        self.base = base_ds
        self.timesteps = timesteps
        self.targets = getattr(base_ds, 'targets', None)
    def __len__(self):
        return len(self.base)
    def __getitem__(self, i):
        x, y = self.base[i]                                        # (2,34,34)
        return x.unsqueeze(0).repeat(self.timesteps, 1, 1, 1), y   # (T,2,34,34)


def main():
    best_acc = 0.0
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', type=str, required=True, help="Dataset: nmnist, gesture, cifar10dvs, mnist, shd, or a Python file with the user's own dataset (my_data.py, see USER_MODELS.md)")
    parser.add_argument('--stdp', action='store_true', help="Basic FL with STDP training in Brian 2 (MNIST, SNN of Fig. 6e)")
    parser.add_argument('--lava', action='store_true', help="Lava/SLAYER clients (default: snnTorch clients)")
    parser.add_argument('--hetero', action='store_true', help="Heterogeneous FL: snnTorch and Lava/SLAYER clients")
    parser.add_argument('--nmhet', action='store_true', help="snnTorch clients with the N-MNIST model of Fig. 6a (the default model of nmnist)")
    parser.add_argument('--ANN', action='store_true', help="ANN-to-SNN training with Sinabs conversion")
    parser.add_argument('--qcfs', action='store_true', help="With --ANN: ANN-to-SNN training with QCFS conversion (direct weight transfer) instead of Sinabs")
    parser.add_argument('--clean', action='store_true', help="Clear the dataset cache")
    parser.add_argument('--limit_samples', type=int, default=None, help="With --stdp: number of training images used (default: all)")
    parser.add_argument('--hfl', action='store_true', help="Hierarchical FL (edge servers between the clients and the cloud server)")
    parser.add_argument('--hetero2', action='store_true', help="Heterogeneous FL: snnTorch (backpropagation) and ANN-to-SNN clients")
    parser.add_argument('--vfl_split', action='store_true', help="Vertical FL, split mode: the clients send their output spikes to the server model")
    parser.add_argument('--vfl_no_split', action='store_true', help="Vertical FL, no-split mode: every client classifies its own slice and the server sums the outputs")
    parser.add_argument('--async', dest='async_fl', action='store_true', help="Asynchronous FL. With --hfl: asynchronous aggregation at each edge server, FedAvg at the cloud server. With --hetero or --hetero2: asynchronous FL over these clients.")
    
    # inference
    parser.add_argument('--inference', action='store_true', help="Evaluate a saved model (no training)")
    parser.add_argument('--model_path', type=str, default=None, help="Path of the saved model (vertical FL, split mode: the common prefix, without _top.pt / _bottom.pt)")
    
    # settings; the defaults are in config.py
    parser.add_argument('--num_clients', type=int, default=cfg.num_clients, help="Number of clients (N)")
    parser.add_argument('--clients_per_round', type=int, default=cfg.clients_per_round, help="Clients selected per round (P)")
    parser.add_argument('--global_rounds', type=int, default=cfg.federated_rounds, help="Number of global rounds (R; R_g in hierarchical FL)")
    parser.add_argument('--local_epochs', type=int, default=cfg.local_epochs, help="Number of local epochs (E)")
    parser.add_argument('--local', action='store_true', help="Client-level centralized learning: each client trains alone on its local dataset (no FL); reports the accuracy statistics over the clients.")
    parser.add_argument('--local_budget', type=int, default=None, help="Number of local epochs per client with --local (default: local_epochs * global_rounds).")
    parser.add_argument('--num_edge_servers', type=int, default=cfg.num_edge_servers, help="Hierarchical FL: number of edge servers (N_e)")
    parser.add_argument('--edge_rounds', type=int, default=cfg.edge_rounds, help="Hierarchical FL: edge rounds per global round (R_e)")
    parser.add_argument('--edge_client_fraction', type=float, default=cfg.edge_client_fraction, help="Hierarchical FL: fraction of the clients of an edge server selected per edge round (rho)")
    parser.add_argument('--timesteps', type=int, default=None, help="Number of timesteps (T). Default: 16; for SHD 1000 (bins of 1 ms), and bins of 1 s / T when given")
    parser.add_argument('--batch_size', type=int, default=cfg.batch_size, help="Mini-batch size")
    parser.add_argument('--iid', action='store_true', help="IID data partitioning")
    parser.add_argument('--non_iid', action='store_true', help="Non-IID data partitioning (Dirichlet)")
    parser.add_argument('--dirichlet_alpha', type=float, default=cfg.dirichlet_alpha, help="Dirichlet concentration alpha of the non-IID partitioning")
    parser.add_argument('--num_workers', type=int, default=cfg.num_workers, help="Data-loader workers")
    parser.add_argument('--data_path', type=str, default=cfg.data_path, help="Dataset directory")
    parser.add_argument('--no_delta', action='store_true', help="The clients send their model instead of the delta update")
    parser.add_argument('--seed', type=int, default=cfg.seed, help="Random seed")
    parser.add_argument('--skip_local_eval', action='store_true', help="Skip the evaluation of the client models")
    parser.add_argument('--async_kappa', type=float, default=cfg.async_kappa, help="Asynchronous FL: utility scaling constant gamma of Eq. (13)")
    parser.add_argument('--async_batch_size', type=int, default=cfg.async_batch_size,
                        help="Asynchronous FL: number of client updates the server collects before it aggregates them (B)")
    parser.add_argument('--min_train_time', type=int, default=cfg.min_train_time, help="Asynchronous FL: lower bound of the training duration of a client")
    parser.add_argument('--max_train_time', type=int, default=cfg.max_train_time, help="Asynchronous FL: upper bound of the training duration of a client")
    parser.add_argument('--lava_defaults', action='store_true', help="Lava/SLAYER blocks use the lava-dl defaults (8-bit weights, one-step delay per block). Without this flag: floating-point weights and no delay.")
    parser.add_argument('--eval_global_lava', action='store_true', help="With --hetero: also evaluate the global model on Lava/SLAYER after every round.")
    parser.add_argument('--lava_clip', type=float, default=0.0, help="Clip the gradient norm of Lava/SLAYER clients to this value (snnTorch clients clip at 1.0). 0 = off.")
    parser.add_argument('--hetero_lava_lr', type=float, default=0.0001, help="Heterogeneous FL with snnTorch and Lava/SLAYER clients (--hetero, also with --async and --hfl): learning rate of the Lava/SLAYER clients (Adam). Default 1e-4, which keeps the Lava/SLAYER updates on the scale of the snnTorch updates; homogeneous --lava runs use 1e-3.")
    parser.add_argument('--hetero_snn_lr', type=float, default=0.01, help="Heterogeneous FL with snnTorch and Lava/SLAYER clients (--hetero, also with --async and --hfl): learning rate of the snnTorch clients (SGD). Default 1e-2, as in homogeneous snnTorch runs.")

    parser.add_argument('--lr', type=float, default=None, help="Learning rate of the snnTorch clients (of the Lava/SLAYER clients with --lava, of the ANN clients with --ANN). Default: the value of the dataset. In heterogeneous runs the second client group keeps its own setting (--hetero_lava_lr for Lava/SLAYER).")
    parser.add_argument('--weight_decay', type=float, default=None, help="Weight decay of the same clients as --lr. Default: the value of the dataset.")
    parser.add_argument('--model', type=str, nargs='+', default=None, help="The user's own models (snnTorch, Lava/SLAYER, ANN, vertical FL or STDP), which replace the built-in models. Give file.py:ClassName for each model the run needs, e.g. --model my_models.py:NetA or, with --hetero, --model a.py:NetA b.py:NetB. A file without a class name uses the default names (SNNModel, ...). See USER_MODELS.md.")

    parser.add_argument('--stdp_steps', type=int, default=None, help="STDP: images per selected client per round (default: stdp_budget / (P * R))")
    parser.add_argument('--stdp_budget', type=int, default=200_000, help="STDP: simulation budget, total number of image presentations of the run")
    parser.add_argument('--stdp_test', type=int, default=None, help="STDP: number of test images used (default: the full test set)")
    
    former = {'--hasync': '--hfl --async', '--async_hetero': '--async --hetero', '--async_hetero2': '--async --hetero2',
              '--hasync_hetero': '--hfl --async --hetero', '--hasync_hetero2': '--hfl --async --hetero2'}
    for a in sys.argv[1:]:
        if a in former: parser.error(f"{a} is now written {former[a]}")
    args = parser.parse_args()
    # The FL modes combine through their flags (--hfl --async, --async --hetero, --hfl --async --hetero2, ...).
    if args.hetero and args.hetero2:
        print("[ERROR] Choose --hetero or --hetero2, not both."); return
    alone = [f for f, on in (('--vfl_split', args.vfl_split), ('--vfl_no_split', args.vfl_no_split), ('--stdp', args.stdp), ('--local', args.local)) if on]
    if (args.hfl or args.async_fl) and alone:
        print(f"[ERROR] {'--hfl' if args.hfl else '--async'} is not available with {alone[0]}."); return
    if args.async_fl and (args.ANN or args.nmhet):
        print(f"[ERROR] --async is not available with {'--ANN' if args.ANN else '--nmhet'}."); return
    if args.async_fl and args.lava and (args.hfl or args.hetero or args.hetero2):
        print(f"[ERROR] --async --lava is not available with {'--hfl' if args.hfl else '--hetero' if args.hetero else '--hetero2'}."); return
    # each combined asynchronous mode has its own training loop (hasync.py, async_hetero.py, hasync_hetero.py)
    args.hasync = args.async_hetero = args.async_hetero2 = args.hasync_hetero = args.hasync_hetero2 = False
    if args.async_fl and (args.hfl or args.hetero or args.hetero2):
        mode = ('hasync' if args.hfl else 'async') + ('_hetero' if args.hetero else '_hetero2' if args.hetero2 else '')
        setattr(args, mode, True); args.async_fl = args.hfl = args.hetero = args.hetero2 = False
    # --dataset is one of the five datasets or a Python file with the user's own dataset
    user_dataset = None
    if args.dataset not in ['nmnist', 'gesture', 'cifar10dvs', 'mnist', 'shd']:
        if '.py' not in args.dataset:
            parser.error(f"argument --dataset: invalid choice: {args.dataset!r} (choose from 'nmnist', 'gesture', 'cifar10dvs', 'mnist', 'shd', or give a Python file with your own dataset)")
        user_dataset = args.dataset
        args.dataset = os.path.splitext(os.path.basename(user_dataset.split('.py')[0] + '.py'))[0]
        if args.dataset in ['nmnist', 'gesture', 'cifar10dvs', 'mnist', 'shd']: args.dataset = 'user_' + args.dataset
    # Vertical FL is selected by --vfl_split (split mode) or --vfl_no_split (no-split mode).
    if args.vfl_split and args.vfl_no_split:
        print("[ERROR] Choose --vfl_split or --vfl_no_split, not both."); return
    args.vertical = args.vfl_split or args.vfl_no_split

    # copy the flags to the configuration
    cfg.num_clients = args.num_clients
    cfg.clients_per_round = args.clients_per_round
    cfg.federated_rounds = args.global_rounds
    cfg.local_epochs = args.local_epochs
    cfg.num_edge_servers = args.num_edge_servers
    cfg.edge_rounds = args.edge_rounds
    cfg.edge_client_fraction = args.edge_client_fraction
    # SHD: the 1 s recordings are binned into 1000 bins of 1 ms, or into T bins of 1 s / T with --timesteps T
    shd_timesteps = 1000 if args.timesteps is None else args.timesteps
    if args.timesteps is None: args.timesteps = cfg.timesteps
    cfg.timesteps = args.timesteps
    cfg.qcfs_levels = cfg.timesteps   # QCFS levels L must equal the SNN time steps T
    cfg.ann_qcfs = args.qcfs
    cfg.batch_size = args.batch_size
    if args.iid and args.non_iid:
        print("[ERROR] Use either --iid or --non_iid, not both."); return
    if args.iid: cfg.iid = True
    if args.non_iid: cfg.iid = False
    cfg.dirichlet_alpha = args.dirichlet_alpha
    cfg.num_workers = args.num_workers
    cfg.data_path = args.data_path
    if args.no_delta: cfg.use_delta = False
    cfg.seed = args.seed
    cfg.async_kappa = args.async_kappa
    cfg.async_batch_size = args.async_batch_size
    cfg.min_train_time = args.min_train_time
    cfg.max_train_time = args.max_train_time
    cfg.lava_clip_norm = args.lava_clip
    # --lr / --weight_decay (None = the defaults of the dataset)
    cfg.lr_override = args.lr; cfg.wd_override = args.weight_decay; cfg.data_name = args.dataset
    if args.stdp and (args.lr is not None or args.weight_decay is not None):
        print("[ERROR] --lr and --weight_decay are not used in STDP training."); return
    if args.lr is not None and (args.hetero or args.async_hetero or args.hasync_hetero): args.hetero_snn_lr = args.lr
    if args.ANN:
        if args.lr is not None: cfg.ann_lr = args.lr
        if args.weight_decay is not None: cfg.ann_wd = args.weight_decay
    if args.lava and args.weight_decay is not None: cfg.lava_wd = args.weight_decay
    if args.lava_defaults:
        cfg.lava_quantize_weights = True
        cfg.lava_delay_shift = True


    if args.limit_samples:
        cfg.limit_samples = args.limit_samples
    else:
        cfg.limit_samples = None

    # user models (--model)
    user_need = set()
    if args.model:
        user_need, err = models.user_model_requirements(args)
        if err: print(f"[ERROR] {err}"); return
        try: user_found, how = models.load_user_models(args.model, user_need, args.dataset, args.num_clients)
        except Exception as e: print(f"[ERROR] {e}"); return
        missing = user_need - models.user_kinds()
        if missing:
            print(f"[ERROR] --model: this mode needs {', '.join(sorted(models._USER_NAMES[k] for k in user_need))}; "
                  f"no model was given for {', '.join(sorted(models._USER_NAMES[k] for k in missing))}."); return
        if 'ann' in user_need:
            # The user's ANN decides between ReLU (Sinabs conversion) and QCFS activations.
            if args.ANN and models.user_ann_uses_qcfs(args.qcfs) != args.qcfs:
                print(f"[ERROR] --model: ANNModel uses {'QCFS' if not args.qcfs else 'ReLU'} activations; "
                      f"{'add' if not args.qcfs else 'remove'} --qcfs."); return
            if not args.ANN: cfg.hetero2_qcfs = models.user_ann_uses_qcfs(cfg.hetero2_qcfs)
        print(f"[Model] User models: {', '.join(user_found)}{how} | used in this run: {', '.join(sorted(models._USER_NAMES[k] for k in user_need))}")
        if args.stdp: stdp.USER_BUILD = models._USER['stdp']
        if not (user_need - models.builtin_kinds()): user_need = set()   # only networks of Spike-FL were named: the built-in run
    # With the user's own models the frame-based datasets are all available.
    lava_data = ['nmnist', 'gesture', 'cifar10dvs'] if 'lava' in user_need else ['nmnist']
    ann_data = ['nmnist', 'gesture', 'cifar10dvs'] if 'ann' in user_need else ['nmnist']
    # Datasets that reach the user's models as frames (T, C, H, W): the user's own dataset, MNIST presented
    # as a constant input (other than with --ANN or --stdp), and SHD for snnTorch and ANN clients.
    frame_data = user_dataset is not None or (bool(args.model) and (
        (args.dataset == 'mnist' and not args.ANN and not args.stdp) or (args.dataset == 'shd' and bool(user_need - {'lava'}))))
    if user_dataset is not None and (args.stdp or not args.model):
        print("[ERROR] --dataset: your own dataset needs your own models (--model); STDP training uses MNIST."); return
    if frame_data: lava_data.append(args.dataset); ann_data.append(args.dataset)

    if args.hetero and args.dataset not in lava_data and not args.vertical:
        print("[ERROR] --hetero only supports 'nmnist' with the built-in models; for 'gesture' or 'cifar10dvs' give matching models with --model."); return
    if args.hetero2 and args.dataset not in ann_data:
        print("[ERROR] --hetero2 only supports 'nmnist' with the built-in models (the ANN architecture is NMNIST-specific); for 'gesture' or 'cifar10dvs' give matching models with --model."); return
    if args.qcfs and not args.ANN:
        print("[ERROR] --qcfs is used with --ANN (homogeneous QCFS ANN-to-SNN)."); return
    if args.ANN and args.dataset not in ann_data + ['mnist']:
        print("[ERROR] --ANN only supports 'nmnist' and 'mnist' with the built-in models; for 'gesture' or 'cifar10dvs' give an ANNModel with --model."); return
    if args.lava and args.dataset not in lava_data + ['shd'] and not args.vertical:
        print("[ERROR] --lava only supports 'nmnist' and 'shd' with the built-in models (SlayerConvSNN/SlayerDenseSNN); for 'gesture' or 'cifar10dvs' give a LavaModel with --model."); return
    if (args.async_hetero or args.hasync_hetero) and args.dataset not in lava_data:
        print("[ERROR] --async --hetero only supports 'nmnist' with the built-in models; for 'gesture' or 'cifar10dvs' give matching models with --model."); return
    if (args.async_hetero2 or args.hasync_hetero2) and args.dataset not in ann_data:
        print("[ERROR] --async --hetero2 only supports 'nmnist' with the built-in models; for 'gesture' or 'cifar10dvs' give matching models with --model."); return

    os.makedirs('Trained', exist_ok=True)
    if args.hfl: log_suffix = f"{args.dataset}_HFL_subserver"; base_name = "hfl"
    elif args.hetero2: log_suffix = f"{args.dataset}_hetero2_snn_ann"; base_name = "hetero2"
    elif args.nmhet: log_suffix = f"{args.dataset}_nmhet"; base_name = "nmhet"
    elif args.hetero: log_suffix = f"{args.dataset}_hetero"; base_name = "hetero"
    elif args.lava: log_suffix = f"{args.dataset}_lava"; base_name = "lava"
    elif args.ANN: log_suffix = f"{args.dataset}_{'qcfs' if args.qcfs else 'sinabs'}_conversion"; base_name = "qcfs" if args.qcfs else "sinabs"
    else: log_suffix = f"{args.dataset}_snnTorch"; base_name = "snnTorch"
    if args.stdp: log_suffix = f"{args.dataset}_stdp_N{cfg.num_clients}_P{cfg.clients_per_round}_{'iid' if cfg.iid else 'noniid'}"

    s_name = f"async_{base_name}" if args.async_fl else (f"vfl_{base_name}" if args.vertical else base_name)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    # Jobs submitted together can start in the same second; the SLURM job id keeps their files apart.
    if os.environ.get('SLURM_JOB_ID'): timestamp += f"_job{os.environ['SLURM_JOB_ID']}"
    sys.stdout = utils.Logger(f"Trained/training_log_{log_suffix}_{timestamp}.txt")
    print("Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks\nAuthor: Ioannis Kaskampas (Sorbonne Université, CNRS, LIP6)")
    utils.set_seed(cfg.seed)

    if args.stdp:
        try: stdp.run_stdp_federated(args)
        except ValueError as e:
            if not args.model: raise
            print(f"[ERROR] --model: {e}")   # the user's build_stdp_network does not follow the naming contract
        return
    
    if (args.lava or args.hetero or args.async_hetero or args.hasync_hetero or (args.dataset == 'shd' and not frame_data)) and not LAVA_AVAILABLE:
        print("[ERROR] Lava not found. Please install lava-dl or check your environment."); return

    if args.clean: utils.clean_cache(args.dataset)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device.upper()}")
    print(f"[Lava] weight quantization: {'ON' if cfg.lava_quantize_weights else 'OFF'} | one-step delay per block: {'ON' if cfg.lava_delay_shift else 'OFF'} | gradient clipping: {cfg.lava_clip_norm if cfg.lava_clip_norm > 0 else 'OFF'}")

    # Datasets (Section V-A)

    tonic.datasets.CIFAR10DVS.url = "https://ndownloader.figshare.com/files/38023437"
    
    tonic.datasets.DVSGesture.train_url = "https://ndownloader.figshare.com/files/38022171"
    tonic.datasets.DVSGesture.test_url = "https://ndownloader.figshare.com/files/38020584"
    
    test_collate = utils.pad_collate 
    if user_dataset is not None:
        try: train_ds, test_ds = utils.load_user_dataset(user_dataset, cfg.data_path, cfg.timesteps)
        except Exception as e: print(f"[ERROR] {e}"); return
    elif frame_data and args.dataset == 'mnist':
        import torchvision
        print(f"[INFO] Loading MNIST as frames of 2x34x34, presented as a constant input over T={cfg.timesteps} time steps")
        train_ds = ConstantCurrentDataset(utils.MNISTtoNMNISTDataset(torchvision.datasets.MNIST(root=cfg.data_path, train=True, download=True)), cfg.timesteps)
        test_ds = ConstantCurrentDataset(utils.MNISTtoNMNISTDataset(torchvision.datasets.MNIST(root=cfg.data_path, train=False, download=True)), cfg.timesteps)
    elif frame_data and args.dataset == 'shd':
        print(f"[INFO] Loading SHD as spike trains of shape (T, 700, 1, 1) with T={shd_timesteps}")
        utils.download_shd(cfg.data_path)
        cfg.timesteps = shd_timesteps
        train_ds = utils.TimeFirstDataset(utils.ExpDatasetSHD(os.path.join(cfg.data_path, 'SHD', 'shd_train.h5'), n_tsteps=shd_timesteps, dt=1.0 / shd_timesteps))
        test_ds = utils.TimeFirstDataset(utils.ExpDatasetSHD(os.path.join(cfg.data_path, 'SHD', 'shd_test.h5'), n_tsteps=shd_timesteps, dt=1.0 / shd_timesteps))
    elif args.dataset == 'mnist':
        if not args.ANN and not args.stdp:
            print("[ERROR] --dataset mnist is only supported with --ANN or --stdp mode."); return
        if args.ANN:
            import torchvision
            print("[INFO] Loading MNIST for ANN training (frames of 2x34x34, the N-MNIST input size)")
            mnist_train_raw = torchvision.datasets.MNIST(root=cfg.data_path, train=True, download=True)
            mnist_test_raw = torchvision.datasets.MNIST(root=cfg.data_path, train=False, download=True)
            train_ds = utils.MNISTtoNMNISTDataset(mnist_train_raw)
            test_ds = utils.MNISTtoNMNISTDataset(mnist_test_raw)
            test_collate = utils.pad_collate_ann
            print(f"[INFO] Preparing MNIST (constant input, T={cfg.timesteps}) for the evaluation of the converted SNN")
            # the converted SNN is tested on the data the ANN was trained on: MNIST frames presented as a
            # constant input over T time steps
            snn_test_ds = ConstantCurrentDataset(test_ds, cfg.timesteps)
            snn_test_loader = DataLoader(snn_test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers, drop_last=True)
            # Random training batch (fixed seed) for the Sinabs weight normalization.
            snn_calib_loader = DataLoader(ConstantCurrentDataset(train_ds, cfg.timesteps), batch_size=cfg.batch_size, shuffle=True,
                                          num_workers=0, generator=torch.Generator().manual_seed(cfg.seed))

    elif args.dataset == 'nmnist':
        sensor_size = tonic.datasets.NMNIST.sensor_size
        if args.ANN:
            print("[INFO] Loading N-MNIST for ANN training (n_time_bins=1)")
            transform_ann = tonic.transforms.Compose([tonic.transforms.Denoise(filter_time=10000), tonic.transforms.ToFrame(sensor_size=sensor_size, n_time_bins=1)])
            train_ds = tonic.DiskCachedDataset(tonic.datasets.NMNIST(save_to=cfg.data_path, train=True, transform=transform_ann), cache_path="./cache/nmnist/ann_train")
            test_ds = tonic.DiskCachedDataset(tonic.datasets.NMNIST(save_to=cfg.data_path, train=False, transform=transform_ann), cache_path="./cache/nmnist/ann_test")
            test_collate = utils.pad_collate_ann 
            print(f"[INFO] Preparing N-MNIST for SNN evaluation (n_time_bins={cfg.timesteps})")
            transform_snn = tonic.transforms.Compose([tonic.transforms.Denoise(filter_time=10000), tonic.transforms.ToFrame(sensor_size=sensor_size, n_time_bins=cfg.timesteps)])
            snn_test_ds = tonic.DiskCachedDataset(tonic.datasets.NMNIST(save_to=cfg.data_path, train=False, transform=transform_snn), cache_path="./cache/nmnist/snn_test")
            snn_test_loader = DataLoader(snn_test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
            # Random training batch (fixed seed), in the SNN encoding, for the Sinabs weight normalization.
            snn_calib_ds = tonic.DiskCachedDataset(tonic.datasets.NMNIST(save_to=cfg.data_path, train=True, transform=transform_snn), cache_path="./cache/nmnist/snn_train")
            snn_calib_loader = DataLoader(snn_calib_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0,
                                          generator=torch.Generator().manual_seed(cfg.seed))
        else:
            transform = tonic.transforms.Compose([tonic.transforms.Denoise(filter_time=10000), tonic.transforms.ToFrame(sensor_size=sensor_size, n_time_bins=cfg.timesteps)])
            train_ds = tonic.DiskCachedDataset(tonic.datasets.NMNIST(save_to=cfg.data_path, train=True, transform=transform), cache_path="./cache/nmnist/train")
            test_ds = tonic.DiskCachedDataset(tonic.datasets.NMNIST(save_to=cfg.data_path, train=False, transform=transform), cache_path="./cache/nmnist/test")
            # snnTorch + ANN-to-SNN clients: the snnTorch clients train on N-MNIST, the ANN clients on MNIST
            # frames padded to the N-MNIST input size
            if args.hetero2 or args.async_hetero2 or args.hasync_hetero2:
                import torchvision
                print("[INFO] hetero2: the ANN clients use MNIST (frames of 2x34x34), the snnTorch clients N-MNIST")
                mnist_train_raw = torchvision.datasets.MNIST(root=cfg.data_path, train=True, download=True)
                mnist_test_raw  = torchvision.datasets.MNIST(root=cfg.data_path, train=False, download=True)
                ann_train_ds = utils.MNISTtoNMNISTDataset(mnist_train_raw)
                ann_test_ds  = utils.MNISTtoNMNISTDataset(mnist_test_raw)
                print(f"[INFO] Preparing the N-MNIST test loader for the ANN-to-SNN conversion after training (n_time_bins={cfg.timesteps})")
                snn_test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=cfg.num_workers)
                # Random training batch (fixed seed) for the Sinabs weight normalization.
                snn_calib_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=0,
                                              generator=torch.Generator().manual_seed(cfg.seed))


    elif args.dataset == 'gesture':
        sensor_size = tonic.datasets.DVSGesture.sensor_size
        cache_transform = tonic.transforms.Compose([tonic.transforms.Denoise(filter_time=10000), tonic.transforms.ToFrame(sensor_size=sensor_size, n_time_bins=cfg.timesteps)])
        train_aug = tonic.transforms.Compose([utils.VideoRandomCrop(size=128, padding=6), utils.VideoRandomRotation(degrees=10)])
        train_ds = tonic.DiskCachedDataset(tonic.datasets.DVSGesture(save_to=cfg.data_path, train=True, transform=cache_transform), cache_path="./cache/gesture/train", transform=train_aug)
        test_ds = tonic.DiskCachedDataset(tonic.datasets.DVSGesture(save_to=cfg.data_path, train=False, transform=cache_transform), cache_path="./cache/gesture/test")
    elif args.dataset == 'cifar10dvs':
        transform = tonic.transforms.Compose([tonic.transforms.Downsample(sensor_size=tonic.datasets.CIFAR10DVS.sensor_size, target_size=(48,48)), tonic.transforms.ToFrame(sensor_size=(48,48,2), n_time_bins=cfg.timesteps)])
        cached_ds = tonic.DiskCachedDataset(tonic.datasets.CIFAR10DVS(save_to=cfg.data_path, transform=transform), cache_path="./cache/cifar10_plif_snn")
        train_size = int(0.9 * len(cached_ds))
        train_ds, test_ds = random_split(cached_ds, [train_size, len(cached_ds)-train_size], generator=torch.Generator().manual_seed(cfg.seed))
    elif args.dataset == 'shd':
        print("[INFO] Loading SHD...")
        utils.download_shd(cfg.data_path)
        train_ds = utils.ExpDatasetSHD(os.path.join(cfg.data_path, 'SHD', 'shd_train.h5'), n_tsteps=shd_timesteps, dt=1.0 / shd_timesteps)
        test_ds = utils.ExpDatasetSHD(os.path.join(cfg.data_path, 'SHD', 'shd_test.h5'), n_tsteps=shd_timesteps, dt=1.0 / shd_timesteps)
        test_collate = None 

    if (args.dataset in ('gesture', 'cifar10dvs') or frame_data) and (args.ANN or args.hetero2 or args.async_hetero2 or args.hasync_hetero2):
        # ANN-to-SNN modes with user models: the ANN clients train on the event frames accumulated over the T time
        # steps (as with N-MNIST); the converted SNN is tested on the T-step frames of the test set.
        test_collate = utils.pad_collate_ann
        snn_test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=utils.pad_collate, num_workers=cfg.num_workers)
        snn_calib_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=utils.pad_collate, num_workers=0,
                                      generator=torch.Generator().manual_seed(cfg.seed))

    print(f"Dataset '{args.dataset}' loaded. ")

    # user models: run them on one batch and derive the snnTorch <-> Lava/SLAYER weight mapping
    if args.model and user_need:
        _rng = (random.getstate(), np.random.get_state(), torch.get_rng_state())   # the check must not change the run's random numbers
        try:
            _items = [train_ds[i] for i in range(2)]
            _x = torch.stack([torch.as_tensor(np.asarray(it[0]), dtype=torch.float32) for it in _items])
            if args.vertical: n_cls = models.check_user_vfl_models(_x, cfg.num_clients, user_need, args.dataset)       # vertical slices of (B, T, C, H, W) frames
            elif args.dataset == 'shd' and not frame_data: n_cls = models.check_user_models(_x, user_need, lava_input=True)   # SHD spike trains: (B, 700, 1, 1, T)
            else: n_cls = models.check_user_models(_x, user_need)                                      # (B, T, C, H, W) frames or (B, C, H, W) images
            print(f"[Model] Checked on a batch of shape {tuple(_x.shape)}: {n_cls} output classes.")
            if {'snn', 'lava'} <= user_need:
                rows = core.build_translation_map(models.get_model(args.dataset, hetero=True), models.get_lava_model(args.dataset))
                print(f"[Model] snnTorch <-> Lava/SLAYER weight mapping ({len(rows)} layers):")
                for r in rows: print(f"          {r}")
        except Exception as e:
            print(f"[ERROR] --model: {e}"); return
        finally:
            random.setstate(_rng[0]); np.random.set_state(_rng[1]); torch.set_rng_state(_rng[2])

    # Vertical FL (Section III-F)
    if args.vertical:
        print("--- Vertical FL ---")
        # CIFAR10-DVS uses the same augmentation as in the other FL modes
        if args.dataset == 'cifar10dvs':
            vfl_train_ds = utils.AugmentedDataset(train_ds, output_size=48)
        else:
            vfl_train_ds = train_ds
        vfl_train_loader = DataLoader(vfl_train_ds, batch_size=cfg.batch_size, shuffle=True, collate_fn=utils.pad_collate, num_workers=cfg.num_workers, drop_last=True)
        # the test set is used in full; only the training loader drops its last incomplete batch
        vfl_test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=utils.pad_collate, num_workers=cfg.num_workers, drop_last=False)
        
        if args.dataset not in ['cifar10dvs', 'nmnist'] + (['gesture'] if user_need else []) and not frame_data:
            print(f"[ERROR] VFL currently only implemented for 'cifar10dvs' and 'nmnist' with the built-in models (also 'gesture' with --model). Got {args.dataset}")
            return

        # inference with saved models
        if args.inference:
            print(f"\n--- RUNNING VFL INFERENCE ---")
            split_mode = not args.vfl_no_split
            client_models = []
            
            dummy_data, _ = next(iter(vfl_test_loader))
            splits = utils.partition_data_vertical(dummy_data, cfg.num_clients, split_axis=4 if dummy_data.dim()==5 else 3)
            
            if split_mode:
                for i in range(cfg.num_clients):
                    is_lava_client = args.lava or (args.hetero and (i % 2 != 0))
                    _slice = splits[i].shape[2:] if splits[i].dim() == 5 else splits[i].shape[1:]
                    if is_lava_client and LAVA_AVAILABLE:
                        m = models.new_vfl_bottom(args.dataset, _slice, lava=True).to(device)
                    else:
                        m = models.new_vfl_bottom(args.dataset, _slice).to(device)
                    client_models.append(m)
                    
                total_features = 0
                with torch.no_grad():
                    for i, split in enumerate(splits):
                        dummy_in = split.to(device)
                        if dummy_in.dim() == 4: dummy_in = dummy_in.unsqueeze(0).repeat(cfg.timesteps,1,1,1,1)
                        elif dummy_in.shape[0] != cfg.timesteps: dummy_in = dummy_in.permute(1,0,2,3,4)
                        out = client_models[i](dummy_in)
                        total_features += out[0, 0].numel()
                top_model, _ = core.build_vfl_top_model(args.dataset, total_features, args.hetero, args.lava, device)
                
                bot_path = args.model_path + f"_bottom_{args.dataset}.pt" if args.model_path else f"Trained/vfl_bottom_{args.dataset}.pt"
                top_path = args.model_path + f"_top_{args.dataset}.pt" if args.model_path else f"Trained/vfl_top_{args.dataset}.pt"
                
                try:
                    top_model.load_state_dict(torch.load(top_path, map_location=device))
                    bottom_states = torch.load(bot_path, map_location=device)
                    for m, state in zip(client_models, bottom_states): m.load_state_dict(state)
                    print(f"[INFO] Successfully loaded {top_path} and {bot_path}")
                except Exception as e:
                    print(f"[ERROR] Could not load VFL models: {e}"); return
                    
            else:
                for i, split in enumerate(splits):
                    slice_shape = split.shape[2:] if split.dim() == 5 else split.shape[1:]
                    m = models.new_vfl_client(args.dataset, slice_shape).to(device)
                    client_models.append(m)
                
                bot_path = args.model_path if args.model_path else f"Trained/vfl_bottom_{args.dataset}.pt"
                try:
                    bottom_states = torch.load(bot_path, map_location=device)
                    for m, state in zip(client_models, bottom_states): m.load_state_dict(state)
                    print(f"[INFO] Successfully loaded {bot_path}")
                except Exception as e:
                    print(f"[ERROR] Could not load VFL models: {e}"); return
                top_model = None

            acc = core.evaluate_vfl(client_models, top_model, vfl_test_loader, device, split_mode)
            print(f"[INFERENCE] VFL Global Accuracy: {acc:.2f}%")
            return
            
        vfl_log, vfl_comm_info = core.train_vfl(vfl_train_loader, vfl_test_loader, device, args.dataset, 
                                 split_mode=(not args.vfl_no_split), 
                                 hetero=args.hetero, 
                                 use_lava=args.lava,
                                 timestamp=timestamp)
        
        split_str = "no_split" if args.vfl_no_split else "split"
        
        if args.lava: backend_str = "lava"
        elif args.hetero: backend_str = "hetero"
        else: backend_str = "snntorch"
        
        csv_filename = f"Trained/vfl_metrics_{args.dataset}_{backend_str}_{split_str}_{timestamp}.csv"
        
        print(f"Saving vertical FL metrics to {csv_filename}...")
        utils.write_to_csv(vfl_log, csv_filename, cfg.num_clients, cfg.dirichlet_alpha, cfg.iid)
        
        # communication cost
        utils.append_summary_to_csv(csv_filename, {
            'round': 'SUMMARY',
            'global_accuracy': f"comm_model_bytes={vfl_comm_info['model_size_bytes']}",
            'global_loss': f"comm_total_bytes={vfl_comm_info['total_comm_bytes']}",
        })
        
        print("Vertical FL training complete.")
        return

    client_indices = utils.partition_data(train_ds, cfg.num_clients, cfg.dirichlet_alpha, cfg.iid)

    # client-level centralized learning (--local, Section VI-A)
    if args.local:
        test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                                 collate_fn=utils.pad_collate, num_workers=cfg.num_workers)
        core.train_local_only(train_ds, test_loader, device, args, client_indices,
                              timestamp, local_epochs=args.local_budget)
        return

    # the ANN clients of --hetero2 have their own partition of the MNIST frames
    if (args.hetero2 or args.async_hetero2 or args.hasync_hetero2) and args.dataset == 'nmnist':
        ann_client_indices = utils.partition_data(ann_train_ds, cfg.num_clients, cfg.dirichlet_alpha, cfg.iid)
    global_accs, global_losses = [], []; avg_local_accs, avg_local_losses = [], []; training_log = []
    
    client_frameworks = {}
    for cid in range(cfg.num_clients):
        # heterogeneous FL: clients with even IDs use snnTorch, clients with odd IDs the other framework or algorithm
        if args.hetero2: client_frameworks[cid] = 'snn' if cid % 2 == 0 else 'ann_hetero'
        elif args.ANN: client_frameworks[cid] = 'ann'
        elif args.hetero: client_frameworks[cid] = 'snn' if cid % 2 == 0 else 'lava'
        elif args.lava: client_frameworks[cid] = 'lava'
        elif args.nmhet: client_frameworks[cid] = 'nmhet'
        else: client_frameworks[cid] = 'snn'

    # Global model and training settings of the selected mode (Table V)
    if args.hetero2:
        print("--- Heterogeneous FL: snnTorch and ANN-to-SNN clients ---")
        global_model = models.get_model(args.dataset, hetero=True).to(device)
        learning_rate = 0.001; weight_decay = 0; evaluate_fn = core.evaluate; test_collate = utils.pad_collate
    elif args.ANN:
        print(f"--- ANN-to-SNN clients ({'QCFS' if args.qcfs else 'Sinabs'} conversion) ---")
        global_model = models.get_model(args.dataset, ann=True).to(device)
        learning_rate = 0.001; weight_decay = 0; evaluate_fn = core.evaluate_ann
    elif args.hetero:
        print("--- Heterogeneous FL: snnTorch and Lava/SLAYER clients ---")
        global_model = models.get_model(args.dataset, hetero=True).to(device); lava_client_model = models.get_lava_model(args.dataset).to(device)
        test_collate = utils.pad_collate; evaluate_fn = core.evaluate; learning_rate = args.hetero_lava_lr; weight_decay = 0   # learning_rate: Lava/SLAYER clients (Adam)
        snn_learning_rate = args.hetero_snn_lr                                                                     # snnTorch clients (SGD)
        print(f"[Hetero] learning rate: snnTorch clients {snn_learning_rate:g} (SGD) | Lava/SLAYER clients {learning_rate:g} (Adam)")
    elif args.nmhet:
        print("--- snnTorch clients (N-MNIST model of Fig. 6a) ---")
        global_model = models.get_model(args.dataset, hetero=True).to(device)
        test_collate = utils.pad_collate; evaluate_fn = core.evaluate; learning_rate = 0.01; weight_decay = 0
    elif args.lava:
        print("--- Lava/SLAYER clients ---")
        if args.async_fl:
            _tc = None if (args.dataset == 'shd' and not frame_data) else utils.lava_collate
            test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                                     collate_fn=_tc, num_workers=cfg.num_workers)
            log = core.train_lava_async_fl(train_ds, test_loader, device, args, client_indices, timestamp)
            utils.write_async_csv(log, f"Trained/lava_async_metrics_{args.dataset}_{timestamp}.csv")
            return
        global_model = models.get_lava_model(args.dataset).to(device)
        test_collate = None if (args.dataset == 'shd' and not frame_data) else utils.lava_collate
        evaluate_fn = core.evaluate_lava; learning_rate = 0.001; weight_decay = 0
    else:

        if args.async_hetero:
            import async_hetero
            test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                                    collate_fn=test_collate, num_workers=cfg.num_workers)
            log = async_hetero.train_async_hetero_fl(train_ds, test_loader, device, args, client_indices, timestamp)
            utils.write_async_csv(log, f"Trained/async_hetero_metrics_{args.dataset}_{timestamp}.csv")
            return

        if args.async_hetero2:
            import async_hetero
            test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                                    collate_fn=test_collate, num_workers=cfg.num_workers)
            # N-MNIST: the ANN clients use the MNIST frames and their partition
            _ann_ds  = ann_train_ds       if ('ann_train_ds' in dir() and args.dataset == 'nmnist') else None
            _ann_idx = ann_client_indices if ('ann_client_indices' in dir() and args.dataset == 'nmnist') else None
            log = async_hetero.train_async_hetero2_fl(train_ds, test_loader, device, args, client_indices,
                                                    ann_train_ds=_ann_ds, ann_client_indices=_ann_idx, timestamp=timestamp)
            utils.write_async_csv(log, f"Trained/async_hetero2_metrics_{args.dataset}_{timestamp}.csv")
            return

        if args.hasync:
            import hasync
            print("--- Hierarchical asynchronous FL ---")
            test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                                    collate_fn=test_collate, num_workers=cfg.num_workers)
            hasync_log = hasync.train_hierarchical_async_fl(
                train_ds, test_loader, device, args, client_indices, timestamp)
            utils.write_async_csv(hasync_log, f"Trained/hasync_metrics_{args.dataset}_{timestamp}.csv")
            return

        if args.hasync_hetero:
            import hasync_hetero
            print("--- Hierarchical asynchronous FL: snnTorch and Lava/SLAYER clients ---")
            test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                                    collate_fn=test_collate, num_workers=cfg.num_workers)
            log = hasync_hetero.train_hasync_hetero_fl(train_ds, test_loader, device, args, client_indices, timestamp)
            utils.write_async_csv(log, f"Trained/hasync_hetero_metrics_{args.dataset}_{timestamp}.csv")
            return

        if args.hasync_hetero2:
            import hasync_hetero
            print("--- Hierarchical asynchronous FL: snnTorch and ANN-to-SNN clients ---")
            test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False,
                                    collate_fn=test_collate, num_workers=cfg.num_workers)
            _ann_ds  = ann_train_ds       if ('ann_train_ds' in dir() and args.dataset == 'nmnist') else None
            _ann_idx = ann_client_indices if ('ann_client_indices' in dir() and args.dataset == 'nmnist') else None
            log = hasync_hetero.train_hasync_hetero2_fl(train_ds, test_loader, device, args, client_indices,
                                                        ann_train_ds=_ann_ds, ann_client_indices=_ann_idx, timestamp=timestamp)
            utils.write_async_csv(log, f"Trained/hasync_hetero2_metrics_{args.dataset}_{timestamp}.csv")
            return


        if args.async_fl:
            print("--- Asynchronous FL ---")

            if cfg.use_delta:
                print("[Async] The aggregation of Eq. (10) uses the client models; delta updates are switched off.")
                cfg.use_delta = False

            loader_workers = cfg.num_workers
            test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=test_collate, num_workers=loader_workers)
            
            # inference with a saved model
            if args.inference:
                if not args.model_path:
                    print("[ERROR] Please provide --model_path for inference.")
                    return
                print(f"\n--- RUNNING INFERENCE ON {args.model_path} ---")
                global_model = models.get_model(args.dataset).to(device)
                global_model.load_state_dict(torch.load(args.model_path, map_location=device))
                acc, loss = core.evaluate(global_model, test_loader, device)
                print(f"[INFERENCE] Final Test Acc: {acc:.2f}% | Loss: {loss:.4f}")
                return

            async_log = core.train_async_fl(train_ds, test_loader, device, args, client_indices, timestamp)
            csv_filename = f"Trained/async_metrics_{args.dataset}_{timestamp}.csv"
            utils.write_async_csv(async_log, csv_filename)
            # communication: one download and one upload per client update
            async_model = models.get_model(args.dataset).to(device)
            total_updates = len(async_log) if async_log else cfg.federated_rounds * cfg.async_batch_size
            model_bytes, total_comm = utils.print_communication_cost(async_model, total_updates, 1, mode_label="async")
            print("\nEstimating the inference energy...")
            snn_uj, ann_uj = utils.print_energy_consumption(async_model, test_loader, device, cfg.timesteps)
            utils.append_summary_to_csv(csv_filename, {
                'update': 'SUMMARY',
                'global_accuracy': f"comm_model_bytes={model_bytes}",
                'global_loss': f"comm_total_bytes={total_comm}",
                'client_id': f"snn_uj={snn_uj:.4f}",
                'client_loss': f"ann_uj={ann_uj:.4f}"
            })
            return
        
        print("--- snnTorch clients ---")
        global_model = models.get_model(args.dataset).to(device)
        test_collate = utils.pad_collate; evaluate_fn = core.evaluate
        if args.dataset == 'gesture': learning_rate, weight_decay = 0.005, 0.01
        elif args.dataset == 'cifar10dvs': learning_rate, weight_decay = 0.1, 5e-4
        else: learning_rate, weight_decay = 0.01, 0

    # --lr / --weight_decay. With --hetero, learning_rate belongs to the Lava/SLAYER clients (--hetero_lava_lr)
    # and --lr has already replaced --hetero_snn_lr; the weight decay is that of the snnTorch clients.
    if args.hetero: weight_decay = core.user_lr_wd(0, weight_decay)[1]
    else: learning_rate, weight_decay = core.user_lr_wd(learning_rate, weight_decay)

    loader_workers = 0 if args.ANN else cfg.num_workers
    test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=test_collate, num_workers=loader_workers)
    
    if args.hetero2 and args.dataset == 'nmnist':
        ann_test_loader = DataLoader(ann_test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=utils.pad_collate_ann, num_workers=0)
    elif args.hetero2:
        ann_test_loader = test_loader   # gesture / cifar10dvs: the ANN is tested on the accumulated frames of the same test set

    if args.hetero or args.lava:
        lava_test_collate = None if (args.dataset == 'shd' and not frame_data) else utils.lava_collate
        lava_test_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=lava_test_collate, num_workers=0)

    # inference with a saved model
    if args.inference:
        if not args.model_path:
            print("[ERROR] Please provide --model_path for inference.")
            return
        print(f"\n--- RUNNING INFERENCE ON {args.model_path} ---")
        global_model.load_state_dict(torch.load(args.model_path, map_location=device))
        
        if args.ANN:
            acc, loss = evaluate_fn(global_model, test_loader, device)
            print(f"[INFERENCE] ANN Pre-Conversion Acc: {acc:.2f}% | Loss: {loss:.4f}")
            if args.qcfs: core.convert_qcfs_and_test(global_model, snn_test_loader, device)
            else: core.convert_to_snn_and_test(global_model, snn_test_loader, device, calib_loader=snn_calib_loader)
        else:
            acc, loss = evaluate_fn(global_model, test_loader, device)
            print(f"[INFERENCE] Final Test Acc: {acc:.2f}% | Loss: {loss:.4f}")
        return

    # Hierarchical FL (Section III-C): in every global round each edge server runs R_e rounds of FedAvg
    # with its own clients, then the cloud averages the edge models, Eq. (9).
    try:
        if args.hfl:
            print(f"\n=== Hierarchical FL (edge servers: {cfg.num_edge_servers} | edge rounds: {cfg.edge_rounds}) ===")
            edge_server_models = [copy.deepcopy(global_model) for _ in range(cfg.num_edge_servers)]
            edge_client_groups = np.array_split(list(range(cfg.num_clients)), cfg.num_edge_servers)
            edge_data_sizes = [sum(len(client_indices[cid]) for cid in group) for group in edge_client_groups]
            for i, group in enumerate(edge_client_groups): print(f"  [Edge Server {i}] clients: {group}")

            for global_round in range(cfg.federated_rounds):
                print(f"\n--- Global Round {global_round + 1}/{cfg.federated_rounds} ---")
                global_w = global_model.state_dict()
                for em in edge_server_models: em.load_state_dict(global_w)
                round_client_metrics = []
                for edge_round in range(cfg.edge_rounds):
                    print(f"  > Edge Round {edge_round + 1}/{cfg.edge_rounds}")
                    for edge_idx, edge_model in enumerate(edge_server_models):
                        potential_clients = edge_client_groups[edge_idx]
                        if len(potential_clients) == 0: continue
                        num_to_select = max(1, int(len(potential_clients) * cfg.edge_client_fraction))
                        selected_edge_clients = np.random.choice(potential_clients, num_to_select, replace=False)
                        edge_client_updates = []
                        
                        for client_id in selected_edge_clients:
                            framework = client_frameworks[client_id]; w = copy.deepcopy(edge_model.state_dict())
                            if framework == 'ann_hetero':
                                ann_ds  = ann_train_ds      if (args.hetero2 and args.dataset == 'nmnist') else train_ds
                                ann_idx = ann_client_indices[client_id] if (args.hetero2 and args.dataset == 'nmnist') else client_indices[client_id]
                                trainer = core.AnnLocalUpdate(client_id, ann_ds, ann_idx, w, learning_rate, device, hetero_ann=True)
                            elif framework == 'ann': trainer = core.AnnLocalUpdate(client_id, train_ds, client_indices[client_id], w, learning_rate, device)
                            elif framework == 'nmhet': trainer = core.LocalUpdate(client_id, train_ds, client_indices[client_id], w, args.dataset, learning_rate, weight_decay, hetero=True)
                            elif args.hetero:
                                if framework == 'lava':
                                    lava_temp = lava_client_model.state_dict(); w = core.translate_weights(w, 'lava', lava_temp)
                                    trainer = core.LavaLocalUpdate(client_id, train_ds, client_indices[client_id], w, lava_client_model, learning_rate, device)
                                else: trainer = core.LocalUpdate(client_id, train_ds, client_indices[client_id], w, args.dataset, snn_learning_rate, weight_decay, hetero=True)
                            elif args.lava: trainer = core.LavaLocalUpdate(client_id, train_ds, client_indices[client_id], w, edge_model, learning_rate, device)
                            else: trainer = core.LocalUpdate(client_id, train_ds, client_indices[client_id], w, args.dataset, learning_rate, weight_decay, hetero=(args.hetero or args.hetero2 or args.nmhet))
                            
                            update, num_samples = trainer.train(cfg.local_epochs)
                            
                            update = {k: v.cpu() for k, v in update.items()}

                            
                            if framework == 'ann':
                                eval_model = trainer.model; curr_eval_fn = core.evaluate_ann
                                sub_loader = test_loader
                            
                            elif framework == 'ann_hetero':
                                eval_model = trainer.model; curr_eval_fn = core.evaluate_ann
                                sub_loader = ann_test_loader

                            elif (args.hetero and framework != 'lava') or args.hetero2 or args.nmhet:
                                curr_eval_fn = core.evaluate
                                eval_model = models.get_model(args.dataset, hetero=True).to(device) if (args.hetero or args.hetero2 or args.nmhet) else models.get_model(args.dataset).to(device)
                                eval_model.load_state_dict(trainer.model.state_dict(), strict=False)
                                sub_loader = test_loader
                            
                            elif framework == 'lava':
                                curr_eval_fn = core.evaluate_lava; eval_model = trainer.model
                                sub_loader = lava_test_loader
                            else:
                                curr_eval_fn = core.evaluate
                                eval_model = models.get_model(args.dataset, hetero=True).to(device) if (args.hetero or args.hetero2 or args.nmhet) else models.get_model(args.dataset).to(device)
                                eval_model.load_state_dict(trainer.model.state_dict(), strict=False)
                                sub_loader = test_loader

                            if args.skip_local_eval:
                                l_acc, l_loss = 0.0, 0.0
                            else:
                                l_acc, l_loss = curr_eval_fn(eval_model, sub_loader, device)
                                print(f"    -> Local Acc: {l_acc:.2f}% | Loss: {l_loss:.4f}")
                            round_client_metrics.append({
                                'client_id': client_id, 
                                'client_accuracy': l_acc, 
                                'client_loss': l_loss,
                                'framework': framework,
                                'edge_server_id': edge_idx,
                                'edge_round': edge_round + 1
                            })
                            
                            if args.hetero and framework=='lava': 
                                update = core.translate_weights(update, 'snn')
                                ref_w = edge_model.state_dict()
                                for k in ref_w.keys():
                                    if k not in update:
                                        update[k] = torch.zeros_like(ref_w[k]).cpu() if cfg.use_delta else ref_w[k].detach().clone().cpu()
                                        
                            edge_client_updates.append((update, num_samples))
                            
                            
                            del trainer, sub_loader, eval_model

                        # edge aggregation: FedAvg over the clients selected in this edge round

                        if edge_client_updates:
                            avg_edge_update = core.FedAvg(edge_client_updates)
                            curr_edge_w = edge_model.state_dict()
                            
                            if cfg.use_delta:
                                for k in curr_edge_w:
                                    if k in avg_edge_update and curr_edge_w[k].is_floating_point(): 
                                        curr_edge_w[k] += avg_edge_update[k].to(device)
                            else: 
                                curr_edge_w = {k: v.to(device) for k, v in avg_edge_update.items()}
                            
                            edge_model.load_state_dict(curr_edge_w)
                            e_acc, e_loss = evaluate_fn(edge_model, test_loader, device)
                            print(f"  [Edge Server {edge_idx}] Edge model Test Acc: {e_acc:.2f}% | Loss: {e_loss:.4f}")
                            
                            round_client_metrics.append({
                                'client_id': f'edge_server_{edge_idx}',
                                'client_accuracy': e_acc,
                                'client_loss': e_loss,
                                'edge_server_id': edge_idx,
                                'edge_round': edge_round + 1
                            })
                            del edge_client_updates, avg_edge_update
                            torch.cuda.empty_cache()

                            # cloud aggregation, Eq. (9)
                print("\n  > The cloud server aggregates the edge models...")
                edge_updates_for_global = []
                for idx, em in enumerate(edge_server_models):
                    current_state = em.state_dict()
                    samples = edge_data_sizes[idx]
                    if cfg.use_delta: 
                        edge_updates_for_global.append(({k: current_state[k] - global_w[k] for k in current_state}, samples))
                    else: 
                        edge_updates_for_global.append((current_state, samples))
                
                new_global_agg = core.FedAvg(edge_updates_for_global)
                curr_global_w = global_model.state_dict()
                
                if cfg.use_delta:
                    for k in curr_global_w:
                        if k in new_global_agg and curr_global_w[k].is_floating_point():
                            curr_global_w[k] += new_global_agg[k].to(device)
                else: 
                    curr_global_w = {k: v.to(device) for k, v in new_global_agg.items()}
                
                global_model.load_state_dict(curr_global_w)
                
                # evaluate the global model
                acc, loss = evaluate_fn(global_model, test_loader, device)
                global_accs.append(acc); global_losses.append(loss)

                _keep = {id(m) for m in global_model.modules()}
                snn.SpikingNeuron.instances[:] = [
                    inst for inst in snn.SpikingNeuron.instances if id(inst) in _keep
                ]
                
                print(f"  [Cloud Server] Global Test Acc: {acc:.2f}% | Loss: {loss:.4f}")
                
                gc.collect()
                torch.cuda.empty_cache()
                n_cuda = sum(1 for o in gc.get_objects() if torch.is_tensor(o) and o.is_cuda)
                print(f"  [GPU memory] allocated {torch.cuda.memory_allocated()/1e9:.2f} GB | "
                      f"peak {torch.cuda.max_memory_allocated()/1e9:.2f} GB | CUDA tensors: {n_cuda}")
                if torch.cuda.is_available(): torch.cuda.reset_peak_memory_stats()
                
                if acc > best_acc:
                    best_acc = acc
                    torch.save(global_model.state_dict(), f"Trained/best_{s_name}_{args.dataset}_{timestamp}.pt")
                    print(f"  New best global model: {acc:.2f}% saved.")
                
                training_log.append({'round': global_round+1, 'global_accuracy': acc, 'global_loss': loss, 'client_metrics': round_client_metrics})
                print("-" * 60)

        # Basic FL (Section III-B): client sampling, local training, FedAvg, evaluation
        else:
            for round_num in range(cfg.federated_rounds):
                print(f"\n--- Federated Round {round_num + 1}/{cfg.federated_rounds} ---")
                selected_clients = random.sample(range(cfg.num_clients), cfg.clients_per_round); print(f"[Server] Broadcasting to {selected_clients}")
                client_updates = []; round_local_acc = []; round_local_loss = []; round_client_metrics = []

                for client_id in selected_clients:
                    framework = client_frameworks[client_id]
                    print(f"  [Client {client_id}] Mode: {framework.upper()}")
                    if framework == 'ann_hetero':
                        w = copy.deepcopy(global_model.state_dict())
                        # N-MNIST: the ANN clients train on the MNIST frames
                        ann_ds  = ann_train_ds      if (args.hetero2 and args.dataset == 'nmnist') else train_ds
                        ann_idx = ann_client_indices[client_id] if (args.hetero2 and args.dataset == 'nmnist') else client_indices[client_id]
                        trainer = core.AnnLocalUpdate(client_id, ann_ds, ann_idx, w, learning_rate, device, hetero_ann=True)
                    elif framework == 'ann': w = copy.deepcopy(global_model.state_dict()); trainer = core.AnnLocalUpdate(client_id, train_ds, client_indices[client_id], w, learning_rate, device)
                    elif framework == 'nmhet':
                        w = copy.deepcopy(global_model.state_dict())
                        trainer = core.LocalUpdate(client_id, train_ds, client_indices[client_id], w, args.dataset, learning_rate, weight_decay, hetero=True)
                    elif args.hetero:
                        if framework == 'lava': lava_temp = lava_client_model.state_dict(); w = core.translate_weights(global_model.state_dict(), 'lava', lava_temp); trainer = core.LavaLocalUpdate(client_id, train_ds, client_indices[client_id], w, lava_client_model, learning_rate, device)
                        else: w = copy.deepcopy(global_model.state_dict()); trainer = core.LocalUpdate(client_id, train_ds, client_indices[client_id], w, args.dataset, snn_learning_rate, weight_decay, hetero=True)
                    elif args.lava: w = copy.deepcopy(global_model.state_dict()); trainer = core.LavaLocalUpdate(client_id, train_ds, client_indices[client_id], w, global_model, learning_rate, device)
                    else: w = copy.deepcopy(global_model.state_dict()); trainer = core.LocalUpdate(client_id, train_ds, client_indices[client_id], w, args.dataset, learning_rate, weight_decay, hetero=(args.hetero or args.hetero2 or args.nmhet))

                    update, num_samples = trainer.train(cfg.local_epochs)
                    if args.hetero and framework == 'lava': 
                        update = core.translate_weights(update, 'snn')
                        
                        # A Lava/SLAYER update only holds the synaptic weights. The other entries of the snnTorch model
                        # (neuron parameters) are filled in so that FedAvg leaves them unchanged.
                        ref_w = global_model.state_dict()
                        dev = next(iter(update.values())).device if update else device
                        for k in ref_w.keys():
                            if k not in update:
                                update[k] = torch.zeros_like(ref_w[k]).to(dev) if cfg.use_delta else ref_w[k].detach().clone().to(dev)
                                
                    if args.hetero:
                        # size of this client's update of the shared synaptic weights, for the log
                        _syn = core.shared_synaptic_keys()
                        _gw = global_model.state_dict()
                        _d = [update[k].float().to(_gw[k].device) - (0 if cfg.use_delta else _gw[k].float()) for k in _syn]
                        _un = torch.sqrt(sum((x ** 2).sum() for x in _d)).item(); _gn = torch.sqrt(sum((_gw[k].float() ** 2).sum() for k in _syn)).item()
                        print(f"    -> Update norm: {_un:.4f} ({100 * _un / max(_gn, 1e-12):.1f}% of the global weights)")
                    client_updates.append((update, num_samples))

                    if framework == 'ann': 
                        eval_model = trainer.model; curr_eval_fn = core.evaluate_ann
                        sub_loader = test_loader
                    elif framework == 'ann_hetero':
                        eval_model = trainer.model; curr_eval_fn = core.evaluate_ann
                        sub_loader = ann_test_loader
                    else:
                        if framework == 'lava': curr_eval_fn = core.evaluate_lava; eval_model = trainer.model; sub_loader = lava_test_loader
                        else: 
                            curr_eval_fn = core.evaluate
                            is_hetero_arch = args.hetero or args.hetero2 or args.nmhet
                            eval_model = models.get_model(args.dataset, hetero=True).to(device) if is_hetero_arch else models.get_model(args.dataset).to(device)
                            eval_model.load_state_dict(trainer.model.state_dict(), strict=False)
                            sub_loader = test_loader
                    if args.skip_local_eval:
                        l_acc, l_loss = 0.0, 0.0
                    else:
                        l_acc, l_loss = curr_eval_fn(eval_model, sub_loader, device)
                        print(f"    -> Local Acc: {l_acc:.2f}% | Loss: {l_loss:.4f}")
                    round_local_acc.append(l_acc); round_local_loss.append(l_loss)
                    round_client_metrics.append({'client_id': client_id, 'client_accuracy': l_acc, 'client_loss': l_loss, 'framework': framework})
                    del trainer; torch.cuda.empty_cache()

                avg_update = core.FedAvg(client_updates); curr_w = global_model.state_dict()
                if cfg.use_delta:
                    for k in curr_w:
                        if k in avg_update and curr_w[k].is_floating_point(): curr_w[k] += avg_update[k]
                else: curr_w = avg_update
                global_model.load_state_dict(curr_w)

                # evaluate the global model
                acc, loss = evaluate_fn(global_model, test_loader, device)
                
                global_accs.append(acc); global_losses.append(loss)
                if args.hetero and args.eval_global_lava:
                    # the same global model, run in Lava/SLAYER
                    g_lava = models.get_lava_model(args.dataset).to(device)
                    g_lava.load_state_dict(core.translate_weights(global_model.state_dict(), 'lava', g_lava.state_dict()), strict=True)
                    acc_l, loss_l = core.evaluate_lava(g_lava, lava_test_loader, device)
                    print(f"[Round {round_num+1}] Global model on Lava/SLAYER: {acc_l:.2f}% | Loss: {loss_l:.4f}")
                    round_client_metrics.append({'client_id': 'global_on_lava', 'client_accuracy': acc_l, 'client_loss': loss_l, 'framework': 'lava'})
                    del g_lava
                
                if acc > best_acc:
                    best_acc = acc
                    torch.save(global_model.state_dict(), f"Trained/best_{s_name}_{args.dataset}_{timestamp}.pt")
                    print(f"New best global model: {acc:.2f}% saved.")
                if round_local_acc: avg_local_accs.append(sum(round_local_acc)/len(round_local_acc)); avg_local_losses.append(sum(round_local_loss)/len(round_local_loss))
                else: avg_local_accs.append(np.nan); avg_local_losses.append(np.nan)
                print(f"[Round {round_num+1}] Global Test Acc: {acc:.2f}% | Loss: {loss:.4f}"); training_log.append({'round': round_num+1, 'global_accuracy': acc, 'global_loss': loss, 'client_metrics': round_client_metrics})

    except KeyboardInterrupt:
        print("\n[WARNING] Training interrupted by user (Ctrl+C). Saving current progress...")

    # Save the global model, the plots and the metrics
    sinabs_acc = None  # set if an ANN-to-SNN conversion is run below
    
    if args.ANN: 
        if args.qcfs:
            base_name = "qcfs"
            sinabs_acc, _ = core.convert_qcfs_and_test(global_model, snn_test_loader, device)
        else:
            base_name = "sinabs"
            sinabs_acc, _ = core.convert_to_snn_and_test(global_model, snn_test_loader, device, calib_loader=snn_calib_loader)
    elif args.hetero2:
        base_name = "hetero2_snn_ann"
        # snnTorch + ANN-to-SNN clients: conversion after the last round
        if cfg.hetero2_qcfs:
            # SNN-domain aggregation (QCFS): the global model is already an SNN
            print("\n[Hetero2] QCFS: the global model is already a spiking model; no Sinabs conversion is applied.")
        elif args.dataset == 'nmnist' or 'ann' in user_need:
            print("\n[Hetero2] Building the ANN from the global model for the Sinabs conversion...")
            ann_for_conversion = models.get_model('nmnist', hetero_ann=True).to(device)
            ann_for_conversion.load_state_dict(global_model.state_dict(), strict=False)
            sinabs_acc, sinabs_snn = core.convert_to_snn_and_test(ann_for_conversion, snn_test_loader, device, calib_loader=snn_calib_loader)
            if sinabs_snn is not None:
                sinabs_path = f"Trained/hetero2_sinabs_snn_{args.dataset}_{timestamp}.pt"
                torch.save(sinabs_snn.state_dict(), sinabs_path)
                print(f"[Hetero2] SNN converted with Sinabs saved to {sinabs_path}")
        else:
            print("[Hetero2] The ANN-to-SNN conversion after training is only available for N-MNIST.")
    elif args.nmhet: base_name = "nmhet"
    elif args.hetero: base_name = "hetero"
    elif args.lava: base_name = "lava"
    else: base_name = "snnTorch"

    if args.hfl: s_name = f"hfl_{base_name}"
    elif args.async_fl: s_name = f"async_{base_name}"
    elif args.vertical: s_name = f"vfl_{base_name}"
    else: s_name = base_name

    torch.save(global_model.state_dict(), f"Trained/fed_model_{args.dataset}_{s_name}_{timestamp}.pt")
    utils.plot_results(global_accs, avg_local_accs, global_losses, avg_local_losses, f"{args.dataset}_{s_name}_{timestamp}")
    rounds_completed = len(training_log) if training_log else cfg.federated_rounds
    if args.hfl:
        model_bytes, total_comm = utils.print_hfl_communication_cost(
            global_model, rounds_completed, cfg.edge_rounds, cfg.num_edge_servers,
            edge_client_groups, cfg.edge_client_fraction)
    else:
        model_bytes, total_comm = utils.print_communication_cost(global_model, rounds_completed, cfg.clients_per_round, mode_label=s_name)
    print("\nEstimating the inference energy...")
    if args.lava and args.dataset == 'shd':
        print("\nEnergy estimate: skipped for SHD (the estimate needs an snnTorch model)")
        snn_uj, ann_uj = 0.0, 0.0
    elif args.ANN:
        print("\nEnergy estimate: skipped for --ANN (the global model is an ANN; the estimate needs an SNN)")
        snn_uj, ann_uj = 0.0, 0.0
    elif args.lava and 'lava' in user_need and models._USER['lava'] not in (models.SlayerConvSNN, models.SlayerDenseSNN):
        print("\nEnergy estimate: skipped for a user Lava/SLAYER model (the estimate needs an snnTorch model)")
        snn_uj, ann_uj = 0.0, 0.0
    elif args.lava:
        energy_model = models.get_model(args.dataset, hetero=True).to(device)
        energy_model.load_state_dict(global_model.state_dict(), strict=False)
        energy_loader = DataLoader(test_ds, batch_size=cfg.batch_size, shuffle=False, collate_fn=utils.pad_collate, num_workers=cfg.num_workers)
        snn_uj, ann_uj = utils.print_energy_consumption(energy_model, energy_loader, device, cfg.timesteps)
    else:
        snn_uj, ann_uj = utils.print_energy_consumption(global_model, test_loader, device, cfg.timesteps)
    
    csv_filename = f"Trained/federated_metrics_{args.dataset}_{s_name}_{timestamp}.csv"
    utils.write_to_csv(training_log, csv_filename, cfg.num_clients, cfg.dirichlet_alpha, cfg.iid)
    
    summary = {
        'round': 'SUMMARY',
        'global_accuracy': f"comm_model_bytes={model_bytes}",
        'global_loss': f"comm_total_bytes={total_comm}",
        'client_id': f"snn_uj={snn_uj:.4f}",
        'client_loss': f"ann_uj={ann_uj:.4f}"
    }
    if sinabs_acc is not None:
        summary['client_accuracy'] = f"{'qcfs' if (args.ANN and args.qcfs) else 'sinabs'}_conversion_acc={sinabs_acc:.2f}%"
    utils.append_summary_to_csv(csv_filename, summary)
    
    if os.path.exists("temp_valid_model.pt"): os.remove("temp_valid_model.pt")

if __name__ == "__main__":
    main()