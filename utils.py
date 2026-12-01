# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Logging, communication and energy estimates, data partitioning, datasets and collate functions.
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import random
import os
import shutil
import csv
import tables
import matplotlib.pyplot as plt
import tonic
from config import cfg
from torchvision.datasets.utils import download_and_extract_archive
# logging and plots
class Logger(object):
    def __init__(self, filename):
        import sys
        self.terminal = sys.stdout; self.log = open(filename, 'w')
    def write(self, message):
        self.terminal.write(message); self.log.write(message)
    def flush(self):
        self.terminal.flush(); self.log.flush()

def set_seed(seed):
    torch.manual_seed(seed); np.random.seed(seed); random.seed(seed)

def plot_results(global_acc, training_acc, global_loss, training_loss, dataset_name):
    if not global_acc: return
    rounds = range(len(global_acc))
    plt.figure(figsize=(10, 6)); plt.plot(rounds, global_acc, label='Global Acc')
    if training_acc and len(training_acc) == len(rounds): plt.plot(rounds, training_acc, label='Avg Local Acc')
    plt.title(f'{dataset_name} Accuracy'); plt.legend(); plt.savefig(f'Trained/federated_accuracy_{dataset_name}.png')
    plt.figure(figsize=(10, 6)); plt.plot(rounds, global_loss, label='Global Loss')
    if training_loss and len(training_loss) == len(rounds): plt.plot(rounds, training_loss, label='Avg Local Loss')
    plt.title(f'{dataset_name} Loss'); plt.legend(); plt.savefig(f'Trained/federated_loss_{dataset_name}.png')

def write_to_csv(log_data, filename, num_clients, dirichlet_alpha, is_iid):
    print(f"Saving metrics to {filename}...")
    with open(filename, 'w', newline='') as csvfile:
        # edge_server_id and edge_round are used in hierarchical FL
        fieldnames = [
            'round', 'global_accuracy', 'global_loss', 
            'total_clients', 'num_clients_selected', 
            'client_id', 'client_accuracy', 'client_loss', 'framework',
            'edge_server_id', 'edge_round',
            'dirichlet_alpha', 'data_split'
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        data_split_type = "IID" if is_iid else f"Non-IID (alpha={dirichlet_alpha})"
        
        for round_log in log_data:
            
            def get_val(metric_dict, key):
                return metric_dict.get(key, 'N/A')

            if not round_log['client_metrics']:
                 writer.writerow({
                     'round': round_log['round'], 
                     'global_accuracy': round_log['global_accuracy'], 
                     'global_loss': round_log['global_loss'], 
                     'total_clients': num_clients, 
                     'num_clients_selected': 0, 
                     'client_id': 'N/A', 'client_accuracy': 0, 'client_loss': 0, 'framework': 'N/A',
                     'edge_server_id': 'N/A', 'edge_round': 'N/A',
                     'dirichlet_alpha': dirichlet_alpha, 'data_split': data_split_type
                 })
            else:
                for client_metric in round_log['client_metrics']:
                    writer.writerow({
                        'round': round_log['round'], 
                        'global_accuracy': round_log['global_accuracy'], 
                        'global_loss': round_log['global_loss'], 
                        'total_clients': num_clients, 
                        'num_clients_selected': len(set(m['client_id'] for m in round_log['client_metrics'] if not str(m['client_id']).startswith('edge_server'))), 
                        'client_id': client_metric['client_id'], 
                        'client_accuracy': client_metric['client_accuracy'], 
                        'client_loss': client_metric['client_loss'], 
                        'framework': get_val(client_metric, 'framework'),
                        'edge_server_id': get_val(client_metric, 'edge_server_id'),
                        'edge_round': get_val(client_metric, 'edge_round'),
                        'dirichlet_alpha': dirichlet_alpha, 'data_split': data_split_type
                    })

def write_async_csv(log_data, filename):
    """Write the log of an asynchronous run: one row per client update, with the terms of Eq. (13)."""
    print(f"Saving asynchronous FL metrics to {filename}...")
    with open(filename, 'w', newline='') as csvfile:
        fieldnames = [
            'update', 'global_accuracy', 'global_loss',
            'client_id', 'staleness', 'spike_rate', 'sample_ratio',
            'beta', 'psi', 'zeta', 'lambda',
            'sr_mean', 'sr_std', 'sim_time', 'global_version'
        ]
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for entry in log_data:
            if not entry['client_metrics']:
                writer.writerow({
                    'update': entry['round'],
                    'global_accuracy': entry.get('global_accuracy', ''),
                    'global_loss': entry.get('global_loss', ''),
                })
            else:
                for cm in entry['client_metrics']:
                    writer.writerow({
                        'update': entry['round'],
                        'global_accuracy': entry.get('global_accuracy', ''),
                        'global_loss': entry.get('global_loss', ''),
                        'client_id': cm.get('client_id', ''),
                        'staleness': cm.get('staleness', ''),
                        'spike_rate': cm.get('spike_rate', ''),
                        'sample_ratio': cm.get('sample_ratio', ''),
                        'beta': cm.get('beta', ''),
                        'psi': cm.get('psi', ''),
                        'zeta': cm.get('zeta', ''),
                        'lambda': cm.get('lambda', ''),
                        'sr_mean': cm.get('sr_mean', ''),
                        'sr_std': cm.get('sr_std', ''),
                        'sim_time': cm.get('sim_time', ''),
                        'global_version': cm.get('global_version', '')
                    })

def print_communication_cost(model, rounds, clients_per_round, mode_label=""):
    """Print the communication cost of a run and return it in bytes."""
    total_bytes = 0
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            total_bytes += v.numel() * v.element_size()
    
    # in every round P clients download the model and upload their update
    total_comm = rounds * clients_per_round * 2 * total_bytes
    
    if total_comm < 1024:
        comm_str = f"{total_comm} B"
    elif total_comm < 1024**2:
        comm_str = f"{total_comm / 1024:.2f} KB"
    elif total_comm < 1024**3:
        comm_str = f"{total_comm / (1024**2):.2f} MB"
    else:
        comm_str = f"{total_comm / (1024**3):.2f} GB"
    
    model_kb = total_bytes / 1024
    print(f"\nCommunication cost{' (' + mode_label + ')' if mode_label else ''}:")
    print(f"   Model size (per transfer): {model_kb:.2f} KB ({total_bytes:,} bytes)")
    print(f"   Rounds: {rounds} | Clients/round: {clients_per_round}")
    print(f"   Total communication: {comm_str}")
    return total_bytes, total_comm

def print_hfl_communication_cost(model, global_rounds, edge_rounds, num_edge_servers, 
                                  edge_client_groups, edge_client_fraction):
    """Communication cost of hierarchical FL: clients <-> edge servers and edge servers <-> cloud."""
    total_bytes = sum(v.numel() * v.element_size() for v in model.state_dict().values() if v.is_floating_point())
    
    # clients <-> edge server, in every edge round of every global round
    client_edge_total = 0
    for group in edge_client_groups:
        clients_per_edge_round = max(1, int(len(group) * edge_client_fraction))
        client_edge_total += global_rounds * edge_rounds * clients_per_edge_round * 2 * total_bytes
    
    # edge servers <-> cloud, once per global round
    edge_cloud_total = global_rounds * num_edge_servers * 2 * total_bytes
    
    total_comm = client_edge_total + edge_cloud_total
    model_kb = total_bytes / 1024
    if total_comm < 1024**2: comm_str = f"{total_comm / 1024:.2f} KB"
    elif total_comm < 1024**3: comm_str = f"{total_comm / (1024**2):.2f} MB"
    else: comm_str = f"{total_comm / (1024**3):.2f} GB"
    
    print(f"\nCommunication cost (hierarchical FL):")
    print(f"   Model size (per transfer): {model_kb:.2f} KB ({total_bytes:,} bytes)")
    print(f"   Clients <-> edge servers: {client_edge_total / (1024**2):.2f} MB")
    print(f"   Edge servers <-> cloud server: {edge_cloud_total / (1024**2):.2f} MB")
    print(f"   Total communication: {comm_str}")
    return total_bytes, total_comm

def print_energy_consumption(model, test_loader, device, timesteps):
    """Estimate the energy of one inference of the SNN and of an ANN with the same layers:
        E_ANN = sum_l FLOPs(l) * E_MAC
        E_SNN = sum_l FLOPs(l) * R_s(l) * T * E_AC
    R_s(l) is the input spike rate of layer l, measured on one test batch. The equations
    follow Xie et al., IEEE TVT 2022, and Aouedi et al., MobiWac 2023; E_MAC and E_AC are the
    45 nm values of Horowitz, ISSCC 2014."""
    model.eval()
    
    E_MAC = 3.2e-12  # 32-bit multiply-accumulate
    E_AC  = 0.1e-12  # 32-bit accumulate
    
    layer_macs = {}      # operations of each Conv/Linear layer, summed over the T time steps
    layer_input_sr = {}  # input spike rate of each layer, summed over the T time steps

    def mac_counter_hook(name):
        def hook(module, input, output):
            inp = input[0].detach()
            if isinstance(module, torch.nn.Conv2d):
                out_h, out_w = output.shape[2], output.shape[3]
                in_c = inp.shape[1]
                k_h, k_w = module.kernel_size
                macs = out_h * out_w * module.out_channels * (in_c * k_h * k_w / module.groups)
            elif isinstance(module, torch.nn.Linear):
                macs = module.out_features * module.in_features
            else:
                return
            layer_macs[name] = layer_macs.get(name, 0) + macs
            # fraction of non-zero inputs
            layer_input_sr[name] = layer_input_sr.get(name, 0) + (inp != 0).float().mean().item()
        return hook
    
    hooks = []
    for name, module in model.named_modules():
        if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
            hooks.append(module.register_forward_hook(mac_counter_hook(name)))

    with torch.no_grad():
        data, _ = next(iter(test_loader))
        data = data.to(device)
        if data.dim() == 5 and data.shape[0] != timesteps:
            data = data.permute(1, 0, 2, 3, 4)
        _ = model(data)

    for h in hooks: h.remove()
    # layer_macs counts one sample (no batch factor), summed over the T time steps

    # ANN: one pass per image
    per_image_macs = sum(layer_macs.values()) / timesteps
    e_ann_joules = per_image_macs * E_MAC

    # SNN: T passes, each operation weighted by the input spike rate of its layer
    e_snn_joules = 0.0
    for name in layer_macs:
        rs_l = layer_input_sr[name] / timesteps      # average input spike rate
        e_snn_joules += layer_macs[name] * rs_l * E_AC

    e_ann_uj = e_ann_joules * 1e6
    e_snn_uj = e_snn_joules * 1e6
    efficiency_ratio = e_ann_uj / max(1e-9, e_snn_uj)

    print(f"\nEnergy estimate (per image):")
    print(f"   ANN energy: {e_ann_uj:.4f} µJ")
    print(f"   SNN energy: {e_snn_uj:.4f} µJ")
    print(f"   SNN is {efficiency_ratio:.2f}x more energy-efficient than ANN.")
    
    return e_snn_uj, e_ann_uj

def append_summary_to_csv(csv_filename, summary_dict):
    """Append a summary row to a CSV file. The first column holds the label of the row; the
    other columns are filled where summary_dict has a value."""
    import csv as _csv
    try:
        with open(csv_filename, 'r', newline='') as f:
            reader = _csv.reader(f)
            header = next(reader)
    except (FileNotFoundError, StopIteration):
        print(f"[WARNING] Cannot append summary: {csv_filename} not found or empty.")
        return
    
    row = {col: '' for col in header}
    for k, v in summary_dict.items():
        if k in row:
            row[k] = v
    
    label_col = header[0]
    if label_col not in summary_dict:
        row[label_col] = 'SUMMARY'
    
    with open(csv_filename, 'a', newline='') as f:
        writer = _csv.DictWriter(f, fieldnames=header)
        writer.writerow(row)
    
    print(f"Summary row appended to {csv_filename}")

# data
def clean_cache(dataset_name):
    cache_map = {'gesture': "./cache/gesture", 'cifar10dvs': "./cache/cifar10_plif_snn", 'nmnist': "./cache/nmnist"}
    if dataset_name in cache_map and os.path.exists(cache_map[dataset_name]):
        try: shutil.rmtree(cache_map[dataset_name]); print(f"[INFO] Cache cleared for {dataset_name}.")
        except Exception as e: print(f"[ERROR] Cache not cleared: {e}")


def download_shd(data_path):
    """Download and extract the SHD dataset if it is not in data_path."""
    shd_dir = os.path.join(data_path, 'SHD')
    os.makedirs(shd_dir, exist_ok=True)
    
    train_file = os.path.join(shd_dir, 'shd_train.h5')
    test_file = os.path.join(shd_dir, 'shd_test.h5')
    
    train_url = "https://zenkelab.org/datasets/shd_train.h5.zip"
    test_url = "https://zenkelab.org/datasets/shd_test.h5.zip"
    
    if not os.path.exists(train_file):
        print(f"[INFO] Downloading the SHD training set to {shd_dir}...")
        download_and_extract_archive(train_url, download_root=shd_dir, extract_root=shd_dir)
        
    if not os.path.exists(test_file):
        print(f"[INFO] Downloading the SHD test set to {shd_dir}...")
        download_and_extract_archive(test_url, download_root=shd_dir, extract_root=shd_dir)


# Split the sample indices among the clients (Section III-A of the paper): equal random
# shares for IID; for non-IID the share of every class follows a Dirichlet distribution
# with concentration alpha, Eqs. (2)-(3).
def partition_data(dataset, num_clients, alpha, iid):
    try:
        if isinstance(dataset, torch.utils.data.Subset):
            if hasattr(dataset.dataset, 'targets'): labels = np.array([dataset.dataset.targets[i] for i in dataset.indices])
            elif hasattr(dataset.dataset, 'labels'): labels = np.array([dataset.dataset.labels[i] for i in dataset.indices])
            else: labels = np.array([dataset.dataset.labels[i] for i in dataset.indices])
        elif isinstance(dataset, tonic.DiskCachedDataset):
            if hasattr(dataset.dataset, 'targets'): labels = np.array(dataset.dataset.targets)
            else: labels = np.array([sample[1] for sample in dataset])
        else:
            if hasattr(dataset, 'targets'): labels = np.array(dataset.targets)
            elif hasattr(dataset, 'labels'): labels = np.array(dataset.labels)
            else: raise AttributeError
    except: labels = np.array([sample[1] for sample in dataset])

    num_classes = len(np.unique(labels))
    client_data = [[] for _ in range(num_clients)]
    if iid:
        all_indices = list(range(len(dataset))); random.shuffle(all_indices)
        splits = np.array_split(all_indices, num_clients)
        for i in range(num_clients): client_data[i] = splits[i].tolist()
    else:
        # own random generator, seeded with cfg.seed
        rng = np.random.default_rng(cfg.seed)
        
        label_indices = {i: np.where(labels == i)[0] for i in range(num_classes)}
        
        for label in label_indices:
            label_indices[label] = label_indices[label].tolist()
            rng.shuffle(label_indices[label])
            
        for label_idx in label_indices.values():
            n_c = len(label_idx)
            
            # shares of this class among the clients
            proportions = rng.dirichlet(np.repeat(alpha, num_clients))
            
            # round down
            num_samples_per_client = (proportions * n_c).astype(int)
            
            diff = n_c - num_samples_per_client.sum()
            
            # the samples left over go to randomly chosen clients, one each
            if diff > 0:
                lucky_clients = rng.choice(num_clients, size=diff, replace=False)
                for client in lucky_clients:
                    num_samples_per_client[client] += 1
            
            start = 0
            for client_id, num_samples in enumerate(num_samples_per_client):
                end = start + num_samples
                client_data[client_id].extend(label_idx[start:end])
                start = end
                
    return client_data

# transforms and datasets
class VideoRandomCrop:
    def __init__(self, size, padding=6):
        self.size = size; self.padding = padding
    def __call__(self, x):
        x = torch.as_tensor(x, dtype=torch.float32)
        x_padded = torch.nn.functional.pad(x, (self.padding, self.padding, self.padding, self.padding))
        t, c, h, w = x_padded.shape; th, tw = self.size, self.size
        i = random.randint(0, h - th); j = random.randint(0, w - tw)
        return x_padded[:, :, i:i+th, j:j+tw]

class VideoRandomRotation:
    def __init__(self, degrees=10): self.degrees = degrees
    def __call__(self, x):
        x = torch.as_tensor(x, dtype=torch.float32); angle = random.uniform(-self.degrees, self.degrees)
        return TF.rotate(x, angle)

class AugmentedDataset(Dataset):
    def __init__(self, dataset, output_size=48):
        self.dataset = dataset
        self.output_size = output_size
    def __len__(self): return len(self.dataset)
    def __getitem__(self, index):
        x, y = self.dataset[index]
        x = torch.as_tensor(x, dtype=torch.float32)
        if random.random() > 0.5:
            angle = random.uniform(-10, 10)
            x = TF.rotate(x, angle)
        x = torch.nn.functional.pad(x, (4,4,4,4)) 
        t, c, h, w = x.shape
        i = random.randint(0, h - self.output_size)
        j = random.randint(0, w - self.output_size)
        x = x[:, :, i:i+self.output_size, j:j+self.output_size]
        return x, y

class MNISTtoNMNISTDataset(Dataset):
    """MNIST samples in the N-MNIST input format, for the ANN clients of --hetero2: pixel values
    scaled to [0, 1], the channel copied to both polarity channels and the 28x28 frame
    zero-padded to 34x34."""
    def __init__(self, dataset):
        self.dataset = dataset
        self.targets = dataset.targets  # labels, read by partition_data
    def __len__(self): return len(self.dataset)
    def __getitem__(self, index):
        img, label = self.dataset[index]
        x = torch.as_tensor(np.array(img), dtype=torch.float32)
        # scale to [0, 1]
        if x.max() > 1.0: x = x / 255.0
        if x.dim() == 2: x = x.unsqueeze(0)
        # copy the channel to both polarity channels
        x = x.repeat(2, 1, 1)
        # zero-pad from 28x28 to 34x34
        x = F.pad(x, (3, 3, 3, 3), value=0.0)
        return x, label

class ExpDatasetSHD(Dataset):
    def __init__(self, h5_path, n_tsteps, dt=1e-3):
        if not os.path.exists(h5_path): raise FileNotFoundError(f"SHD file not found at {h5_path}.")
        self.file = tables.open_file(h5_path, mode='r')
        self.times = self.file.root.spikes.times
        self.units = self.file.root.spikes.units
        self.labels = self.file.root.labels
        self.n_units = 700; self.n_tsteps = n_tsteps; self.dt = dt
        self.unit_offset = self._detect_unit_offset()

    def _detect_unit_offset(self):
        """Channel ids in the file are 0-based (0..699) or 1-based (1..700). Scan the samples
        until an id 0 or an id n_units is found: an id 0 means 0-based, an id n_units 1-based."""
        for i in range(len(self.labels)):
            u = np.asarray(self.units[i])
            if u.size == 0: continue
            if int(u.min()) == 0:
                print("[SHD] Channel ids are 0-based (0..699)."); return 0
            if int(u.max()) >= self.n_units:
                print("[SHD] Channel ids are 1-based (1..700)."); return 1
        print("[SHD] No channel id 0 or 700 found; treating channel ids as 0-based.")
        return 0

    def __len__(self): return len(self.labels)
    def __getitem__(self, idx):
        times = self.times[idx]; units = self.units[idx]; label = self.labels[idx]
        spikes = torch.zeros((self.n_units, 1, 1, self.n_tsteps), dtype=torch.float32)
        bin_idx = (times / self.dt).astype(np.int64)
        valid_time = (bin_idx >= 0) & (bin_idx < self.n_tsteps)
        unit_idx = units.astype(np.int64) - self.unit_offset
        valid_unit = (unit_idx >= 0) & (unit_idx < self.n_units)
        valid = valid_time & valid_unit
        if not np.any(valid): return spikes, torch.tensor(label, dtype=torch.long)
        bin_idx = bin_idx[valid]; unit_idx = unit_idx[valid]
        spikes[unit_idx, 0, 0, bin_idx] = 1.0
        return spikes, torch.tensor(label, dtype=torch.long)
    def __del__(self):
        try: self.file.close()
        except Exception: pass

class TimeFirstDataset(Dataset):
    """A dataset whose samples are (C, H, W, T), like SHD, seen with the time axis first: (T, C, H, W)."""
    def __init__(self, dataset):
        self.dataset = dataset
        if hasattr(dataset, 'labels'): self.labels = dataset.labels   # read by partition_data
    def __len__(self): return len(self.dataset)
    def __getitem__(self, index):
        x, y = self.dataset[index]
        return x.permute(3, 0, 1, 2), int(y)

def load_user_dataset(spec, data_path, timesteps):
    """The user's own dataset: --dataset my_data.py, or my_data.py:function for another function name.
    The file defines load_dataset(data_path, timesteps), which returns the training set and the test
    set. Each is a torch Dataset whose samples are (frames, label), with frames of shape (T, C, H, W)
    and an integer label. See user_dataset_template.py."""
    import importlib.util
    path, func = spec, 'load_dataset'
    i = spec.rfind(':')
    if i > 1 and not spec[i + 1:].startswith(('/', '\\')): path, func = spec[:i], spec[i + 1:]
    if not os.path.isfile(path): raise FileNotFoundError(f"--dataset: file not found: {path}")
    module_spec = importlib.util.spec_from_file_location('spikefl_user_dataset', path)
    mod = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(mod)
    if not callable(getattr(mod, func, None)): raise ValueError(f"--dataset: {path} does not define the function {func}(data_path, timesteps).")
    sets = getattr(mod, func)(data_path, timesteps)
    if not (isinstance(sets, (tuple, list)) and len(sets) == 2): raise ValueError(f"--dataset: {func} must return (training set, test set).")
    for name, ds in zip(('training', 'test'), sets):
        if len(ds) == 0: raise ValueError(f"--dataset: the {name} set is empty.")
        x, y = ds[0]
        if torch.as_tensor(np.asarray(x)).dim() != 4:
            raise ValueError(f"--dataset: a sample of the {name} set has shape {tuple(np.asarray(x).shape)}; expected frames (T, C, H, W).")
        int(y)
    return sets[0], sets[1]

# collate functions
def pad_collate(batch):
    data = [torch.as_tensor(item[0], dtype=torch.float32) for item in batch]
    targets = torch.LongTensor([item[1] for item in batch])
    padded_data = pad_sequence(data, batch_first=True, padding_value=0)
    return padded_data, targets

def pad_collate_ann(batch):
    data = [torch.as_tensor(item[0], dtype=torch.float32) for item in batch]
    targets = torch.LongTensor([item[1] for item in batch])
    padded_data = pad_sequence(data, batch_first=True, padding_value=0)
    return padded_data, targets

def lava_collate(batch):
    data_list = []; target_list = []; required_timesteps = cfg.timesteps
    for (data, target) in batch:
        d = torch.as_tensor(data, dtype=torch.float32).permute(1, 2, 3, 0)
        current_t = d.shape[-1]
        if current_t < required_timesteps: d = F.pad(d, (0, required_timesteps - current_t))
        elif current_t > required_timesteps: d = d[..., :required_timesteps]
        data_list.append(d); target_list.append(target)
    return torch.stack(data_list), torch.tensor(target_list)

# vertical FL
def partition_data_vertical(data, num_clients, split_axis=3):
    """Split a batch along its width into one slice per client (Section III-F). Every client
    gets floor(W/N) columns and the last client also the remaining ones.
    data: (T, B, C, H, W) with split_axis=4, or (B, C, H, W) with split_axis=3."""
    if isinstance(data, torch.Tensor):
        if data.shape[split_axis] < num_clients:
             raise ValueError(f"VFL Partition Error: Dimension {split_axis} size ({data.shape[split_axis]}) is smaller than num_clients ({num_clients}). Cannot split unique features.")
             
        dim_size = data.shape[split_axis]
        split_size = dim_size // num_clients
        splits = list(torch.split(data, split_size, dim=split_axis))
        
        # the remaining columns go to the last client
        if len(splits) > num_clients:
            last = torch.cat(splits[num_clients-1:], dim=split_axis)
            splits = splits[:num_clients-1]
            splits.append(last)
        return splits
    return []