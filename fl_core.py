# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Client training, server aggregation and evaluation, and the training loops of vertical FL,
# asynchronous FL and client-level centralized learning.
import torch
import copy
import sys
import numpy as np
import math
import heapq
from torch.utils.data import DataLoader, Subset
from torch.optim import SGD
from torch.nn import CrossEntropyLoss
import snntorch.functional as SF
from snntorch import utils as snn_utils
from config import cfg
import utils
import models
from models import get_model, SlayerConvSNN, SlayerDenseSNN
from utils import AugmentedDataset, pad_collate, pad_collate_ann, lava_collate, ExpDatasetSHD
import snntorch as snn
import gc
# optional backends
try:
    from sinabs.from_torch import from_model
    import sinabs.layers as sl
    SINABS_AVAILABLE = True
except ImportError:
    SINABS_AVAILABLE = False

try:
    import lava.lib.dl.slayer as slayer
    LAVA_AVAILABLE = True 
except ImportError:
    slayer = None
    LAVA_AVAILABLE = False

# Server aggregation
def FedAvg(updates_list):
    """FedAvg (Section III-B of the paper): average of the client models, Eq. (5), or of their
    delta updates, Eq. (6), weighted by the number of samples of each client.
    All clients must send the same entries."""
    num_clients = len(updates_list)
    if num_clients == 0: return {}
    best_idx = 0; max_keys = 0
    for i, (update, _) in enumerate(updates_list):
        if len(update) > max_keys: max_keys = len(update); best_idx = i
    total_samples = sum(n for (_, n) in updates_list)
    if total_samples == 0: return copy.deepcopy(updates_list[best_idx][0])
    avg = copy.deepcopy(updates_list[best_idx][0])
    for k, v in avg.items():
        if v.is_floating_point(): v.zero_()
    for update, n in updates_list:
        for k, v in update.items():
            if k in avg and avg[k].is_floating_point(): avg[k] += v * n
    for k, v in avg.items():
        if v.is_floating_point(): avg[k] /= total_samples
    return avg

# Weight mapping between a user's snnTorch model and Lava/SLAYER model (--model). It is
# derived from the two models by build_translation_map(); None means the built-in N-MNIST
# pair, whose mapping is written out in translate_weights().
_KEYMAP = None

def build_translation_map(snn_model, lava_model):
    """Pair the synaptic layers of an snnTorch model (Conv2d / Linear) and of a Lava/SLAYER
    model (trainable synapses) in the order in which they are defined, and check that each
    pair holds the same weights up to a reshape: conv (O, I, kH, kW) <-> (O, I, kH, kW, 1),
    dense (O, I) <-> (O, I, 1, 1, 1). translate_weights() then uses this mapping."""
    global _KEYMAP
    snn_layers = [(n, m) for n, m in snn_model.named_modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    lava_layers = [(n, m) for n, m in lava_model.named_modules()
                   if isinstance(m, torch.nn.Conv3d) and any(p.requires_grad for p in m.parameters())]
    def table():
        return ("\n    SNNModel layers:  " + ", ".join(f"{n} {tuple(m.weight.shape)}" for n, m in snn_layers) +
                "\n    LavaModel layers: " + ", ".join(f"{n} {tuple(m.weight.shape)}" for n, m in lava_layers))
    if len(snn_layers) != len(lava_layers) or not snn_layers:
        raise ValueError(f"SNNModel has {len(snn_layers)} Conv2d/Linear layers and LavaModel has {len(lava_layers)} trainable "
                         f"synapses; heterogeneous FL needs the same synaptic layers in both models." + table())
    lava_sd = lava_model.state_dict(); to_lava, to_snn, rows = {}, {}, []
    for (sn, sm), (ln, lm) in zip(snn_layers, lava_layers):
        if sm.bias is not None:
            raise ValueError(f"SNNModel layer '{sn}' has a bias, which Lava/SLAYER synapses do not have; build it with bias=False.")
        sk, lk = f"{sn}.weight", f"{ln}.weight"
        if lk not in lava_sd:
            raise ValueError(f"LavaModel synapse '{ln}' uses weight normalization; build the block with weight_norm=False.")
        ss, ls = tuple(sm.weight.shape), tuple(lava_sd[lk].shape)
        if ss[:2] != ls[:2] or sm.weight.numel() != lava_sd[lk].numel():
            raise ValueError(f"Layer mismatch: SNNModel '{sn}' {ss} cannot be paired with LavaModel '{ln}' {ls}; "
                             f"the two models need the same synaptic layers in the same order." + table())
        to_lava[sk] = (lk, ls); to_snn[lk] = (sk, ss); rows.append(f"{sk} {ss}  <->  {lk} {ls}")
    _KEYMAP = {'lava': to_lava, 'snn': to_snn}
    return rows

def user_lr_wd(lr, wd):
    """Learning rate and weight decay of a run: the values given with --lr / --weight_decay,
    else the defaults `lr`, `wd` of the dataset."""
    o_lr, o_wd = getattr(cfg, 'lr_override', None), getattr(cfg, 'wd_override', None)
    return (lr if o_lr is None else o_lr), (wd if o_wd is None else o_wd)

def shared_synaptic_keys():
    """snnTorch-side names of the synaptic weights that snnTorch and Lava/SLAYER clients share."""
    if _KEYMAP is not None: return list(_KEYMAP['lava'].keys())
    return ['conv0.weight', 'conv1.weight', 'conv2.weight', 'fc0.weight', 'fc1.weight']

# Translate a model between the snnTorch and the Lava/SLAYER format (Section III-D): the synaptic
# weights are renamed and reshaped, their values are not changed.
def translate_weights(state_dict, to_type='lava', template_dict=None):
    new_state_dict = {}
    if template_dict is not None: new_state_dict = copy.deepcopy(template_dict)
    if _KEYMAP is not None:   # user models: mapping derived from the two models
        for key, value in state_dict.items():
            if key in _KEYMAP[to_type]:
                new_key, shape = _KEYMAP[to_type][key]
                new_state_dict[new_key] = value.reshape(shape)
        return new_state_dict
    for key, value in state_dict.items():
        if to_type == 'lava':
            if any(x in key for x in ['beta', 'threshold', 'graded_spikes_factor', 'reset_mechanism_val']): continue
            new_key = None; new_val = value
            if 'conv0.' in key: new_key = key.replace('conv0.', 'blocks.0.synapse.')
            elif 'conv1.' in key: new_key = key.replace('conv1.', 'blocks.1.synapse.')
            elif 'conv2.' in key: new_key = key.replace('conv2.', 'blocks.2.synapse.')
            elif 'fc0.' in key: new_key = key.replace('fc0.', 'blocks.4.synapse.')
            elif 'fc1.' in key: new_key = key.replace('fc1.', 'blocks.5.synapse.')
            if new_key:
                if value.dim() == 4: new_val = value.unsqueeze(-1)
                elif value.dim() == 2: new_val = value.reshape(value.shape[0], value.shape[1], 1, 1, 1)
                new_state_dict[new_key] = new_val
        elif to_type == 'snn':
            if 'neuron' in key: continue
            new_key = None; new_val = value
            if 'blocks.0.synapse.' in key: new_key = key.replace('blocks.0.synapse.', 'conv0.')
            elif 'blocks.1.synapse.' in key: new_key = key.replace('blocks.1.synapse.', 'conv1.')
            elif 'blocks.2.synapse.' in key: new_key = key.replace('blocks.2.synapse.', 'conv2.')
            elif 'blocks.4.synapse.' in key: new_key = key.replace('blocks.4.synapse.', 'fc0.')
            elif 'blocks.5.synapse.' in key: new_key = key.replace('blocks.5.synapse.', 'fc1.')
            if new_key:
                if value.dim() == 5:
                    if value.shape[-1] == 1 and value.shape[2] > 1: new_val = value.squeeze(-1)
                    elif value.shape[2] == 1 and value.shape[3] == 1: new_val = value.view(value.shape[0], value.shape[1])
                new_state_dict[new_key] = new_val
    return new_state_dict

# Local training of a client
#
# snnTorch client with backpropagation training (Section III-B, step 2). train() returns the delta
# update of Eq. (4), or the model with --no_delta, and the number of samples.
class LocalUpdate:
    def __init__(self, client_id, dataset, indices, global_model_state, model_name, learning_rate, weight_decay, hetero=False):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.client_id = client_id; self.model_name = model_name
        self.learning_rate = learning_rate; self.weight_decay = weight_decay
        self.model = get_model(model_name, hetero=hetero).to(self.device)
        self.model.load_state_dict(global_model_state)
        self.criterion = SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)
        if model_name == 'cifar10dvs': self.criterion = SF.mse_count_loss(correct_rate=0.7, incorrect_rate=0.2)
        _rates = models.user_loss_rates(self.model)
        if _rates is not None: self.criterion = SF.mse_count_loss(correct_rate=_rates[0], incorrect_rate=_rates[1])
        subset_data = Subset(dataset, indices)
        if model_name == 'cifar10dvs': self.train_data = AugmentedDataset(subset_data, output_size=48)
        else: self.train_data = subset_data
        self.train_loader = DataLoader(self.train_data, batch_size=cfg.batch_size, shuffle=True, collate_fn=pad_collate, num_workers=cfg.num_workers, pin_memory=True)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.learning_rate, momentum=0.9, weight_decay=self.weight_decay)
        self.optimizer = models.user_optimizer(self.model, self.learning_rate, self.weight_decay, self.optimizer)

    def train(self, epochs):
        initial_weights = copy.deepcopy(self.model.state_dict())
        self.model.train()
        scheduler = None; is_batch_scheduler = False
        if self.model_name == 'cifar10dvs':
            scheduler = torch.optim.lr_scheduler.OneCycleLR(self.optimizer, max_lr=self.learning_rate, epochs=epochs, steps_per_epoch=len(self.train_loader)); is_batch_scheduler = True
        elif self.model_name == 'gesture':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs); is_batch_scheduler = False
        if hasattr(self.model, 'configure_scheduler'):
            scheduler, is_batch_scheduler = models.user_scheduler(self.model, self.optimizer, epochs, len(self.train_loader))
        print(f"  [Client {self.client_id}] Starting local training...")
        for epoch in range(epochs):
            num_batches = len(self.train_loader)
            for i, (data, targets) in enumerate(self.train_loader):
                data, targets = data.to(self.device), targets.to(self.device)
                x_seq = data.permute(1, 0, 2, 3, 4)
                self.optimizer.zero_grad(); out_spikes = self.model(x_seq)
                loss = self.criterion(out_spikes, targets)
                print(f"\r    Epoch {epoch + 1}/{epochs} | Batch {i + 1}/{num_batches} | Loss: {loss.item():.4f}", end="")
                loss.backward(); torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()

                snn.Leaky.detach_hidden()

                if is_batch_scheduler and scheduler: scheduler.step()
            if not is_batch_scheduler and scheduler: scheduler.step()
        print(); updated_weights = self.model.state_dict(); del self.train_loader
        if cfg.use_delta: return {k: updated_weights[k] - initial_weights[k] for k in updated_weights}, len(self.train_data)
        else: return updated_weights, len(self.train_data)

class AsyncLocalUpdate(LocalUpdate):
    """snnTorch client of asynchronous FL. Besides the model, train() returns the average firing
    rate of the neurons during local training, Eq. (17)."""
    def train(self, epochs):
        initial_weights = copy.deepcopy(self.model.state_dict())
        self.model.train()

        # count the output spikes of all spiking layers during training
        total_spikes = 0
        total_elements_processed = 0
        
        def make_hook():
            def hook(module, input, output):
                nonlocal total_spikes, total_elements_processed
                out_tensor = output[0] if isinstance(output, tuple) else output
                out_tensor = out_tensor.detach()
                total_spikes += out_tensor.sum().item()
                total_elements_processed += out_tensor.numel()
            return hook
        
        # a Leaky neuron inside a PLIFNode is skipped, so that its spikes are counted once
        plif_leakys = set()
        for name, module in self.model.named_modules():
            if 'PLIFNode' in type(module).__name__:
                plif_leakys.add(id(module.leaky))
        
        hooks = []
        for name, module in self.model.named_modules():
            if id(module) in plif_leakys:
                continue
            if hasattr(module, 'threshold') or 'Leaky' in str(type(module)) or 'PLIF' in str(type(module)):
                hooks.append(module.register_forward_hook(make_hook()))

        scheduler = None
        is_batch_scheduler = False
        if self.model_name == 'cifar10dvs':
            scheduler = torch.optim.lr_scheduler.OneCycleLR(self.optimizer, max_lr=self.learning_rate, epochs=epochs, steps_per_epoch=len(self.train_loader))
            is_batch_scheduler = True
        elif self.model_name == 'gesture':
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=epochs)
            is_batch_scheduler = False
        if hasattr(self.model, 'configure_scheduler'):
            scheduler, is_batch_scheduler = models.user_scheduler(self.model, self.optimizer, epochs, len(self.train_loader))
        
        print(f"  [Async Client {self.client_id}] Starting local training...")
        for epoch in range(epochs):
            for i, (data, targets) in enumerate(self.train_loader):
                data, targets = data.to(self.device), targets.to(self.device)
                x_seq = data.permute(1, 0, 2, 3, 4)
                self.optimizer.zero_grad()
                out_spikes = self.model(x_seq)
                loss = self.criterion(out_spikes, targets)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                if is_batch_scheduler and scheduler:
                    scheduler.step()
            
            if not is_batch_scheduler and scheduler:
                scheduler.step()
        
        for h in hooks:
            h.remove()
        
        # average firing rate, Eq. (17)
        avg_spike_rate = total_spikes / max(1, total_elements_processed)
        
        updated_weights = self.model.state_dict()
        del self.train_loader
        
        if cfg.use_delta:
            delta = {k: updated_weights[k] - initial_weights[k] for k in updated_weights}
            return delta, len(self.train_data), avg_spike_rate
        else:
            return updated_weights, len(self.train_data), avg_spike_rate
        
def _snn_firing_rate(model, x_seq):
    """Fraction of active outputs of the spiking layers in one forward pass: the firing rate of
    Eq. (17), measured on one batch."""
    total_spikes = 0
    total_elements = 0
    def _hook(module, inp, out):
        nonlocal total_spikes, total_elements
        o = out[0] if isinstance(out, tuple) else out
        o = o.detach()
        total_spikes += o.sum().item()
        total_elements += o.numel()
    plif_leakys = set()
    for _, m in model.named_modules():
        if 'PLIFNode' in type(m).__name__:
            plif_leakys.add(id(m.leaky))
    hooks = []
    for _, m in model.named_modules():
        if id(m) in plif_leakys:
            continue
        if hasattr(m, 'threshold') or 'Leaky' in str(type(m)) or 'PLIF' in str(type(m)):
            hooks.append(m.register_forward_hook(_hook))
    model.eval()
    with torch.no_grad():
        model(x_seq)
    for h in hooks:
        h.remove()
    return total_spikes / max(1, total_elements)

# Client with ANN-to-SNN training (Section III-D). It trains the ANN counterpart of the SNN on
# frames accumulated over time and returns weights in the format of the global model.
class AnnLocalUpdate:
    def __init__(self, client_id, dataset, indices, global_model_state, learning_rate, device, hetero_ann=False):
        self.client_id = client_id; self.device = device; self.learning_rate = learning_rate; self.hetero_ann = hetero_ann
        self.global_state_ref = copy.deepcopy(global_model_state)
        self.model = get_model('nmnist', hetero_ann=True).to(self.device) if hetero_ann else get_model('nmnist', ann=True).to(self.device)
        self.model.load_state_dict(global_model_state, strict=False)
        # learning rate and weight decay of the ANN clients (--lr / --weight_decay in --ANN runs)
        _lr, _wd = getattr(cfg, 'ann_lr', 0.01), getattr(cfg, 'ann_wd', 1e-4)
        self.optimizer = SGD(self.model.parameters(), lr=_lr, momentum=0.9, weight_decay=_wd)
        self.optimizer = models.user_optimizer(self.model, _lr, _wd, self.optimizer)
        subset = Subset(dataset, indices)
        if getattr(cfg, 'data_name', None) == 'cifar10dvs': subset = AugmentedDataset(subset, output_size=48)   # as for the snnTorch clients
        self.train_loader = DataLoader(subset, batch_size=cfg.batch_size, shuffle=True, num_workers=0, collate_fn=pad_collate_ann)
        self.avg_spike_rate = None          # average firing rate, if measure_spike_rate is set
        self.measure_spike_rate = False     # set by the asynchronous heterogeneous modes, for Eq. (18)

    def train(self, epochs):
        self.model.train()
        print(f"  [Client {self.client_id}] Starting ANN training (mean squared error loss)...")
        num_batches = len(self.train_loader)
        
        # same loss as the snnTorch clients: mean squared error on the outputs
        loss_fn = torch.nn.MSELoss()
        in_shape = (2, 34, 34)   # input size of the ANN; updated from the training data below

        for epoch in range(epochs):
            for i, (data, label) in enumerate(self.train_loader):
                # frames accumulated over the T time steps and divided by T
                if data.dim() == 5: data = data.sum(dim=1) / float(cfg.timesteps)
                data = data.to(self.device, dtype=torch.float32); label = label.to(self.device)
                in_shape = tuple(data.shape[1:])

                # Targets for the correct and the other classes: 0.8*T and 0.2*T with ReLU activations,
                # 0.8 and 0.2 with QCFS activations, whose outputs are firing rates.
                _hi, _lo = models.user_loss_rates(self.model) or (0.8, 0.2)
                if getattr(self.model, 'use_qcfs', False):
                    hi_t, lo_t = _hi, _lo
                else:
                    hi_t, lo_t = _hi * cfg.timesteps, _lo * cfg.timesteps
                self.optimizer.zero_grad()
                output = self.model(data)

                target = torch.full_like(output, lo_t)   # (batch, classes)
                target[torch.arange(label.size(0)), label] = hi_t

                loss = loss_fn(output, target)
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                self.optimizer.step()
                print(f"\r    Epoch {epoch+1}/{epochs} | Batch {i+1}/{num_batches} | Loss: {loss.item():.4f}", end="")
        print()

        ann_state = self.model.state_dict()

        # Homogeneous ANN-to-SNN training with Sinabs conversion (--ANN): the client converts its ANN
        # and sends the weights of the converted SNN. The states of the spiking neurons are not sent.
        if (not self.hetero_ann) and SINABS_AVAILABLE and not getattr(self.model, 'use_qcfs', False):
            try:
                # convert the ANN and copy the weights of the converted SNN into the update
                conv_src = self.model.net if hasattr(self.model, 'net') else self.model
                prefix = "net." if hasattr(self.model, 'net') else ""
                client_snn = from_model(conv_src, input_shape=in_shape,
                                        batch_size=cfg.batch_size).spiking_model
                n_mapped = 0
                for sk, sv in client_snn.state_dict().items():
                    if sk.endswith('.weight'):
                        mk = f"{prefix}{sk}"
                        if mk in ann_state:
                            ann_state[mk] = sv.detach().to(self.device); n_mapped += 1
                print(f"  [Client {self.client_id}] ANN-to-SNN conversion (Sinabs): sent {n_mapped} weight tensors of the converted SNN.")
            except Exception as e:
                print(f"  [Client {self.client_id}] ANN-to-SNN conversion skipped ({e}); sending the ANN weights.")

        # snnTorch + ANN-to-SNN clients (--hetero2). A QCFS ANN is trained at the scale of an SNN with
        # threshold 1.0, so its weights are loaded into the SNN as they are; the neuron parameters
        # are those of the global model. The SNN neurons are leaky (beta = 0.9), whereas QCFS
        # assumes integrate-and-fire neurons.
        elif self.hetero_ann:
            try:
                snn = get_model('nmnist', hetero=True).to(self.device)
                snn.load_state_dict(self.global_state_ref, strict=False)
                snn.load_state_dict(ann_state, strict=False)
                ann_state = snn.state_dict()

                # firing rate of the converted SNN, for Eq. (18)
                if getattr(self, 'measure_spike_rate', False):
                    try:
                        _d, _ = next(iter(self.train_loader))
                        _d = _d.to(self.device)
                        _xseq = _d.permute(1, 0, 2, 3, 4) if _d.dim() == 5 \
                            else _d.unsqueeze(0).repeat(cfg.timesteps, 1, 1, 1, 1)
                        self.avg_spike_rate = _snn_firing_rate(snn, _xseq)
                    except Exception as _e:
                        print(f"  [Client {self.client_id}] Firing rate of the converted SNN not measured ({_e}).")
                        self.avg_spike_rate = None

                tag = "QCFS clip-floor" if cfg.hetero2_qcfs else "weight-copy"
                print(f"  [Client {self.client_id}] ANN-to-SNN conversion ({tag}): weights transferred to the spiking model.")
            except Exception as e:
                print(f"  [Client {self.client_id}] ANN-to-SNN conversion skipped ({e}); sending the ANN weights.")

        updated_state = {}
        for glob_k, glob_v in self.global_state_ref.items():
            if glob_k in ann_state:
                updated_state[glob_k] = ann_state[glob_k].detach().clone().to(self.device)
            else:
                updated_state[glob_k] = glob_v.detach().clone().to(self.device)

        # ANN-domain aggregation with ReLU ANN clients (hetero2_qcfs = False): the update of the
        # client is scaled by 2/T (Sections III-D and VI-E). QCFS updates are not scaled.
        dampen = 1.0
        if self.hetero_ann:
            dampen = float(getattr(cfg, 'hetero2_ann_dampen', 1.0)) if cfg.hetero2_qcfs else (2.0 / float(cfg.timesteps))

        if cfg.use_delta:
            delta = {k: updated_state[k] - self.global_state_ref[k].to(self.device) for k in updated_state}
            if dampen != 1.0:
                delta = {k: v * dampen if v.is_floating_point() else v for k, v in delta.items()}
            return delta, len(self.train_loader.dataset)
        if dampen != 1.0:
            for k, v in updated_state.items():
                if v.is_floating_point():
                    g = self.global_state_ref[k].to(self.device)
                    updated_state[k] = g + dampen * (v - g)
        return updated_state, len(self.train_loader.dataset)

# Lava/SLAYER client with backpropagation training
class LavaLocalUpdate:
    def __init__(self, client_id, dataset, indices, global_model_state, model, learning_rate, device):
        self.client_id = client_id; self.device = device; self.learning_rate = learning_rate
        self.model = models.new_lava_like(model).to(self.device)   # built-in SlayerConvSNN / SlayerDenseSNN, or the user's LavaModel
        _true_rate, _false_rate = models.lava_loss_rates(self.model)
        self.error = slayer.loss.SpikeRate(true_rate=_true_rate, false_rate=_false_rate, reduction='sum').to(self.device)
        self.model.load_state_dict(global_model_state, strict=False)
        self.classifier = slayer.classifier.Rate.predict
        _wd = getattr(cfg, 'lava_wd', 0.0)   # --weight_decay in --lava runs; 0 otherwise
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate, weight_decay=_wd)
        self.optimizer = models.user_optimizer(self.model, self.learning_rate, _wd, self.optimizer)
        collate_fn = lava_collate
        if isinstance(self.model, SlayerDenseSNN) or isinstance(dataset, ExpDatasetSHD): collate_fn = None

        self.train_loader = DataLoader(Subset(dataset, indices), batch_size=cfg.batch_size, shuffle=True, num_workers=0, collate_fn=collate_fn)

        self.avg_spike_rate = None          # average firing rate, if measure_spike_rate is set
        self.measure_spike_rate = False     # set by the asynchronous heterogeneous modes, for Eq. (18)

    def train(self, epochs):
        self.model.train(); initial_weights = copy.deepcopy(self.model.state_dict())

        # count the output spikes of the SLAYER blocks, for Eq. (18)
        _total_spikes = 0; _total_elements = 0; _hooks = []
        if getattr(self, 'measure_spike_rate', False):
            def _blk_hook(module, inp, out):
                nonlocal _total_spikes, _total_elements
                o = out[0] if isinstance(out, tuple) else out
                o = o.detach()
                _total_spikes += o.sum().item(); _total_elements += o.numel()
            for _, module in self.model.named_modules():
                # Flatten only reshapes the spikes of the previous block and is skipped
                if 'block' in type(module).__module__ and type(module).__name__ != 'Flatten':
                    _hooks.append(module.register_forward_hook(_blk_hook))

        print(f"  [Client {self.client_id}] Starting Lava/SLAYER training...")
        for epoch in range(epochs):
            num_batches = len(self.train_loader)
            for i, (input, label) in enumerate(self.train_loader):
                input = input.to(self.device); label = label.to(self.device)
                self.optimizer.zero_grad(); output = self.model(input); loss = self.error(output, label)
                loss.backward()
                if cfg.lava_clip_norm > 0: torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=cfg.lava_clip_norm)
                self.optimizer.step()
                print(f"\r    Epoch {epoch + 1}/{epochs} | Batch {i + 1}/{num_batches} | Loss: {loss.item():.4f}", end="")
                sys.stdout.flush()
        print(); updated_weights = self.model.state_dict()

        if _hooks:
            for h in _hooks:
                h.remove()
            self.avg_spike_rate = _total_spikes / max(1, _total_elements)

        if cfg.use_delta: return {k: updated_weights[k] - initial_weights[k] for k in updated_weights}, len(self.train_loader.dataset)
        else: return updated_weights, len(self.train_loader.dataset)
# Evaluation
def evaluate(model, test_loader, device):
    model.eval()
    # target rates of the loss: 0.7 / 0.2 for models with PLIF neurons (CIFAR10-DVS), else 0.8 / 0.2
    from models import PLIFNode
    has_plif = any(isinstance(m, PLIFNode) for m in model.modules())
    criterion = SF.mse_count_loss(correct_rate=0.7, incorrect_rate=0.2) if has_plif else SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)
    _rates = models.user_loss_rates(model)
    if _rates is not None: criterion = SF.mse_count_loss(correct_rate=_rates[0], incorrect_rate=_rates[1])
    total_loss, num_correct, num_samples = 0, 0, 0
    with torch.no_grad():
        for data, targets in test_loader:
            data, targets = data.to(device), targets.to(device)
            x_seq = data.permute(1, 0, 2, 3, 4)
            out_spikes = model(x_seq); loss = criterion(out_spikes, targets)
            total_loss += loss.item(); spike_counts = out_spikes.sum(0)
            _, predicted = spike_counts.max(1)
            num_correct += (predicted == targets).sum().item(); num_samples += targets.size(0)
    return 100.0 * num_correct / num_samples, total_loss / len(test_loader)


def evaluate_ann(model, test_loader, device):
    model.eval(); correct = 0; total = 0; running_loss = 0.0
    loss_fn = torch.nn.MSELoss()
    with torch.no_grad():
        for data, label in test_loader:
            if data.dim() == 5: data = data.sum(dim=1) / float(cfg.timesteps)
            data = data.to(device, dtype=torch.float32); label = label.to(device)
            
            # same targets as in training: rates for QCFS, spike counts for ReLU
            _hr, _lr = models.user_loss_rates(model) or (0.8, 0.2)
            _hi, _lo = (_hr, _lr) if getattr(model, 'use_qcfs', False) else (_hr * cfg.timesteps, _lr * cfg.timesteps)
            out = model(data)
            target = torch.full_like(out, _lo)   # (batch, classes)
            target[torch.arange(label.size(0)), label] = _hi
            loss = loss_fn(out, target); running_loss += loss.item()
            pred = out.argmax(dim=1); correct += (pred == label).sum().item(); total += label.numel()

    acc = 100.0 * correct / total if total > 0 else 0.0
    avg_loss = running_loss / len(test_loader) if len(test_loader) > 0 else 0.0
    return acc, avg_loss

def evaluate_lava(model, test_loader, device):
    model.eval(); classifier = slayer.classifier.Rate.predict
    _true_rate, _false_rate = models.lava_loss_rates(model)
    error = slayer.loss.SpikeRate(true_rate=_true_rate, false_rate=_false_rate, reduction='sum').to(device)
    correct = 0; total_loss = 0; num_samples = 0
    with torch.no_grad():
        for i, (input, label) in enumerate(test_loader):
            input = input.to(device); label = label.to(device)
            output = model(input); loss = error(output, label)
            if isinstance(model, SlayerDenseSNN): scores = output.sum(dim=-1).squeeze(-1).squeeze(-1); prediction = scores.argmax(dim=1)
            elif output.dim() > 3: prediction = output.flatten(1, -2).sum(dim=-1).argmax(dim=1)   # user model with output (B, classes, 1, 1, T)
            else: prediction = classifier(output)
            correct += (prediction == label).sum().item(); total_loss += loss.item(); num_samples += label.shape[0]
            print(f"\r    Eval Batch {i+1}/{len(test_loader)} | Acc: {100*correct/num_samples:.2f}%", end="")
            sys.stdout.flush()
    print(); return 100 * correct / num_samples, total_loss / len(test_loader)



def convert_qcfs_and_test(ann_model, snn_test_loader, device):
    """QCFS conversion: load the QCFS-trained weights unchanged into the spiking N-MNIST
    network (threshold 1.0) and evaluate it over T time steps."""
    print("\n[INFO] Converting trained QCFS ANN to SNN by direct weight transfer...")
    snn = get_model('nmnist', hetero=True).to(device)
    missing, _ = snn.load_state_dict(ann_model.state_dict(), strict=False)
    if any(k.endswith('.weight') for k in missing):
        print(f"[ERROR] Weights missing after transfer: {missing}"); return 0.0, None
    snn.eval(); correct = 0; total = 0
    with torch.no_grad():
        for i, (data, label) in enumerate(snn_test_loader):
            x = data.to(device, dtype=torch.float32).permute(1, 0, 2, 3, 4)   # (T, B, 2, 34, 34)
            label = label.to(device)
            pred = snn(x).sum(0).argmax(1)
            correct += (pred == label).sum().item(); total += label.numel()
            print(f"\r    Batch {i+1}/{len(snn_test_loader)} | Acc: {100*correct/total:.2f}%", end="")
    final_acc = 100.0 * correct / total if total > 0 else 0.0
    print(f"\n[RESULT] Final SNN Accuracy (QCFS): {final_acc:.2f}%"); return final_acc, snn


def convert_to_snn_and_test(ann_model, snn_test_loader, device, n_time_steps=None,
                            normalize=True, percentile=99.9, calib_loader=None):
    """Convert a ReLU ANN to a spiking model with Sinabs and evaluate it.
    calib_loader: loader of training samples in the SNN encoding (B, T, 2, 34, 34), used for
    the data-based weight normalization. If None, a batch of snn_test_loader is used."""
    if not SINABS_AVAILABLE: return 0.0, None
    if n_time_steps is None: n_time_steps = cfg.timesteps   # set here so that --timesteps applies
    print("\n[INFO] Converting trained ANN to SNN using Sinabs...")
    ann_cpu = copy.deepcopy(ann_model).to("cpu").eval()
    model_to_convert = ann_cpu.net if hasattr(ann_cpu, 'net') else ann_cpu
    # Input size (C, H, W) of one time step, read from the data: (2, 34, 34) for N-MNIST.
    try: chw = tuple(torch.as_tensor(snn_test_loader.dataset[0][0]).shape[-3:])
    except Exception: chw = (2, 34, 34)

    # Data-based weight normalization (Rueckauer et al., 2017): every Conv/Linear layer is rescaled
    # so that the given percentile of its activations on real data reaches the firing threshold.
    if normalize:
        try:
            from sinabs.utils import normalize_weights
            import torch.nn as _nn
            # pair every ReLU with the Conv/Linear layer before it; the last layer is not rescaled
            param_layers, output_layers, _last = [], [], None
            for _name, _m in model_to_convert.named_modules():
                if isinstance(_m, (_nn.Conv2d, _nn.Linear)):
                    _last = _name
                elif isinstance(_m, _nn.ReLU) and _last is not None:
                    param_layers.append(_last); output_layers.append(_name); _last = None
            if param_layers and output_layers:
                # calibration batch in the encoding that the converted SNN receives at inference
                if calib_loader is None:
                    print("[WARNING] No calibration loader given; normalizing on a batch of the test loader.")
                _calib = calib_loader if calib_loader is not None else snn_test_loader
                _sample = next(iter(_calib))[0].reshape(-1, *chw).float().to("cpu")
                normalize_weights(model_to_convert, _sample, output_layers, param_layers, percentile=percentile)
                print(f"[INFO] Normalized {len(param_layers)} layer(s) @ p{percentile} "
                      f"(param: {param_layers}).")
            else:
                print("[WARNING] No ReLU/Conv|Linear pairs found; skipping normalization.")
        except Exception as e:
            print(f"[WARNING] Weight normalization skipped ({e}); converting without normalization.")

    try:
        snn_model = from_model(model=model_to_convert, input_shape=chw, batch_size=cfg.batch_size).spiking_model
        snn_model = snn_model.to(device).eval(); print("[INFO] Conversion successful.")
    except Exception as e: print(f"[ERROR] Conversion failed: {e}"); return 0.0, None
    correct = 0; total = 0
    with torch.no_grad():
        for i, (data, label) in enumerate(snn_test_loader):
            B = data.shape[0]; data = data.to(device, dtype=torch.float32); label = label.to(device)
            x = data.reshape(-1, *chw)
            if hasattr(snn_model, 'reset_states'): snn_model.reset_states()
            out = snn_model(x).reshape(B, n_time_steps, -1).sum(dim=1)
            correct += (out.argmax(dim=1) == label).sum().item(); total += label.numel()
            print(f"\r    Batch {i+1}/{len(snn_test_loader)} | Acc: {100*correct/total:.2f}%", end="")
    final_acc = 100.0 * correct / total if total > 0 else 0.0
    print(f"\n[RESULT] Final SNN Accuracy: {final_acc:.2f}%"); return final_acc, snn_model

# Vertical FL (Section III-F)
def evaluate_vfl(client_models, top_model, test_loader, device, split_mode):
    """Evaluate the vertical FL models on the test set."""
    for m in client_models: m.eval()
    if top_model: top_model.eval()
    
    correct = 0; total = 0
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(device), target.to(device)
            data = data.permute(1, 0, 2, 3, 4)
            
            client_inputs = utils.partition_data_vertical(data, cfg.num_clients, split_axis=4)
            
            client_outs = [client_models[i](client_inputs[i]) for i in range(cfg.num_clients)]
            
            if split_mode:
                out = top_model(client_outs)
            else:
                # no-split mode: the server sums the client outputs, Eq. (22)
                out = torch.stack(client_outs).sum(dim=0)
            
            # prediction from the output firing rates, Eq. (23)
            avg_firing_rate = out.mean(0)
            _, predicted = avg_firing_rate.max(1)
            correct += (predicted == target).sum().item()
            total += target.size(0)
            
    return 100.0 * correct / total

def build_vfl_top_model(dataset_name, total_features, hetero, use_lava, device):
    """Server model of split vertical FL. Returns (model, True if it is a Lava/SLAYER model).
    Lava/SLAYER clients only, CIFAR10-DVS: LavaVFLTopModel. All other cases: VFLTopModel."""
    user_top = models.new_user_vfl_top(total_features)   # the user's VFLTopModel (--model)
    if user_top is not None: return user_top.to(device), False
    if use_lava and not hetero and dataset_name == 'cifar10dvs':
        return models.LavaVFLTopModel(dataset_name, total_features).to(device), True
    if use_lava or hetero:
        top = models.VFLTopModel(dataset_name, total_features, has_lava_client=True,
                                 all_lava=(use_lava and not hetero)).to(device)
        return top, False
    return models.VFLTopModel(dataset_name, total_features).to(device), False


# Vertical FL training. Every client holds a vertical slice of each sample and the server holds the
# labels. Split mode: the clients send their output spikes to the server model and receive the
# gradients, Eq. (20). No-split mode: every client classifies its slice and the server sums the
# outputs, Eqs. (21)-(22).
def train_vfl(train_loader, test_loader, device, dataset_name, split_mode=True, hetero=False, use_lava=False, timestamp=""):
    print(f"\n=== Vertical FL (split mode: {split_mode} | heterogeneous clients: {hetero} | Lava/SLAYER clients: {use_lava}) ===")
    vfl_log = []
    best_vfl_acc = 0.0
    # optimizer settings of the snnTorch models
    if dataset_name == 'nmnist':
        snn_lr = 0.01; snn_momentum = 0.9; snn_wd = 0
    elif dataset_name == 'cifar10dvs':
        snn_lr = 0.1; snn_momentum = 0.95; snn_wd = 1e-4
    else:
        snn_lr = 1e-3; snn_momentum = 0.9; snn_wd = 0
    snn_lr, snn_wd = user_lr_wd(snn_lr, snn_wd)

    # optimizer settings of the Lava/SLAYER models
    lava_lr = 0.001

    dummy_data, _ = next(iter(train_loader))
    splits = utils.partition_data_vertical(dummy_data, cfg.num_clients, split_axis=4 if dummy_data.dim()==5 else 3)
    
    client_models = []
    client_opts = []
    
    if split_mode:
        # client models
        for i in range(cfg.num_clients):
            is_lava_client = use_lava or (hetero and (i % 2 != 0))
            slice_shape = splits[i].shape[2:] if splits[i].dim() == 5 else splits[i].shape[1:]   # (C, H, W_i)

            if is_lava_client: 
                print(f"  [Client {i}] Backend: Lava/SLAYER")
                if not LAVA_AVAILABLE:
                     print("    [WARNING] Lava not found. Falling back to snnTorch (SGD).")
                     m = models.new_vfl_bottom(dataset_name, slice_shape).to(device)
                     opt = torch.optim.SGD(m.parameters(), lr=snn_lr, momentum=snn_momentum, weight_decay=snn_wd)
                else:
                     m = models.new_vfl_bottom(dataset_name, slice_shape, lava=True).to(device)
                     # Adam for the Lava/SLAYER clients
                     opt = torch.optim.Adam(m.parameters(), lr=lava_lr)
            else:
                print(f"  [Client {i}] Backend: snnTorch")
                m = models.new_vfl_bottom(dataset_name, slice_shape).to(device)
                opt = torch.optim.SGD(m.parameters(), lr=snn_lr, momentum=snn_momentum, weight_decay=snn_wd)
                
            client_models.append(m)
            client_opts.append(opt)
            
        # server model: its input is the output of all clients together
        total_features = 0
        with torch.no_grad():
            for i, split in enumerate(splits):
                dummy_in = split.to(device)
                if dummy_in.dim() == 4: dummy_in = dummy_in.unsqueeze(0).repeat(cfg.timesteps,1,1,1,1)
                elif dummy_in.shape[0] != cfg.timesteps: dummy_in = dummy_in.permute(1,0,2,3,4)
                out = client_models[i](dummy_in)
                total_features += out[0, 0].numel()   # features per sample and time step

        print(f"  [VFL Setup] Features of all clients at the server: {total_features}")
        top_model, _is_lava_top = build_vfl_top_model(dataset_name, total_features, hetero, use_lava, device)
        print(f"  [VFL Setup] Server model: {type(top_model).__name__}"
              f"{' (Lava/SLAYER)' if _is_lava_top else ' (snnTorch)'}")
        
        # optimizer of the server model
        if use_lava:
            print(f"  [Server] Optimizer: Adam (learning rate {lava_lr}), as for the Lava/SLAYER clients")
            top_opt = torch.optim.Adam(top_model.parameters(), lr=lava_lr)
        else:
            print(f"  [Server] Optimizer: SGD (learning rate {snn_lr})")
            top_opt = torch.optim.SGD(top_model.parameters(), lr=snn_lr, momentum=snn_momentum, weight_decay=snn_wd)
        
    else:
        print("  [Mode] No-split: every client classifies its own slice.")
        top_model = None 
        for i, split in enumerate(splits):
            slice_shape = split.shape[2:] if split.dim() == 5 else split.shape[1:]
            
            is_lava_client = use_lava or (hetero and (i % 2 != 0))
            
            if is_lava_client:
                if not LAVA_AVAILABLE or dataset_name != 'nmnist':
                    if dataset_name != 'nmnist':
                        print(f"  [Client {i}] Lava no-split only supports nmnist; falling back to snnTorch.")
                    else:
                        print(f"  [Client {i}] Lava not available; falling back to snnTorch.")
                    m = models.new_vfl_client(dataset_name, slice_shape).to(device)
                    opt = torch.optim.SGD(m.parameters(), lr=snn_lr, momentum=snn_momentum, weight_decay=snn_wd)
                else:
                    print(f"  [Client {i}] Backend: Lava/SLAYER")
                    m = models.LavaVFLNoSplitClientModel(dataset_name, slice_shape).to(device)
                    opt = torch.optim.Adam(m.parameters(), lr=lava_lr)
            else:
                print(f"  [Client {i}] Backend: snnTorch")
                m = models.new_vfl_client(dataset_name, slice_shape).to(device)
                opt = torch.optim.SGD(m.parameters(), lr=snn_lr, momentum=snn_momentum, weight_decay=snn_wd)
            
            client_models.append(m)
            client_opts.append(opt)
    
    # Loss function. The SLAYER spike-rate loss needs the SLAYER server model (CIFAR10-DVS).
    use_slayer_loss = split_mode and use_lava and not hetero and dataset_name == 'cifar10dvs' and isinstance(top_model, models.LavaVFLTopModel)
    if use_slayer_loss:
        print("  [Config] Loss function: SLAYER spike-rate loss")
        criterion = slayer.loss.SpikeRate(true_rate=0.8, false_rate=0.2, reduction='mean').to(device)
    elif use_lava:
        # Lava/SLAYER clients with an snnTorch server model, or no-split mode: rate cross-entropy
        print("  [Config] Loss function: rate cross-entropy")
        criterion = SF.ce_rate_loss()
    else:
        # snnTorch: spike-count mean squared error
        print("  [Config] Loss function: spike-count mean squared error")
        if dataset_name == 'cifar10dvs':
            criterion = SF.mse_count_loss(correct_rate=0.7, incorrect_rate=0.2)
        else:
            criterion = SF.mse_count_loss(correct_rate=0.8, incorrect_rate=0.2)
        _rates = models.user_loss_rates(top_model if split_mode else client_models[0])   # true_rate / false_rate of a user model
        if _rates is not None: criterion = SF.mse_count_loss(correct_rate=_rates[0], incorrect_rate=_rates[1])
    
    # OneCycle learning-rate schedule over the R rounds for CIFAR10-DVS
    schedulers = []
    if dataset_name == 'cifar10dvs' and not use_lava:
        steps_per_epoch = len(train_loader)
        if split_mode and top_opt is not None:
            schedulers.append(torch.optim.lr_scheduler.OneCycleLR(
                top_opt, max_lr=snn_lr, epochs=cfg.federated_rounds, steps_per_epoch=steps_per_epoch))
        for opt in client_opts:
            schedulers.append(torch.optim.lr_scheduler.OneCycleLR(
                opt, max_lr=snn_lr, epochs=cfg.federated_rounds, steps_per_epoch=steps_per_epoch))
        print(f"  [Scheduler] OneCycleLR enabled for {len(schedulers)} optimizer(s)")
    
    try:
        for epoch in range(cfg.federated_rounds):
            for m in client_models: m.train()
            if top_model: top_model.train()
            
            total_loss = 0
            for batch_idx, (data, targets) in enumerate(train_loader):
                data, targets = data.to(device), targets.to(device)
                data = data.permute(1, 0, 2, 3, 4)
                
                client_inputs = utils.partition_data_vertical(data, cfg.num_clients, split_axis=4)
                
                debug = (batch_idx == 0)
                if debug: print(f"\n--- Round {epoch+1}, first batch: client outputs ---")

                client_outputs = []
                for i in range(cfg.num_clients):
                    client_opts[i].zero_grad()
                    out = client_models[i](client_inputs[i])
                    out.retain_grad() 
                    client_outputs.append(out)
                    if debug:
                        print(f" -> [Client {i}] output shape: {list(out.shape)} | firing rate: {out.mean().item():.4f}")
                
                if split_mode:
                    top_opt.zero_grad()
                    final_pred = top_model(client_outputs)
                else:
                    final_pred = torch.stack(client_outputs).sum(dim=0)
                
                # the SLAYER loss takes (B, classes, T), the snnTorch losses take (T, B, classes)
                if use_slayer_loss:
                    loss = criterion(final_pred.permute(1, 2, 0), targets)
                else:
                    loss = criterion(final_pred, targets)
                loss.backward()
                
                # gradient clipping for the snnTorch models only
                if not use_lava:
                    if split_mode and top_model is not None:
                        torch.nn.utils.clip_grad_norm_(top_model.parameters(), max_norm=1.0)
                    for cm in client_models:
                        torch.nn.utils.clip_grad_norm_(cm.parameters(), max_norm=1.0)
                
                if split_mode: top_opt.step()
                for opt in client_opts: opt.step()
                
                # the schedulers step once per batch
                for sch in schedulers: sch.step()
                    
                total_loss += loss.item()
                sys.stdout.write(f"\r  VFL Epoch {epoch+1} | Batch {batch_idx+1}/{len(train_loader)} | Loss: {loss.item():.4f}")
                sys.stdout.flush()
            
            print() 
            acc = evaluate_vfl(client_models, top_model, test_loader, device, split_mode)
            if acc > best_vfl_acc:
                best_vfl_acc = acc
                if top_model is not None:
                    torch.save(top_model.state_dict(), f"Trained/best_vfl_top_{dataset_name}_{timestamp}.pt")
                torch.save([m.state_dict() for m in client_models], f"Trained/best_vfl_bottom_{dataset_name}_{timestamp}.pt")
                print(f"  New best global model: {acc:.2f}% saved.")
            print(f"  [Round {epoch+1}] Global Test Acc: {acc:.2f}%")
            vfl_log.append({
                'round': epoch+1, 
                'global_accuracy': acc, 
                'global_loss': total_loss / len(train_loader) if len(train_loader) > 0 else 0, 
                'client_metrics': []
            })

    except KeyboardInterrupt:
        print("\n[WARNING] Training interrupted by user (Ctrl+C). Saving current progress...")

    if top_model: torch.save(top_model.state_dict(), f"Trained/vfl_top_{dataset_name}_{timestamp}.pt")
    torch.save([m.state_dict() for m in client_models], f"Trained/vfl_bottom_{dataset_name}_{timestamp}.pt")
    
    # communication: in every batch the clients send their output spikes and receive gradients of the same size
    epochs_completed = len(vfl_log)
    n_batches = len(train_loader)
    total_act_bytes = 0
    with torch.no_grad():
        dummy_data, _ = next(iter(train_loader))
        dummy_data = dummy_data.to(device).permute(1, 0, 2, 3, 4)
        dummy_splits = utils.partition_data_vertical(dummy_data, cfg.num_clients, split_axis=4)
        for i in range(cfg.num_clients):
            out = client_models[i](dummy_splits[i])
            total_act_bytes += out.numel() * out.element_size()
    comm_per_batch = total_act_bytes * 2
    total_vfl_comm = epochs_completed * n_batches * comm_per_batch
    if total_vfl_comm < 1024**2: comm_str = f"{total_vfl_comm / 1024:.2f} KB"
    elif total_vfl_comm < 1024**3: comm_str = f"{total_vfl_comm / (1024**2):.2f} MB"
    else: comm_str = f"{total_vfl_comm / (1024**3):.2f} GB"
    print(f"\nCommunication cost (vertical FL):")
    print(f"   Activation size per batch (all clients): {total_act_bytes / 1024:.2f} KB")
    print(f"   Rounds: {epochs_completed} | Batches/round: {n_batches}")
    print(f"   Total communication (output spikes and gradients): {comm_str}")

    return vfl_log, {'model_size_bytes': total_act_bytes, 'total_comm_bytes': total_vfl_comm, 'epochs': epochs_completed, 'batches_per_epoch': n_batches}

# Asynchronous FL (Section III-E)
def ada_fed_asy_aggregate(global_weights, client_update, staleness_I, spike_rate, sample_ratio, sr_stats):
    """Add one client model to the global model, Eq. (10):
        M_g <- (1 - lambda) * M_g + lambda * M_i,   lambda = gamma * psi * beta * zeta   (Eq. (13))
    psi is the sample ratio, Eq. (14), beta the staleness factor, Eq. (16), and zeta the spike-rate
    factor, Eq. (18). zeta is 1 while the firing-rate history of the client has fewer than two
    entries. Returns the new global model, lambda and the three factors."""
    # staleness factor, Eq. (16)
    beta = 1.0 / (1.0 + math.exp(staleness_I))
    
    # sample ratio, Eq. (14)
    psi = sample_ratio
    
    # spike-rate factor, Eq. (18)
    n_history = sr_stats.get('n_history', 0)
    if n_history < 2:
        zeta = 1.0
    else:
        mu = sr_stats['mean']
        sigma = sr_stats['std']
        if sigma < 1e-8:
            zeta = 1.0
        else:
            exponent = -0.5 * ((spike_rate - mu) ** 2) / (sigma ** 2)
            zeta = (1.0 / (math.sqrt(2 * math.pi) * sigma)) * math.exp(exponent)

    # utility coefficient, Eq. (13), kept in [0, 1]
    lam = cfg.async_kappa * beta * psi * zeta
    lam = max(0.0, min(1.0, lam))
    
    # Eq. (10)
    new_global = {}
    for k in global_weights.keys():
        # integer entries such as batch counters are not interpolated
        if not global_weights[k].is_floating_point():
            if cfg.use_delta: new_global[k] = global_weights[k] + client_update[k].to(global_weights[k].device)
            else: new_global[k] = client_update[k].to(global_weights[k].device)
            continue
        if cfg.use_delta:
            new_global[k] = global_weights[k] + lam * client_update[k].to(global_weights[k].device)
        else:
            new_global[k] = (1 - lam) * global_weights[k] + lam * client_update[k].to(global_weights[k].device)
    
    return new_global, lam, {'beta': beta, 'psi': psi, 'zeta': zeta}

# Asynchronous FL with snnTorch clients (Section III-E). All clients start at t = 0. The server
# aggregates the client models in their order of arrival, B per round, and then sends the new
# global model to the B clients that were aggregated.
def train_async_fl(train_ds, test_loader, device, args, client_indices, timestamp=""):
    best_async_acc = 0.0
    print(f"\n=== Asynchronous FL ===")
    print(f"  gamma: {cfg.async_kappa} | training duration of a client: {cfg.min_train_time} to {cfg.max_train_time}")
    
    global_model = models.get_model(args.dataset).to(device)
    global_weights = global_model.state_dict()
    
    # events ordered by finish time: (finish time, counter, client, model version, time sent, model sent)
    event_queue = []
    _seq_counter = 0  # breaks ties in the queue
    global_time = 0
    global_version = 0
    
    # firing-rate history of every client, for Eq. (18)
    sr_history = {cid: [] for cid in range(cfg.num_clients)}
    training_log = []
    
    total_samples = sum([len(idx) for idx in client_indices])
    
    # learning rate and weight decay (Table V)
    if args.dataset == 'nmnist': lr, wd = 0.01, 0
    elif args.dataset == 'cifar10dvs': lr, wd = 0.1, 1e-4
    elif args.dataset == 'gesture': lr, wd = 0.1, 5e-4
    else: lr, wd = 0.01, 0
    lr, wd = user_lr_wd(lr, wd)
    
    # all clients receive the initial model at t = 0, each with its own training duration
    for cid in range(cfg.num_clients):
        train_time = np.random.randint(cfg.min_train_time, cfg.max_train_time + 1)
        finish_time = global_time + train_time
        t_send = global_time
        w_copy = {k: v.cpu().clone() for k, v in global_weights.items()}
        _seq_counter += 1
        heapq.heappush(event_queue, (finish_time, _seq_counter, cid, global_version, t_send, w_copy))
    
    # R rounds of B client updates each
    total_updates_target = cfg.federated_rounds * cfg.async_batch_size
    update_count = 0
    batch_buffer = []  # updates waiting to be aggregated
 
    try:
        while update_count < total_updates_target:
            if not event_queue: break
            
            # next client to finish
            curr_time, _seq, cid, start_ver, t_send, w_client_start = heapq.heappop(event_queue)
            global_time = curr_time
            
            w_client_start = {k: v.to(device) for k, v in w_client_start.items()}
            trainer = AsyncLocalUpdate(cid, train_ds, client_indices[cid], w_client_start, args.dataset, lr, wd)
            update_result, num_samples, spike_rate = trainer.train(cfg.local_epochs)
            del w_client_start, trainer
            _keep = {id(m) for m in global_model.modules()}
            snn.SpikingNeuron.instances[:] = [
                inst for inst in snn.SpikingNeuron.instances if id(inst) in _keep
            ]
            gc.collect()
            torch.cuda.empty_cache()
            
            update_result = {k: v.cpu() for k, v in update_result.items()}
            batch_buffer.append((cid, start_ver, t_send, update_result, num_samples, spike_rate, curr_time))
            
            # B updates have arrived: aggregate them in their order of arrival
            if len(batch_buffer) >= cfg.async_batch_size:
                
                # median firing rate of the B clients
                batch_spike_rates = [sr for (_, _, _, _, _, sr, _) in batch_buffer]
                round_median = np.median(batch_spike_rates)

                batch_log_entries = []
                for (b_cid, b_start_ver, b_t_send, b_update, b_num_samples, b_spike_rate, b_time) in batch_buffer:

                    # it goes into the history of each of them
                    sr_history[b_cid].append(round_median)

                    # mean and standard deviation of the client's history
                    client_sr = sr_history[b_cid]
                    sr_mean = np.mean(client_sr) if len(client_sr) > 0 else 0.0
                    sr_std = np.std(client_sr) if len(client_sr) > 1 else 0.0
                    sr_stats = {'mean': sr_mean, 'std': sr_std, 'n_history': len(client_sr)}
                    
                    # staleness, Eq. (15)
                    staleness_I = b_time - b_t_send
                    sample_ratio = b_num_samples / total_samples
                    
                    # Eq. (10)
                    b_update_gpu = {k: v.to(device) for k, v in b_update.items()}
                    global_weights, applied_lambda, agg_components = ada_fed_asy_aggregate(
                        global_weights, b_update_gpu, staleness_I, b_spike_rate, sample_ratio, sr_stats
                    )
                    update_count += 1
                    del b_update, b_update_gpu
                    
                    print(f"  [Async] t={b_time} | Client {b_cid} | staleness={staleness_I} | firing rate={b_spike_rate:.3f} | lambda={applied_lambda:.4f}")
                    
                    batch_log_entries.append({
                        'round': update_count,
                        'global_accuracy': '',
                        'global_loss': '',
                        'client_metrics': [{
                            'client_id': b_cid,
                            'client_accuracy': b_spike_rate,
                            'client_loss': applied_lambda,
                            'staleness': staleness_I,
                            'spike_rate': b_spike_rate,
                            'sample_ratio': sample_ratio,
                            'beta': agg_components['beta'],
                            'psi': agg_components['psi'],
                            'zeta': agg_components['zeta'],
                            'lambda': applied_lambda,
                            'sim_time': b_time,
                            'global_version': global_version,
                            'sr_mean': sr_mean,
                            'sr_std': sr_std
                        }]
                    })
                
                global_version += 1
                
                
                # evaluate the global model after the round
                global_model.load_state_dict(global_weights)
                eval_acc, eval_loss = evaluate(global_model, test_loader, device)
                if eval_acc > best_async_acc:
                    best_async_acc = eval_acc
                    torch.save(global_weights, f"Trained/best_async_{args.dataset}_{timestamp}.pt")
                    print(f"New best global model: {eval_acc:.2f}% saved.")
                print(f"  [Round {global_version}] Global Test Acc: {eval_acc:.2f}% | Loss: {eval_loss:.4f}")
                _n = sum(1 for o in gc.get_objects() if torch.is_tensor(o) and o.is_cuda)
                print(f"  [GPU memory] allocated {torch.cuda.memory_allocated()/1e9:.2f} GB | CUDA tensors: {_n}")
                
                for entry in batch_log_entries:
                    entry['global_accuracy'] = eval_acc
                    entry['global_loss'] = eval_loss
                training_log.extend(batch_log_entries)
                
                # the clients that just finished receive the new global model and start a new task
                n_to_schedule = len(batch_buffer)
                pending_cids = {entry[2] for entry in event_queue}
                available_cids = [c for c in range(cfg.num_clients) if c not in pending_cids]
                
                if len(available_cids) >= n_to_schedule:
                    next_cids = np.random.choice(available_cids, size=n_to_schedule, replace=False)
                elif len(available_cids) > 0:
                    extras_needed = n_to_schedule - len(available_cids)
                    extras = np.random.choice(cfg.num_clients, size=extras_needed, replace=True)
                    next_cids = np.concatenate([np.array(available_cids), extras])
                else:
                    next_cids = np.random.choice(cfg.num_clients, size=n_to_schedule, replace=True)
                
                for next_cid in next_cids:
                    next_train_time = np.random.randint(cfg.min_train_time, cfg.max_train_time + 1)
                    next_finish = global_time + next_train_time
                    next_t_send = global_time
                    w_next = {k: v.cpu().clone() for k, v in global_weights.items()}
                    _seq_counter += 1
                    heapq.heappush(event_queue, (next_finish, _seq_counter, int(next_cid), global_version, next_t_send, w_next))
                
                batch_buffer.clear()

    except KeyboardInterrupt: 
        print("\n[WARNING] Training interrupted by user (Ctrl+C). Saving current progress...")
 
    torch.save(global_weights, f"Trained/async_fed_model_{args.dataset}_{timestamp}.pt")
    print("Asynchronous FL training complete.")
    return training_log


def train_lava_async_fl(train_ds, test_loader, device, args, client_indices, timestamp=""):
    """Asynchronous FL with Lava/SLAYER clients only (--lava --async). Same procedure as
    train_async_fl, with the models kept in the Lava/SLAYER format."""
    print("\n=== Asynchronous FL, Lava/SLAYER clients ===")
    print(f"  B: {cfg.async_batch_size} | gamma: {cfg.async_kappa} | rounds: {cfg.federated_rounds}")

    if cfg.use_delta:
        print("[Async] The aggregation of Eq. (10) uses the client models; delta updates are switched off.")
        cfg.use_delta = False

    lr, wd = 0.001, 0.0   # Adam settings of the Lava/SLAYER clients
    lr, wd = user_lr_wd(lr, wd)

    global_model = models.get_lava_model(args.dataset).to(device)
    global_weights = global_model.state_dict()

    total_samples = max(1, sum(len(client_indices[c]) for c in range(cfg.num_clients)))
    sr_history = {c: [] for c in range(cfg.num_clients)}

    event_queue = []      # (finish time, counter, client, time the model was sent, model sent)
    seq = 0
    t = 0
    for c in range(cfg.num_clients):
        tt = np.random.randint(cfg.min_train_time, cfg.max_train_time + 1)
        w_copy = {k: v.cpu().clone() for k, v in global_weights.items()}
        seq += 1
        heapq.heappush(event_queue, (t + tt, seq, int(c), t, w_copy))

    total_updates_target = cfg.federated_rounds * cfg.async_batch_size
    updates_done = 0
    batch_buffer = []
    best_acc = 0.0
    training_log = []

    try:
        while updates_done < total_updates_target and event_queue:
            curr_time, _s, cid, t_send, w_start = heapq.heappop(event_queue)
            t = curr_time

            trainer = LavaLocalUpdate(cid, train_ds, client_indices[cid],
                                      {k: v.to(device) for k, v in w_start.items()},
                                      global_model, lr, device)
            trainer.measure_spike_rate = True     # firing rate of the SLAYER blocks, for Eq. (18)
            upd, ns = trainer.train(cfg.local_epochs)
            sr = getattr(trainer, 'avg_spike_rate', None)
            upd = {k: v.cpu() for k, v in upd.items()}
            del trainer, w_start
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            batch_buffer.append((int(cid), t_send, upd, ns, sr, curr_time))

            if len(batch_buffer) >= cfg.async_batch_size:
                srs = [b[4] for b in batch_buffer if b[4] is not None]
                round_median = float(np.median(srs)) if srs else None
                batch_rows = []

                for (b_cid, b_tsend, b_update, b_ns, b_sr, b_time) in batch_buffer:
                    if b_sr is not None and round_median is not None:
                        sr_history[b_cid].append(round_median)
                        csr = sr_history[b_cid]
                        sr_stats = {'mean': float(np.mean(csr)) if csr else 0.0,
                                    'std': float(np.std(csr)) if len(csr) > 1 else 0.0,
                                    'n_history': len(csr)}
                        sr_val = b_sr
                    else:
                        sr_stats = {'mean': 0.0, 'std': 0.0, 'n_history': 0}
                        sr_val = 0.0

                    staleness_I = b_time - b_tsend
                    sample_ratio = b_ns / total_samples
                    b_update_gpu = {k: v.to(device) for k, v in b_update.items()}
                    global_weights, lam, comps = ada_fed_asy_aggregate(
                        global_weights, b_update_gpu, staleness_I, sr_val, sample_ratio, sr_stats)
                    updates_done += 1
                    del b_update_gpu

                    print(f"  [Async] t={b_time} | Client {b_cid} | staleness={staleness_I} "
                          f"| zeta={comps['zeta']:.3f} | lambda={lam:.4f}")
                    batch_rows.append({
                        'client_id': b_cid, 'staleness': staleness_I,
                        'spike_rate': (b_sr if b_sr is not None else ''),
                        'sample_ratio': sample_ratio, 'beta': comps['beta'],
                        'psi': comps['psi'], 'zeta': comps['zeta'], 'lambda': lam,
                        'sr_mean': sr_stats['mean'], 'sr_std': sr_stats['std'], 'sim_time': b_time})
                    if updates_done >= total_updates_target:
                        break

                global_model.load_state_dict(global_weights)
                acc, loss = evaluate_lava(global_model, test_loader, device)
                print(f"  Global Test Acc: {acc:.2f}% | Loss: {loss:.4f}")
                if acc > best_acc:
                    best_acc = acc
                    torch.save(global_weights, f"Trained/best_lava_async_{args.dataset}_{timestamp}.pt")
                    print(f"New best global model: {acc:.2f}% saved.")
                training_log.append({'round': len(training_log) + 1, 'global_accuracy': acc,
                                     'global_loss': loss, 'client_metrics': batch_rows})

                n_sched = len(batch_buffer)
                pending = {e[2] for e in event_queue}
                avail = [c for c in range(cfg.num_clients) if c not in pending]
                if len(avail) >= n_sched:
                    nxt = np.random.choice(avail, n_sched, replace=False)
                elif len(avail) > 0:
                    extra = np.random.choice(cfg.num_clients, n_sched - len(avail), replace=True)
                    nxt = np.concatenate([np.array(avail), extra])
                else:
                    nxt = np.random.choice(cfg.num_clients, n_sched, replace=True)
                for nc in nxt:
                    ntt = np.random.randint(cfg.min_train_time, cfg.max_train_time + 1)
                    w_next = {k: v.cpu().clone() for k, v in global_weights.items()}
                    seq += 1
                    heapq.heappush(event_queue, (t + ntt, seq, int(nc), t, w_next))
                batch_buffer.clear()

    except KeyboardInterrupt:
        print("\n[WARNING] Training interrupted by user (Ctrl+C). Saving current progress...")

    torch.save(global_weights, f"Trained/lava_async_fed_model_{args.dataset}_{timestamp}.pt")
    print("Asynchronous FL training complete.")
    return training_log


def train_local_only(train_ds, test_loader, device, args, client_indices, timestamp="", local_epochs=None):
    """Client-level centralized learning (--local, Section VI-A): every client trains alone on its
    local dataset, starting from the same initial model, and is tested on the common test set.
    The accuracy statistics over the clients are printed and the per-client results are
    written to a CSV file."""
    import csv, os

    if cfg.use_delta:
        cfg.use_delta = False  # the trained model is needed here, not the delta update

    # Default: E * R epochs, as many as a client that takes part in every round of basic FL.
    # Section VI-A uses R * E * P / N epochs, which is set with --local_budget.
    if local_epochs is None:
        local_epochs = args.local_epochs * args.global_rounds

    # learning rate and weight decay as in basic FL (Table V)
    if args.dataset == 'gesture':      lr, wd = 0.005, 0.01
    elif args.dataset == 'cifar10dvs': lr, wd = 0.1, 5e-4
    else:                           lr, wd = 0.01, 0.0
    lr, wd = user_lr_wd(lr, wd)

    print(f"\n=== Client-level centralized learning (no aggregation) ===")
    print(f"  clients={cfg.num_clients} | epochs/client={local_epochs} | lr={lr} | wd={wd} | dataset={args.dataset}")

    # all clients start from the same initial model
    init_model = get_model(args.dataset).to(device)
    init_state = copy.deepcopy(init_model.state_dict())
    del init_model
    eval_model = get_model(args.dataset).to(device)

    per_client, client_rows = [], []
    for cid in range(cfg.num_clients):
        idx = client_indices[cid]
        if len(idx) == 0:
            print(f"  [Client {cid}] empty local dataset, skipped."); continue
        trainer = LocalUpdate(cid, train_ds, idx, copy.deepcopy(init_state),
                              args.dataset, lr, wd, hetero=False)
        weights, n = trainer.train(local_epochs)          # the trained model
        eval_model.load_state_dict(weights)
        acc, loss = evaluate(eval_model, test_loader, device)
        per_client.append(acc)
        client_rows.append({'client_id': cid, 'num_samples': int(n),
                            'client_accuracy': float(acc), 'client_loss': float(loss)})
        print(f"  [Client {cid}] local-only test acc: {acc:.2f}% | loss {loss:.4f} | n={n}")
        del trainer
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    arr = np.array(per_client) if per_client else np.array([0.0])
    mean, mn, mx, sd = float(arr.mean()), float(arr.min()), float(arr.max()), float(arr.std())
    print(f"\n[LOCAL-ONLY] n_clients={len(per_client)} | mean={mean:.2f}% | "
          f"min={mn:.2f}% | max={mx:.2f}% | std={sd:.2f}")

    os.makedirs("Trained", exist_ok=True)
    csv_path = f"Trained/local_only_metrics_{args.dataset}_{timestamp}.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["client_id", "num_samples", "client_accuracy", "client_loss"])
        for r in client_rows:
            w.writerow([r['client_id'], r['num_samples'],
                        f"{r['client_accuracy']:.4f}", f"{r['client_loss']:.4f}"])
        w.writerow([]); w.writerow(["mean", "min", "max", "std"])
        w.writerow([f"{mean:.4f}", f"{mn:.4f}", f"{mx:.4f}", f"{sd:.4f}"])
    print(f"[LOCAL-ONLY] wrote {csv_path}")

    return [{'round': 1, 'global_accuracy': mean, 'global_loss': 0.0,
             'client_metrics': client_rows,
             'local_mean': mean, 'local_min': mn, 'local_max': mx, 'local_std': sd}]