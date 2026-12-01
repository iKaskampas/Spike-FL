# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# SNN models of the case studies (Section V of the paper, Figs. 6 and 7) and the functions
# that return the model of a run.
import torch
import torch.nn as nn
import numpy as np
import snntorch as snn
from snntorch import surrogate
from snntorch import utils
from config import cfg

try:
    import lava.lib.dl.slayer as slayer
except ImportError:
    slayer = None

def lava_block_kwargs():
    """Options passed to every SLAYER CUBA block. By default lava-dl rounds the weights to
    8 bits in every forward pass and delays the output spikes of a block by one time step.
    config.py switches both off, unless --lava_defaults is given."""
    kw = {"delay_shift": cfg.lava_delay_shift}
    if not cfg.lava_quantize_weights:
        kw["pre_hook_fx"] = None
    return kw



# PLIF neuron (learnable time constant), used in the CIFAR10-DVS model
class PLIFNode(nn.Module):
    def __init__(self, init_tau=2.0, spike_grad=surrogate.atan(), detach_mem=False):
        super().__init__()
        self.detach_mem = detach_mem
        init_a = -np.log(init_tau - 1.0)
        self.a = nn.Parameter(torch.tensor(init_a, dtype=torch.float32))
        self.leaky = snn.Leaky(beta=0.5, spike_grad=spike_grad, init_hidden=False)
        self.mem = None
    def reset(self): self.mem = None
    def forward(self, x):
        beta = 1.0 - torch.sigmoid(self.a)
        beta = torch.clamp(beta, 0.01, 0.99)
        self.leaky.beta = beta
        if self.mem is None or self.mem.device != x.device or self.mem.shape != x.shape:
            self.mem = torch.zeros_like(x)
        spk, self.mem = self.leaky(x, self.mem)
        if self.detach_mem:
            self.mem = self.mem.detach()
        return spk

# CIFAR10-DVS model (Fig. 6c)
class CIFAR10_PLIF_Net(nn.Module):
    def __init__(self, dropout=0.5):
        super().__init__()
        self.time_steps = cfg.timesteps
        self.conv1 = nn.Conv2d(2, 64, 3, padding=1, bias=False)
        self.bn1 = snn.BatchNormTT2d(64, self.time_steps)
        self.plif1 = PLIFNode(init_tau=2.0)
        self.pool1 = nn.MaxPool2d(2) 
        self.conv2 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
        self.bn2 = snn.BatchNormTT2d(128, self.time_steps)
        self.plif2 = PLIFNode(init_tau=2.0)
        self.pool2 = nn.MaxPool2d(2)
        self.conv3 = nn.Conv2d(128, 256, 3, padding=1, bias=False)
        self.bn3 = snn.BatchNormTT2d(256, self.time_steps)
        self.plif3 = PLIFNode(init_tau=2.0)
        self.pool3 = nn.MaxPool2d(2)
        self.flatten_dim = 256 * 6 * 6 
        self.fc1 = nn.Linear(self.flatten_dim, 1024, bias=False)
        self.dropout1 = nn.Dropout(dropout)
        self.plif4 = PLIFNode(init_tau=2.0)
        self.fc2 = nn.Linear(1024, 10, bias=False)
        self.plif5 = PLIFNode(init_tau=2.0)

    def forward(self, x):
        T = x.size(0)
        self.plif1.reset(); self.plif2.reset(); self.plif3.reset(); self.plif4.reset(); self.plif5.reset()
        spk_out_rec = []
        for step in range(T):
            x_step = x[step]
            cur1 = self.conv1(x_step); cur1 = self.bn1[step](cur1); spk1 = self.plif1(cur1); spk1 = self.pool1(spk1)
            cur2 = self.conv2(spk1); cur2 = self.bn2[step](cur2); spk2 = self.plif2(cur2); spk2 = self.pool2(spk2)
            cur3 = self.conv3(spk2); cur3 = self.bn3[step](cur3); spk3 = self.plif3(cur3); spk3 = self.pool3(spk3)
            flat_cur = spk3.view(x.size(1), -1)
            fc1_out = self.fc1(flat_cur); fc1_out = self.dropout1(fc1_out); spk4 = self.plif4(fc1_out)
            spk5 = self.plif5(self.fc2(spk4)); spk_out_rec.append(spk5)
        return torch.stack(spk_out_rec)

# IBM DVS Gesture model (Fig. 6b)
class Gesture_CSNN(nn.Module):
    def __init__(self, beta=0.95, spike_grad=surrogate.atan()):
        super().__init__()
        self.beta = beta; self.spike_grad = spike_grad; self.time_steps = cfg.timesteps
        self.conv1 = nn.Conv2d(2, 16, kernel_size=3, padding=1, bias=False); self.bn1 = snn.BatchNormTT2d(16, self.time_steps); self.pool1 = nn.MaxPool2d(2); self.lif1 = snn.Leaky(beta=self.beta, spike_grad=self.spike_grad) 
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False); self.bn2 = snn.BatchNormTT2d(32, self.time_steps); self.pool2 = nn.MaxPool2d(2); self.lif2 = snn.Leaky(beta=self.beta, spike_grad=self.spike_grad)
        self.conv3 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False); self.bn3 = snn.BatchNormTT2d(64, self.time_steps); self.pool3 = nn.MaxPool2d(2); self.lif3 = snn.Leaky(beta=self.beta, spike_grad=self.spike_grad)
        self.conv4 = nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False); self.bn4 = snn.BatchNormTT2d(128, self.time_steps); self.pool4 = nn.MaxPool2d(2); self.lif4 = snn.Leaky(beta=self.beta, spike_grad=self.spike_grad)
        self.conv5 = nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False); self.bn5 = snn.BatchNormTT2d(256, self.time_steps); self.pool5 = nn.MaxPool2d(2); self.lif5 = snn.Leaky(beta=self.beta, spike_grad=self.spike_grad)
        self.dropout1 = nn.Dropout(0.7)
        self.fc1 = nn.Linear(4096, 512, bias=False); self.lif6 = snn.Leaky(beta=self.beta, spike_grad=self.spike_grad)
        self.fc2 = nn.Linear(512, 11, bias=False); self.lif7 = snn.Leaky(beta=self.beta, spike_grad=self.spike_grad)

    def forward(self, x):
        T, B, C, H, W = x.size()
        mem1 = self.lif1.init_leaky(); mem2 = self.lif2.init_leaky(); mem3 = self.lif3.init_leaky(); mem4 = self.lif4.init_leaky(); mem5 = self.lif5.init_leaky(); mem6 = self.lif6.init_leaky(); mem7 = self.lif7.init_leaky()
        spk_out_rec = []
        for step in range(T):
            x_step = x[step]
            cur1 = self.bn1[step](self.conv1(x_step)); spk1, mem1 = self.lif1(cur1, mem1); spk1_pooled = self.pool1(spk1)
            cur2 = self.bn2[step](self.conv2(spk1_pooled)); spk2, mem2 = self.lif2(cur2, mem2); spk2_pooled = self.pool2(spk2)
            cur3 = self.bn3[step](self.conv3(spk2_pooled)); spk3, mem3 = self.lif3(cur3, mem3); spk3_pooled = self.pool3(spk3)
            cur4 = self.bn4[step](self.conv4(spk3_pooled)); spk4, mem4 = self.lif4(cur4, mem4); spk4_pooled = self.pool4(spk4)
            cur5 = self.bn5[step](self.conv5(spk4_pooled)); spk5, mem5 = self.lif5(cur5, mem5); spk5_pooled = self.pool5(spk5)
            flat_cur5 = spk5_pooled.view(B, -1); flat_cur5 = self.dropout1(flat_cur5)
            fc1_cur = self.fc1(flat_cur5); spk6, mem6 = self.lif6(fc1_cur, mem6)
            fc2_cur = self.fc2(spk6); spk7, mem7 = self.lif7(fc2_cur, mem7)
            spk_out_rec.append(spk7)
        return torch.stack(spk_out_rec)

# N-MNIST models. Spike-FL uses NMNIST_Hetero_Net (Fig. 6a).
class NMNIST_CSNN(nn.Module):
    def __init__(self, beta=0.9, spike_grad=surrogate.atan()):
        super().__init__()
        self.time_steps = cfg.timesteps
        self.conv1 = nn.Conv2d(2, 24, kernel_size=5, stride=1, bias=False); self.bn1 = snn.BatchNormTT2d(24, self.time_steps); self.lif1  = snn.Leaky(beta=beta, learn_beta=False, spike_grad=spike_grad, init_hidden=True); self.pool1 = nn.MaxPool2d(2) 
        self.conv2 = nn.Conv2d(24, 48, kernel_size=5, stride=1, bias=False); self.bn2 = snn.BatchNormTT2d(48, self.time_steps); self.lif2  = snn.Leaky(beta=beta, learn_beta=False, spike_grad=spike_grad, init_hidden=True); self.pool2 = nn.MaxPool2d(2)
        self.flatten_dim = 1200 
        self.fc1   = nn.Linear(self.flatten_dim, 128, bias=False); self.lif3  = snn.Leaky(beta=beta, learn_beta=False, spike_grad=spike_grad, init_hidden=True)
        self.fc2   = nn.Linear(128, 10, bias=False); self.lif4  = snn.Leaky(beta=beta, learn_beta=False, spike_grad=spike_grad, init_hidden=True, output=True)

    def forward(self, x):
        utils.reset(self)
        T = x.size(0); spk_out_rec = []
        for step in range(T):
            cur1 = self.conv1(x[step]); cur1 = self.bn1[step](cur1); spk1 = self.lif1(cur1); spk1 = self.pool1(spk1)
            cur2 = self.conv2(spk1); cur2 = self.bn2[step](cur2); spk2 = self.lif2(cur2); spk2 = self.pool2(spk2)
            flat_spk2 = spk2.view(x.size(1), -1)
            cur3 = self.fc1(flat_spk2); spk3 = self.lif3(cur3)
            cur4 = self.fc2(spk3); spk4, _ = self.lif4(cur4); spk_out_rec.append(spk4)
        return torch.stack(spk_out_rec)

class NMNIST_Hetero_Net(nn.Module):
    def __init__(self, beta=0.9, spike_grad=surrogate.atan()):
        super().__init__()
        self.conv0 = nn.Conv2d(2, 16, kernel_size=5, stride=2, padding=1, bias=False); self.lif0 = snn.Leaky(beta=beta, learn_beta=False, spike_grad=spike_grad, init_hidden=True)
        self.conv1 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False); self.lif1 = snn.Leaky(beta=beta, learn_beta=False, spike_grad=spike_grad, init_hidden=True)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False); self.lif2 = snn.Leaky(beta=beta, learn_beta=False, spike_grad=spike_grad, init_hidden=True)
        self.fc0 = nn.Linear(64*8*8, 512, bias=False); self.lif3 = snn.Leaky(beta=beta, learn_beta=False, spike_grad=spike_grad, init_hidden=True)
        self.fc1 = nn.Linear(512, 10, bias=False); self.lif4 = snn.Leaky(beta=beta, learn_beta=False, spike_grad=spike_grad, init_hidden=True, output=True)
    def forward(self, x):
        utils.reset(self); T = x.size(0); spk_out_rec = []
        for step in range(T):
            x_step = x[step]
            x1 = self.conv0(x_step); spk0 = self.lif0(x1)
            x2 = self.conv1(spk0); spk1 = self.lif1(x2)
            x3 = self.conv2(spk1); spk2 = self.lif2(x3)
            flat = spk2.view(spk2.size(0), -1)
            x4 = self.fc0(flat); spk3 = self.lif3(x4)
            x5 = self.fc1(spk3); spk4, _ = self.lif4(x5); spk_out_rec.append(spk4)
        return torch.stack(spk_out_rec)

class QCFS(nn.Module):
    """QCFS activation of Bu et al. (ICLR 2022) for ANN-to-SNN conversion. It replaces ReLU
    while the ANN is trained and takes L levels between 0 and theta, like the firing rate of
    an integrate-and-fire neuron over L time steps. theta equals the threshold of the spiking
    neurons (1.0), so the trained weights are copied to the SNN without rescaling."""
    def __init__(self, theta=1.0, L=16):
        super().__init__()
        self.theta = float(theta)   # a plain number, so it is not stored with the model
        self.L = int(L)

    def forward(self, x):
        # quantize to L levels in [0, theta]
        q = torch.clamp(torch.floor(x * self.L / self.theta + 0.5), min=0.0, max=float(self.L))
        q = q * (self.theta / self.L)
        # straight-through estimator: gradient 1 inside [0, theta], 0 outside
        clipped = torch.clamp(x, min=0.0, max=self.theta)
        return clipped + (q - clipped).detach()


class NMNIST_Hetero_ANN(nn.Module):
    # ANN with the layers of NMNIST_Hetero_Net, for ANN-to-SNN conversion: ReLU activations for
    # Sinabs conversion, QCFS activations with use_qcfs=True. The weights are those of the SNN.
    def __init__(self, use_qcfs=False):
        super(NMNIST_Hetero_ANN, self).__init__()
        self.use_qcfs = use_qcfs
        def act():
            return QCFS(theta=1.0, L=cfg.qcfs_levels) if use_qcfs else nn.ReLU()
        self.conv0 = nn.Conv2d(2, 16, kernel_size=5, stride=2, padding=1, bias=False); self.act0 = act()
        self.conv1 = nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1, bias=False); self.act1 = act()
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1, bias=False); self.act2 = act()
        self.fc0 = nn.Linear(64*8*8, 512, bias=False); self.act3 = act()
        self.fc1 = nn.Linear(512, 10, bias=False)
    def forward(self, x):
        x = self.act0(self.conv0(x)); x = self.act1(self.conv1(x)); x = self.act2(self.conv2(x)); x = x.flatten(1); x = self.act3(self.fc0(x)); x = self.fc1(x)
        return x

class SimpleCNN(nn.Module):
    def __init__(self):
        super(SimpleCNN, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels=2, out_channels=8, kernel_size=3, padding=1, bias=False), nn.ReLU(), nn.AvgPool2d(2, 2),
            nn.Conv2d(in_channels=8, out_channels=16, kernel_size=3, padding=1, bias=False), nn.ReLU(), nn.AvgPool2d(2, 2),
            nn.Conv2d(in_channels=16, out_channels=16, kernel_size=3, padding=1, stride=2, bias=False), nn.ReLU(), nn.Flatten(),
            nn.Linear(16 * 4 * 4, 10, bias=False), nn.ReLU(),
        )
        for layer in self.net.modules():
            if isinstance(layer, (nn.Conv2d, nn.Linear)): nn.init.xavier_normal_(layer.weight.data)
    def forward(self, x): return self.net(x)

# Lava/SLAYER models: SlayerConvSNN for N-MNIST (Fig. 6a), SlayerDenseSNN for SHD (Fig. 6d)
class SlayerConvSNN(torch.nn.Module):
    def __init__(self):
        super(SlayerConvSNN, self).__init__()
        if slayer is None: raise ImportError("Lava not installed.")
        neuron_params = { "threshold": 1.0, "current_decay": 0.25, "voltage_decay": 0.03, "tau_grad": 0.03, "scale_grad": 3, "requires_grad": False }
        self.blocks = torch.nn.ModuleList([
            slayer.block.cuba.Conv(neuron_params, 2, 16, 5, padding=1, stride=2, **lava_block_kwargs()), 
            slayer.block.cuba.Conv(neuron_params, 16, 32, 3, padding=1, stride=2, **lava_block_kwargs()),
            slayer.block.cuba.Conv(neuron_params, 32, 64, 3, padding=1, stride=1, **lava_block_kwargs()),
            slayer.block.cuba.Flatten(),
            slayer.block.cuba.Dense(neuron_params, 64 * 8 * 8, 512, weight_norm=False, delay=False, **lava_block_kwargs()),
            slayer.block.cuba.Dense(neuron_params, 512, 10, weight_norm=False, delay=False, **lava_block_kwargs())
        ])
    def forward(self, spike):
        for block in self.blocks: spike = block(spike)
        return spike

class SlayerDenseSNN(torch.nn.Module):
    def __init__(self):
        super(SlayerDenseSNN, self).__init__()
        if slayer is None: raise ImportError("Lava not installed.")
        neuron_params = { "threshold": 1.5, "current_decay": 0.5, "voltage_decay": 0.001, "requires_grad": False }
        self.blocks = torch.nn.ModuleList([
            slayer.block.cuba.Dense(neuron_params, 700, 128, weight_norm=False, delay=False, **lava_block_kwargs()),
            slayer.block.cuba.Dense(neuron_params, 128, 128, weight_norm=False, delay=False, **lava_block_kwargs()),
            slayer.block.cuba.Dense(neuron_params, 128, 128, weight_norm=False, delay=False, **lava_block_kwargs()),
            slayer.block.cuba.Dense(neuron_params, 128, 20, weight_norm=False, delay=False, **lava_block_kwargs())
        ])
    def forward(self, spikes):
        for block in self.blocks: spikes = block(spikes)
        return spikes


# Vertical FL models (Section III-F, Fig. 7)
class VFLBottomModel(nn.Module):
    """Client model of split vertical FL (snnTorch): the convolutional layers, applied to the
    client's slice of the frames."""
    def __init__(self, base_model_name):
        super().__init__()
        self.base_name = base_model_name
        
        if base_model_name == 'cifar10dvs':
            # convolutional layers of the CIFAR10-DVS model
            self.conv1 = nn.Conv2d(2, 64, 3, padding=1, bias=False)
            self.bn1 = snn.BatchNormTT2d(64, cfg.timesteps)
            self.plif1 = PLIFNode(init_tau=2.0)
            self.pool1 = nn.MaxPool2d(2) 
            self.conv2 = nn.Conv2d(64, 128, 3, padding=1, bias=False)
            self.bn2 = snn.BatchNormTT2d(128, cfg.timesteps)
            self.plif2 = PLIFNode(init_tau=2.0)
            self.pool2 = nn.MaxPool2d(2)
            self.conv3 = nn.Conv2d(128, 256, 3, padding=1, bias=False)
            self.bn3 = snn.BatchNormTT2d(256, cfg.timesteps)
            self.plif3 = PLIFNode(init_tau=2.0)
            self.pool3 = nn.MaxPool2d(2)
            
        elif base_model_name == 'nmnist':
            # N-MNIST. The padding and ceil_mode keep a narrow slice from shrinking to zero width
            # in the two pooling layers.
            self.conv1 = nn.Conv2d(2, 24, kernel_size=5, stride=1, padding=2, bias=False)
            self.bn1 = snn.BatchNormTT2d(24, cfg.timesteps)
            self.lif1 = snn.Leaky(beta=0.9, learn_beta=False, spike_grad=surrogate.atan(), init_hidden=True)
            self.pool1 = nn.MaxPool2d(2, ceil_mode=True)
            
            self.conv2 = nn.Conv2d(24, 48, kernel_size=5, stride=1, padding=2, bias=False)
            self.bn2 = snn.BatchNormTT2d(48, cfg.timesteps)
            self.lif2 = snn.Leaky(beta=0.9, learn_beta=False, spike_grad=surrogate.atan(), init_hidden=True)
            self.pool2 = nn.MaxPool2d(2, ceil_mode=True)

    def forward(self, x):
        if self.base_name == 'cifar10dvs':
            self.plif1.reset(); self.plif2.reset(); self.plif3.reset()
        else:  # N-MNIST: Leaky neurons, reset by snnTorch
            utils.reset(self)
        
        T = x.size(0)
        spk_out_rec = []
        
        for step in range(T):
            x_step = x[step]
            
            if self.base_name == 'cifar10dvs':
                cur1 = self.conv1(x_step); cur1 = self.bn1[step](cur1); spk1 = self.plif1(cur1); spk1 = self.pool1(spk1)
                cur2 = self.conv2(spk1); cur2 = self.bn2[step](cur2); spk2 = self.plif2(cur2); spk2 = self.pool2(spk2)
                cur3 = self.conv3(spk2); cur3 = self.bn3[step](cur3); spk3 = self.plif3(cur3); spk3 = self.pool3(spk3)
                spk_out_rec.append(spk3)
                
            elif self.base_name == 'nmnist':
                cur1 = self.conv1(x_step); cur1 = self.bn1[step](cur1); spk1 = self.lif1(cur1); spk1 = self.pool1(spk1)
                cur2 = self.conv2(spk1); cur2 = self.bn2[step](cur2); spk2 = self.lif2(cur2); spk2 = self.pool2(spk2)
                spk_out_rec.append(spk2)

        return torch.stack(spk_out_rec)

class VFLTopModel(nn.Module):
    """Server model of split vertical FL: the fully connected layers, applied to the
    concatenated outputs of the clients, Eq. (20)."""
    def __init__(self, base_model_name, input_dim, has_lava_client=False, all_lava=False):
        super().__init__()
        self.base_name = base_model_name
        self.has_lava_client = has_lava_client
        self.all_lava = all_lava

        if base_model_name == 'cifar10dvs':
            self.fc1 = nn.Linear(input_dim, 1024, bias=False)
            # batch normalization when a client uses Lava/SLAYER, whose spike rates differ from
            # those of the PLIF neurons
            if has_lava_client:
                self.bn1 = snn.BatchNormTT1d(1024, cfg.timesteps)
            self.dropout1 = nn.Dropout(0.5)
            # With Lava/SLAYER clients only, the membrane potential is detached from the gradient.
            # With mixed clients it is kept, for the snnTorch clients.
            self.plif4 = PLIFNode(init_tau=2.0, detach_mem=all_lava)
            self.fc2 = nn.Linear(1024, 10, bias=False)
            self.plif5 = PLIFNode(init_tau=2.0, detach_mem=all_lava)

        elif base_model_name == 'nmnist':
            self.fc1 = nn.Linear(input_dim, 128, bias=False)
            self.bn1 = snn.BatchNormTT1d(128, cfg.timesteps)
            self.lif3 = snn.Leaky(beta=0.9, learn_beta=False, spike_grad=surrogate.atan(), init_hidden=True)
            self.fc2 = nn.Linear(128, 10, bias=False)
            self.lif4 = snn.Leaky(beta=0.9, learn_beta=False, spike_grad=surrogate.atan(), init_hidden=True, output=True)

    def forward(self, client_outputs):
        # client_outputs: one tensor (T, B, C, H, W) per client
        T = client_outputs[0].size(0)
        B = client_outputs[0].size(1)

        if self.base_name == 'cifar10dvs':
            self.plif4.reset(); self.plif5.reset()
        else:  # N-MNIST
            utils.reset(self)
        
        spk_out_rec = []
        for step in range(T):
            flat_feats = [out[step].reshape(B, -1) for out in client_outputs]
            combined = torch.cat(flat_feats, dim=1) 
            
            if self.base_name == 'cifar10dvs':
                cur1 = self.fc1(combined)
                # batch normalization with Lava/SLAYER clients only
                if self.has_lava_client:
                    cur1 = self.bn1[step](cur1)
                cur1 = self.dropout1(cur1)
                spk4 = self.plif4(cur1)

                spk5 = self.plif5(self.fc2(spk4))
                spk_out_rec.append(spk5)
                
            elif self.base_name == 'nmnist':
                cur1 = self.fc1(combined)
                cur1 = self.bn1[step](cur1)
                spk3 = self.lif3(cur1)
                
                spk4, _ = self.lif4(self.fc2(spk3))
                spk_out_rec.append(spk4)
                
        return torch.stack(spk_out_rec)
    
class VFLNoSplitClientModel(nn.Module):
    """Client model of no-split vertical FL (snnTorch): every client classifies its own slice,
    Eq. (21)."""
    def __init__(self, base_model_name, input_slice_shape):
        super().__init__()
        self.base_name = base_model_name
        
        # convolutional layers
        self.features = VFLBottomModel(base_model_name)
        
        # size of their output for this slice
        with torch.no_grad():
            dummy = torch.zeros(1, 1, *input_slice_shape) # (T, B, C, H, W)
            out = self.features(dummy)
            flat_dim = out.shape[2] * out.shape[3] * out.shape[4]
            
        # classifier
        if base_model_name == 'cifar10dvs':
            self.fc1 = nn.Linear(flat_dim, 1024, bias=False)
            self.dropout1 = nn.Dropout(0.5)
            self.plif4 = PLIFNode(init_tau=2.0)
            self.fc2 = nn.Linear(1024, 10, bias=False)
            self.plif5 = PLIFNode(init_tau=2.0)
            
        elif base_model_name == 'nmnist':
            self.fc1 = nn.Linear(flat_dim, 128, bias=False)
            self.bn1 = snn.BatchNormTT1d(128, cfg.timesteps) 
            self.lif3 = snn.Leaky(beta=0.9, learn_beta=False, spike_grad=surrogate.atan(), init_hidden=True)
            self.fc2 = nn.Linear(128, 10, bias=False)
            self.lif4 = snn.Leaky(beta=0.9, learn_beta=False, spike_grad=surrogate.atan(), init_hidden=True, output=True)

    def forward(self, x):

        if self.base_name == 'cifar10dvs':
            self.plif4.reset(); self.plif5.reset()
        else:  # N-MNIST
            utils.reset(self)
        
        # features: (T, B, C, H, W)
        feat_stack = self.features(x)
        
        T = feat_stack.size(0)
        B = feat_stack.size(1)
        
        spk_out_rec = []
        for step in range(T):
            flat = feat_stack[step].reshape(B, -1)
            
            if self.base_name == 'cifar10dvs':
                x = self.fc1(flat)
                x = self.dropout1(x)
                spk4 = self.plif4(x)
                spk5 = self.plif5(self.fc2(spk4))
                spk_out_rec.append(spk5)
                
            elif self.base_name == 'nmnist':
                x = self.fc1(flat)
                x = self.bn1[step](x)
                spk3 = self.lif3(x)
                
                spk4, _ = self.lif4(self.fc2(spk3))
                spk_out_rec.append(spk4)
                
        return torch.stack(spk_out_rec)
    


class LavaVFLBottomModel(nn.Module):
    """Lava/SLAYER client model of split vertical FL, with the convolutional blocks of SlayerConvSNN."""
    # CUBA neuron parameters for N-MNIST
    NEURON_PARAMS_NMNIST = {
        "threshold": 1.0,
        "current_decay": 0.25,
        "voltage_decay": 0.03,
        "tau_grad": 0.03,
        "scale_grad": 3,
        "requires_grad": True,
    }
    # CUBA neuron parameters for CIFAR10-DVS
    NEURON_PARAMS_CIFAR = {
        "threshold": 1.0,
        "current_decay": 0.25,
        "voltage_decay": 0.03,
        "tau_grad": 0.03,
        "scale_grad": 3,
        "requires_grad": True,
    }

    def __init__(self, base_model_name):
        super().__init__()
        if slayer is None:
            raise ImportError("Lava not installed. Cannot use LavaVFLBottomModel.")

        self.base_model_name = base_model_name

        if base_model_name == 'nmnist' or base_model_name == 'shd' or base_model_name == 'gesture':
            neuron_params = LavaVFLBottomModel.NEURON_PARAMS_NMNIST
            self.blocks = nn.ModuleList([
                slayer.block.cuba.Conv(neuron_params, 2, 16, 5, padding=1, stride=2, **lava_block_kwargs()),
                slayer.block.cuba.Conv(neuron_params, 16, 32, 3, padding=1, stride=2, **lava_block_kwargs()),
                slayer.block.cuba.Conv(neuron_params, 32, 64, 3, padding=1, stride=1, **lava_block_kwargs())
            ])

        elif base_model_name == 'cifar10dvs':
            neuron_params = LavaVFLBottomModel.NEURON_PARAMS_CIFAR
            self.blocks = nn.ModuleList([
                slayer.block.cuba.Conv(neuron_params, 2, 64, 3, padding=1, **lava_block_kwargs()),
                slayer.block.cuba.Pool(neuron_params, 2, 2, **lava_block_kwargs()),
                slayer.block.cuba.Conv(neuron_params, 64, 128, 3, padding=1, **lava_block_kwargs()),
                slayer.block.cuba.Pool(neuron_params, 2, 2, **lava_block_kwargs()),
                slayer.block.cuba.Conv(neuron_params, 128, 256, 3, padding=1, **lava_block_kwargs()),
                slayer.block.cuba.Pool(neuron_params, 2, 2, **lava_block_kwargs())
            ])

    def forward(self, x):
        # (T, B, C, H, W) -> SLAYER layout (B, C, H, W, T)
        x_lava = x.permute(1, 2, 3, 4, 0)

        for block in self.blocks:
            x_lava = block(x_lava)

        # back to (T, B, C, H, W)
        return x_lava.permute(4, 0, 1, 2, 3)
    
class LavaVFLTopModel(torch.nn.Module):
    """Lava/SLAYER server model of split vertical FL. It is used for CIFAR10-DVS when all
    clients are Lava/SLAYER clients; with mixed clients the server keeps VFLTopModel."""
    NEURON_PARAMS = LavaVFLBottomModel.NEURON_PARAMS_CIFAR

    def __init__(self, base_model_name, input_dim):
        super().__init__()
        if slayer is None:
            raise ImportError("Lava not installed. Cannot use LavaVFLTopModel.")
        if base_model_name != 'cifar10dvs':
            raise NotImplementedError(
                f"LavaVFLTopModel currently supports only 'cifar10dvs'. Got '{base_model_name}'.")
        
        self.base_name = base_model_name
        np_ = LavaVFLTopModel.NEURON_PARAMS
        
        # same layer sizes as VFLTopModel for CIFAR10-DVS
        self.blocks = torch.nn.ModuleList([
            slayer.block.cuba.Dense(np_, input_dim, 1024, weight_norm=False, delay=False, **lava_block_kwargs()),
            slayer.block.cuba.Dense(np_, 1024, 10, weight_norm=False, delay=False, **lava_block_kwargs()),
        ])

    def forward(self, client_outputs):
        """client_outputs: one tensor (T, B, C, H, W) per client. Returns the output spikes (T, B, 10)."""
        # concatenate the client outputs along the channels
        if len(client_outputs) == 1:
            combined = client_outputs[0]
        else:
            combined = torch.cat(client_outputs, dim=2)
        
        # flatten to (T, B, features)
        T, B = combined.shape[0], combined.shape[1]
        combined = combined.reshape(T, B, -1)
        
        # SLAYER layout (B, features, T)
        x_lava = combined.permute(1, 2, 0)
        
        for block in self.blocks:
            x_lava = block(x_lava)
        
        # back to (T, B, 10)
        out = x_lava.permute(2, 0, 1)
        return out


class LavaVFLNoSplitClientModel(nn.Module):
    """Lava/SLAYER client model of no-split vertical FL (N-MNIST only): the convolutional
    blocks of LavaVFLBottomModel followed by two dense blocks."""
    def __init__(self, base_model_name, input_slice_shape):
        super().__init__()
        if slayer is None:
            raise ImportError("Lava not installed. Cannot use LavaVFLNoSplitClientModel.")
        if base_model_name != 'nmnist':
            raise NotImplementedError(
                f"LavaVFLNoSplitClientModel currently only supports 'nmnist', got '{base_model_name}'. "
                "Use snnTorch (VFLNoSplitClientModel) for other datasets."
            )

        self.base_model_name = base_model_name

        neuron_params = {
            "threshold": 1.0,
            "current_decay": 0.25,
            "voltage_decay": 0.03,
            "tau_grad": 0.03,
            "scale_grad": 3,
            "requires_grad": True
        }

        self.feature_blocks = nn.ModuleList([
            slayer.block.cuba.Conv(neuron_params, 2, 16, 5, padding=1, stride=2, **lava_block_kwargs()),
            slayer.block.cuba.Conv(neuron_params, 16, 32, 3, padding=1, stride=2, **lava_block_kwargs()),
            slayer.block.cuba.Conv(neuron_params, 32, 64, 3, padding=1, stride=1, **lava_block_kwargs())
        ])

        # size of the convolutional output for this slice (C, H, W_i)
        with torch.no_grad():
            T_dummy = 4  # any small T
            dummy = torch.zeros(1, *input_slice_shape, T_dummy)  # (B, C, H, W, T)
            x = dummy
            for block in self.feature_blocks:
                x = block(x)
            flat_dim = x.shape[1] * x.shape[2] * x.shape[3]

        # classifier: two dense blocks, output (B, 10, T)
        self.classifier_blocks = nn.ModuleList([
            slayer.block.cuba.Flatten(),
            slayer.block.cuba.Dense(neuron_params, flat_dim, 128, weight_norm=False, delay=False, **lava_block_kwargs()),
            slayer.block.cuba.Dense(neuron_params, 128, 10, weight_norm=False, delay=False, **lava_block_kwargs())
        ])

    def forward(self, x):
        # (T, B, C, H, W) -> (B, C, H, W, T)
        x_lava = x.permute(1, 2, 3, 4, 0)

        for block in self.feature_blocks:
            x_lava = block(x_lava)

        for block in self.classifier_blocks:
            x_lava = block(x_lava)

        # (B, 10, T) -> (T, B, 10)
        return x_lava.permute(2, 0, 1)
    

# User models (--model my_models.py:MyNet ...)
# The files given with --model hold the user's models, picked by class name or defined
# under the default names below; see USER_MODELS.md. The factory functions of this file
# (get_model, get_lava_model, new_vfl_bottom, ...) return them instead of the built-in
# models, so every FL mode trains the user's model.
#   SNNModel   snnTorch model       input (T, B, C, H, W)  -> output spikes (T, B, classes)
#   LavaModel  Lava/SLAYER model    input (B, C, H, W, T)  -> output spikes (B, classes, T)
#   ANNModel   ANN (ReLU or QCFS)   input (B, C, H, W)     -> output (B, classes)
#   Vertical FL (client i holds the slice of width W_i; all inputs and outputs are time-first):
#   VFLBottomModel      snnTorch client, split mode     (T, B, C, H, W_i) -> spikes (T, B, ...)
#   LavaVFLBottomModel  Lava/SLAYER client, split mode  (T, B, C, H, W_i) -> spikes (T, B, ...)
#   VFLTopModel         server, split mode              list of client outputs -> (T, B, classes)
#   VFLClientModel      snnTorch client, no-split mode  (T, B, C, H, W_i) -> spikes (T, B, classes)
#   STDP training:
#   build_stdp_network  function(training) returning a Brian 2 Network
# SNNModel, LavaModel and ANNModel are built without arguments (ANNModel may accept use_qcfs).
_USER = {'snn': None, 'lava': None, 'ann': None, 'vfl_bottom': None, 'vfl_lava_bottom': None, 'vfl_top': None, 'vfl_client': None, 'stdp': None}
_USER_NAMES = {'snn': 'SNNModel', 'lava': 'LavaModel', 'ann': 'ANNModel', 'vfl_bottom': 'VFLBottomModel', 'vfl_lava_bottom': 'LavaVFLBottomModel',
               'vfl_top': 'VFLTopModel', 'vfl_client': 'VFLClientModel', 'stdp': 'build_stdp_network'}

# Vertical FL networks of models.py and the model of the run each one is. They are built from the dataset
# name, so a run for which one of them is named with --model keeps its built-in model.
_OWN_VFL = {'VFLBottomModel': 'vfl_bottom', 'LavaVFLBottomModel': 'vfl_lava_bottom', 'VFLTopModel': 'vfl_top',
            'LavaVFLTopModel': 'vfl_top', 'VFLNoSplitClientModel': 'vfl_client'}
_BUILTIN = set()

def split_model_arg(arg):
    """Split one value of --model into the file and the classes picked from it:
         my_models.py                         the classes with the default names
         my_models.py:TestModel               the class TestModel
         my_models.py:NetA,NetB               two classes of the same file
         my_models.py:LavaModel=NetB          NetB, to be used as the Lava/SLAYER model
    Returns (file, [(default name or None, class name), ...])."""
    path, picks = arg, []
    i = arg.rfind(':')
    if i > 1 and not arg[i + 1:].startswith(('/', '\\')):   # the colon of a drive letter (C:\...) is not a separator
        path = arg[:i]
        for item in arg[i + 1:].split(','):
            if not item.strip(): continue
            role, _, name = item.rpartition('=')
            picks.append((role.strip() or None, name.strip()))
    return path, picks

# order in which models given by class name only are taken when their kind cannot be recognised
_ROLE_ORDER = ['snn', 'lava', 'ann', 'vfl_bottom', 'vfl_lava_bottom', 'vfl_top', 'vfl_client', 'stdp']
_FRAME_SHAPE = {'nmnist': (2, 34, 34), 'mnist': (2, 34, 34), 'cifar10dvs': (2, 48, 48), 'gesture': (2, 128, 128)}

def _uses_package(model, *packages):
    return any(type(m).__module__.split('.')[0] in packages for m in model.modules())

def _guess_kind(obj, need, dataset=None, num_clients=1):
    """Which of the model kinds in `need` a user class is, or None if it cannot be told.
    A Lava/SLAYER model is recognised by its SLAYER blocks, an snnTorch model by its spiking
    neurons and an ANN by having neither. In vertical FL the server model is the class that is
    built from the input size."""
    import inspect
    if not inspect.isclass(obj): return 'stdp' if 'stdp' in need and callable(obj) else None
    try:
        if set(need) & {'vfl_bottom', 'vfl_lava_bottom', 'vfl_top', 'vfl_client'}:
            required = [q.name for q in list(inspect.signature(obj.__init__).parameters.values())[1:]
                        if q.default is q.empty and q.kind in (q.POSITIONAL_ONLY, q.POSITIONAL_OR_KEYWORD)]
            if required and required[0] != 'slice_shape': kind = 'vfl_top'
            else:
                c, h, w = _FRAME_SHAPE.get(dataset, (2, 34, 34))
                m = _construct(obj, (c, h, max(1, w // max(1, num_clients))))
                kind = 'vfl_lava_bottom' if _uses_package(m, 'lava') else ('vfl_client' if 'vfl_client' in need else 'vfl_bottom')
        else:
            m = obj()
            if _uses_package(m, 'lava'): kind = 'lava'
            elif _uses_package(m, 'snntorch', 'sinabs') or any(isinstance(x, PLIFNode) for x in m.modules()): kind = 'snn'
            else: kind = 'ann'
    except Exception:
        return None
    return kind if kind in need else None

def load_user_models(entries, need=(), dataset=None, num_clients=1):
    """Load the files given with --model and register the user's models.
    entries: the values of --model (see split_model_arg); need: the model kinds of the run.
    Returns (descriptions of the registered models, note on how they were assigned)."""
    import importlib.util, inspect, os, sys
    if isinstance(entries, str): entries = [entries]
    kind_of = {name: kind for kind, name in _USER_NAMES.items()}
    own = sys.modules[__name__]   # models.py itself may be given, to name one of the networks of Spike-FL
    own_stdp = sys.modules.get('stdp')   # stdp.py as well, for its STDP network
    mods, chosen, by_name = {}, {}, []   # file -> module; kind -> (file, name, object); classes given by name only
    builtin = {}                         # kind -> vertical FL network of models.py or STDP network of stdp.py named for it
    own_top = 'LavaVFLTopModel' if (set(need) == {'vfl_lava_bottom', 'vfl_top'} and dataset == 'cifar10dvs') else 'VFLTopModel'
    for arg in entries:
        path, picks = split_model_arg(arg)
        if not os.path.isfile(path): raise FileNotFoundError(f"--model: file not found: {path}")
        if path not in mods:
            if os.path.samefile(path, __file__): mods[path] = own
            elif own_stdp is not None and os.path.samefile(path, own_stdp.__file__): mods[path] = own_stdp
            else:
                spec = importlib.util.spec_from_file_location('spikefl_user_models' if not mods else f'spikefl_user_models_{len(mods)}', path)
                mods[path] = importlib.util.module_from_spec(spec); spec.loader.exec_module(mods[path])
        if mods[path] is own and not picks:
            raise ValueError("--model: name the networks to take from models.py, for example models.py:NMNIST_Hetero_Net.")
        if mods[path] is own_stdp:   # the run keeps the STDP network of Spike-FL
            if any(name != 'build_stdp_network' for _, name in picks): raise ValueError("--model: the STDP network of stdp.py is build_stdp_network.")
            if 'stdp' not in need: raise ValueError("--model: build_stdp_network of stdp.py is used with --stdp.")
            builtin['stdp'] = 'build_stdp_network'; continue
        for role, name in picks:
            if not hasattr(mods[path], name): raise ValueError(f"--model: {path} does not define {name}.")
            if mods[path] is own and name.startswith(('VFL', 'LavaVFL')):
                kind = _OWN_VFL.get(name)
                if kind not in need: raise ValueError(f"--model: this mode does not use {name} of models.py.")
                if dataset not in ('nmnist', 'cifar10dvs'): raise ValueError(f"--model: {name} of models.py is built for nmnist and cifar10dvs.")
                if kind == 'vfl_top' and name != own_top: raise ValueError(f"--model: the server model of this run in models.py is {own_top}.")
                builtin[kind] = name; continue
            item = (path, name, getattr(mods[path], name))
            if role is None: by_name.append(item)
            elif role in kind_of: chosen[kind_of[role]] = item
            else: raise ValueError(f"--model: unknown name '{role}' in '{role}={name}'; use one of {', '.join(_USER_NAMES.values())}.")
    # classes given by name only: find out which model of the run each of them is
    note = ''
    if builtin.get('vfl_top') == 'LavaVFLTopModel' and 'vfl_lava_bottom' not in builtin:
        raise ValueError("--model: LavaVFLTopModel of models.py works with LavaVFLBottomModel of models.py only; give your own server model.")
    free = [k for k in _ROLE_ORDER if k in need and k not in chosen and k not in builtin]
    wanted = ', '.join(_USER_NAMES[k] for k in free)
    if len(by_name) > len(free):
        raise ValueError(f"--model: {len(by_name)} classes were given by name ({', '.join(n for _, n, _ in by_name)}), but this mode "
                         f"needs {len(free)} ({wanted}).")
    if by_name:
        if len(free) == 1: kinds = free
        else:
            state = torch.get_rng_state()
            kinds = [_guess_kind(obj, free, dataset, num_clients) for _, _, obj in by_name]
            torch.set_rng_state(state)
            if None in kinds or len(set(kinds)) < len(kinds):
                if len(by_name) < len(free):
                    raise ValueError(f"--model: this mode needs {wanted}; say which of them {by_name[0][1]} is: "
                                     f"{os.path.basename(by_name[0][0])}:<name>={by_name[0][1]}, with <name> one of {wanted}.")
                kinds = free; note = ' (assigned in the order given)'
        for kind, item in zip(kinds, by_name): chosen[kind] = item
    # the other models are taken by their default names
    found = []
    for kind, default in _USER_NAMES.items():
        if kind in builtin:
            _BUILTIN.add(kind)
            found.append((default if builtin[kind] == default else f"{default} = {builtin[kind]}") + (" (stdp.py)" if kind == 'stdp' else " (models.py)"))
            continue
        if kind in chosen: path, name, obj = chosen[kind]
        else:
            path = next((f for f, m in mods.items() if m is not own and m is not own_stdp and hasattr(m, default)), None)
            if path is None: continue
            name, obj = default, getattr(mods[path], default)
        if kind == 'stdp':
            if not callable(obj): raise TypeError(f"--model: {name} in {path} must be a function.")
        elif not (inspect.isclass(obj) and issubclass(obj, torch.nn.Module)):
            raise TypeError(f"--model: {name} in {path} must be a torch.nn.Module class.")
        _USER[kind] = obj
        found.append((default if name == default else f"{default} = {name}") + (f" ({os.path.basename(path)})" if len(mods) > 1 else ''))
    if not found: raise ValueError(f"--model: {', '.join(mods)} define{'s' if len(mods) == 1 else ''} none of {', '.join(_USER_NAMES.values())}.")
    return found, note

def user_kinds():
    return {k for k, v in _USER.items() if v is not None} | _BUILTIN

def builtin_kinds():
    """Models of the run for which the network of Spike-FL itself (models.py, stdp.py) was named."""
    return set(_BUILTIN)

def user_model_requirements(args):
    """Model kinds a run needs from the --model file: (set, None), or (None, error message)."""
    if args.stdp: return {'stdp'}, None
    if args.vertical:
        if args.vfl_no_split:
            if args.hetero or args.lava:
                return None, "--model: no-split vertical FL with Lava/SLAYER clients is not available with user models."
            return {'vfl_client'}, None
        if args.hetero: return {'vfl_bottom', 'vfl_lava_bottom', 'vfl_top'}, None
        if args.lava: return {'vfl_lava_bottom', 'vfl_top'}, None
        return {'vfl_bottom', 'vfl_top'}, None
    if args.hetero or args.async_hetero or args.hasync_hetero: return {'snn', 'lava'}, None
    if args.hetero2 or args.async_hetero2 or args.hasync_hetero2: return {'snn', 'ann'}, None
    if args.ANN: return ({'ann', 'snn'} if args.qcfs else {'ann'}), None   # QCFS weights are loaded into the SNN model
    if args.lava: return {'lava'}, None
    return {'snn'}, None

def _user_ann_takes_qcfs():
    import inspect
    return 'use_qcfs' in inspect.signature(_USER['ann'].__init__).parameters

def _new_user_ann(use_qcfs):
    m = _USER['ann'](use_qcfs=use_qcfs) if _user_ann_takes_qcfs() else _USER['ann']()
    if not hasattr(m, 'use_qcfs'): m.use_qcfs = any(isinstance(x, QCFS) for x in m.modules())
    return m

def user_ann_uses_qcfs(default):
    """Activation of the user's ANN: `default` if ANNModel accepts use_qcfs, else what the model contains."""
    return default if _user_ann_takes_qcfs() else bool(_new_user_ann(default).use_qcfs)

def get_lava_model(dataset_name):
    """Lava/SLAYER model of a run: the user's LavaModel if given, else the built-in model."""
    if _USER['lava'] is not None: return _USER['lava']()
    return SlayerDenseSNN() if dataset_name == 'shd' else SlayerConvSNN()

def new_lava_like(model):
    """A fresh Lava/SLAYER model of the same class as `model`."""
    return type(model)()

def lava_loss_rates(model):
    """Target spike rates (correct, incorrect) of the SLAYER spike-rate loss. A user model
    may set the class attributes true_rate / false_rate; the default is 0.8 / 0.2."""
    if isinstance(model, SlayerDenseSNN): return 0.25, 0.01
    return float(getattr(model, 'true_rate', 0.8)), float(getattr(model, 'false_rate', 0.2))

# vertical FL
def _construct(cls, *args):
    """Build a user model, passing `args` only if its constructor takes arguments."""
    import inspect
    n = len([p for p in list(inspect.signature(cls.__init__).parameters.values())[1:]
             if p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD)])
    return cls(*args[:n])

def new_vfl_bottom(dataset_name, slice_shape=None, lava=False):
    """Client model of split vertical FL. slice_shape: (C, H, W_i) of this client's slice."""
    kind = 'vfl_lava_bottom' if lava else 'vfl_bottom'
    if _USER[kind] is not None: return _construct(_USER[kind], tuple(slice_shape) if slice_shape is not None else None)
    return LavaVFLBottomModel(dataset_name) if lava else VFLBottomModel(dataset_name)

def new_vfl_client(dataset_name, slice_shape):
    """snnTorch client model of no-split vertical FL."""
    if _USER['vfl_client'] is not None: return _construct(_USER['vfl_client'], tuple(slice_shape))
    return VFLNoSplitClientModel(dataset_name, slice_shape)

def new_user_vfl_top(input_dim):
    """The user's server model of split vertical FL, or None if the built-in one is used."""
    return _USER['vfl_top'](input_dim) if _USER['vfl_top'] is not None else None

def check_user_vfl_models(sample, num_clients, need, dataset=None):
    """Build the user's vertical FL models for `num_clients` slices of a batch (B, T, C, H, W),
    run them once and check the output shapes. Returns the number of classes."""
    import utils as _fl_utils
    x = sample.permute(1, 0, 2, 3, 4); T, B = x.shape[0], x.shape[1]
    slices = _fl_utils.partition_data_vertical(x, num_clients, split_axis=4)
    def shape_of(s): return f"(T={T}, B={B}, {', '.join(map(str, s.shape[2:]))})"
    with torch.no_grad():
        if 'vfl_client' in need:
            n_cls = set()
            for i, s in enumerate(slices):
                out = new_vfl_client(dataset, s.shape[2:]).eval()(s)
                if not (torch.is_tensor(out) and out.dim() == 3 and out.shape[0] == T and out.shape[1] == B):
                    raise ValueError(f"VFLClientModel (client {i}): for an input of shape {shape_of(s)} the output must have shape "
                                     f"(T, B, classes); got {tuple(out.shape) if torch.is_tensor(out) else type(out).__name__}.")
                n_cls.add(out.shape[2])
            if len(n_cls) > 1: raise ValueError(f"VFLClientModel gives different numbers of classes for different slices: {sorted(n_cls)}.")
            return n_cls.pop()
        outs = []
        for i, s in enumerate(slices):
            lava = ('vfl_bottom' not in need) or ('vfl_lava_bottom' in need and i % 2 != 0)
            name = 'LavaVFLBottomModel' if lava else 'VFLBottomModel'
            out = new_vfl_bottom(dataset, s.shape[2:], lava=lava).eval()(s)
            if not (torch.is_tensor(out) and out.dim() >= 3 and out.shape[0] == T and out.shape[1] == B):
                raise ValueError(f"{name} (client {i}): for an input of shape {shape_of(s)} the output must be spikes of shape "
                                 f"(T, B, ...); got {tuple(out.shape) if torch.is_tensor(out) else type(out).__name__}.")
            outs.append(out)
        total = sum(o[0, 0].numel() for o in outs)
        top = new_user_vfl_top(total)
        if top is None:   # VFLTopModel of models.py was named
            import fl_core
            top = fl_core.build_vfl_top_model(dataset, total, 'vfl_lava_bottom' in need, 'vfl_bottom' not in need, 'cpu')[0]
        out = top.eval()(outs)
        if not (torch.is_tensor(out) and out.dim() == 3 and out.shape[0] == T and out.shape[1] == B):
            raise ValueError(f"VFLTopModel: for {len(outs)} client outputs with {total} features in total the output must have shape "
                             f"(T, B, classes); got {tuple(out.shape) if torch.is_tensor(out) else type(out).__name__}.")
        return out.shape[2]

# Optional training settings. A user model class may define
#   true_rate, false_rate                                   target rates of the loss (correct / incorrect class)
#   configure_optimizer(self, lr, weight_decay)             -> optimizer
#   configure_scheduler(self, optimizer, epochs, steps_per_epoch)
#                                                           -> scheduler (stepped every epoch) or (scheduler, 'batch')
# The built-in models define none of them, so their training is unchanged.
def user_loss_rates(model):
    """(true_rate, false_rate) if the model sets them, else None."""
    if hasattr(model, 'true_rate') and hasattr(model, 'false_rate'): return float(model.true_rate), float(model.false_rate)
    return None

def user_optimizer(model, lr, weight_decay, default):
    """The model's own optimizer if it defines configure_optimizer, else `default`."""
    return model.configure_optimizer(lr, weight_decay) if hasattr(model, 'configure_optimizer') else default

def user_scheduler(model, optimizer, epochs, steps_per_epoch):
    """(scheduler, stepped_per_batch) from the model's configure_scheduler."""
    s = model.configure_scheduler(optimizer, epochs, steps_per_epoch)
    if isinstance(s, (tuple, list)): return s[0], (len(s) > 1 and str(s[1]).lower() == 'batch')
    return s, False

def _first_pass(name, model, x):
    """Run a user model once. A failure is reported with the name of the model and the input shape."""
    try: return model(x)
    except Exception as e:
        raise ValueError(f"{name} (class {type(model).__name__}) could not process an input of shape {tuple(x.shape)}: {e}")

def check_user_models(sample, need, lava_input=False):
    """Build each user model the run needs, run it once on a small batch and check the output
    shape, so that a model that does not fit the data fails at start-up with a clear message.
    sample: (B, T, C, H, W) frames as produced by utils.pad_collate, or (B, C, H, W) images.
    lava_input: the batch is already in the Lava/SLAYER layout (B, ..., T), as for SHD.
    Returns the number of classes."""
    classes = {}
    if lava_input:
        with torch.no_grad(): out = _first_pass('LavaModel', get_lava_model(None).eval(), sample)
        if not (torch.is_tensor(out) and out.dim() >= 3 and out.shape[0] == sample.shape[0] and out.shape[-1] == sample.shape[-1]
                and out[0, :, ..., 0].numel() == out.shape[1]):
            raise ValueError(f"LavaModel: for an input of shape {tuple(sample.shape)} (B, ..., T) the output must be the output-layer "
                             f"spikes of shape (B, classes, T); got {tuple(out.shape) if torch.is_tensor(out) else type(out).__name__}.")
        return out.shape[1]
    frames = sample if sample.dim() == 5 else None
    B = sample.shape[0]; T = sample.shape[1] if frames is not None else None
    with torch.no_grad():
        if 'snn' in need and frames is not None:
            m = get_model(None).eval(); out = _first_pass('SNNModel', m, frames.permute(1, 0, 2, 3, 4))
            if not (torch.is_tensor(out) and out.dim() == 3 and out.shape[0] == T and out.shape[1] == B):
                raise ValueError(f"SNNModel: for an input of shape (T={T}, B={B}, {', '.join(map(str, frames.shape[2:]))}) the output must be the "
                                 f"output-layer spikes of shape (T, B, classes); got {tuple(out.shape) if torch.is_tensor(out) else type(out).__name__}.")
            classes['SNNModel'] = out.shape[2]
        if 'lava' in need and frames is not None:
            m = get_lava_model(None).eval(); out = _first_pass('LavaModel', m, frames.permute(0, 2, 3, 4, 1))
            if not (torch.is_tensor(out) and out.dim() >= 3 and out.shape[0] == B and out.shape[-1] == T and out[0, :, ..., 0].numel() == out.shape[1]):
                raise ValueError(f"LavaModel: for an input of shape (B={B}, {', '.join(map(str, frames.shape[2:]))}, T={T}) the output must be the "
                                 f"output-layer spikes of shape (B, classes, T); got {tuple(out.shape) if torch.is_tensor(out) else type(out).__name__}.")
            classes['LavaModel'] = out.shape[1]
        if 'ann' in need:
            x = frames.sum(dim=1) / float(cfg.timesteps) if frames is not None else sample
            m = get_model(None, ann=True).eval(); out = _first_pass('ANNModel', m, x)
            if not (torch.is_tensor(out) and out.dim() == 2 and out.shape[0] == B):
                raise ValueError(f"ANNModel: for an input of shape (B={B}, {', '.join(map(str, x.shape[1:]))}) the output must have shape "
                                 f"(B, classes); got {tuple(out.shape) if torch.is_tensor(out) else type(out).__name__}.")
            classes['ANNModel'] = out.shape[1]
    if len(set(classes.values())) > 1:
        raise ValueError(f"The user models have different numbers of output classes: {classes}.")
    if {'snn', 'ann'} <= set(need):
        # The ANN and the snnTorch model exchange weights by layer name.
        snn_w = {k: tuple(v.shape) for k, v in get_model(None).state_dict().items()}
        ann_w = {f"{n}.{p}": tuple(getattr(mod, p).shape) for n, mod in get_model(None, ann=True).named_modules()
                 if isinstance(mod, (nn.Conv2d, nn.Linear)) for p in ('weight', 'bias') if getattr(mod, p) is not None}
        bad = [f"{k} {s}" for k, s in ann_w.items() if snn_w.get(k) != s]
        if bad or not ann_w:
            snn_l = [f"{n}.weight {tuple(mod.weight.shape)}" for n, mod in get_model(None).named_modules() if isinstance(mod, (nn.Conv2d, nn.Linear))]
            raise ValueError("ANNModel and SNNModel must use the same names and shapes for their Conv2d / Linear layers "
                             "(copy the SNNModel and replace the spiking neurons by ReLU or QCFS activations).\n"
                             f"    ANNModel layers without a counterpart in SNNModel: {bad}\n    SNNModel layers: {snn_l}")
    return next(iter(classes.values())) if classes else None

def get_model(dataset_name, hetero=False, ann=False, hetero_ann=False):
    # Model of a run: the user's model if --model is given, otherwise the model of the dataset.
    if hetero_ann:
        if _USER['ann'] is not None: return _new_user_ann(cfg.hetero2_qcfs)
        return NMNIST_Hetero_ANN(use_qcfs=cfg.hetero2_qcfs)
    if ann:
        if _USER['ann'] is not None: return _new_user_ann(cfg.ann_qcfs)
        return NMNIST_Hetero_ANN(use_qcfs=cfg.ann_qcfs)   # --ANN: ReLU for Sinabs (default), QCFS with --qcfs
    if _USER['snn'] is not None: return _USER['snn']()
    if dataset_name == 'nmnist': return NMNIST_Hetero_Net()
    elif dataset_name == 'gesture': return Gesture_CSNN()
    elif dataset_name == 'cifar10dvs': return CIFAR10_PLIF_Net()
    elif dataset_name == 'shd': return SlayerDenseSNN()
    else: raise ValueError(f"Unknown dataset: {dataset_name}")