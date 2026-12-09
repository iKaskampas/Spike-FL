# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Template for your own models in Spike-FL.
#
#   python main.py --dataset nmnist --model user_models_template.py               (snnTorch)
#   python main.py --dataset nmnist --model user_models_template.py --lava        (Lava/SLAYER)
#   python main.py --dataset nmnist --model user_models_template.py --ANN         (ANN-to-SNN, Sinabs)
#   python main.py --dataset nmnist --model user_models_template.py --hetero      (snnTorch + Lava/SLAYER)
#   python main.py --dataset nmnist --model user_models_template.py --hetero2     (snnTorch + ANN-to-SNN)
#   python main.py --dataset nmnist --model user_models_template.py --vfl_split   (vertical FL)
#
# Copy this file and change the layers. Keep the class names, or give the names of your
# classes after the file name, e.g. --model my_models.py:MyNet or, with --hetero,
# --model my_models.py:MyNet,MyLavaNet (see USER_MODELS.md). The models of a run may also
# come from different files. Define only the classes the run needs:
#
#   class               used for                 input                 output
#   ------------------  -----------------------  --------------------  -----------------------------
#   SNNModel            snnTorch clients         (T, B, C, H, W)       output spikes (T, B, classes)
#   LavaModel           Lava/SLAYER clients      (B, C, H, W, T)       output spikes (B, classes, T)
#   ANNModel            ANN-to-SNN clients       (B, C, H, W)          (B, classes)
#   VFLBottomModel      vertical FL client       (T, B, C, H, W_i)     spikes (T, B, ...)
#   LavaVFLBottomModel  vertical FL Lava client  (T, B, C, H, W_i)     spikes (T, B, ...)
#   VFLTopModel         vertical FL server       list of client outputs  output spikes (T, B, classes)
#   VFLClientModel      vertical FL, no split    (T, B, C, H, W_i)     output spikes (T, B, classes)
#
#   T: time steps, B: batch size. C, H, W of one frame: N-MNIST 2x34x34,
#   IBM DVS Gesture 2x128x128, CIFAR10-DVS 2x48x48. In vertical FL, client i holds a
#   vertical slice of width W_i.
#   For STDP training with Brian 2 see user_stdp_template.py.
#
# At start-up Spike-FL runs each model on one batch and stops with a message if an
# output shape is wrong.
#
# Heterogeneous FL (Section III-D of the paper) needs matching models:
#   --hetero   SNNModel and LavaModel must have the same synaptic layers (Conv2d / Linear
#              <-> SLAYER Conv / Dense) in the same order, without bias. Spike-FL pairs
#              them in order and prints the mapping. Layer names are free.
#   --hetero2  ANNModel and SNNModel must use the same names for their Conv2d / Linear
#              layers: copy the SNNModel and replace the neurons by activations.
#
# Training settings. By default a model is trained with the settings of the dataset
# (Table V of the paper); --lr and --weight_decay change the learning rate and the weight
# decay. SNNModel, LavaModel and ANNModel may also define (all optional, see SNNModel):
#   true_rate, false_rate                                   target rates of the loss
#   configure_optimizer(self, lr, weight_decay)             the optimizer
#   configure_scheduler(self, optimizer, epochs, steps_per_epoch)   (SNNModel only) the scheduler
import torch
import torch.nn as nn
import snntorch as snn
from snntorch import surrogate
from snntorch import utils as snn_utils

from config import cfg
from models import QCFS, lava_block_kwargs, slayer   # slayer is None if lava-dl is not installed


# snnTorch model
class SNNModel(nn.Module):
    def __init__(self):
        super().__init__()
        sg = surrogate.atan()
        self.conv1 = nn.Conv2d(2, 12, kernel_size=5, stride=2, padding=2, bias=False)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=sg, init_hidden=True)
        self.conv2 = nn.Conv2d(12, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=sg, init_hidden=True)
        self.fc1 = nn.Linear(32 * 9 * 9, 128, bias=False)
        self.lif3 = snn.Leaky(beta=0.9, spike_grad=sg, init_hidden=True)
        self.fc2 = nn.Linear(128, 10, bias=False)
        self.lif4 = snn.Leaky(beta=0.9, spike_grad=sg, init_hidden=True, output=True)

    # Optional training settings; delete the "#" to use them.
    # true_rate, false_rate = 0.8, 0.2          # target rates of the spike-count loss (correct / incorrect class)
    #
    # def configure_optimizer(self, lr, weight_decay):          # lr, weight_decay: dataset defaults or --lr / --weight_decay
    #     return torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
    #
    # def configure_scheduler(self, optimizer, epochs, steps_per_epoch):   # called at every local training
    #     return torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)          # stepped every epoch
    #     # return torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=0.1, epochs=epochs,
    #     #                                            steps_per_epoch=steps_per_epoch), 'batch'  # stepped every batch

    def forward(self, x):                       # x: (T, B, 2, 34, 34)
        snn_utils.reset(self)                   # reset the membrane potentials for every batch
        out = []
        for t in range(x.size(0)):
            s = self.lif1(self.conv1(x[t]))
            s = self.lif2(self.conv2(s))
            s = self.lif3(self.fc1(s.flatten(1)))
            s, _ = self.lif4(self.fc2(s))
            out.append(s)
        return torch.stack(out)                 # (T, B, 10)


# Lava/SLAYER model with the same synaptic layers as SNNModel
class LavaModel(nn.Module):
    # Optional: target spike rates of the SLAYER spike-rate loss (default 0.8 / 0.2).
    true_rate, false_rate = 0.8, 0.2

    def __init__(self):
        super().__init__()
        if slayer is None: raise ImportError("lava-dl is not installed.")
        neuron = {"threshold": 1.0, "current_decay": 0.25, "voltage_decay": 0.03,
                  "tau_grad": 0.03, "scale_grad": 3, "requires_grad": False}
        # lava_block_kwargs(): no weight quantization and no extra one-step delay per block,
        # unless the run uses --lava_defaults. Keep weight_norm=False so the weights can be exchanged.
        kw = dict(weight_norm=False, delay=False, **lava_block_kwargs())
        self.blocks = nn.ModuleList([
            slayer.block.cuba.Conv(neuron, 2, 12, 5, stride=2, padding=2, **kw),
            slayer.block.cuba.Conv(neuron, 12, 32, 3, stride=2, padding=1, **kw),
            slayer.block.cuba.Flatten(),
            slayer.block.cuba.Dense(neuron, 32 * 9 * 9, 128, **kw),
            slayer.block.cuba.Dense(neuron, 128, 10, **kw),
        ])

    def forward(self, x):                       # x: (B, 2, 34, 34, T)
        for block in self.blocks: x = block(x)
        return x                                # (B, 10, T)


# ANN with the same layer names as SNNModel (ANN-to-SNN conversion)
class ANNModel(nn.Module):
    # use_qcfs is optional. If the constructor has it, Spike-FL chooses the activation
    # (ReLU for Sinabs conversion, QCFS with --qcfs and in --hetero2). Without it, the
    # activations found in the model decide.
    # Use nn.ReLU() modules, not torch.relu(): Sinabs replaces the modules by spiking neurons.
    def __init__(self, use_qcfs=False):
        super().__init__()
        act = (lambda: QCFS(theta=1.0, L=cfg.qcfs_levels)) if use_qcfs else nn.ReLU
        self.conv1 = nn.Conv2d(2, 12, kernel_size=5, stride=2, padding=2, bias=False); self.act1 = act()
        self.conv2 = nn.Conv2d(12, 32, kernel_size=3, stride=2, padding=1, bias=False); self.act2 = act()
        self.fc1 = nn.Linear(32 * 9 * 9, 128, bias=False); self.act3 = act()
        self.fc2 = nn.Linear(128, 10, bias=False)

    def forward(self, x):                       # x: (B, 2, 34, 34)
        x = self.act1(self.conv1(x))
        x = self.act2(self.conv2(x))
        x = self.act3(self.fc1(x.flatten(1)))
        return self.fc2(x)                      # (B, 10)


# Vertical FL (--vfl_split, --vfl_no_split, Section III-F): every client holds a vertical slice of the frames
class VFLBottomModel(nn.Module):
    """Client model of split vertical FL (snnTorch). It is convolutional, so the same class
    serves slices of any width. The constructor may also take the slice shape (C, H, W_i):
    def __init__(self, slice_shape)."""
    def __init__(self):
        super().__init__()
        sg = surrogate.atan()
        self.conv1 = nn.Conv2d(2, 8, kernel_size=3, padding=1, bias=False)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=sg, init_hidden=True)
        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1, bias=False)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=sg, init_hidden=True)
        self.pool = nn.MaxPool2d(2, ceil_mode=True)

    def forward(self, x):                       # x: (T, B, 2, 34, W_i)
        snn_utils.reset(self)
        out = []
        for t in range(x.size(0)):
            s = self.pool(self.lif1(self.conv1(x[t])))
            s = self.pool(self.lif2(self.conv2(s)))
            out.append(s)
        return torch.stack(out)                 # spikes (T, B, 16, 9, ceil(W_i / 4)), sent to the server


class LavaVFLBottomModel(nn.Module):
    """Lava/SLAYER client of split vertical FL (--vfl_split --hetero: every second client;
    --vfl_split --lava: all clients). Same input and output layout as VFLBottomModel."""
    def __init__(self):
        super().__init__()
        if slayer is None: raise ImportError("lava-dl is not installed.")
        neuron = {"threshold": 1.0, "current_decay": 0.25, "voltage_decay": 0.03,
                  "tau_grad": 0.03, "scale_grad": 3, "requires_grad": True}
        self.blocks = nn.ModuleList([
            slayer.block.cuba.Conv(neuron, 2, 8, 3, stride=2, padding=1, **lava_block_kwargs()),
            slayer.block.cuba.Conv(neuron, 8, 16, 3, stride=2, padding=1, **lava_block_kwargs()),
        ])

    def forward(self, x):                       # x: (T, B, 2, 34, W_i)
        x = x.permute(1, 2, 3, 4, 0)            # SLAYER layout (B, C, H, W, T)
        for block in self.blocks: x = block(x)
        return x.permute(4, 0, 1, 2, 3)         # back to (T, B, ...)


class VFLTopModel(nn.Module):
    """Server model of split vertical FL. input_dim: number of features of all clients together."""
    def __init__(self, input_dim):
        super().__init__()
        sg = surrogate.atan()
        self.fc1 = nn.Linear(input_dim, 128, bias=False)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=sg, init_hidden=True)
        self.fc2 = nn.Linear(128, 10, bias=False)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=sg, init_hidden=True, output=True)

    def forward(self, client_outputs):          # list with one tensor (T, B, ...) per client
        snn_utils.reset(self)
        out = []
        for t in range(client_outputs[0].size(0)):
            features = torch.cat([o[t].flatten(1) for o in client_outputs], dim=1)
            s = self.lif1(self.fc1(features))
            s, _ = self.lif2(self.fc2(s))
            out.append(s)
        return torch.stack(out)                 # (T, B, 10)


class VFLClientModel(nn.Module):
    """Client model of no-split vertical FL (--vfl_no_split): every client
    classifies its own slice and the server sums the outputs. slice_shape: (C, H, W_i)."""
    def __init__(self, slice_shape):
        super().__init__()
        self.features = VFLBottomModel()
        with torch.no_grad():
            n = self.features(torch.zeros(1, 1, *slice_shape))[0, 0].numel()
        self.fc = nn.Linear(n, 10, bias=False)
        self.lif = snn.Leaky(beta=0.9, spike_grad=surrogate.atan(), init_hidden=True, output=True)

    def forward(self, x):                       # x: (T, B, 2, 34, W_i)
        f = self.features(x)
        snn_utils.reset(self.lif)
        out = []
        for t in range(f.size(0)):
            s, _ = self.lif(self.fc(f[t].flatten(1)))
            out.append(s)
        return torch.stack(out)                 # (T, B, 10)
