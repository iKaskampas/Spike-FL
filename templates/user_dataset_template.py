# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Template for your own dataset in Spike-FL.
#
#   python main.py --dataset user_dataset_template.py --model user_dataset_template.py:DigitNet
#
# The file given with --dataset defines load_dataset(data_path, timesteps), which returns
# the training set and the test set. Each is a torch Dataset whose samples are
# (frames, label):
#
#   frames   float tensor (T, C, H, W), one frame per time step
#   label    integer class
#
# An attribute `targets` with all labels makes the data partitioning fast. Spike-FL splits
# the training set among the clients (--iid / --non_iid) and tests on the test set. The
# models come from --model and must fit the frames: an snnTorch model receives
# (T, B, C, H, W), a Lava/SLAYER model (B, C, H, W, T) and an ANN the frames summed over
# time, (B, C, H, W). Another function name is given as --dataset my_data.py:my_function.
#
# This example presents the MNIST digits as Poisson spike trains of 1x28x28 frames.

import torch
import torch.nn as nn
import torchvision
import snntorch as snn
from snntorch import surrogate, utils as snn_utils
from torch.utils.data import Dataset


class RateCodedMNIST(Dataset):
    """MNIST digits as spike frames (T, 1, 28, 28): a pixel fires with a probability equal to its intensity."""
    def __init__(self, root, train, timesteps):
        self.base = torchvision.datasets.MNIST(root=root, train=train, download=True)
        self.targets = [int(y) for y in self.base.targets]
        self.timesteps = timesteps

    def __len__(self):
        return len(self.base)

    def __getitem__(self, index):
        image, label = self.base[index]
        p = torchvision.transforms.functional.to_tensor(image)        # (1, 28, 28), values in [0, 1]
        g = torch.Generator().manual_seed(index)                      # the same spikes every time the sample is read
        frames = (torch.rand((self.timesteps, *p.shape), generator=g) < p).float()
        return frames, int(label)


def load_dataset(data_path, timesteps):
    return RateCodedMNIST(data_path, True, timesteps), RateCodedMNIST(data_path, False, timesteps)


class DigitNet(nn.Module):
    """A small snnTorch model for the frames above."""
    def __init__(self):
        super().__init__()
        grad = surrogate.atan()
        self.conv1 = nn.Conv2d(1, 8, 5, stride=2, bias=False)
        self.lif1 = snn.Leaky(beta=0.9, spike_grad=grad, init_hidden=True)
        self.fc1 = nn.Linear(8 * 12 * 12, 10, bias=False)
        self.lif2 = snn.Leaky(beta=0.9, spike_grad=grad, init_hidden=True, output=True)

    def forward(self, x):                       # x: (T, B, 1, 28, 28)
        snn_utils.reset(self)
        out = []
        for t in range(x.shape[0]):
            s = self.lif1(self.conv1(x[t]))
            spk, _ = self.lif2(self.fc1(s.flatten(1)))
            out.append(spk)
        return torch.stack(out)                 # output spikes (T, B, 10)
