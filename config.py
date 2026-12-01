# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Default settings of Spike-FL. They can be changed from the command line,
# see Table III of the paper.
class Config:
    def __init__(self):
        # basic FL (Section III-B)
        self.num_clients = 100              # N
        self.clients_per_round = 10         # P
        self.federated_rounds = 100        # R (R_g in hierarchical FL)
        self.local_epochs = 5              # E

        # hierarchical FL (Section III-C)
        self.num_edge_servers = 3          # N_e
        self.edge_rounds = 8               # R_e, edge rounds per global round
        self.edge_client_fraction = 0.1    # rho, fraction of the clients of an edge server selected per edge round
        
        # data
        self.timesteps = 16                # T (SHD uses 1000 unless --timesteps is given)
        self.batch_size = 32               # mini-batch size
        self.iid = False                   # False: Dirichlet non-IID partitioning (Section III-A)
        self.dirichlet_alpha = 0.5         # alpha of the Dirichlet distribution
        self.num_workers = 4
        self.data_path = "data/" # dataset directory
        # True: clients send the delta update of Eq. (4). False: they send their model.
        self.use_delta = True

        # Heterogeneous FL with snnTorch and ANN-to-SNN clients (--hetero2, Section III-D).
        # True : SNN-domain aggregation, the ANN clients use QCFS activations.
        # False: ANN-domain aggregation, ReLU ANN clients whose updates are scaled by 2/T.
        self.hetero2_qcfs = True
        self.qcfs_levels = self.timesteps   # number of QCFS levels, equal to T
        self.ann_qcfs = False   # set by --ANN --qcfs
        # Lava/SLAYER blocks. With both options False the blocks keep floating-point weights and add
        # no delay, so that they compute the same synaptic input as snnTorch from the same weights.
        # --lava_defaults sets both to True (8-bit weights, one-step delay per block).
        self.lava_quantize_weights = False
        self.lava_delay_shift = False
        # gradient-norm clipping of the Lava/SLAYER clients, 0 = off (--lava_clip)
        self.lava_clip_norm = 0.0

        self.seed = 42

        # asynchronous FL (Section III-E)
        self.async_kappa = 0.5              # gamma in Eq. (13)
        self.async_batch_size = 5           # B, number of client updates per round
        self.min_train_time = 1             # the training duration of a client is drawn
        self.max_train_time = 5             # between these two values
cfg = Config()