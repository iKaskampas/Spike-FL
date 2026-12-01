# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Basic FL with STDP training in Brian 2 (--stdp, Section VI-C of the paper).
# The network is that of Fig. 6e. The clients send the updates of the input weights and of
# the thresholds of the excitatory neurons, and the server averages them with FedAvg.
from brian2 import *
from collections import defaultdict
from pathlib import Path
from progressbar import progressbar
from random import randrange, seed as rseed
import random
from struct import unpack
import numpy as np
import csv
import gzip
import json
import os
import sys
from datetime import datetime
from config import cfg
# constants
MODE = 'observe'

N_TRAIN = 50_000
N_OBSERVE = 10_000
N_TEST = 10_000
SEED = 42

N_SAVE_POINTS = 100
N_INP = 784
N_NEURONS = 400
V_EXC_REST = -65 * mV
V_INH_REST = -60 * mV
INTENSITY = 2
W_EXC_INH = 10.4
W_INH_EXC = 17.0
DATA_PATH = Path("Trained/stdp_logs")
def save_npy(arr, path):
    arr = np.array(arr)
    print('%-9s %-15s => %-30s' % ('Saving', arr.shape, path))
    np.save(path, arr)

def load_npy(path):
    arr = np.load(path)
    print('%-9s %-30s => %-15s' % ('Loading', path, arr.shape))
    return arr

def _read_idx(path):
    """Read one raw MNIST idx file (plain or .gz) and return its bytes after the header."""
    path = Path(path)
    if not path.exists() and Path(str(path) + '.gz').exists(): path = Path(str(path) + '.gz')
    opener = gzip.open if path.suffix == '.gz' else open
    with opener(path, 'rb') as f: return f.read()

def read_mnist(training):
    """MNIST as (x, y): x has shape (N, 784) with the pixel values divided by 8, y holds the labels.
    If cfg.mnist_idx_dir is set, the raw idx files are read from that folder; otherwise
    torchvision loads MNIST from cfg.data_path. Both give the same images in the same order."""
    idx_dir = getattr(cfg, 'mnist_idx_dir', None)
    if idx_dir:
        tag = 'train' if training else 't10k'
        img = _read_idx(Path(idx_dir) / f'{tag}-images-idx3-ubyte')
        lab = _read_idx(Path(idx_dir) / f'{tag}-labels-idx1-ubyte')
        n_images = unpack('>I', img[4:8])[0]
        x = np.frombuffer(img, dtype=np.uint8, offset=16).reshape(n_images, -1) / 8.0
        y = np.frombuffer(lab, dtype=np.uint8, offset=8).astype(np.int64)
        if training: print(f"[INFO] MNIST dataset: {n_images} images, 28x28 pixels each.")
        return x, y

    import torchvision   # imported here so that the standalone runner does not need PyTorch
    path = Path(cfg.data_path)
    dataset = torchvision.datasets.MNIST(root=path, train=training, download=True)
    if training:
        print(f"[INFO] MNIST dataset: {len(dataset)} images, 28x28 pixels each.")
    # flatten to (N, 784) and divide the pixel values by 8
    x = dataset.data.numpy().reshape(len(dataset), -1) / 8.0
    y = dataset.targets.numpy()
    return x, y

# The user's own network builder (build_stdp_network in the file given with --model), or None
# for the network of the paper below. See user_stdp_template.py. A user builder must follow:
#   build_stdp_network(training) -> brian2.Network containing objects with these names:
#     'inp'      PoissonGroup with one input per pixel (784 for MNIST); Spike-FL sets its rates
#     'exc'      NeuronGroup of the excitatory neurons, with a variable `theta` (volt)
#     'inp_exc'  Synapses from 'inp' to 'exc', fully connected, with a variable `w`
#     'sp_exc'   SpikeMonitor of 'exc'
#   training=True : plastic network, as used by the clients (STDP and adapting theta)
#   training=False: fixed network for labelling and testing; Spike-FL loads the global
#                   weights `w` and thresholds `theta` into it after it is built.
USER_BUILD = None

def build_network(training):
    """Network of a client (training=True) or of the labelling / test phase (training=False)."""
    global N_NEURONS, N_INP
    if USER_BUILD is None: return build_stdp_network(training)
    net = USER_BUILD(training)
    for name in ('inp', 'exc', 'inp_exc', 'sp_exc'):
        try: net[name]
        except KeyError: raise ValueError(f"build_stdp_network: the network has no object named '{name}'.")
    N_NEURONS, N_INP = len(net['exc']), len(net['inp'])
    if len(net['inp_exc'].w) != N_INP * N_NEURONS:
        raise ValueError(f"build_stdp_network: 'inp_exc' must connect every input to every excitatory neuron "
                         f"({N_INP} x {N_NEURONS} synapses); it has {len(net['inp_exc'].w)}.")
    if not training:
        set_parameters(net, load_npy(DATA_PATH / 'weights.npy'), load_npy(DATA_PATH / 'theta.npy'))
    return net

# STDP network of Spike-FL (Fig. 6e). A run takes it by default; --model stdp.py:build_stdp_network names it.
def build_stdp_network(training):
    eqs = '''
    dv/dt = (v_rest - v + i_exc + i_inh) / tau_mem  : volt (unless refractory)
    i_exc = ge * -v                         : volt
    i_inh = gi * (v_inh_base - v)           : volt
    dge/dt = -ge/(1 * ms)                   : 1
    dgi/dt = -gi/(2 * ms)                   : 1
    dtimer/dt = 0.1                         : second
    '''
    reset = 'v = %r; timer = 0 * ms' % V_EXC_REST
    if training:
        exc_eqs = eqs + '''
        dtheta/dt = -theta / (1e7 * ms)         : volt
        '''
        arr_theta = np.ones(N_NEURONS) * 20 * mV
        reset += '; theta += 0.05 * mV'
    else:
        exc_eqs = eqs + '''
        theta                                   : volt
        '''
        arr_theta = load_npy(DATA_PATH / 'theta.npy') * volt
    exc_eqs = Equations(exc_eqs,
                        tau_mem = 100 * ms,
                        v_rest = V_EXC_REST,
                        v_inh_base = -100 * mV)
    ng_exc = NeuronGroup(
        N_NEURONS, exc_eqs,
        threshold = 'v > (theta - 72 * mV) and (timer > 5 * ms)',
        refractory = 5 * ms,
        reset = reset,
        method = 'euler',
        name = 'exc')
    ng_exc.v = V_EXC_REST - 40 * mV
    ng_exc.theta = arr_theta

    inh_eqs = Equations(eqs,
                        tau_mem = 10 * ms,
                        v_rest = V_INH_REST,
                        v_inh_base = -85 * mV)
    ng_inh = NeuronGroup(N_NEURONS, inh_eqs,
                         threshold = 'v > -40 * mV',
                         refractory = 2 * ms,
                         reset = 'v = -45 * mV',
                         method = 'euler',
                         name = 'inh')
    ng_inh.v = V_INH_REST - 40 * mV

    syns_exc_inh = Synapses(ng_exc, ng_inh,
                            model = 'w : 1',
                            on_pre = 'ge_post += w')
    syns_exc_inh.connect(j = 'i')
    syns_exc_inh.w = W_EXC_INH

    syns_inh_exc = Synapses(ng_inh, ng_exc,
                            model = 'w : 1',
                            on_pre = 'gi_post += w')
    syns_inh_exc.connect(True)

    weights = (-np.identity(N_NEURONS) + 1) * W_INH_EXC
    syns_inh_exc.w = weights.reshape(-1)

    pg_inp = PoissonGroup(N_INP, 0 * Hz, name = 'inp')

    # input synapses, plastic during training
    model = 'w : 1'
    on_post = ''
    on_pre = 'ge_post += w'
    if training:
        # Triplet STDP rule of Eq. (24): depression at a presynaptic spike, potentiation at a
        # postsynaptic spike. The weights stay in [0, 1].
        on_pre += '; pre = 1.; w = clip(w - 0.0001 * post1, 0, 1.0)'
        on_post += 'post2bef = post2; w = clip(w + 0.01 * pre * post2bef, 0, 1.0); post1 = 1.; post2 = 1.'
        model += '''
        post2bef                        : 1
        dpre/dt   = -pre/(20 * ms)      : 1 (event-driven)
        dpost1/dt = -post1/(20 * ms)    : 1 (event-driven)
        dpost2/dt = -post2/(40 * ms)    : 1 (event-driven)
        '''
        weights = (np.random.random(N_INP * N_NEURONS) + 0.01) * 0.3
    else:
        weights = load_npy(DATA_PATH / 'weights.npy')

    syns_inp_exc = Synapses(
        pg_inp, ng_exc,
        model = model,
        on_pre = on_pre,
        on_post = on_post,
        name = 'inp_exc'
    )
    syns_inp_exc.connect(True)
    syns_inp_exc.delay = 'rand() * 10 * ms'
    syns_inp_exc.w = weights

    exc_mon = SpikeMonitor(ng_exc, name = 'sp_exc')
    net = Network([pg_inp, ng_exc, ng_inh,
                   syns_inp_exc, syns_exc_inh, syns_inh_exc,
                   exc_mon])
    net.run(0 * ms)
    return net

def show_sample(net, sample, intensity, recursion_depth=0):
    """Present one image for 350 ms, followed by 150 ms of rest, and return the spike counts of
    the excitatory neurons. If they emit fewer than 5 spikes, the image is presented again
    with a higher input rate (at most 5 times)."""
    if recursion_depth > 5:
        return np.zeros(N_NEURONS)

    exc_mon = net['sp_exc']
    prev = exc_mon.count[:]

    # Poisson input rates: pixel value x intensity (Hz)
    net['inp'].rates = sample * intensity * Hz

    net.run(350 * ms)
    # spikes emitted during the rest are not counted
    next = exc_mon.count[:]
    net['inp'].rates = 0 * Hz
    net.run(150 * ms)
    pat = next - prev
    cnt = np.sum(pat)

    # too few spikes: present the image again with a higher intensity
    if cnt < 5:
        return show_sample(net, sample, intensity + 1, recursion_depth + 1)
    return pat

def predict(groups, rates):
    """Predicted class: the one whose neurons have the highest mean firing rate."""
    avgs = []
    for grp in groups:
        if len(grp) == 0:
            avgs.append(0.0)
        else:
            avgs.append(rates[grp].mean())
    return np.argmax(avgs)

def normalize_plastic_weights(syns):
    conns = np.reshape(syns.w, (N_INP, N_NEURONS))
    col_sums = np.sum(conns, axis = 0)
    factors = 78./ col_sums
    conns *= factors
    syns.w = conns.reshape(-1)

def stats(net):
    tick = int(defaultclock.t / defaultclock.dt)
    cnt = np.sum(net['sp_exc'].count[:])

    inp_exc = net['inp_exc']
    w_mu = np.mean(inp_exc.w)
    w_std = np.std(inp_exc.w)

    exc = net['exc']
    theta = exc.theta / mV
    theta_mu = np.mean(theta)
    theta_sig = np.std(theta)
    return [tick, cnt, w_mu, w_std, theta_mu, theta_sig]

def get_parameters(net):
    w = np.array(net['inp_exc'].w)
    theta = np.array(net['exc'].theta / volt)
    return w, theta

def set_parameters(net, w, theta):
    net['inp_exc'].w = w
    net['exc'].theta = theta * volt

# Training and test on a single machine, without FL
def local_train(net, X, Y, indices, n_steps, start_iter=0, start_index=0):
    rows = []
    n_local = len(indices)
    for step in range(n_steps):
        i_global = start_iter + step
        ix = indices[(start_index + step) % n_local]
        normalize_plastic_weights(net['inp_exc'])
        show_sample(net, X[ix], INTENSITY)
        if i_global % 10_000 == 0:
            print(f"[INFO] Local training iteration {i_global}")
        rows.append(stats(net) + [Y[ix]])
    return net, rows

def test():
    conf = np.zeros((10, 10))
    assign = np.load(DATA_PATH / 'assign.npy')
    groups = [np.where(assign == i)[0] for i in range(10)]
    X, Y = read_mnist(False)
    net = build_network(False)
    for i in progressbar(range(N_TEST)):
        ix = randrange(len(X))
        exc = show_sample(net, X[ix], INTENSITY)
        guess = predict(groups, exc)
        real = Y[ix]
        conf[real, guess] += 1
    print('Accuracy: %6.3f' % (np.trace(conf) / np.sum(conf)))
    conf = conf/conf.sum(axis=1)[:,None]
    print(np.around(conf, 2))
    save_npy(conf, DATA_PATH / 'confusion.npy')

def train():
    print("[INFO] Starting STANDALONE training...")
    X, Y = read_mnist(True)
    n_samples = X.shape[0]
    net = build_network(True)
    rows = [stats(net) + [-1]]
    w_hist = [np.array(net['inp_exc'].w)]
    ratio = max(N_TRAIN // N_SAVE_POINTS, 1)
    for i in progressbar(range(N_TRAIN)):
        ix = i % n_samples
        normalize_plastic_weights(net['inp_exc'])
        show_sample(net, X[ix], INTENSITY)
        if i % 10_000 == 0: print(f"[INFO] Training iteration {i}/{N_TRAIN}")
        rows.append(stats(net) + [Y[ix]])
        if i % ratio == 0: w_hist.append(np.array(net['inp_exc'].w))
    save_npy(rows, DATA_PATH / 'train_stats.npy')
    save_npy(w_hist, DATA_PATH / 'train_w_hist.npy')
    save_npy(net['inp_exc'].w, DATA_PATH / 'weights.npy')
    save_npy(net['exc'].theta, DATA_PATH / 'theta.npy')
    print("[INFO] Training completed.")

def observe(limit=None):
    """Assign a class to every excitatory neuron from the first `limit`
    images of the full MNIST training set (default N_OBSERVE)."""
    X, Y = read_mnist(True)
    n_samples = X.shape[0]
    net = build_network(False)
    rows = [stats(net) + [-1]]
    responses = defaultdict(list)

    actual_limit = limit if limit is not None else N_OBSERVE
    print(f"[INFO] Running Observation phase on {actual_limit} samples...")

    for i in progressbar(range(actual_limit)):
        ix = i % n_samples
        sample = X[ix]
        cls = Y[ix]
        exc = show_sample(net, sample, INTENSITY)
        rows.append(stats(net) + [Y[ix]])
        responses[cls].append(exc)
    res = np.zeros((10, N_NEURONS))
    for cls, vals in responses.items(): res[cls] = np.array(vals).mean(axis = 0)
    assign = np.argmax(res, axis = 0)
    save_npy(assign, DATA_PATH / 'assign.npy')
    save_npy(rows, DATA_PATH / 'observe_stats.npy')

# Federated training. A run has a fixed budget of image presentations (--stdp_budget),
# shared equally between the rounds and the selected clients.
STDP_BUDGET = 200_000      # total image presentations over the FL run
FL_N_OBSERVE = 2_000       # training images used for neuron labelling
FL_N_TEST = None           # None = full MNIST test set

def seed_all(s):
    """Seed Brian 2, Python and NumPy so that runs are reproducible."""
    seed(s); rseed(s); np.random.seed(s)

def verbose_local_train(net, X, Y, indices, n_steps, client_id, start_index=0):
    """Local training of one client: present `n_steps` images of its local dataset, starting
    at position `start_index` and continuing from the beginning when the end is reached."""
    rows = []
    n_local = len(indices)

    for step in range(n_steps):
        ix = indices[(start_index + step) % n_local]
        sample = X[ix]
        label = Y[ix]

        normalize_plastic_weights(net['inp_exc'])
        show_sample(net, sample, INTENSITY)

        current_stats = stats(net)
        rows.append(current_stats + [label])

        if step % 10 == 0 or step == n_steps - 1:
            spikes = current_stats[1]
            w_mu = current_stats[2]
            w_std = current_stats[3]
            print(f"\r    Step {step+1}/{n_steps} | Spikes: {int(spikes):<3} | Avg W: {w_mu:.4f} | Std W: {w_std:.4f}", end="", flush=True)

    print()
    return net, rows

def evaluate_and_save(csv_writer, csv_file, test_limit=None):
    """Test the global model on the MNIST test set. test_limit=None uses all 10,000 images,
    otherwise `test_limit` different images drawn at random."""
    assign = np.load(DATA_PATH / 'assign.npy')
    groups = [np.where(assign == i)[0] for i in range(10)]
    empty = [c for c in range(10) if len(groups[c]) == 0]
    if empty: print(f"[WARNING] No excitatory neuron assigned to class(es) {empty}.")
    X, Y = read_mnist(training=False)

    if test_limit is None or test_limit >= len(X):
        test_idx = np.arange(len(X))
    else:
        test_idx = np.random.default_rng(cfg.seed).permutation(len(X))[:test_limit]
    np.save(DATA_PATH / 'test_indices.npy', test_idx)
    print(f"\n[STDP-FL] Starting Evaluation on {len(test_idx)} distinct test samples...")

    net = build_network(training=False)
    conf = np.zeros((10, 10))

    for i, ix in enumerate(test_idx):
        exc = show_sample(net, X[ix], INTENSITY)
        guess = predict(groups, exc)
        conf[Y[ix], guess] += 1
        if i % 20 == 0: print(f"\rTesting {i}/{len(test_idx)}...", end="", flush=True)

    print(f"\rTesting {len(test_idx)}/{len(test_idx)} - Done.")
    accuracy = np.trace(conf) / np.sum(conf)
    std_err = np.sqrt(accuracy * (1 - accuracy) / np.sum(conf))
    print(f"\n[RESULT] Final Accuracy: {accuracy*100:.2f}% (standard error {std_err*100:.2f} pp)")

    conf_norm = conf / (conf.sum(axis=1)[:,None] + 1e-10)
    print("Confusion Matrix:"); print(np.around(conf_norm, 2))
    save_npy(conf, DATA_PATH / 'confusion.npy')

    csv_writer.writerow(["FINAL_TEST", 0, 0, 0, 0, 0, accuracy])
    csv_file.flush()
    print(f"[RESULT] Metrics saved to CSV")
    return accuracy

class _LabelView:
    """Gives utils.partition_data access to the labels."""
    def __init__(self, y): self.targets = np.asarray(y)
    def __len__(self): return len(self.targets)

def make_partitions(Y, num_clients, iid, alpha):
    """Partition the data with utils.partition_data, as in the other FL modes (Section III-A).
    Each non-IID partition is shuffled once, so that a client does not see its images
    class by class. The order then stays fixed for the run."""
    import utils
    parts = utils.partition_data(_LabelView(Y), num_clients, alpha, iid)
    parts = [np.asarray(p, dtype=int) for p in parts]
    if not iid:
        rng = np.random.default_rng(cfg.seed)
        parts = [rng.permutation(p) for p in parts]
    if min(len(p) for p in parts) == 0:   # 'from brian2 import *' replaces any() and all()
        raise ValueError("An empty client partition was generated; use a different seed or alpha.")
    joined = np.sort(np.concatenate(parts))
    if not np.array_equal(joined, np.arange(len(Y))):
        raise AssertionError("Partitions must cover every training image exactly once.")
    sizes = np.array([len(p) for p in parts])
    print(f"[STDP-FL] {'IID' if iid else f'Non-IID (alpha={alpha})'} partition: |D_i| "
          f"mean {sizes.mean():.0f}, min {sizes.min()}, max {sizes.max()}, std {sizes.std():.0f}")
    return parts

def run_stdp_federated(args):
    global MNIST_PATH, DATA_PATH
    print("\n=== Basic FL with STDP training (Brian 2) ===")
    seed_all(cfg.seed)

    N, P, R = cfg.num_clients, cfg.clients_per_round, cfg.federated_rounds
    budget = getattr(args, 'stdp_budget', None) or STDP_BUDGET
    steps = getattr(args, 'stdp_steps', None) or max(1, round(budget / (P * R)))
    n_test = getattr(args, 'stdp_test', None) or FL_N_TEST
    n_observe = getattr(args, 'stdp_observe', None) or FL_N_OBSERVE

    # one folder per run, so that parallel runs do not overwrite each other's files
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    if os.environ.get('SLURM_JOB_ID'): timestamp += f"_job{os.environ['SLURM_JOB_ID']}"
    dist = 'iid' if cfg.iid else f'noniid_a{cfg.dirichlet_alpha}'
    run_name = f"{timestamp}_N{N}_P{P}_{dist}_seed{cfg.seed}"
    base_data_path = Path(cfg.data_path) / "mnist"
    MNIST_PATH = base_data_path
    DATA_PATH = Path("Trained/stdp_logs") / run_name; DATA_PATH.mkdir(parents=True, exist_ok=True)
    # and one Cython cache per run, for the same reason
    cache = Path(os.environ.get('BRIAN_CACHE_DIR', str(DATA_PATH / 'brian_cache')))
    cache.mkdir(parents=True, exist_ok=True)
    prefs.codegen.runtime.cython.cache_dir = str(cache.resolve())

    csv_path = f"Trained/federated_metrics_mnist_stdp_{run_name}.csv"
    csv_file = open(csv_path, "w", newline=""); csv_writer = csv.writer(csv_file)
    csv_writer.writerow(["round", "avg_spike_count", "avg_weight", "std_weight", "avg_theta", "std_theta", "accuracy"])
    print(f"[STDP-FL] Run directory: {DATA_PATH}"); print(f"[STDP-FL] Metrics Log: {csv_path}")
    print(f"[STDP-FL] N/P = {N}/{P}, R = {R}, S = {steps} images per selected client per round "
          f"(~{P * R * steps:,} presentations in total)")

    try:
        X, Y = read_mnist(training=True)
        # --limit_samples shortens the training set only
        if args.limit_samples is not None and args.limit_samples > 0:
            if args.limit_samples < len(X): X = X[:args.limit_samples]; Y = Y[:args.limit_samples]
    except FileNotFoundError: print(f"\n[ERROR] MNIST byte files not found in '{MNIST_PATH}'."); return

    client_indices = make_partitions(Y, N, cfg.iid, cfg.dirichlet_alpha)
    np.savez(DATA_PATH / 'partitions.npz', **{f'client_{k}': p for k, p in enumerate(client_indices)})
    positions = np.zeros(N, dtype=np.int64)   # next image of each client's local dataset
    presented = np.zeros(N, dtype=np.int64)   # images presented by each client so far
    selection_rng = np.random.default_rng(cfg.seed + 1)

    with open(DATA_PATH / 'config.json', 'w') as f:
        json.dump({'num_clients': N, 'clients_per_round': P, 'rounds': R, 'steps': steps,
                   'budget': budget, 'iid': cfg.iid, 'dirichlet_alpha': cfg.dirichlet_alpha,
                   'seed': cfg.seed, 'limit_samples': args.limit_samples,
                   'observe_samples': n_observe, 'test_samples': n_test or 'full'}, f, indent=2)

    print("[STDP-FL] Building initial global network...")
    net_global = build_network(training=True)
    w_global, theta_global = get_parameters(net_global); del net_global

    log_file = open(DATA_PATH / 'client_training.csv', 'w', newline='')
    log_writer = csv.writer(log_file)
    log_writer.writerow(['round', 'client', 'partition_size', 'start_position', 'next_position',
                         'presentations_this_round', 'client_total_presentations'])

    rounds_done = 0
    try:
        for rnd in range(R):
            print(f"\n--- STDP Federated Round {rnd+1}/{R} ---")
            active_clients = selection_rng.choice(N, size=P, replace=False)
            print(f"[Server] Broadcasting global model to {len(active_clients)}/{N} clients: {list(active_clients)}")

            deltas_w = []; deltas_theta = []; ns = []; round_stats = []

            for client_id in active_clients:
                print(f"  [Client {client_id}] Initializing local training.")

                net_k = build_network(training=True); set_parameters(net_k, w_global, theta_global)
                idx_k = client_indices[client_id]; n_samples = len(idx_k)
                start = int(positions[client_id])

                net_k, client_rows = verbose_local_train(
                    net_k, X, Y,
                    indices=idx_k,
                    n_steps=steps,
                    client_id=client_id,
                    start_index=start
                )
                positions[client_id] = (start + steps) % n_samples
                presented[client_id] += steps
                log_writer.writerow([rnd + 1, int(client_id), n_samples, start,
                                     int(positions[client_id]), steps, int(presented[client_id])])

                final_stats = client_rows[-1]; round_stats.append(final_stats)
                w_k, theta_k = get_parameters(net_k)

                # delta updates, aggregated with FedAvg as in Eq. (6)
                deltas_w.append(w_k - w_global)
                deltas_theta.append(theta_k - theta_global)
                ns.append(n_samples)
                del net_k

            print(f"[Server] Aggregating updates from {len(active_clients)} clients...")
            ns = np.asarray(ns, dtype=float); weights = ns / ns.sum()
            w_global += np.tensordot(weights, np.stack(deltas_w), axes=(0,0))
            theta_global += np.tensordot(weights, np.stack(deltas_theta), axes=(0,0))

            avg_stats = np.mean([s[1:6] for s in round_stats], axis=0)

            log_row = [rnd + 1] + avg_stats.tolist() + ["-"]; csv_writer.writerow(log_row); csv_file.flush(); log_file.flush()
            print(f"[Server] Round {rnd+1} Global Avg -> Spikes: {avg_stats[0]:.1f}, W: {avg_stats[1]:.4f}, Std W: {avg_stats[2]:.4f}, Theta: {avg_stats[3]:.4f}")
            np.save(DATA_PATH / "weights.npy", w_global); np.save(DATA_PATH / "theta.npy", theta_global)
            rounds_done = rnd + 1   # only fully aggregated rounds are counted

    except KeyboardInterrupt:
        print("\n[WARNING] Training interrupted by user (Ctrl+C). Proceeding to the evaluation...")
    log_file.close()

    distinct = int(np.sum([min(int(presented[k]), len(p)) for k, p in enumerate(client_indices)]))
    print("\n[STDP-FL] Training Complete. Global weights saved.")
    print(f"[STDP-FL] Presentations: {int(presented.sum()):,} | distinct training images used: {distinct:,} / {len(Y):,}")

    # communication: in every round P clients download w and theta and upload their updates
    w_bytes = w_global.nbytes  # 784 * 400 * 8 bytes (float64)
    theta_bytes = theta_global.nbytes  # 400 * 8 bytes
    model_bytes = w_bytes + theta_bytes
    total_comm = rounds_done * P * 2 * model_bytes
    if total_comm < 1024**2: comm_str = f"{total_comm / 1024:.2f} KB"
    elif total_comm < 1024**3: comm_str = f"{total_comm / (1024**2):.2f} MB"
    else: comm_str = f"{total_comm / (1024**3):.2f} GB"
    print(f"\nCommunication cost (STDP):")
    print(f"   Model size (per transfer): {model_bytes / 1024:.2f} KB (w: {w_bytes:,} + theta: {theta_bytes:,} bytes)")
    print(f"   Rounds: {rounds_done} | Clients/round: {P}")
    print(f"   Total communication: {comm_str}")
    csv_writer.writerow(["COMM_COST", model_bytes, total_comm, comm_str, rounds_done, P, ""])
    csv_file.flush()

    print("\n[STDP-FL] Starting Neuron Assignment (Observe Phase)...")
    observe(limit=n_observe)
    accuracy = evaluate_and_save(csv_writer, csv_file, test_limit=n_test)
    csv_file.close()

    with open(DATA_PATH / 'summary.json', 'w') as f:
        json.dump({'accuracy': float(accuracy), 'rounds_done': rounds_done,
                   'presentations': int(presented.sum()), 'distinct_training_images': distinct,
                   'presented_per_client': presented.tolist()}, f, indent=2)

if __name__ == '__main__':
    seed(SEED); rseed(SEED); np.random.seed(SEED)
    DATA_PATH.mkdir(parents = True, exist_ok = True)

    cmds = dict(train=train, observe=observe, test=test)
    if len(sys.argv) > 1 and sys.argv[1] in cmds:
        cmd = sys.argv[1]
        print(f"Running standalone mode: {cmd}")
        cmds[cmd]()
    else:
        print(f"No valid command arg provided. Defaulting to MODE='{MODE}'...")