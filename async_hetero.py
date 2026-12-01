# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Asynchronous FL with heterogeneous clients (Sections III-D and III-E of the paper).
#   --async --hetero    snnTorch and Lava/SLAYER clients
#   --async --hetero2   snnTorch and ANN-to-SNN clients
# Clients with even IDs use snnTorch. The global model is kept in snnTorch format; the
# model of a Lava/SLAYER client is translated to this format before it is aggregated.
# The aggregation is that of asynchronous FL, Eq. (10). With the built-in models both
# modes run on N-MNIST.

import gc
import copy
import heapq
import numpy as np
import torch

import fl_core as core
import models
from config import cfg

try:
    import snntorch as snn
    _HAS_SNN = True
except Exception:
    _HAS_SNN = False


def _prune_snn_registry(reference_model):
    if not _HAS_SNN:
        return
    keep = {id(m) for m in reference_model.modules()}
    try:
        snn.SpikingNeuron.instances[:] = [
            inst for inst in snn.SpikingNeuron.instances if id(inst) in keep
        ]
    except Exception:
        pass
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _lr_wd(dataset):
    if dataset == 'nmnist':
        return 0.01, 0.0
    if dataset == 'cifar10dvs':
        return 0.1, 1e-4
    if dataset == 'gesture':
        return 0.1, 5e-4
    return 0.01, 0.0


def _run_async_hetero(mode, train_ds, test_loader, device, args, client_indices,
                      ann_train_ds=None, ann_client_indices=None, timestamp=""):
    """Asynchronous FL loop of --async --hetero (mode='hetero') and --async --hetero2 (mode='hetero2')."""
    assert mode in ('hetero', 'hetero2')
    print(f"\n=== Asynchronous FL with heterogeneous clients ({mode.upper()}) ===")

    if cfg.use_delta:
        print(f"[{mode} async] The aggregation of Eq. (10) uses the client models; delta updates are switched off.")
        cfg.use_delta = False

    lr, wd = _lr_wd(args.dataset)
    lr, wd = core.user_lr_wd(lr, wd)   # --lr / --weight_decay (snnTorch clients)
    # snnTorch and Lava/SLAYER clients have their own learning rates (--hetero_snn_lr, --hetero_lava_lr)
    lava_lr = lr
    if mode == 'hetero':
        lr, lava_lr = args.hetero_snn_lr, args.hetero_lava_lr
        print(f"[{mode}] learning rate: snnTorch clients {lr:g} (SGD) | Lava/SLAYER clients {lava_lr:g} (Adam)")

    # global model, in snnTorch format
    global_model = models.get_model(args.dataset, hetero=True).to(device)
    global_weights = global_model.state_dict()

    # Lava/SLAYER model of the odd clients (--async --hetero only)
    lava_template = models.get_lava_model(args.dataset).to(device) if mode == 'hetero' else None

    # even client IDs: snnTorch; odd IDs: Lava/SLAYER or ANN-to-SNN
    frameworks = {}
    for cid in range(cfg.num_clients):
        if mode == 'hetero2':
            frameworks[cid] = 'snn' if cid % 2 == 0 else 'ann_hetero'
        else:
            frameworks[cid] = 'snn' if cid % 2 == 0 else 'lava'

    total_samples = max(1, sum(len(client_indices[c]) for c in range(cfg.num_clients)))
    sr_history = {c: [] for c in range(cfg.num_clients)}

    def _train_client(cid, w_snn_start):
        """Train one client, starting from the global model `w_snn_start`.
        Returns (model in snnTorch format, number of samples, firing rate or None,
        firing rate available, missing entries to fill)."""
        fw = frameworks[cid]
        w_dev = {k: v.to(device) for k, v in w_snn_start.items()}

        if fw == 'snn':
            tr = core.AsyncLocalUpdate(cid, train_ds, client_indices[cid],
                                       w_dev, args.dataset, lr, wd, hetero=True)
            upd, ns, sr = tr.train(cfg.local_epochs)
            out = {k: v.cpu() for k, v in upd.items()}
            del tr
            return out, ns, sr, True, False

        if fw == 'ann_hetero':
            ds = ann_train_ds if ann_train_ds is not None else train_ds
            idx = (ann_client_indices[cid] if ann_client_indices is not None
                   else client_indices[cid])
            tr = core.AnnLocalUpdate(cid, ds, idx, w_dev, lr, device, hetero_ann=True)
            tr.measure_spike_rate = True          # firing rate of the converted SNN, for Eq. (18)
            upd, ns = tr.train(cfg.local_epochs)
            sr = getattr(tr, 'avg_spike_rate', None)
            out = {k: v.cpu() for k, v in upd.items()}
            del tr
            return out, ns, sr, (sr is not None), False

        # Lava/SLAYER client: translate the global model, train, translate the result back
        lava_temp = lava_template.state_dict()
        w_lava = core.translate_weights(w_dev, 'lava', lava_temp)
        tr = core.LavaLocalUpdate(cid, train_ds, client_indices[cid], w_lava,
                                  lava_template, lava_lr, device)
        tr.measure_spike_rate = True              # firing rate of the SLAYER blocks, for Eq. (18)
        upd_lava, ns = tr.train(cfg.local_epochs)
        sr = getattr(tr, 'avg_spike_rate', None)
        upd_snn = core.translate_weights({k: v.cpu() for k, v in upd_lava.items()}, 'snn')
        del tr
        return upd_snn, ns, sr, (sr is not None), True

    event_queue = []      # (finish time, counter, client, time the model was sent, model sent)
    seq = 0
    t = 0
    training_log = []
    best_acc = 0.0

    for cid in range(cfg.num_clients):
        train_time = np.random.randint(cfg.min_train_time, cfg.max_train_time + 1)
        w_copy = {k: v.cpu().clone() for k, v in global_weights.items()}
        seq += 1
        heapq.heappush(event_queue, (t + train_time, seq, cid, t, w_copy))

    total_updates_target = cfg.federated_rounds * cfg.async_batch_size
    updates_done = 0
    batch_buffer = []

    try:
        while updates_done < total_updates_target and event_queue:
            curr_time, _s, cid, t_send, w_start = heapq.heappop(event_queue)
            t = curr_time

            update, num_samples, spike_rate, has_sr, needs_pad = _train_client(cid, w_start)
            del w_start
            _prune_snn_registry(global_model)

            batch_buffer.append((cid, frameworks[cid], t_send, update, num_samples,
                                 spike_rate, has_sr, needs_pad, curr_time))

            if len(batch_buffer) >= cfg.async_batch_size:
                # median firing rate of the clients of this batch for which it was measured
                snn_srs = [b[5] for b in batch_buffer if b[6]]
                round_median = float(np.median(snn_srs)) if snn_srs else None
                batch_rows = []

                for (b_cid, b_fw, b_tsend, b_update, b_ns, b_sr, b_has_sr,
                     b_needs_pad, b_time) in batch_buffer:

                    # A translated Lava/SLAYER model only holds the synaptic weights. The other entries are
                    # taken from the current global model, so that Eq. (10) leaves them unchanged.
                    if b_needs_pad:
                        for k in global_weights.keys():
                            if k not in b_update:
                                b_update[k] = global_weights[k].detach().cpu().clone()

                    if b_has_sr and round_median is not None:
                        sr_history[b_cid].append(round_median)
                        csr = sr_history[b_cid]
                        sr_stats = {
                            'mean': float(np.mean(csr)) if csr else 0.0,
                            'std': float(np.std(csr)) if len(csr) > 1 else 0.0,
                            'n_history': len(csr),
                        }
                        sr_val = b_sr
                    else:
                        # no firing rate for this client: zeta = 1
                        sr_stats = {'mean': 0.0, 'std': 0.0, 'n_history': 0}
                        sr_val = 0.0

                    staleness_I = b_time - b_tsend
                    sample_ratio = b_ns / total_samples
                    b_update_gpu = {k: v.to(device) for k, v in b_update.items()}
                    global_weights, lam, comps = core.ada_fed_asy_aggregate(
                        global_weights, b_update_gpu, staleness_I, sr_val, sample_ratio, sr_stats
                    )
                    updates_done += 1
                    del b_update_gpu

                    print(f"  [Async {mode}] t={b_time} | Client {b_cid} ({b_fw}) "
                          f"| staleness={staleness_I} | zeta={comps['zeta']:.3f} | lambda={lam:.4f}")
                    batch_rows.append({
                        'client_id': f"{b_cid}:{b_fw}",
                        'staleness': staleness_I,
                        'spike_rate': (b_sr if b_has_sr else ''),
                        'sample_ratio': sample_ratio,
                        'beta': comps['beta'], 'psi': comps['psi'], 'zeta': comps['zeta'],
                        'lambda': lam,
                        'sr_mean': sr_stats['mean'], 'sr_std': sr_stats['std'],
                        'sim_time': b_time,
                    })
                    if updates_done >= total_updates_target:
                        break

                # evaluate the global model after the B updates
                global_model.load_state_dict(global_weights)
                acc, loss = core.evaluate(global_model, test_loader, device)
                print(f"  Global Test Acc: {acc:.2f}% | Loss: {loss:.4f}")
                if acc > best_acc:
                    best_acc = acc
                    torch.save(global_weights, f"Trained/best_async_{mode}_{args.dataset}_{timestamp}.pt")
                    print(f"New best global model ({mode}): {acc:.2f}% saved.")

                training_log.append({
                    'round': len(training_log) + 1,
                    'global_accuracy': acc,
                    'global_loss': loss,
                    'client_metrics': batch_rows,
                })

                # the clients that just finished receive the new global model and start a new task
                n_sched = len(batch_buffer)
                pending = {e[2] for e in event_queue}
                available = [c for c in range(cfg.num_clients) if c not in pending]
                if len(available) >= n_sched:
                    next_cids = np.random.choice(available, size=n_sched, replace=False)
                elif len(available) > 0:
                    extras = np.random.choice(cfg.num_clients, size=n_sched - len(available), replace=True)
                    next_cids = np.concatenate([np.array(available), extras])
                else:
                    next_cids = np.random.choice(cfg.num_clients, size=n_sched, replace=True)

                for nc in next_cids:
                    ntt = np.random.randint(cfg.min_train_time, cfg.max_train_time + 1)
                    w_next = {k: v.cpu().clone() for k, v in global_weights.items()}
                    seq += 1
                    heapq.heappush(event_queue, (t + ntt, seq, int(nc), t, w_next))

                batch_buffer.clear()

    except KeyboardInterrupt:
        print("\n[WARNING] Training interrupted by user (Ctrl+C). Saving current progress...")

    torch.save(global_weights, f"Trained/async_{mode}_fed_model_{args.dataset}_{timestamp}.pt")
    print(f"\nAsynchronous FL ({mode}) training complete.")
    return training_log



def train_async_hetero_fl(train_ds, test_loader, device, args, client_indices, timestamp=""):
    """Asynchronous FL with snnTorch and Lava/SLAYER clients (--async --hetero)."""
    return _run_async_hetero('hetero', train_ds, test_loader, device, args,
                             client_indices, timestamp=timestamp)


def train_async_hetero2_fl(train_ds, test_loader, device, args, client_indices,
                           ann_train_ds=None, ann_client_indices=None, timestamp=""):
    """Asynchronous FL with snnTorch and ANN-to-SNN clients (--async --hetero2).
    For N-MNIST the ANN clients train on MNIST frames padded to the N-MNIST size,
    given in `ann_train_ds` / `ann_client_indices`. Without them they use `train_ds`."""
    return _run_async_hetero('hetero2', train_ds, test_loader, device, args,
                             client_indices, ann_train_ds=ann_train_ds,
                             ann_client_indices=ann_client_indices, timestamp=timestamp)