# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Hierarchical asynchronous FL with heterogeneous clients (Section VI-H of the paper).
#   --hfl --async --hetero    snnTorch and Lava/SLAYER clients
#   --hfl --async --hetero2   snnTorch and ANN-to-SNN clients
# As in hasync.py, each edge server runs asynchronous FL over its own clients and the
# cloud averages the edge models with FedAvg. Clients with even IDs use snnTorch, and
# all models are kept in snnTorch format at the edge servers and at the cloud.
# The firing-rate history of Eq. (18) is kept per edge server and starts again at every
# global round. With the built-in models both modes run on N-MNIST.

import gc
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


def _prune(reference_model):
    if not _HAS_SNN:
        return
    keep = {id(m) for m in reference_model.modules()}
    try:
        snn.SpikingNeuron.instances[:] = [i for i in snn.SpikingNeuron.instances if id(i) in keep]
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


def _run_edge_async_hetero(mode, edge_start_weights, edge_client_ids, target_updates, edge_batch,
                           train_ds, device, args, client_indices, frameworks, lava_template,
                           ann_train_ds, ann_client_indices, lr, wd, lava_lr, reference_model, edge_idx, g_round):
    """Asynchronous FL at one edge server with mixed clients. Starts from the model
    received from the cloud and returns the edge model (snnTorch format) and the log rows."""
    edge_weights = {k: v.to(device) for k, v in edge_start_weights.items()}
    total_samples_edge = max(1, sum(len(client_indices[c]) for c in edge_client_ids))
    sr_history = {int(c): [] for c in edge_client_ids}
    event_queue = []
    seq = 0
    t = 0
    log_rows = []

    for c in edge_client_ids:
        tt = np.random.randint(cfg.min_train_time, cfg.max_train_time + 1)
        w_copy = {k: v.cpu().clone() for k, v in edge_weights.items()}
        seq += 1
        heapq.heappush(event_queue, (t + tt, seq, int(c), t, w_copy))

    updates_done = 0
    batch_buffer = []

    while updates_done < target_updates and event_queue:
        curr_time, _s, cid, t_send, w_start = heapq.heappop(event_queue)
        t = curr_time
        fw = frameworks[cid]
        w_dev = {k: v.to(device) for k, v in w_start.items()}
        del w_start

        if fw == 'snn':
            tr = core.AsyncLocalUpdate(cid, train_ds, client_indices[cid], w_dev,
                                       args.dataset, lr, wd, hetero=True)
            upd, ns, sr = tr.train(cfg.local_epochs)
            update = {k: v.cpu() for k, v in upd.items()}
            has_sr, needs_pad = True, False
            del tr
        elif fw == 'ann_hetero':
            ds = ann_train_ds if ann_train_ds is not None else train_ds
            idx = ann_client_indices[cid] if ann_client_indices is not None else client_indices[cid]
            tr = core.AnnLocalUpdate(cid, ds, idx, w_dev, lr, device, hetero_ann=True)
            tr.measure_spike_rate = True          # firing rate of the converted SNN, for Eq. (18)
            upd, ns = tr.train(cfg.local_epochs)
            sr = getattr(tr, 'avg_spike_rate', None)
            update = {k: v.cpu() for k, v in upd.items()}
            has_sr, needs_pad = (sr is not None), False
            del tr
        else:  # Lava/SLAYER client
            lava_temp = lava_template.state_dict()
            w_lava = core.translate_weights(w_dev, 'lava', lava_temp)
            tr = core.LavaLocalUpdate(cid, train_ds, client_indices[cid], w_lava,
                                      lava_template, lava_lr, device)
            tr.measure_spike_rate = True          # firing rate of the SLAYER blocks, for Eq. (18)
            upd_lava, ns = tr.train(cfg.local_epochs)
            sr = getattr(tr, 'avg_spike_rate', None)
            update = core.translate_weights({k: v.cpu() for k, v in upd_lava.items()}, 'snn')
            has_sr, needs_pad = (sr is not None), True
            del tr
        _prune(reference_model)

        batch_buffer.append((int(cid), fw, t_send, update, ns, sr, has_sr, needs_pad, curr_time))

        if len(batch_buffer) >= edge_batch:
            snn_srs = [b[5] for b in batch_buffer if b[6]]
            round_median = float(np.median(snn_srs)) if snn_srs else None

            for (b_cid, b_fw, b_tsend, b_update, b_ns, b_sr, b_has_sr, b_needs_pad, b_time) in batch_buffer:
                # A translated Lava/SLAYER model only holds the synaptic weights. The other entries are
                # taken from the current edge model, so that Eq. (10) leaves them unchanged.
                if b_needs_pad:
                    for k in edge_weights.keys():
                        if k not in b_update:
                            b_update[k] = edge_weights[k].detach().cpu().clone()

                if b_has_sr and round_median is not None:
                    sr_history[b_cid].append(round_median)
                    csr = sr_history[b_cid]
                    sr_stats = {'mean': float(np.mean(csr)) if csr else 0.0,
                                'std': float(np.std(csr)) if len(csr) > 1 else 0.0,
                                'n_history': len(csr)}
                    sr_val = b_sr
                else:
                    sr_stats = {'mean': 0.0, 'std': 0.0, 'n_history': 0}  # no firing rate for this client: zeta = 1
                    sr_val = 0.0

                staleness_I = b_time - b_tsend
                sample_ratio = b_ns / total_samples_edge
                b_update_gpu = {k: v.to(device) for k, v in b_update.items()}
                edge_weights, lam, comps = core.ada_fed_asy_aggregate(
                    edge_weights, b_update_gpu, staleness_I, sr_val, sample_ratio, sr_stats)
                updates_done += 1
                del b_update_gpu

                log_rows.append({
                    'client_id': f"{b_cid}:{b_fw}", 'edge_server_id': edge_idx,
                    'global_round': g_round + 1, 'staleness': staleness_I,
                    'spike_rate': (b_sr if b_has_sr else ''), 'sample_ratio': sample_ratio,
                    'beta': comps['beta'], 'psi': comps['psi'], 'zeta': comps['zeta'],
                    'lambda': lam, 'sr_mean': sr_stats['mean'], 'sr_std': sr_stats['std'],
                    'sim_time': b_time})
                if updates_done >= target_updates:
                    break

            n_sched = len(batch_buffer)
            pending = {e[2] for e in event_queue}
            avail = [int(c) for c in edge_client_ids if int(c) not in pending]
            if len(avail) >= n_sched:
                nxt = np.random.choice(avail, n_sched, replace=False)
            elif len(avail) > 0:
                extra = np.random.choice([int(c) for c in edge_client_ids], n_sched - len(avail), replace=True)
                nxt = np.concatenate([np.array(avail), extra])
            else:
                nxt = np.random.choice([int(c) for c in edge_client_ids], n_sched, replace=True)
            for nc in nxt:
                ntt = np.random.randint(cfg.min_train_time, cfg.max_train_time + 1)
                w_next = {k: v.cpu().clone() for k, v in edge_weights.items()}
                seq += 1
                heapq.heappush(event_queue, (t + ntt, seq, int(nc), t, w_next))
            batch_buffer.clear()

    return edge_weights, log_rows


def _run_hasync_hetero(mode, train_ds, test_loader, device, args, client_indices,
                       ann_train_ds=None, ann_client_indices=None, timestamp=""):
    assert mode in ('hetero', 'hetero2')
    print(f"\n=== Hierarchical asynchronous FL with heterogeneous clients ({mode.upper()}) ===")
    print(f"  Edge servers: {cfg.num_edge_servers} | edge rounds: {cfg.edge_rounds} "
          f"| B: {cfg.async_batch_size}")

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
    cloud_model = models.get_model(args.dataset, hetero=True).to(device)
    global_weights = cloud_model.state_dict()
    lava_template = models.get_lava_model(args.dataset).to(device) if mode == 'hetero' else None

    frameworks = {}
    for cid in range(cfg.num_clients):
        if mode == 'hetero2':
            frameworks[cid] = 'snn' if cid % 2 == 0 else 'ann_hetero'
        else:
            frameworks[cid] = 'snn' if cid % 2 == 0 else 'lava'

    edge_client_groups = np.array_split(list(range(cfg.num_clients)), cfg.num_edge_servers)
    edge_data_sizes = [max(1, sum(len(client_indices[cid]) for cid in group)) for group in edge_client_groups]
    for i, group in enumerate(edge_client_groups):
        print(f"  [Edge Server {i}] clients: {list(group)} | "
              f"frameworks: {[frameworks[int(c)] for c in group]}")

    best_acc = 0.0
    training_log = []

    try:
        for g_round in range(cfg.federated_rounds):
            print(f"\n--- Global Round {g_round + 1}/{cfg.federated_rounds} ---")
            global_start = {k: v.detach().clone() for k, v in global_weights.items()}
            edge_final_states = []
            round_rows = []

            for edge_idx, group in enumerate(edge_client_groups):
                group = [int(c) for c in group]
                if len(group) == 0:
                    edge_final_states.append({k: v.clone() for k, v in global_start.items()})
                    continue
                edge_batch = max(1, min(cfg.async_batch_size, len(group)))
                target_updates = cfg.edge_rounds * edge_batch
                print(f"  > Edge Server {edge_idx}: running {target_updates} async updates over {len(group)} clients")
                edge_weights, edge_log = _run_edge_async_hetero(
                    mode, global_start, group, target_updates, edge_batch, train_ds, device, args,
                    client_indices, frameworks, lava_template, ann_train_ds, ann_client_indices,
                    lr, wd, lava_lr, cloud_model, edge_idx, g_round)
                edge_final_states.append(edge_weights)
                round_rows.extend(edge_log)
                cloud_model.load_state_dict(edge_weights)
                e_acc, e_loss = core.evaluate(cloud_model, test_loader, device)
                print(f"    [Edge Server {edge_idx}] Edge model Test Acc: {e_acc:.2f}% | Loss: {e_loss:.4f}")

            edge_updates = [({k: v.cpu() for k, v in edge_final_states[i].items()}, edge_data_sizes[i])
                            for i in range(cfg.num_edge_servers)]
            new_global = core.FedAvg(edge_updates)
            global_weights = {k: v.to(device) for k, v in new_global.items()}
            cloud_model.load_state_dict(global_weights)
            g_acc, g_loss = core.evaluate(cloud_model, test_loader, device)
            print(f"  [Global Round {g_round + 1}] Global Test Acc: {g_acc:.2f}% | Loss: {g_loss:.4f}")

            if g_acc > best_acc:
                best_acc = g_acc
                torch.save(global_weights, f"Trained/best_hasync_{mode}_{args.dataset}_{timestamp}.pt")
                print(f"New best global model ({mode}): {g_acc:.2f}% saved.")

            training_log.append({'round': g_round + 1, 'global_accuracy': g_acc,
                                 'global_loss': g_loss, 'client_metrics': round_rows})
            del edge_final_states, edge_updates, new_global
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    except KeyboardInterrupt:
        print("\n[WARNING] Training interrupted by user (Ctrl+C). Saving current progress...")

    torch.save(global_weights, f"Trained/hasync_{mode}_fed_model_{args.dataset}_{timestamp}.pt")
    print(f"\nHierarchical asynchronous FL ({mode}) training complete.")
    return training_log



def train_hasync_hetero_fl(train_ds, test_loader, device, args, client_indices, timestamp=""):
    """Hierarchical asynchronous FL with snnTorch and Lava/SLAYER clients (--hfl --async --hetero)."""
    return _run_hasync_hetero('hetero', train_ds, test_loader, device, args,
                              client_indices, timestamp=timestamp)


def train_hasync_hetero2_fl(train_ds, test_loader, device, args, client_indices,
                            ann_train_ds=None, ann_client_indices=None, timestamp=""):
    """Hierarchical asynchronous FL with snnTorch and ANN-to-SNN clients (--hfl --async --hetero2).
    For N-MNIST the ANN clients train on `ann_train_ds` / `ann_client_indices`
    (MNIST frames padded to the N-MNIST size)."""
    return _run_hasync_hetero('hetero2', train_ds, test_loader, device, args, client_indices,
                              ann_train_ds=ann_train_ds, ann_client_indices=ann_client_indices,
                              timestamp=timestamp)