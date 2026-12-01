# Spike-FL: Open-Source Federated Learning Framework for Spiking Neural Networks
# Author: Ioannis Kaskampas
# Copyright 2026 Sorbonne Université, Centre National de la Recherche Scientifique
# License: GNU General Public License version 3 (see LICENSE)
# "The paper" in the comments is the Spike-FL paper of the same title (see README.md).
#
# Hierarchical asynchronous FL (--hfl --async), snnTorch clients.
#
# Each edge server runs asynchronous FL over its own clients (Section III-E of
# the paper). At the end of a global round the cloud averages the edge models
# with FedAvg, weighted by the data held under each edge server (Section III-C).

import gc
import copy
import math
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
    """snnTorch keeps a list of all neuron objects ever created. Remove those left
    behind by the client trainers, otherwise memory grows with every update."""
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


def _lr_wd_for(dataset):
    """Learning rate and weight decay per dataset, as in asynchronous FL (Table V)."""
    if dataset == 'nmnist':
        return 0.01, 0.0
    if dataset == 'cifar10dvs':
        return 0.1, 1e-4
    if dataset == 'gesture':
        return 0.1, 5e-4
    return 0.01, 0.0


def _run_edge_async(edge_start_weights, edge_client_ids, target_updates,
                    train_ds, device, args, client_indices, lr, wd,
                    reference_model, edge_idx, g_round):
    """Asynchronous FL at one edge server.

    Starts from the model received from the cloud, aggregates `target_updates`
    client updates in their order of arrival and returns the edge model and
    the log rows of these updates.
    """
    edge_weights = {k: v.to(device) for k, v in edge_start_weights.items()}
    total_samples_edge = max(1, sum(len(client_indices[c]) for c in edge_client_ids))

    # B cannot exceed the number of clients of this edge server
    edge_batch = max(1, min(cfg.async_batch_size, len(edge_client_ids)))

    sr_history = {int(c): [] for c in edge_client_ids}   # firing-rate history per client, restarted at every global round
    event_queue = []          # (finish time, counter, client, time the model was sent, model sent)
    seq = 0
    t = 0
    log_rows = []

    # all clients of the edge start at t = 0, each with its own training duration
    for c in edge_client_ids:
        train_time = np.random.randint(cfg.min_train_time, cfg.max_train_time + 1)
        w_copy = {k: v.cpu().clone() for k, v in edge_weights.items()}
        seq += 1
        heapq.heappush(event_queue, (t + train_time, seq, int(c), t, w_copy))

    updates_done = 0
    batch_buffer = []

    while updates_done < target_updates and event_queue:
        curr_time, _s, cid, t_send, w_start = heapq.heappop(event_queue)
        t = curr_time

        w_start = {k: v.to(device) for k, v in w_start.items()}
        trainer = core.AsyncLocalUpdate(cid, train_ds, client_indices[cid],
                                        w_start, args.dataset, lr, wd)
        update, num_samples, spike_rate = trainer.train(cfg.local_epochs)
        del w_start, trainer
        _prune_snn_registry(reference_model)

        update = {k: v.cpu() for k, v in update.items()}
        batch_buffer.append((int(cid), t_send, update, num_samples, spike_rate, curr_time))

        if len(batch_buffer) >= edge_batch:
            # B updates have arrived. Their median firing rate goes into the history of each client.
            round_median = float(np.median([b[4] for b in batch_buffer]))

            for (b_cid, b_tsend, b_update, b_ns, b_sr, b_time) in batch_buffer:
                sr_history[b_cid].append(round_median)
                csr = sr_history[b_cid]
                sr_stats = {
                    'mean': float(np.mean(csr)) if csr else 0.0,
                    'std': float(np.std(csr)) if len(csr) > 1 else 0.0,
                    'n_history': len(csr),
                }
                staleness_I = b_time - b_tsend                    # staleness, Eq. (15)
                sample_ratio = b_ns / total_samples_edge          # sample ratio, Eq. (14), within this edge group

                # edge model <- (1 - lambda) * edge model + lambda * client model, Eqs. (10) and (13)

                b_update_gpu = {k: v.to(device) for k, v in b_update.items()}
                edge_weights, lam, comps = core.ada_fed_asy_aggregate(
                    edge_weights, b_update_gpu, staleness_I, b_sr, sample_ratio, sr_stats
                )
                updates_done += 1
                del b_update_gpu

                log_rows.append({
                    'client_id': b_cid,
                    'client_accuracy': b_sr,
                    'client_loss': lam,
                    'edge_server_id': edge_idx,
                    'global_round': g_round + 1,
                    'staleness': staleness_I,
                    'spike_rate': b_sr,
                    'sample_ratio': sample_ratio,
                    'beta': comps['beta'],
                    'psi': comps['psi'],
                    'zeta': comps['zeta'],
                    'lambda': lam,
                    'sr_mean': sr_stats['mean'],
                    'sr_std': sr_stats['std'],
                    'sim_time': b_time,
                })
                if updates_done >= target_updates:
                    break

            # the clients that just finished receive the new edge model and start a new task
            n_sched = len(batch_buffer)
            pending = {e[2] for e in event_queue}
            available = [int(c) for c in edge_client_ids if int(c) not in pending]
            if len(available) >= n_sched:
                next_cids = np.random.choice(available, size=n_sched, replace=False)
            elif len(available) > 0:
                extras = np.random.choice([int(c) for c in edge_client_ids],
                                          size=n_sched - len(available), replace=True)
                next_cids = np.concatenate([np.array(available), extras])
            else:
                next_cids = np.random.choice([int(c) for c in edge_client_ids],
                                             size=n_sched, replace=True)

            for nc in next_cids:
                ntt = np.random.randint(cfg.min_train_time, cfg.max_train_time + 1)
                w_next = {k: v.cpu().clone() for k, v in edge_weights.items()}
                seq += 1
                heapq.heappush(event_queue, (t + ntt, seq, int(nc), t, w_next))

            batch_buffer.clear()

    return edge_weights, log_rows


def train_hierarchical_async_fl(train_ds, test_loader, device, args,
                                client_indices, timestamp=""):
    """Hierarchical asynchronous FL: asynchronous aggregation at the edge servers,
    FedAvg at the cloud. Returns the training log, one entry per global round."""
    print("\n=== Hierarchical asynchronous FL (asynchronous aggregation at the edge servers, FedAvg at the cloud server) ===")
    print(f"  Edge servers: {cfg.num_edge_servers} | edge rounds: {cfg.edge_rounds} "
          f"| B: {cfg.async_batch_size} | gamma: {cfg.async_kappa}")

    # Eq. (10) combines full models, so clients send their model and not the delta update
    if cfg.use_delta:
        print("[Async] The aggregation of Eq. (10) uses the client models; delta updates are switched off.")
        cfg.use_delta = False

    lr, wd = _lr_wd_for(args.dataset)
    lr, wd = core.user_lr_wd(lr, wd)   # --lr / --weight_decay

    # cloud model, also used for the evaluations
    cloud_model = models.get_model(args.dataset).to(device)
    global_weights = cloud_model.state_dict()

    # disjoint client groups, one per edge server (Eq. (7)), and the data under each of them (Eq. (8))
    edge_client_groups = np.array_split(list(range(cfg.num_clients)), cfg.num_edge_servers)
    edge_data_sizes = [max(1, sum(len(client_indices[cid]) for cid in group))
                       for group in edge_client_groups]
    for i, group in enumerate(edge_client_groups):
        print(f"  [Edge Server {i}] clients: {list(group)}")

    best_acc = 0.0
    training_log = []

    try:
        for g_round in range(cfg.federated_rounds):
            print(f"\n--- Global Round {g_round + 1}/{cfg.federated_rounds} ---")
            # every edge server starts the round from the cloud model
            global_start = {k: v.detach().clone() for k, v in global_weights.items()}

            edge_final_states = []
            round_client_rows = []

            for edge_idx, group in enumerate(edge_client_groups):
                group = [int(c) for c in group]
                if len(group) == 0:
                    edge_final_states.append({k: v.clone() for k, v in global_start.items()})
                    continue

                edge_batch = max(1, min(cfg.async_batch_size, len(group)))
                target_updates = cfg.edge_rounds * edge_batch
                print(f"  > Edge Server {edge_idx}: running {target_updates} async updates "
                      f"over {len(group)} clients")

                edge_weights, edge_log = _run_edge_async(
                    global_start, group, target_updates, train_ds, device, args,
                    client_indices, lr, wd, cloud_model, edge_idx, g_round
                )
                edge_final_states.append(edge_weights)
                round_client_rows.extend(edge_log)

                # accuracy of the edge model, for the log only
                cloud_model.load_state_dict(edge_weights)
                e_acc, e_loss = core.evaluate(cloud_model, test_loader, device)
                print(f"    [Edge Server {edge_idx}] Edge model Test Acc: {e_acc:.2f}% | Loss: {e_loss:.4f}")

            # cloud aggregation: FedAvg over the edge models, Eq. (9)
            edge_updates_for_global = [
                ({k: v.cpu() for k, v in edge_final_states[i].items()}, edge_data_sizes[i])
                for i in range(cfg.num_edge_servers)
            ]
            new_global = core.FedAvg(edge_updates_for_global)
            global_weights = {k: v.to(device) for k, v in new_global.items()}

            # evaluate the new global model
            cloud_model.load_state_dict(global_weights)
            g_acc, g_loss = core.evaluate(cloud_model, test_loader, device)
            print(f"  [Global Round {g_round + 1}] Global Test Acc: {g_acc:.2f}% | Loss: {g_loss:.4f}")

            if g_acc > best_acc:
                best_acc = g_acc
                torch.save(global_weights, f"Trained/best_hasync_{args.dataset}_{timestamp}.pt")
                print(f"New best global model: {g_acc:.2f}% saved.")

            training_log.append({
                'round': g_round + 1,
                'global_accuracy': g_acc,
                'global_loss': g_loss,
                'client_metrics': round_client_rows,
            })

            del edge_final_states, edge_updates_for_global, new_global
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    except KeyboardInterrupt:
        print("\n[WARNING] Training interrupted by user (Ctrl+C). Saving current progress...")

    torch.save(global_weights, f"Trained/hasync_fed_model_{args.dataset}_{timestamp}.pt")
    print("\nHierarchical asynchronous FL training complete.")
    return training_log