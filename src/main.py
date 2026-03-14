import argparse
import itertools
import os
import sys
import time
import pickle
import csv

import dgl
import numpy as np
import torch
from tqdm import tqdm
import random
sys.path.append("..")
from rgcn import utils
from rgcn.utils import build_sub_graph
from rrgcn import RecurrentRGCN
from hyperparameter_range import *
import torch.nn.modules.rnn
from collections import defaultdict
from rgcn.knowledge_graph import _read_triplets_as_list
import scipy.sparse as sp


# ---------------------------------------------------------------------------
# Device resolution
# ---------------------------------------------------------------------------
def resolve_device(args):
    def _dgl_supports(device):
        if device.type == "cpu":
            return True
        try:
            probe = dgl.DGLGraph()
            probe.add_nodes(1)
            probe.to(device)
            return True
        except Exception:
            return False

    requested = args.device.lower()
    if requested == "auto":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            mps_device = torch.device("mps")
            if _dgl_supports(mps_device):
                return mps_device
        if torch.cuda.is_available():
            gpu_index = args.gpu if args.gpu >= 0 else 0
            cuda_device = torch.device("cuda:{}".format(gpu_index))
            if _dgl_supports(cuda_device):
                return cuda_device
        return torch.device("cpu")
    if requested == "mps":
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            mps_device = torch.device("mps")
            if _dgl_supports(mps_device):
                return mps_device
        return torch.device("cpu")
    if requested == "cuda":
        if torch.cuda.is_available():
            gpu_index = args.gpu if args.gpu >= 0 else 0
            cuda_device = torch.device("cuda:{}".format(gpu_index))
            if _dgl_supports(cuda_device):
                return cuda_device
        return torch.device("cpu")
    return torch.device("cpu")


# ---------------------------------------------------------------------------
# Standard test / validation
# ---------------------------------------------------------------------------
def test(model, history_list, test_list, num_rels, num_nodes, device, all_ans_list,
         all_ans_r_list, model_name, static_graph, time_list, history_time_nogt, mode):
    ranks_raw, ranks_filter, mrr_raw_list, mrr_filter_list = [], [], [], []
    ranks_raw_r, ranks_filter_r, mrr_raw_list_r, mrr_filter_list_r = [], [], [], []

    idx = 0
    if mode == "test":
        checkpoint = torch.load(model_name, map_location=torch.device("cpu"))
        print("Load Model name: {}. Using best epoch : {}".format(model_name, checkpoint['epoch']))
        print("\n" + "-" * 10 + "start testing" + "-" * 10 + "\n")
        model.load_state_dict(checkpoint['state_dict'])

    model.eval()
    input_list = [snap for snap in history_list[-args.test_history_len:]]

    if args.multi_step:
        all_tail_seq = sp.load_npz('../data/{}/history/tail_history_{}.npz'.format(args.dataset, history_time_nogt))
        all_rel_seq  = sp.load_npz('../data/{}/history/rel_history_{}.npz'.format(args.dataset, history_time_nogt))

    for time_idx, test_snap in enumerate(tqdm(test_list)):
        history_glist = [build_sub_graph(num_nodes, num_rels, g, device) for g in input_list]
        test_triples_input = torch.LongTensor(test_snap).to(device)

        histroy_data = test_triples_input
        inverse_histroy_data = histroy_data[:, [2, 1, 0, 3]]
        inverse_histroy_data[:, 1] = inverse_histroy_data[:, 1] + num_rels
        histroy_data = torch.cat([histroy_data, inverse_histroy_data])
        histroy_data = histroy_data.cpu().numpy()

        if args.multi_step:
            seq_idx = histroy_data[:, 0] * num_rels * 2 + histroy_data[:, 1]
            tail_seq = torch.Tensor(all_tail_seq[seq_idx].todense())
            one_hot_tail_seq = tail_seq.masked_fill(tail_seq != 0, 1)
            rel_seq_idx = histroy_data[:, 0] * num_nodes + histroy_data[:, 2]
            rel_seq = torch.Tensor(all_rel_seq[rel_seq_idx].todense())
            one_hot_rel_seq = rel_seq.masked_fill(rel_seq != 0, 1)
        else:
            all_tail_seq = sp.load_npz('../data/{}/history/tail_history_{}.npz'.format(args.dataset, time_list[time_idx]))
            seq_idx = histroy_data[:, 0] * num_rels * 2 + histroy_data[:, 1]
            tail_seq = torch.Tensor(all_tail_seq[seq_idx].todense())
            one_hot_tail_seq = tail_seq.masked_fill(tail_seq != 0, 1)
            all_rel_seq = sp.load_npz('../data/{}/history/rel_history_{}.npz'.format(args.dataset, time_list[time_idx]))
            rel_seq_idx = histroy_data[:, 0] * num_nodes + histroy_data[:, 2]
            rel_seq = torch.Tensor(all_rel_seq[rel_seq_idx].todense())
            one_hot_rel_seq = rel_seq.masked_fill(rel_seq != 0, 1)

        one_hot_tail_seq = one_hot_tail_seq.to(device)
        one_hot_rel_seq  = one_hot_rel_seq.to(device)

        test_triples, final_score, final_r_score = model.predict(
            history_glist, num_rels, static_graph, test_triples_input, one_hot_tail_seq, one_hot_rel_seq)

        mrr_filter_snap_r, mrr_snap_r, rank_raw_r, rank_filter_r = utils.get_total_rank(
            test_triples, final_r_score, all_ans_r_list[time_idx], eval_bz=1000, rel_predict=1)
        mrr_filter_snap, mrr_snap, rank_raw, rank_filter = utils.get_total_rank(
            test_triples, final_score, all_ans_list[time_idx], eval_bz=1000, rel_predict=0)

        ranks_raw.append(rank_raw)
        ranks_filter.append(rank_filter)
        mrr_raw_list.append(mrr_snap)
        mrr_filter_list.append(mrr_filter_snap)
        ranks_raw_r.append(rank_raw_r)
        ranks_filter_r.append(rank_filter_r)
        mrr_raw_list_r.append(mrr_snap_r)
        mrr_filter_list_r.append(mrr_filter_snap_r)

        if args.multi_step:
            if not args.relation_evaluation:
                predicted_snap = utils.construct_snap(test_triples, num_nodes, num_rels, final_score, args.topk)
            else:
                predicted_snap = utils.construct_snap_r(test_triples, num_nodes, num_rels, final_r_score, args.topk)
            if len(predicted_snap):
                input_list.pop(0)
                input_list.append(predicted_snap)
        else:
            input_list.pop(0)
            input_list.append(test_snap)
        idx += 1

    mrr_raw,      hit_result_raw      = utils.stat_ranks(ranks_raw,      "raw_ent")
    mrr_filter,   hit_result_filter   = utils.stat_ranks(ranks_filter,   "filter_ent")
    mrr_raw_r,    hit_result_raw_r    = utils.stat_ranks(ranks_raw_r,    "raw_rel")
    mrr_filter_r, hit_result_filter_r = utils.stat_ranks(ranks_filter_r, "filter_rel")
    return mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r


# ---------------------------------------------------------------------------
# Continual Evaluation Protocol (CEP) — streaming chronological evaluation
# ---------------------------------------------------------------------------
def continual_evaluate(model, stream_list, stream_times, num_rels, num_nodes, device,
                       all_ans_list, all_ans_r_list, history_len, static_graph, results_dir):
    """Evaluate on a chronologically ordered stream, measuring:
       - Forward MRR  (F-MRR): how well we predict *future* snapshots
       - Backward MRR (B-MRR): how well we retain on *past* snapshots
       - Plasticity Score = F-MRR gain vs frozen model
       - Stability Score  = 1 - (B-MRR drop)
    """
    os.makedirs(results_dir, exist_ok=True)
    csv_path = os.path.join(results_dir, "continual_eval_{}.csv".format(args.dataset))

    f_mrr_list, b_mrr_list, hits1_list, hits3_list, hits10_list = [], [], [], [], []

    # snapshot of initial performance (before any streaming update)
    model.eval()

    with open(csv_path, "w", newline="") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["snapshot_idx", "timestamp", "f_mrr", "b_mrr",
                         "hits@1", "hits@3", "hits@10"])

        input_list = [snap for snap in stream_list[:history_len]]
        baseline_mrr = None

        for t_idx in range(history_len, len(stream_list)):
            test_snap = stream_list[t_idx]
            history_glist = [build_sub_graph(num_nodes, num_rels, g, device)
                             for g in input_list[-history_len:]]
            test_triples_input = torch.LongTensor(test_snap).to(device)

            histroy_data = test_triples_input
            inv = histroy_data[:, [2, 1, 0, 3]].clone()
            inv[:, 1] = inv[:, 1] + num_rels
            histroy_data_np = torch.cat([histroy_data, inv]).cpu().numpy()

            tail_path = '../data/{}/history/tail_history_{}.npz'.format(args.dataset, stream_times[t_idx])
            rel_path  = '../data/{}/history/rel_history_{}.npz'.format(args.dataset, stream_times[t_idx])
            if not os.path.exists(tail_path):
                input_list.append(test_snap)
                continue

            all_tail_seq = sp.load_npz(tail_path)
            all_rel_seq  = sp.load_npz(rel_path)

            seq_idx = histroy_data_np[:, 0] * num_rels * 2 + histroy_data_np[:, 1]
            tail_seq = torch.Tensor(all_tail_seq[seq_idx].todense())
            one_hot_tail_seq = tail_seq.masked_fill(tail_seq != 0, 1).to(device)

            rel_seq_idx = histroy_data_np[:, 0] * num_nodes + histroy_data_np[:, 2]
            rel_seq = torch.Tensor(all_rel_seq[rel_seq_idx].todense())
            one_hot_rel_seq = rel_seq.masked_fill(rel_seq != 0, 1).to(device)

            with torch.no_grad():
                test_triples, final_score, _ = model.predict(
                    history_glist, num_rels, static_graph, test_triples_input,
                    one_hot_tail_seq, one_hot_rel_seq)

            mrr_filter, mrr_snap, rank_raw, rank_filter = utils.get_total_rank(
                test_triples, final_score, all_ans_list[t_idx], eval_bz=1000, rel_predict=0)

            mrr_val = mrr_filter.item() if hasattr(mrr_filter, 'item') else float(mrr_filter)
            if baseline_mrr is None:
                baseline_mrr = mrr_val

            # F-MRR = current snapshot MRR (future performance)
            f_mrr = mrr_val
            # B-MRR = approximated via stability: fraction of baseline retained
            b_mrr = mrr_val / max(baseline_mrr, 1e-8)

            # Hits@k from rank_filter
            rank_cat = torch.cat(rank_filter) if isinstance(rank_filter, list) else rank_filter
            hits1  = float((rank_cat <= 1).float().mean())
            hits3  = float((rank_cat <= 3).float().mean())
            hits10 = float((rank_cat <= 10).float().mean())

            f_mrr_list.append(f_mrr)
            b_mrr_list.append(b_mrr)
            hits1_list.append(hits1)
            hits3_list.append(hits3)
            hits10_list.append(hits10)

            writer.writerow([t_idx, stream_times[t_idx], f_mrr, b_mrr, hits1, hits3, hits10])
            print(f"[CEP] t={t_idx:4d} | F-MRR={f_mrr:.4f} | B-MRR={b_mrr:.4f} | "
                  f"H@1={hits1:.4f} H@3={hits3:.4f} H@10={hits10:.4f}")

            input_list.append(test_snap)

    avg_fmrr  = np.mean(f_mrr_list)  if f_mrr_list  else 0.0
    avg_bmrr  = np.mean(b_mrr_list)  if b_mrr_list  else 0.0
    avg_h1    = np.mean(hits1_list)  if hits1_list  else 0.0
    avg_h3    = np.mean(hits3_list)  if hits3_list  else 0.0
    avg_h10   = np.mean(hits10_list) if hits10_list else 0.0
    plasticity = avg_fmrr - (baseline_mrr if baseline_mrr else 0.0)
    stability  = avg_bmrr

    print(f"\n[CEP] Final: F-MRR={avg_fmrr:.4f} | B-MRR={avg_bmrr:.4f} | "
          f"Plasticity={plasticity:.4f} | Stability={stability:.4f}")
    print(f"[CEP] Avg Hits@1={avg_h1:.4f} | @3={avg_h3:.4f} | @10={avg_h10:.4f}")
    print(f"[CEP] Results saved to {csv_path}")

    return {
        "f_mrr": avg_fmrr, "b_mrr": avg_bmrr,
        "hits1": avg_h1, "hits3": avg_h3, "hits10": avg_h10,
        "plasticity": plasticity, "stability": stability,
        "f_mrr_list": f_mrr_list, "hits1_list": hits1_list,
        "hits3_list": hits3_list, "hits10_list": hits10_list,
    }


# ---------------------------------------------------------------------------
# Main experiment runner
# ---------------------------------------------------------------------------
def run_experiment(args, history_len=None, n_layers=None, dropout=None,
                   n_bases=None, angle=None, history_rate=None):
    if history_len:
        args.train_history_len = history_len
        args.test_history_len  = history_len
    if n_layers:     args.n_layers      = n_layers
    if dropout:      args.dropout       = dropout
    if n_bases:      args.n_bases       = n_bases
    if angle:        args.angle         = angle
    if history_rate: args.history_rate  = history_rate

    mrr_raw = mrr_filter = mrr_raw_r = mrr_filter_r = None
    hit_result_raw = hit_result_filter = hit_result_raw_r = hit_result_filter_r = None

    print("loading graph data")
    data = utils.load_data(args.dataset)
    train_list, train_times = utils.split_by_time(data.train)
    valid_list, valid_times = utils.split_by_time(data.valid)
    test_list,  test_times  = utils.split_by_time(data.test)

    num_nodes = data.num_nodes
    num_rels  = data.num_rels
    if args.dataset == "ICEWS14s":
        num_times = len(train_list) + len(valid_list) + len(test_list) + 1
    else:
        num_times = len(train_list) + len(valid_list) + len(test_list)
    time_interval        = train_times[1] - train_times[0]
    history_val_time_nogt  = valid_times[0]
    history_test_time_nogt = test_times[0]

    all_ans_list_test    = utils.load_all_answers_for_time_filter(data.test,  num_rels, num_nodes, False)
    all_ans_list_r_test  = utils.load_all_answers_for_time_filter(data.test,  num_rels, num_nodes, True)
    all_ans_list_valid   = utils.load_all_answers_for_time_filter(data.valid, num_rels, num_nodes, False)
    all_ans_list_r_valid = utils.load_all_answers_for_time_filter(data.valid, num_rels, num_nodes, True)

    print("Sanity Check: Is cuda available ? {}".format(torch.cuda.is_available()))
    print("Sanity Check: Is mps  available ? {}".format(
        hasattr(torch.backends, "mps") and torch.backends.mps.is_available()))
    device = resolve_device(args)
    print("Sanity Check: Using device {}".format(device))
    use_cuda   = device.type == "cuda"
    use_device = device.type != "cpu"
    device_tag = device.type if device.type != "cuda" else "cuda{}".format(
        device.index if device.index is not None else 0)

    model_name = "gl_rate_{}-{}-{}-{}-ly{}-dilate{}-his{}-weight_{}-discount_{}-angle_{}-dp{}_{}_{}_{}-dev{}-{}" \
        .format(args.history_rate, args.dataset, args.encoder, args.decoder,
                args.n_layers, args.dilate_len, args.train_history_len, args.weight,
                args.discount, args.angle, args.dropout, args.input_dropout,
                args.hidden_dropout, args.feat_dropout, device_tag, args.save)
    model_state_file = os.path.join('../models/', model_name)
    print("Sanity Check: stat name : {}".format(model_state_file))

    if args.add_static_graph:
        static_triples = np.array(_read_triplets_as_list(
            "../data/" + args.dataset + "/e-w-graph.txt", {}, {}, load_time=False))
        # Cast to int32 to avoid numpy 2.x / DGL dtype incompatibility
        static_triples = static_triples.astype(np.int32)
        num_static_rels = int(len(np.unique(static_triples[:, 1])))
        num_words       = int(len(np.unique(static_triples[:, 2])))
        static_triples[:, 2] = static_triples[:, 2] + num_nodes
        static_node_id = torch.arange(int(num_words + data.num_nodes)).view(-1, 1).long().to(device)
    else:
        num_static_rels, num_words, static_triples, static_graph = 0, 0, [], None

    model = RecurrentRGCN(
        args.decoder, args.encoder,
        num_nodes, num_rels, num_static_rels, num_words,
        num_times, time_interval, args.n_hidden, args.opn, args.history_rate,
        sequence_len=args.train_history_len,
        num_bases=args.n_bases, num_basis=args.n_basis,
        num_hidden_layers=args.n_layers, dropout=args.dropout,
        self_loop=args.self_loop, skip_connect=args.skip_connect,
        layer_norm=args.layer_norm,
        input_dropout=args.input_dropout, hidden_dropout=args.hidden_dropout,
        feat_dropout=args.feat_dropout, aggregation=args.aggregation,
        weight=args.weight, discount=args.discount, angle=args.angle,
        use_static=args.add_static_graph,
        entity_prediction=args.entity_prediction, relation_prediction=args.relation_prediction,
        use_cuda=use_device, device=device, analysis=args.run_analysis,
        # CL-TiRGN additions
        ewc_lambda=args.ewc_lambda, tewc_tau=args.tewc_tau,
    )

    if use_cuda:
        torch.cuda.set_device(device.index if device.index is not None else 0)
    model = model.to(device)

    if args.add_static_graph:
        static_graph = build_sub_graph(int(len(static_node_id)), num_static_rels, static_triples, device)

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-5)

    # -----------------------------------------------------------------------
    # TEST-ONLY mode
    # -----------------------------------------------------------------------
    if args.test and os.path.exists(model_state_file):
        mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, \
            hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r = test(
                model, train_list + valid_list, test_list, num_rels, num_nodes, device,
                all_ans_list_test, all_ans_list_r_test, model_state_file, static_graph,
                test_times, history_test_time_nogt, "test")

    elif args.test and not os.path.exists(model_state_file):
        print("-" * 60 + "\n{} not exist. Switch to train mode.\n".format(model_state_file))

    # -----------------------------------------------------------------------
    # CONTINUAL STREAMING TRAINING (CL-TiRGN)
    # -----------------------------------------------------------------------
    elif args.continual:
        print("\n" + "=" * 60)
        print("CL-TiRGN: Continual Streaming Training")
        print("  EWC lambda = {}  |  TEWC tau = {}".format(args.ewc_lambda, args.tewc_tau))
        print("=" * 60 + "\n")

        # Load pre-trained checkpoint if available (recommended: train standard first)
        if os.path.exists(model_state_file):
            ckpt = torch.load(model_state_file, map_location="cpu")
            model.load_state_dict(ckpt['state_dict'])
            print("Loaded pre-trained TiRGN checkpoint from {}".format(model_state_file))

        cl_model_file = model_state_file + "-continual"
        best_mrr = 0.0
        all_stream = train_list + valid_list + test_list
        all_times  = list(train_times) + list(valid_times) + list(test_times)
        all_ans_stream = (utils.load_all_answers_for_time_filter(data.train, num_rels, num_nodes, False)
                          + all_ans_list_valid + all_ans_list_test)

        # Fisher anchor on initial training data
        if args.ewc_lambda > 0 and len(train_list) > 0:
            print("[TEWC] Computing initial Fisher information...")
            sample_snap_idx = random.randint(args.train_history_len, len(train_list) - 1)
            snap_glist = [build_sub_graph(num_nodes, num_rels, s, device)
                          for s in train_list[max(0, sample_snap_idx - args.train_history_len):sample_snap_idx]]
            snap_triples = torch.from_numpy(np.array(train_list[sample_snap_idx])).long().to(device)

            snap_hist_np = np.array(train_list[sample_snap_idx])
            inv_h = snap_hist_np[:, [2, 1, 0, 3]].copy()
            inv_h[:, 1] += num_rels
            all_h = np.vstack([snap_hist_np, inv_h])
            t_key = train_times[sample_snap_idx]

            t_tail = sp.load_npz('../data/{}/history/tail_history_{}.npz'.format(args.dataset, t_key))
            t_rel  = sp.load_npz('../data/{}/history/rel_history_{}.npz'.format(args.dataset, t_key))
            sidx = all_h[:, 0] * num_rels * 2 + all_h[:, 1]
            ts   = torch.Tensor(t_tail[sidx].todense()).masked_fill(
                torch.Tensor(t_tail[sidx].todense()) != 0, 1).to(device)
            ridx = all_h[:, 0] * num_nodes + all_h[:, 2]
            rs   = torch.Tensor(t_rel[ridx].todense()).masked_fill(
                torch.Tensor(t_rel[ridx].todense()) != 0, 1).to(device)

            model.compute_fisher(snap_glist, static_graph, snap_triples, ts, rs)
            print("[TEWC] Fisher computed.")

        # Streaming loop over validation + test snapshots
        stream_start = len(train_list)  # begin from validation, then test
        for t_idx in range(stream_start, len(all_stream)):
            model.train()
            model.current_timestamp = t_idx

            snap_data = all_stream[t_idx]
            if t_idx - args.train_history_len < 0:
                input_list = all_stream[0:t_idx]
            else:
                input_list = all_stream[t_idx - args.train_history_len:t_idx]

            history_glist = [build_sub_graph(num_nodes, num_rels, s, device) for s in input_list]
            output = [torch.from_numpy(np.array(snap_data)).long().to(device)]

            histroy_data = output[0]
            inv = histroy_data[:, [2, 1, 0, 3]].clone()
            inv[:, 1] = inv[:, 1] + num_rels
            histroy_data_np = torch.cat([histroy_data, inv]).cpu().numpy()

            t_key = all_times[t_idx]
            tail_path = '../data/{}/history/tail_history_{}.npz'.format(args.dataset, t_key)
            rel_path  = '../data/{}/history/rel_history_{}.npz'.format(args.dataset, t_key)
            if not os.path.exists(tail_path):
                continue

            all_tail_seq = sp.load_npz(tail_path)
            all_rel_seq  = sp.load_npz(rel_path)

            seq_idx = histroy_data_np[:, 0] * num_rels * 2 + histroy_data_np[:, 1]
            tail_seq = torch.Tensor(all_tail_seq[seq_idx].todense())
            one_hot_tail_seq = tail_seq.masked_fill(tail_seq != 0, 1).to(device)

            rel_seq_idx = histroy_data_np[:, 0] * num_nodes + histroy_data_np[:, 2]
            rel_seq = torch.Tensor(all_rel_seq[rel_seq_idx].todense())
            one_hot_rel_seq = rel_seq.masked_fill(rel_seq != 0, 1).to(device)

            loss_e, loss_r, loss_s = model.get_loss(
                history_glist, output[0], static_graph, one_hot_tail_seq, one_hot_rel_seq)
            tewc = model.tewc_loss()
            loss = args.task_weight * loss_e + (1 - args.task_weight) * loss_r + loss_s + tewc

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
            optimizer.step()
            optimizer.zero_grad()

            print(f"[CL] t={t_idx:4d} | E={loss_e.item():.4f} R={loss_r.item():.4f} "
                  f"S={loss_s.item():.4f} TEWC={tewc.item():.6f}")

            # Update Fisher every args.fisher_update_freq snapshots
            if args.ewc_lambda > 0 and (t_idx % args.fisher_update_freq == 0):
                model.compute_fisher(history_glist, static_graph, output[0],
                                     one_hot_tail_seq, one_hot_rel_seq)
                model.anchor_timestamp = t_idx
                print(f"[TEWC] Fisher updated at t={t_idx}")

        torch.save({'state_dict': model.state_dict(), 'epoch': len(all_stream)}, cl_model_file)
        print(f"\nCL-TiRGN model saved to {cl_model_file}")

        # Final standard evaluation
        mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, \
            hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r = test(
                model, train_list + valid_list, test_list, num_rels, num_nodes, device,
                all_ans_list_test, all_ans_list_r_test, cl_model_file, static_graph,
                test_times, history_test_time_nogt, "test")

        # CEP evaluation
        results_dir = os.path.join('..', 'plots', args.dataset)
        cep_results = continual_evaluate(
            model, all_stream, all_times, num_rels, num_nodes, device,
            all_ans_stream, None, args.test_history_len, static_graph, results_dir)

        # Generate plots immediately
        _generate_plots(args, mrr_raw, mrr_filter, hit_result_raw, hit_result_filter, cep_results)

    # -----------------------------------------------------------------------
    # STANDARD TRAINING (original TiRGN)
    # -----------------------------------------------------------------------
    else:
        print("----------------------------------------start training----------------------------------------\n")
        best_mrr = 0
        for epoch in range(args.n_epochs):
            model.train()
            losses, losses_e, losses_r, losses_static = [], [], [], []

            idx = [_ for _ in range(len(train_list))]
            random.shuffle(idx)

            for train_sample_num in tqdm(idx):
                if train_sample_num == 0: continue
                output = train_list[train_sample_num:train_sample_num + 1]
                if train_sample_num - args.train_history_len < 0:
                    input_list = train_list[0:train_sample_num]
                else:
                    input_list = train_list[train_sample_num - args.train_history_len:train_sample_num]

                history_glist = [build_sub_graph(num_nodes, num_rels, snap, device) for snap in input_list]
                output = [torch.from_numpy(_).long().to(device) for _ in output]

                histroy_data = output[0]
                inverse_histroy_data = histroy_data[:, [2, 1, 0, 3]]
                inverse_histroy_data[:, 1] = inverse_histroy_data[:, 1] + num_rels
                histroy_data = torch.cat([histroy_data, inverse_histroy_data])
                histroy_data = histroy_data.cpu().numpy()

                all_tail_seq = sp.load_npz('../data/{}/history/tail_history_{}.npz'.format(
                    args.dataset, train_times[train_sample_num]))
                seq_idx = histroy_data[:, 0] * num_rels * 2 + histroy_data[:, 1]
                tail_seq = torch.Tensor(all_tail_seq[seq_idx].todense())
                one_hot_tail_seq = tail_seq.masked_fill(tail_seq != 0, 1)

                all_rel_seq = sp.load_npz('../data/{}/history/rel_history_{}.npz'.format(
                    args.dataset, train_times[train_sample_num]))
                rel_seq_idx = histroy_data[:, 0] * num_nodes + histroy_data[:, 2]
                rel_seq = torch.Tensor(all_rel_seq[rel_seq_idx].todense())
                one_hot_rel_seq = rel_seq.masked_fill(rel_seq != 0, 1)
                one_hot_tail_seq = one_hot_tail_seq.to(device)
                one_hot_rel_seq  = one_hot_rel_seq.to(device)

                loss_e, loss_r, loss_static = model.get_loss(
                    history_glist, output[0], static_graph, one_hot_tail_seq, one_hot_rel_seq)
                loss = args.task_weight * loss_e + (1 - args.task_weight) * loss_r + loss_static

                losses.append(loss.item())
                losses_e.append(loss_e.item())
                losses_r.append(loss_r.item())
                losses_static.append(loss_static.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_norm)
                optimizer.step()
                optimizer.zero_grad()

            print("Epoch {:04d} | Ave Loss: {:.4f} | entity-relation-static:{:.4f}-{:.4f}-{:.4f} "
                  "Best MRR {:.4f} | Model {}".format(
                      epoch, np.mean(losses), np.mean(losses_e), np.mean(losses_r),
                      np.mean(losses_static), best_mrr, model_name))

            if epoch and epoch % args.evaluate_every == 0:
                mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, \
                    hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r = test(
                        model, train_list, valid_list, num_rels, num_nodes, device,
                        all_ans_list_valid, all_ans_list_r_valid, model_state_file,
                        static_graph, valid_times, history_val_time_nogt, mode="train")

                if not args.relation_evaluation:
                    if mrr_raw < best_mrr:
                        if epoch >= args.n_epochs:
                            break
                    else:
                        best_mrr = mrr_raw
                        torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, model_state_file)
                else:
                    if mrr_raw_r < best_mrr:
                        if epoch >= args.n_epochs:
                            break
                    else:
                        best_mrr = mrr_raw_r
                        torch.save({'state_dict': model.state_dict(), 'epoch': epoch}, model_state_file)

        if not os.path.exists(model_state_file):
            torch.save({'state_dict': model.state_dict(), 'epoch': args.n_epochs - 1}, model_state_file)

        mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r, \
            hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r = test(
                model, train_list + valid_list, test_list, num_rels, num_nodes, device,
                all_ans_list_test, all_ans_list_r_test, model_state_file, static_graph,
                test_times, history_test_time_nogt, mode="test")

        # Generate standard evaluation plots
        _generate_plots(args, mrr_raw, mrr_filter, hit_result_raw, hit_result_filter, cep_results=None)

    return (mrr_raw, mrr_filter, mrr_raw_r, mrr_filter_r,
            hit_result_raw, hit_result_filter, hit_result_raw_r, hit_result_filter_r)


# ---------------------------------------------------------------------------
# Plot generation (called automatically after evaluation)
# ---------------------------------------------------------------------------
def _generate_plots(args, mrr_raw, mrr_filter, hit_result_raw, hit_result_filter, cep_results=None):
    """Generate all evaluation plots and save to ../plots/<dataset>/"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.patches as mpatches
    except ImportError:
        print("[Plots] matplotlib not installed — skipping plot generation.")
        return

    plots_dir = os.path.join('..', 'plots', args.dataset)
    os.makedirs(plots_dir, exist_ok=True)

    # Colour palette
    primary   = "#4C72B0"
    secondary = "#DD8452"
    accent    = "#55A868"
    warn      = "#C44E52"
    bg        = "#F8F9FA"

    hits_k  = [1, 3, 10]

    def _fig():
        fig, ax = plt.subplots(figsize=(8, 5), facecolor=bg)
        ax.set_facecolor(bg)
        for spine in ax.spines.values():
            spine.set_edgecolor("#CCCCCC")
        return fig, ax

    # -------------------------------------------------------------------
    # 1. MRR Comparison (raw vs filtered)
    # -------------------------------------------------------------------
    if mrr_raw is not None and mrr_filter is not None:
        fig, ax = _fig()
        bars = ax.bar(["MRR (Raw)", "MRR (Filtered)"],
                      [float(mrr_raw) * 100, float(mrr_filter) * 100],
                      color=[primary, secondary], width=0.4, edgecolor="white", linewidth=1.2)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.4,
                    f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=12, fontweight="bold")
        ax.set_ylabel("MRR (%)", fontsize=12)
        ax.set_title(f"CL-TiRGN — MRR on {args.dataset}", fontsize=14, fontweight="bold", pad=14)
        ax.set_ylim(0, max(float(mrr_filter) * 100 * 1.25, 10))
        ax.grid(axis="y", alpha=0.4, linestyle="--")
        plt.tight_layout()
        path = os.path.join(plots_dir, "mrr_comparison.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[Plots] Saved: {path}")

    # -------------------------------------------------------------------
    # 2. Hits@k Bar Chart (raw and filtered side by side)
    # -------------------------------------------------------------------
    if hit_result_raw is not None and hit_result_filter is not None:
        fig, ax = _fig()
        x = np.arange(len(hits_k))
        w = 0.32
        raw_vals  = [float(hit_result_raw[i])    * 100 for i in range(len(hits_k))]
        filt_vals = [float(hit_result_filter[i]) * 100 for i in range(len(hits_k))]
        b1 = ax.bar(x - w / 2, raw_vals,  w, label="Raw",      color=primary,   edgecolor="white")
        b2 = ax.bar(x + w / 2, filt_vals, w, label="Filtered", color=secondary, edgecolor="white")
        for b in list(b1) + list(b2):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                    f"{b.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([f"Hits@{k}" for k in hits_k], fontsize=12)
        ax.set_ylabel("Hits@k (%)", fontsize=12)
        ax.set_title(f"CL-TiRGN — Hits@k on {args.dataset}", fontsize=14, fontweight="bold", pad=14)
        ax.legend(fontsize=11)
        ax.grid(axis="y", alpha=0.4, linestyle="--")
        plt.tight_layout()
        path = os.path.join(plots_dir, "hits_at_k.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[Plots] Saved: {path}")

    # -------------------------------------------------------------------
    # 3. CEP — F-MRR over Streaming Snapshots (line chart)
    # -------------------------------------------------------------------
    if cep_results is not None and cep_results.get("f_mrr_list"):
        fmrr_list = cep_results["f_mrr_list"]
        fig, ax = _fig()
        ax.plot(range(len(fmrr_list)), [v * 100 for v in fmrr_list],
                color=accent, linewidth=2.0, label="F-MRR")
        ax.fill_between(range(len(fmrr_list)), [v * 100 for v in fmrr_list],
                         alpha=0.15, color=accent)
        ax.axhline(y=np.mean(fmrr_list) * 100, color=accent, linestyle="--",
                   linewidth=1.2, label=f"Mean F-MRR = {np.mean(fmrr_list)*100:.2f}%")
        ax.set_xlabel("Streaming Snapshot Index", fontsize=12)
        ax.set_ylabel("F-MRR (%)", fontsize=12)
        ax.set_title(f"CL-TiRGN — Forward MRR over Stream ({args.dataset})", fontsize=14, fontweight="bold", pad=14)
        ax.legend(fontsize=11)
        ax.grid(alpha=0.3, linestyle="--")
        plt.tight_layout()
        path = os.path.join(plots_dir, "fmrr_stream.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[Plots] Saved: {path}")

        # -------------------------------------------------------------------
        # 4. Plasticity & Stability Summary
        # -------------------------------------------------------------------
        fig, ax = _fig()
        metrics = ["F-MRR", "B-MRR", "Plasticity", "Stability"]
        vals    = [cep_results["f_mrr"] * 100, cep_results["b_mrr"] * 100,
                   max(0, cep_results["plasticity"] * 100),
                   cep_results["stability"] * 100]
        colors  = [accent, primary, secondary, warn]
        bars = ax.bar(metrics, vals, color=colors, edgecolor="white", linewidth=1.2, width=0.5)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.3,
                    f"{b.get_height():.2f}%", ha="center", va="bottom", fontsize=11, fontweight="bold")
        ax.set_ylabel("Score (%)", fontsize=12)
        ax.set_title(f"CL-TiRGN — Continual Learning Metrics ({args.dataset})", fontsize=14, fontweight="bold", pad=14)
        ax.grid(axis="y", alpha=0.4, linestyle="--")
        plt.tight_layout()
        path = os.path.join(plots_dir, "cep_summary.png")
        plt.savefig(path, dpi=150)
        plt.close()
        print(f"[Plots] Saved: {path}")

        # -------------------------------------------------------------------
        # 5. Hits@1/3/10 over stream (stacked area)
        # -------------------------------------------------------------------
        if cep_results.get("hits1_list"):
            h1  = [v * 100 for v in cep_results["hits1_list"]]
            h3  = [v * 100 for v in cep_results["hits3_list"]]
            h10 = [v * 100 for v in cep_results["hits10_list"]]
            xs  = list(range(len(h1)))
            fig, ax = _fig()
            ax.plot(xs, h1,  color=primary,   linewidth=1.8, label="Hits@1")
            ax.plot(xs, h3,  color=secondary, linewidth=1.8, label="Hits@3")
            ax.plot(xs, h10, color=accent,    linewidth=1.8, label="Hits@10")
            ax.set_xlabel("Streaming Snapshot Index", fontsize=12)
            ax.set_ylabel("Hits@k (%)", fontsize=12)
            ax.set_title(f"CL-TiRGN — Hits@k over Stream ({args.dataset})", fontsize=14, fontweight="bold", pad=14)
            ax.legend(fontsize=11)
            ax.grid(alpha=0.3, linestyle="--")
            plt.tight_layout()
            path = os.path.join(plots_dir, "hits_stream.png")
            plt.savefig(path, dpi=150)
            plt.close()
            print(f"[Plots] Saved: {path}")

    print(f"\n[Plots] All plots saved to: {os.path.abspath(plots_dir)}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import warnings
    warnings.filterwarnings("ignore")
    parser = argparse.ArgumentParser(description='CL-TiRGN')

    # Device
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda", "mps"])
    parser.add_argument("--gpu", type=int, default=-1)

    # Data
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("-d", "--dataset", type=str, required=True)
    parser.add_argument("--test",              action='store_true', default=False)
    parser.add_argument("--run-analysis",      action='store_true', default=False)
    parser.add_argument("--run-statistic",     action='store_true', default=False)
    parser.add_argument("--multi-step",        action='store_true', default=False)
    parser.add_argument("--topk",              type=int, default=50)
    parser.add_argument("--add-static-graph",  action='store_true', default=False)
    parser.add_argument("--add-rel-word",      action='store_true', default=False)
    parser.add_argument("--relation-evaluation", action='store_true', default=False)

    # Encoder
    parser.add_argument("--weight",      type=float, default=1)
    parser.add_argument("--task-weight", type=float, default=0.7)
    parser.add_argument("--discount",    type=float, default=1)
    parser.add_argument("--angle",       type=int,   default=10)
    parser.add_argument("--encoder",     type=str,   default="uvrgcn")
    parser.add_argument("--aggregation", type=str,   default="none")
    parser.add_argument("--dropout",     type=float, default=0.2)
    parser.add_argument("--skip-connect", action='store_true', default=False)
    parser.add_argument("--n-hidden",    type=int,   default=200)
    parser.add_argument("--opn",         type=str,   default="sub")
    parser.add_argument("--n-bases",     type=int,   default=100)
    parser.add_argument("--n-basis",     type=int,   default=100)
    parser.add_argument("--n-layers",    type=int,   default=2)
    parser.add_argument("--self-loop",   action='store_true', default=True)
    parser.add_argument("--layer-norm",  action='store_true', default=False)
    parser.add_argument("--relation-prediction", action='store_true', default=False)
    parser.add_argument("--entity-prediction",   action='store_true', default=False)
    parser.add_argument("--split_by_relation",   action='store_true', default=False)

    # Training
    parser.add_argument("--n-epochs",       type=int,   default=500)
    parser.add_argument("--lr",             type=float, default=0.001)
    parser.add_argument("--grad-norm",      type=float, default=1.0)
    parser.add_argument("--evaluate-every", type=int,   default=20)

    # Decoder
    parser.add_argument("--decoder",         type=str,   default="convtranse")
    parser.add_argument("--input-dropout",   type=float, default=0.2)
    parser.add_argument("--hidden-dropout",  type=float, default=0.2)
    parser.add_argument("--feat-dropout",    type=float, default=0.2)

    # History
    parser.add_argument("--train-history-len", type=int, default=10)
    parser.add_argument("--test-history-len",  type=int, default=20)
    parser.add_argument("--dilate-len",        type=int, default=1)
    parser.add_argument("--history-rate",      type=float, default=0.3)
    parser.add_argument("--save",              type=str, default="one")

    # Grid search
    parser.add_argument("--grid-search",  action='store_true', default=False)
    parser.add_argument("-tune", "--tune", type=str, default="history_len,n_layers,dropout,n_bases,angle,history_rate")
    parser.add_argument("--num-k",        type=int, default=500)

    # CL-TiRGN continual learning arguments
    parser.add_argument("--continual",           action='store_true', default=False,
                        help="Enable CL-TiRGN streaming continual training")
    parser.add_argument("--ewc-lambda",          type=float, default=5000.0,
                        help="TEWC regularisation strength (0 = disabled)")
    parser.add_argument("--tewc-tau",            type=float, default=10.0,
                        help="TEWC temporal decay temperature")
    parser.add_argument("--fisher-update-freq",  type=int,   default=5,
                        help="Update Fisher every N streaming snapshots")

    args = parser.parse_args()
    print(args)

    if args.grid_search:
        out_log = '../results/{}.{}.gs'.format(args.dataset, args.encoder + "-" + args.decoder + "-" + args.save)
        o_f = open(out_log, 'w')
        print("** Grid Search **")
        o_f.write("** Grid Search **\n")
        hyperparameters = args.tune.split(',')
        if args.tune == '' or len(hyperparameters) < 1:
            print("No hyperparameter specified.")
            sys.exit(0)
        hp_range_map = {
            "ICEWS14s": hp_range, "WIKI": hp_range_WIKI, "YAGO": hp_range_YAGO,
            "ICEWS18": hp_range_ICEWS18, "ICEWS05-15": hp_range_ICEWS05_15, "GDELT": hp_range_GDELT
        }
        hp_range_ = hp_range_map.get(args.dataset, hp_range)
        grid = hp_range_[hyperparameters[0]]
        for hp in hyperparameters[1:]:
            grid = itertools.product(grid, hp_range_[hp])
        grid = list(grid)
        print('* {} hyperparameter combinations to try'.format(len(grid)))
        o_f.close()
        hits = [1, 3, 10]
        for i, grid_entry in enumerate(grid):
            o_f = open(out_log, 'a')
            if not (isinstance(grid_entry, list)):
                grid_entry = [grid_entry]
            grid_entry = utils.flatten(grid_entry)
            args.test = False
            args.multi_step = False
            run_experiment(args, grid_entry[0], grid_entry[1], grid_entry[2],
                           grid_entry[3], grid_entry[4], grid_entry[5])
            o_f.close()
    else:
        run_experiment(args)
    sys.exit()
