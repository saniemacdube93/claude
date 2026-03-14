import os
import numpy as np
from scipy import sparse
import scipy.sparse as sp
from tqdm import tqdm
import argparse
import multiprocessing as mp
from multiprocessing import Pool

# Global variables for shared access in worker processes
_unique_triples = None
_num_e = None
_num_r = None
_dataset = None
_save_dir = None

def init_worker(shared_triples, num_e, num_r, dataset, save_dir):
    global _unique_triples, _num_e, _num_r, _dataset, _save_dir
    _unique_triples = shared_triples
    _num_e = num_e
    _num_r = num_r
    _dataset = dataset
    _save_dir = save_dir

def save_history_slice(args):
    tim, k = args
    
    tail_path = os.path.join(_save_dir, 'tail_history_{}.npz'.format(tim))
    rel_path  = os.path.join(_save_dir, 'rel_history_{}.npz'.format(tim))
    
    if os.path.exists(tail_path) and os.path.exists(rel_path):
        return

    if k == 0:
        tail_seq = sp.csr_matrix((_num_e * _num_r, _num_e))
        rel_seq = sp.csr_matrix((_num_e * (_num_r // 2 * 2), _num_r)) # Adjusted for consistency
    else:
        active = _unique_triples[:k]
        
        # entity history
        row = active[:, 0] * _num_r + active[:, 1]
        col = active[:, 2]
        d = np.ones(len(row))
        tail_seq = sp.csr_matrix((d, (row, col)), shape=(_num_e * _num_r, _num_e))

        # relation history
        num_r_raw = _num_r // 2
        rel_row = active[:, 0] * _num_e + active[:, 2]
        rel_col = active[:, 1]
        rel_d = np.ones(len(rel_row))
        rel_seq = sp.csr_matrix((rel_d, (rel_row, rel_col)), shape=(_num_e * _num_e, _num_r))
    
    sp.save_npz(tail_path, tail_seq)
    sp.save_npz(rel_path, rel_seq)

def load_all_quadruples(inPath):
    quadrupleList = []
    for fileName in ['train.txt', 'valid.txt', 'test.txt']:
        p = os.path.join(inPath, fileName)
        if not os.path.exists(p): continue
        with open(p, 'r') as fr:
            for line in fr:
                line_split = line.split()
                quadrupleList.append([int(line_split[0]), int(line_split[1]), int(line_split[2]), int(line_split[3])])
    return np.asarray(quadrupleList)

def get_total_number(inPath):
    with open(os.path.join(inPath, 'stat.txt'), 'r') as fr:
        for line in fr:
            line_split = line.split()
            return int(line_split[0]), int(line_split[1])

def main():
    args_p = argparse.ArgumentParser()
    args_p.add_argument('--dataset', type=str, default='ICEWS14s')
    args_p.add_argument('--workers', type=int, default=8)
    args_ext = args_p.parse_args()
    print(args_ext)

    inPath = '../data/{}'.format(args_ext.dataset)
    all_data = load_all_quadruples(inPath)
    num_e, num_r_raw = get_total_number(inPath)
    num_r = num_r_raw * 2
    
    save_dir = os.path.join(inPath, 'history')
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    all_times = np.unique(all_data[:, 3])
    all_times.sort()

    print("Pre-calculating history prefixes...")
    # Add inverse relations
    inv_data = all_data.copy()
    inv_data[:, [0, 2]] = inv_data[:, [2, 0]]
    inv_data[:, 1] += num_r_raw
    full_data = np.concatenate([all_data, inv_data], axis=0)
    
    # Sort by time to find first seen times
    full_data = full_data[full_data[:, 3].argsort()]
    unique_triples, first_indices = np.unique(full_data[:, :3], axis=0, return_index=True)
    first_seen_times = full_data[first_indices, 3]
    
    # Sort unique_triples by first_seen_time so that for any t, history is a prefix [:k]
    sort_idx = first_seen_times.argsort()
    unique_triples = unique_triples[sort_idx]
    sorted_times = first_seen_times[sort_idx]

    tasks = []
    for tim in tqdm(all_times, desc="Preparing tasks"):
        k = np.searchsorted(sorted_times, tim, side='left')
        tasks.append((tim, k))

    print(f"Starting {len(tasks)} parallel workers...")
    # Use 'forkserver' or 'fork' if possible to avoid duplicating unique_triples
    # 'fork' is standard on Unix and fast.
    try:
        mp.set_start_method('fork')
    except RuntimeError:
        pass

    with Pool(args_ext.workers, initializer=init_worker, 
              initargs=(unique_triples, num_e, num_r, args_ext.dataset, save_dir)) as p:
        list(tqdm(p.imap_unordered(save_history_slice, tasks), total=len(tasks), desc="Processing"))

if __name__ == '__main__':
    main()
