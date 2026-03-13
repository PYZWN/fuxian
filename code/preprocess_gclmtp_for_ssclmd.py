#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
GCLMTP 数据的 SSCLMD 式预处理脚本。

SSCLMD 使用前需先跑：
  1. data_preparation.py  → 得到 lnc/mi/dis 属性图 (*_att_graph.txt)
  2. calculating_similarity.py → 得到拓扑图内边 (one_hot_*_sim_*.txt)

使用 GCLMTP 数据时，若未跑上述两步，当前是直接使用 GCLMTP 自带的 fusion_sim。
本脚本对 GCLMTP 数据做与 SSCLMD 一致的预处理，生成 one_hot_*_sim 和 *_att_graph，
训练时即可与 SSCLMD 流程一致（拓扑图用 GIP+融合+阈值，属性图用 fusion 的 kNN）。

用法（在 SSCLMD/code 下）:
  python preprocess_gclmtp_for_ssclmd.py --dataset 1
  python preprocess_gclmtp_for_ssclmd.py --dataset 2
  python preprocess_gclmtp_for_ssclmd.py --dataset 1 2
"""

import os
import sys
import argparse
import numpy as np

# 复用 calculating_similarity 的 GIP + 融合 + 阈值
from calculating_similarity import (
    calculate_GaussianKernel_sim,
    fuse_similarity,
)


def construct_knn_graph(sim_matrix, top_k=22):
    num_nodes = sim_matrix.shape[0]
    knn_matrix = np.zeros((num_nodes, num_nodes))
    for i in range(num_nodes):
        sorted_indices = np.argsort(-sim_matrix[i, :])[:top_k]
        for j in sorted_indices:
            knn_matrix[i][j] = 1
            knn_matrix[j][i] = 1
    knn_matrix = knn_matrix - np.diag(np.diag(knn_matrix))
    return knn_matrix


def _detect_zero_based(pairs: np.ndarray) -> np.ndarray:
    if pairs.size == 0:
        return pairs
    if pairs.min() >= 1:
        return pairs.astype(np.int64) - 1
    return pairs.astype(np.int64)


def _build_matrix_from_pairs(pairs: np.ndarray, n_row: int, n_col: int) -> np.ndarray:
    if pairs.size == 0:
        return np.zeros((n_row, n_col), dtype=np.float32)
    pairs = _detect_zero_based(pairs)
    mat = np.zeros((n_row, n_col), dtype=np.float32)
    mat[pairs[:, 0], pairs[:, 1]] = 1.0
    return mat


def load_gclmtp_dataset1(base_dir: str):
    d1 = os.path.join(base_dir, "dataset1")
    lda = np.loadtxt(os.path.join(d1, "lnc_dis_association.txt"))
    mda = np.loadtxt(os.path.join(d1, "mi_dis.txt"))
    lmi = np.loadtxt(os.path.join(d1, "lnc_mi_interaction.txt"))
    return lda, mda, lmi, d1


def load_gclmtp_dataset2(base_dir: str):
    d2 = os.path.join(base_dir, "dataset2")

    def load_pairs(fname):
        arr = np.loadtxt(os.path.join(d2, fname), dtype=np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    lda_pairs = np.vstack([load_pairs("lnc_dis_train_id1.txt"), load_pairs("lnc_dis_test_id1.txt")])
    lda_pairs = _detect_zero_based(lda_pairs)
    n_lnc = int(lda_pairs[:, 0].max()) + 1
    n_dis = int(lda_pairs[:, 1].max()) + 1
    lda = _build_matrix_from_pairs(lda_pairs, n_lnc, n_dis)

    mda_pairs = np.vstack([load_pairs("mi_dis_train_id1.txt"), load_pairs("mi_dis_test_id1.txt")])
    mda_pairs = _detect_zero_based(mda_pairs)
    n_mi = int(mda_pairs[:, 0].max()) + 1
    n_dis2 = int(mda_pairs[:, 1].max()) + 1
    n_dis = max(n_dis, n_dis2)
    mda = _build_matrix_from_pairs(mda_pairs, n_mi, n_dis)

    lmi_pairs = np.vstack([load_pairs("mi_lnc_train_id1.txt"), load_pairs("mi_lnc_test_id1.txt")])
    lmi_pairs = _detect_zero_based(lmi_pairs)
    lmi_pairs = np.column_stack([lmi_pairs[:, 1], lmi_pairs[:, 0]])
    n_lnc2 = int(lmi_pairs[:, 0].max()) + 1
    n_mi2 = int(lmi_pairs[:, 1].max()) + 1
    n_lnc, n_mi = max(n_lnc, n_lnc2), max(n_mi, n_mi2)
    lmi = _build_matrix_from_pairs(lmi_pairs, n_lnc, n_mi)

    return lda, mda, lmi, d2


def run_preprocess_for_dir(lda, mda, lmi, out_dir: str, top_k: int = 22):
    lnc_dis, mi_dis, lnc_mi = lda, mda, lmi

    # 三组 (alpha, theta)：LDA 0.9/0.6, MDA 0.9/0.5, LMI 0.5/0.5
    param_sets = [(0.9, 0.6), (0.9, 0.5), (0.5, 0.5)]

    for a, b in param_sets:
        lnc_gau_1 = calculate_GaussianKernel_sim(lnc_dis)
        lnc_gau_2 = calculate_GaussianKernel_sim(lnc_mi)
        lnc_sim = fuse_similarity(lnc_gau_1, lnc_gau_2, a, b)
        np.savetxt(os.path.join(out_dir, f"one_hot_lnc_sim_{a}{b}.txt"), lnc_sim)

        mi_gau_1 = calculate_GaussianKernel_sim(mi_dis)
        mi_gau_2 = calculate_GaussianKernel_sim(lnc_mi.T)
        mi_sim = fuse_similarity(mi_gau_1, mi_gau_2, a, b)
        np.savetxt(os.path.join(out_dir, f"one_hot_mi_sim_{a}{b}.txt"), mi_sim)

        dis_gau_1 = calculate_GaussianKernel_sim(lnc_dis.T)
        dis_gau_2 = calculate_GaussianKernel_sim(mi_dis.T)
        dis_sim = fuse_similarity(dis_gau_1, dis_gau_2, a, b)
        np.savetxt(os.path.join(out_dir, f"one_hot_dis_sim_{a}{b}.txt"), dis_sim)
        print(f"  Saved one_hot_*_sim_{a}{b}.txt")

    # 属性图：用 fusion_sim 做 kNN（与 SSCLMD 用 k-mer 做 kNN 思路一致，GCLMTP 无序列时用融合相似度）
    lnc_fusion = np.loadtxt(os.path.join(out_dir, "lnc_fusion_sim.txt"))
    mi_fusion = np.loadtxt(os.path.join(out_dir, "mi_fusion_sim.txt"))
    dis_fusion = np.loadtxt(os.path.join(out_dir, "dis_fusion_sim.txt"))

    for name, sim in [("lnc", lnc_fusion), ("mi", mi_fusion), ("dis", dis_fusion)]:
        att = construct_knn_graph(sim, top_k=top_k)
        np.savetxt(os.path.join(out_dir, f"{name}_att_graph.txt"), att, fmt="%d")
    print("  Saved lnc_att_graph.txt, mi_att_graph.txt, dis_att_graph.txt")


def main():
    parser = argparse.ArgumentParser(description="Preprocess GCLMTP data with SSCLMD-style GIP and kNN.")
    parser.add_argument("--dataset", nargs="+", type=int, default=[1], choices=[1, 2],
                        help="Which GCLMTP dataset(s) to preprocess (1 and/or 2).")
    parser.add_argument("--gclmtp_data", type=str, default=None,
                        help="Path to GCLMTP/data. Default: ../.. from code dir.")
    parser.add_argument("--top_k", type=int, default=22, help="k for kNN attribute graph.")
    args = parser.parse_args()

    base_dir = args.gclmtp_data
    if base_dir is None:
        base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "GCLMTP", "data")
    if not os.path.isdir(base_dir):
        print(f"GCLMTP data dir not found: {base_dir}", file=sys.stderr)
        sys.exit(1)

    for ds in args.dataset:
        print(f"Preprocessing GCLMTP dataset{ds} ...")
        if ds == 1:
            lda, mda, lmi, out_dir = load_gclmtp_dataset1(base_dir)
        else:
            lda, mda, lmi, out_dir = load_gclmtp_dataset2(base_dir)
        run_preprocess_for_dir(lda, mda, lmi, out_dir, top_k=args.top_k)
        print(f"Done: {out_dir}")
    print("Preprocess finished. You can run main.py with --data_source gclmtp_d1 (or gclmtp_d2).")


if __name__ == "__main__":
    main()
