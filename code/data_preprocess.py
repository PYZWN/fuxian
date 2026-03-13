from sklearn.model_selection import KFold
from torch_geometric.data import Data
from torch.utils.data import Dataset, DataLoader
from utils import *
import numpy as np
import torch
import scipy.sparse as sp
import os
from parms_setting import settings


class Data_class(Dataset):

    def __init__(self, triple):
        self.entity1 = triple[:, 0]
        self.entity2 = triple[:, 1]
        self.label = triple[:, 2]

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):

        return self.label[index], (self.entity1[index], self.entity2[index])


def _create_folds_cv1(positive, negative_all, n_splits, seed):
    """
    5-cv1：阳性随机 n_splits 份；
    每折训练集 = 4 份阳性 + 等量随机阴性，测试集 = 1 份阳性 + 全部阴性。
    返回: list[(train_data, test_data)]，其中 data 形状为 (n, 3)，最后一列为标签 1/0。
    """
    rng = np.random.default_rng(seed)
    pos = positive.copy()
    rng.shuffle(pos)
    pos_splits = np.array_split(pos, n_splits)
    folds = []
    n_neg_all = negative_all.shape[0]
    for fold in range(n_splits):
        test_pos = pos_splits[fold]
        train_pos = np.vstack([pos_splits[i] for i in range(n_splits) if i != fold])
        n_train_pos = train_pos.shape[0]
        # 训练集阴性：从全部阴性中随机抽取与训练阳性数量相等的样本
        idx = rng.choice(n_neg_all, size=min(n_train_pos, n_neg_all), replace=(n_train_pos > n_neg_all))
        train_neg = negative_all[idx]
        # 训练集
        train_labels = np.concatenate([np.ones(train_pos.shape[0], dtype=np.int64),
                                       np.zeros(train_neg.shape[0], dtype=np.int64)]).reshape(-1, 1)
        train_pairs = np.vstack([train_pos, train_neg])
        train_data = np.concatenate([train_pairs, train_labels], axis=1)
        # 测试集：该折阳性 + 全部阴性
        test_labels = np.concatenate([np.ones(test_pos.shape[0], dtype=np.int64),
                                      np.zeros(negative_all.shape[0], dtype=np.int64)]).reshape(-1, 1)
        test_pairs = np.vstack([test_pos, negative_all])
        test_data = np.concatenate([test_pairs, test_labels], axis=1)
        folds.append((train_data, test_data))
    return folds


def _create_folds_cv2(positive, negative_all, n_splits, seed):
    """
    5-cv2：平衡集（全部阳性 + 等量阴性）随机 n_splits 份；
    每折 1 份测试、其余训练。
    返回: list[(train_data, test_data)]，结构同上。
    """
    rng = np.random.default_rng(seed)
    pos = positive.copy()
    rng.shuffle(pos)
    n_pos = pos.shape[0]
    n_neg_all = negative_all.shape[0]
    n_sample_neg = min(n_pos, n_neg_all)
    idx = rng.choice(n_neg_all, size=n_sample_neg, replace=False)
    neg_samp = negative_all[idx]
    pairs = np.vstack([pos, neg_samp])
    labels = np.concatenate([np.ones(n_pos, dtype=np.int64),
                             np.zeros(n_sample_neg, dtype=np.int64)]).reshape(-1, 1)
    all_data = np.concatenate([pairs, labels], axis=1)
    rng.shuffle(all_data)
    splits = np.array_split(all_data, n_splits)
    folds = []
    for fold in range(n_splits):
        test_data = splits[fold]
        train_data = np.vstack([splits[i] for i in range(n_splits) if i != fold])
        folds.append((train_data, test_data))
    return folds


def _detect_zero_based(pairs: np.ndarray) -> np.ndarray:
    """将可能是 1-based 的 (n,2) 索引对标准化为 0-based。"""
    if pairs.size == 0:
        return pairs
    if pairs.min() >= 1:
        return pairs.astype(np.int64) - 1
    return pairs.astype(np.int64)


def _build_matrix_from_pairs(pairs: np.ndarray, n_row: int = None, n_col: int = None) -> np.ndarray:
    """根据 (row, col) 索引对构造 0/1 矩阵。"""
    if pairs.size == 0:
        if n_row is None or n_col is None:
            raise ValueError("Cannot infer matrix shape from empty pairs.")
        return np.zeros((n_row, n_col), dtype=np.float32)
    pairs = _detect_zero_based(pairs)
    if n_row is None:
        n_row = int(pairs[:, 0].max()) + 1
    if n_col is None:
        n_col = int(pairs[:, 1].max()) + 1
    mat = np.zeros((n_row, n_col), dtype=np.float32)
    mat[pairs[:, 0], pairs[:, 1]] = 1.0
    return mat


def _load_gclmtp_dataset1(base_dir: str):
    """从 GCLMTP/data/dataset1 读取三种关联矩阵和相似度/融合相似度矩阵。"""
    d1_dir = os.path.join(base_dir, "dataset1")
    lda_mat = np.loadtxt(os.path.join(d1_dir, "lnc_dis_association.txt"))
    mda_mat = np.loadtxt(os.path.join(d1_dir, "mi_dis.txt"))
    lmi_mat = np.loadtxt(os.path.join(d1_dir, "lnc_mi_interaction.txt"))

    # 相似度/融合相似度
    lnc_fusion = np.loadtxt(os.path.join(d1_dir, "lnc_fusion_sim.txt"))
    mi_fusion = np.loadtxt(os.path.join(d1_dir, "mi_fusion_sim.txt"))
    dis_fusion = np.loadtxt(os.path.join(d1_dir, "dis_fusion_sim.txt"))

    # 这里简单地将融合相似度同时作为 topology 相似度和 attribute 图
    return {
        "lda": lda_mat,
        "mda": mda_mat,
        "lmi": lmi_mat,
        "l_l_t": lnc_fusion,
        "m_m_t": mi_fusion,
        "d_d_t": dis_fusion,
        "l_l_f": lnc_fusion,
        "m_m_f": mi_fusion,
        "d_d_f": dis_fusion,
    }


def _load_gclmtp_dataset2(base_dir: str):
    """从 GCLMTP/data/dataset2 使用 train/test id 构造三种关联矩阵和相似度矩阵。"""
    d2_dir = os.path.join(base_dir, "dataset2")

    def _load_pairs(fname):
        path = os.path.join(d2_dir, fname)
        arr = np.loadtxt(path, dtype=np.int64)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    # LDA: lnc-dis
    lda_pairs = np.vstack([
        _load_pairs("lnc_dis_train_id1.txt"),
        _load_pairs("lnc_dis_test_id1.txt"),
    ])
    lda_pairs = _detect_zero_based(lda_pairs)
    n_lnc = int(lda_pairs[:, 0].max()) + 1
    n_dis = int(lda_pairs[:, 1].max()) + 1
    lda_mat = _build_matrix_from_pairs(lda_pairs, n_lnc, n_dis)

    # MDA: mi-dis
    mda_pairs = np.vstack([
        _load_pairs("mi_dis_train_id1.txt"),
        _load_pairs("mi_dis_test_id1.txt"),
    ])
    mda_pairs = _detect_zero_based(mda_pairs)
    n_mi = int(mda_pairs[:, 0].max()) + 1
    n_dis2 = int(mda_pairs[:, 1].max()) + 1
    n_dis = max(n_dis, n_dis2)
    mda_mat = _build_matrix_from_pairs(mda_pairs, n_mi, n_dis)

    # LMI: mi-lnc，注意需要转置成 (lnc, mi)
    lmi_pairs_mi_lnc = np.vstack([
        _load_pairs("mi_lnc_train_id1.txt"),
        _load_pairs("mi_lnc_test_id1.txt"),
    ])
    lmi_pairs_mi_lnc = _detect_zero_based(lmi_pairs_mi_lnc)
    # swap to (lnc, mi)
    lmi_pairs = np.vstack([lmi_pairs_mi_lnc[:, 1], lmi_pairs_mi_lnc[:, 0]]).T
    n_lnc2 = int(lmi_pairs[:, 0].max()) + 1
    n_mi2 = int(lmi_pairs[:, 1].max()) + 1
    n_lnc = max(n_lnc, n_lnc2)
    n_mi = max(n_mi, n_mi2)
    lmi_mat = _build_matrix_from_pairs(lmi_pairs, n_lnc, n_mi)

    # 融合相似度
    lnc_fusion = np.loadtxt(os.path.join(d2_dir, "lnc_fusion_sim.txt"))
    mi_fusion = np.loadtxt(os.path.join(d2_dir, "mi_fusion_sim.txt"))
    dis_fusion = np.loadtxt(os.path.join(d2_dir, "dis_fusion_sim.txt"))

    return {
        "lda": lda_mat,
        "mda": mda_mat,
        "lmi": lmi_mat,
        "l_l_t": lnc_fusion,
        "m_m_t": mi_fusion,
        "d_d_t": dis_fusion,
        "l_l_f": lnc_fusion,
        "m_m_f": mi_fusion,
        "d_d_f": dis_fusion,
    }


def load_data(args, n_splits=5):
    """
    读取正负样本，根据 cv_strategy 生成 5 折 (5-cv1 或 5-cv2)，
    然后为每折构建拓扑图/属性图和 DataLoader。
    """
    cv_strategy = getattr(args, "cv_strategy", "cv2")
    data_source = getattr(args, "data_source", "ssclmd_d1")

    _BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    ssclmd_data_root = os.path.join(_BASE_DIR, "..", "data")
    gclmtp_data_root = os.path.join(_BASE_DIR, "..", "..", "GCLMTP", "data")

    # 根据数据源准备正负样本
    if data_source.startswith("ssclmd"):
        print(f"Loading SSCLMD data from {args.in_file}, seed={args.seed}, cv_strategy={cv_strategy}...")
        positive = np.loadtxt(args.in_file, dtype=np.int64)
        negative_all = np.loadtxt(args.neg_sample, dtype=np.int64)
        print(f"Positive examples: {positive.shape[0]}, Negative pool: {negative_all.shape[0]}.")
    else:
        print(f"Loading GCLMTP data (source={data_source}), seed={args.seed}, cv_strategy={cv_strategy}...")
        if data_source == "gclmtp_d1":
            mats = _load_gclmtp_dataset1(gclmtp_data_root)
        elif data_source == "gclmtp_d2":
            mats = _load_gclmtp_dataset2(gclmtp_data_root)
        else:
            raise ValueError(f"Unknown data_source: {data_source}")

        if args.task_type == "LDA":
            assoc = mats["lda"]
        elif args.task_type == "MDA":
            assoc = mats["mda"]
        elif args.task_type == "LMI":
            assoc = mats["lmi"]
        else:
            raise ValueError(f"Unsupported task_type: {args.task_type}")

        # 正负样本对：从矩阵中直接构造；(row, col) 与 assoc 的 (n_row, n_col) 一致，保证 0-based
        pos_idx = np.argwhere(assoc == 1)
        neg_idx = np.argwhere(assoc == 0)
        positive = pos_idx.astype(np.int64)
        negative_all = neg_idx.astype(np.int64)
        # 若存在 1-based 索引则转为 0-based，并裁剪到矩阵范围内
        n_row, n_col = assoc.shape
        for arr in (positive, negative_all):
            if arr.size > 0 and arr.min() >= 1:
                arr -= 1
            arr[:, 0] = np.clip(arr[:, 0], 0, n_row - 1)
            arr[:, 1] = np.clip(arr[:, 1], 0, n_col - 1)
        print(f"GCLMTP {data_source} {args.task_type}: Positive={positive.shape[0]}, Negative pool={negative_all.shape[0]}.")

    if cv_strategy == "cv1":
        folds = _create_folds_cv1(positive, negative_all, n_splits, args.seed)
    else:
        folds = _create_folds_cv2(positive, negative_all, n_splits, args.seed)

    cv_train_loaders = []
    cv_test_loaders = []

    data_s = data_f = None

    # 基础数据目录
    if data_source == "ssclmd_d1":
        _DATA_DIR = os.path.join(ssclmd_data_root, "dataset1")
    elif data_source == "ssclmd_d2":
        _DATA_DIR = os.path.join(ssclmd_data_root, "dataset2")
    else:
        _DATA_DIR = None  # GCLMTP 不使用 SSCLMD data 目录

    for fold_idx, (train_data, test_data) in enumerate(folds):
        print(f"Preparing graphs for fold {fold_idx + 1}/{n_splits}...")
        train_positive = train_data[train_data[:, 2] == 1][:, :2]

        # Construct adjacency
        if data_source.startswith("gclmtp"):
            # 使用 GCLMTP 矩阵；拓扑/属性图优先用预处理结果（与 SSCLMD 一致），否则用 fusion_sim
            mats_current = mats
            lda_full = mats_current["lda"]
            mda_full = mats_current["mda"]
            lmi_full = mats_current["lmi"]

            if args.task_type == 'LDA':
                n_lnc, n_dis = lda_full.shape
                l_d = sp.coo_matrix(
                    (np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                    shape=(n_lnc, n_dis), dtype=np.float32
                ).toarray()
                m_d = mda_full
                l_m = lmi_full
                a, b = 0.9, 0.6
            elif args.task_type == 'MDA':
                n_mi, n_dis = mda_full.shape
                m_d = sp.coo_matrix(
                    (np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                    shape=(n_mi, n_dis), dtype=np.float32
                ).toarray()
                l_d = lda_full
                l_m = lmi_full
                a, b = 0.9, 0.5
            elif args.task_type == 'LMI':
                n_lnc, n_mi = lmi_full.shape
                l_m = sp.coo_matrix(
                    (np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                    shape=(n_lnc, n_mi), dtype=np.float32
                ).toarray()
                l_d = lda_full
                m_d = mda_full
                a, b = 0.5, 0.5
            else:
                raise ValueError(f"Unsupported task_type: {args.task_type}")

            gclmtp_dir = os.path.join(gclmtp_data_root, "dataset1" if data_source == "gclmtp_d1" else "dataset2")
            one_hot_lnc = os.path.join(gclmtp_dir, f"one_hot_lnc_sim_{a}{b}.txt")
            att_lnc = os.path.join(gclmtp_dir, "lnc_att_graph.txt")
            use_preprocessed = os.path.isfile(one_hot_lnc) and os.path.isfile(att_lnc)
            if use_preprocessed:
                l_l_t = np.loadtxt(os.path.join(gclmtp_dir, f"one_hot_lnc_sim_{a}{b}.txt"))
                m_m_t = np.loadtxt(os.path.join(gclmtp_dir, f"one_hot_mi_sim_{a}{b}.txt"))
                d_d_t = np.loadtxt(os.path.join(gclmtp_dir, f"one_hot_dis_sim_{a}{b}.txt"))
                l_l_f = np.loadtxt(os.path.join(gclmtp_dir, "lnc_att_graph.txt"))
                m_m_f = np.loadtxt(os.path.join(gclmtp_dir, "mi_att_graph.txt"))
                d_d_f = np.loadtxt(os.path.join(gclmtp_dir, "dis_att_graph.txt"))
                if fold_idx == 0:
                    print("Using GCLMTP preprocessed graphs (one_hot_*_sim + *_att_graph).")
            else:
                l_l_t = mats_current["l_l_t"]
                m_m_t = mats_current["m_m_t"]
                d_d_t = mats_current["d_d_t"]
                l_l_f = mats_current["l_l_f"]
                m_m_f = mats_current["m_m_f"]
                d_d_f = mats_current["d_d_f"]
                if fold_idx == 0:
                    print("Using GCLMTP fusion_sim as topology and attribute graphs (run preprocess_gclmtp_for_ssclmd.py for SSCLMD-style preprocessing).")

        else:
            # SSCLMD 原始数据（dataset1 / dataset2）
            if args.task_type == 'LDA':
                # l_d: 根据该折训练阳性构造
                # shape 由 lnc_dis_association_new2 决定，而不是写死
                lda_full = np.loadtxt(os.path.join(_DATA_DIR, "lnc_dis_association_new2.txt"))
                n_lnc, n_dis = lda_full.shape
                l_d = sp.coo_matrix(
                    (np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                    shape=(n_lnc, n_dis), dtype=np.float32
                ).toarray()
                m_d = np.loadtxt(os.path.join(_DATA_DIR, "mi_dis_association_new2.txt"))
                l_m = np.loadtxt(os.path.join(_DATA_DIR, "lnc_mi_interaction_new2.txt"))

                a = 0.9
                b = 0.6
                l_l_t = np.loadtxt(os.path.join(_DATA_DIR, f"one_hot_lnc_sim_{a}{b}.txt"))
                m_m_t = np.loadtxt(os.path.join(_DATA_DIR, f"one_hot_mi_sim_{a}{b}.txt"))
                d_d_t = np.loadtxt(os.path.join(_DATA_DIR, f"one_hot_dis_sim_{a}{b}.txt"))

                l_l_f = np.loadtxt(os.path.join(_DATA_DIR, "lnc_att_graph.txt"))
                m_m_f = np.loadtxt(os.path.join(_DATA_DIR, "mi_att_graph.txt"))
                d_d_f = np.loadtxt(os.path.join(_DATA_DIR, "dis_att_graph.txt"))

            elif args.task_type == 'MDA':
                mda_full = np.loadtxt(os.path.join(_DATA_DIR, "mi_dis_association_new2.txt"))
                n_mi, n_dis = mda_full.shape
                m_d = sp.coo_matrix(
                    (np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                    shape=(n_mi, n_dis), dtype=np.float32
                ).toarray()
                l_d = np.loadtxt(os.path.join(_DATA_DIR, "lnc_dis_association_new2.txt"))
                l_m = np.loadtxt(os.path.join(_DATA_DIR, "lnc_mi_interaction_new2.txt"))

                a = 0.9
                b = 0.5
                l_l_t = np.loadtxt(os.path.join(_DATA_DIR, f"one_hot_lnc_sim_{a}{b}.txt"))
                m_m_t = np.loadtxt(os.path.join(_DATA_DIR, f"one_hot_mi_sim_{a}{b}.txt"))
                d_d_t = np.loadtxt(os.path.join(_DATA_DIR, f"one_hot_dis_sim_{a}{b}.txt"))

                l_l_f = np.loadtxt(os.path.join(_DATA_DIR, "lnc_att_graph.txt"))
                m_m_f = np.loadtxt(os.path.join(_DATA_DIR, "mi_att_graph.txt"))
                d_d_f = np.loadtxt(os.path.join(_DATA_DIR, "dis_att_graph.txt"))

            elif args.task_type == 'LMI':
                lmi_full = np.loadtxt(os.path.join(_DATA_DIR, "lnc_mi_interaction_new2.txt"))
                n_lnc, n_mi = lmi_full.shape
                l_m = sp.coo_matrix(
                    (np.ones(train_positive.shape[0]), (train_positive[:, 0], train_positive[:, 1])),
                    shape=(n_lnc, n_mi), dtype=np.float32
                ).toarray()
                l_d = np.loadtxt(os.path.join(_DATA_DIR, "lnc_dis_association_new2.txt"))
                m_d = np.loadtxt(os.path.join(_DATA_DIR, "mi_dis_association_new2.txt"))

                a = 0.5
                b = 0.5
                l_l_t = np.loadtxt(os.path.join(_DATA_DIR, f"one_hot_lnc_sim_{a}{b}.txt"))
                m_m_t = np.loadtxt(os.path.join(_DATA_DIR, f"one_hot_mi_sim_{a}{b}.txt"))
                d_d_t = np.loadtxt(os.path.join(_DATA_DIR, f"one_hot_dis_sim_{a}{b}.txt"))

                l_l_f = np.loadtxt(os.path.join(_DATA_DIR, "lnc_att_graph.txt"))
                m_m_f = np.loadtxt(os.path.join(_DATA_DIR, "mi_att_graph.txt"))
                d_d_f = np.loadtxt(os.path.join(_DATA_DIR, "dis_att_graph.txt"))

            else:
                raise ValueError(f"Unsupported task_type: {args.task_type}")

        if fold_idx == 0:
            args.n_lnc = int(l_d.shape[0])
            args.n_dis = int(l_d.shape[1])
            args.n_mi = int(m_d.shape[0])

        # Constructing topology and attribute graph adjacency matrices
        s_adj = construct_structure_graph(l_d, m_d, l_m, l_l_t, m_m_t, d_d_t)
        f_adj = construct_feature_graph(l_l_f, m_m_f, d_d_f)

        s_adj = laplacian_norm(s_adj)
        f_adj = laplacian_norm(f_adj)

        # Generating feature matrix
        np.random.seed(args.seed)
        features = np.random.normal(loc=0, scale=1, size=(s_adj.shape[0], args.dimensions))
        node_feature = row_normalize(features)

        # Adversarial nodes
        np.random.seed(args.seed)
        idx = np.arange(node_feature.shape[0])
        idx = np.random.permutation(idx)
        shuf_feature = node_feature[idx]

        # Build data loader
        params = {'batch_size': args.batch, 'shuffle': True, 'num_workers': args.workers, 'drop_last': True}

        training_set = Data_class(train_data)
        train_loader = DataLoader(training_set, **params)

        test_set = Data_class(test_data)
        test_loader = DataLoader(test_set, **params)

        cv_train_loaders.append(train_loader)
        cv_test_loaders.append(test_loader)

        # Construct edges
        edges_s = s_adj.nonzero()
        edge_index_s = torch.tensor(np.vstack((edges_s[0], edges_s[1])), dtype=torch.long)

        edges_f = f_adj.nonzero()
        edge_index_f = torch.tensor(np.vstack((edges_f[0], edges_f[1])), dtype=torch.long)

        x = torch.tensor(node_feature, dtype=torch.float)
        shuf_feature = torch.tensor(shuf_feature, dtype=torch.float)

        data_s = Data(x=x, edge_index=edge_index_s)
        data_f = Data(x=shuf_feature, edge_index=edge_index_f)

    print('Loading finished!')
    return data_s, data_f, cv_train_loaders, cv_test_loaders
