import argparse
import os

"For dataset 1 and dataset 2 parameter are different, you can modify according to your own needs"

def settings():
    parser = argparse.ArgumentParser()

    # public parameters
    parser.add_argument('--seed', type=int, default=0,
                        help='Random seed. Default is 0.')

    parser.add_argument('--no-cuda', action='store_true', default=False,
                        help='Disables CUDA training.')

    parser.add_argument('--workers', type=int, default=0,
                        help='Number of parallel workers. Default is 0.')

    # 数据路径：默认相对于当前文件所在目录的上一级 data/
    _BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    _DATA_DIR = os.path.join(_BASE_DIR, "..", "data")

    parser.add_argument('--in_file', default=os.path.join(_DATA_DIR, "dataset1", "LDA.edgelist"),        # read positive data
                        help='Path to positive samples file, e.g., ../data/dataset1/LDA.edgelist')

    parser.add_argument('--neg_sample', default=os.path.join(_DATA_DIR, "dataset1", "no_LDA.edgelist"),  # read negative data
                        help='Path to negative samples file, e.g., ../data/dataset1/no_LDA.edgelist')

    parser.add_argument('--task_type', default="LDA", choices=['LDA', 'MDA','LMI'],  # task type
                        help='Initial prediction task type. Default is LDA.')

    parser.add_argument(
        '--data_source',
        default='ssclmd_d1',
        choices=['ssclmd_d1', 'ssclmd_d2', 'gclmtp_d1', 'gclmtp_d2'],
        help=(
            "Dataset source configuration. "
            "'ssclmd_d1' / 'ssclmd_d2' use SSCLMD's own dataset1/dataset2 under ../data, "
            "'gclmtp_d1' / 'gclmtp_d2' use dataset1/dataset2 from the sibling GCLMTP project."
        )
    )

    parser.add_argument('--cv_strategy', default="cv2", choices=['cv1', 'cv2'],
                        help='Cross-validation strategy: cv1 (test includes all negatives) or cv2 (balanced folds).')

    # Training settings
    parser.add_argument('--lr', type=float, default=5e-4,
                        help='Initial learning rate. Default is 5e-4.')

    parser.add_argument('--dropout', type=float, default=0.5,
                        help='Dropout rate. Default is 0.5.')

    parser.add_argument('--weight_decay', default=5e-4,
                        help='Weight decay (L2 loss on parameters) Default is 5e-4.')

    parser.add_argument('--batch', type=int, default=25,
                        help='Batch size. Default is 25.')

    parser.add_argument('--epochs', type=int, default=80,
                        help='Number of epochs to train. Default is 80.')

    parser.add_argument('--loss_ratio1', type=float, default=0.1,  # LDA：1，MDA and LMI：0.1
                        help='Ratio of self_supervision. Default is 1 (LDA), 0.1 (MDA,LMI)')

    # model parameter setting
    parser.add_argument('--dimensions', type=int, default=512,  # LDA:512 MDA/LMI:1024
                        help='dimensions of feature d. Default is 512 (LDA), 1024 (LDA and LMI)')

    parser.add_argument('--hidden1', default=256,
                        help='Embedding dimension of encoder layer 1 for SSCLMD. Default is d/2.')

    parser.add_argument('--hidden2', default=128,
                        help='Embedding dimension of encoder layer 2 for SSCLMD. Default is d/4.')

    parser.add_argument('--decoder1', default=512,
                        help='Embedding dimension of decoder layer 1 for SSCLMD. Default is 512.')

    args = parser.parse_args()

    return args
