import os
import sys
import argparse
import json
import warnings
from trainer import run_experiment, run_multiple_experiments
from utils.data_utils import ExperimentConfig

os.environ['LOKY_MAX_CPU_COUNT'] = str(os.cpu_count())
os.environ['OMP_NUM_THREADS'] = str(min(4, os.cpu_count()))
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')



def create_coil20_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.dataset_name = 'coil20'
    config.num_samples = 1440
    config.num_views = 3
    config.feature_dims = [30, 19, 30]
    config.num_clusters = 20
    config.num_clients = 5
    config.client_fraction = 1.0
    config.is_iid = True
    config.fuzzy_index = 1.3
    config.local_epochs = 5
    config.global_rounds = 50
    config.local_learning_rate = 0.1
    config.server_learning_rate = 0.2
    config.init_method = 'kmeans++'
    config.convergence_threshold = 1e-4

    return config


def create_mnist_10k_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.dataset_name = 'mnist_10k'
    config.num_samples = 10000
    config.num_views = 3
    config.feature_dims = [30, 9, 30]
    config.num_clusters = 10
    config.num_clients = 5
    config.client_fraction = 1.0
    config.is_iid = False
    config.fuzzy_index = 1.5
    config.local_epochs = 50
    config.global_rounds = 100
    config.local_learning_rate = 0.1
    config.server_learning_rate = 0.2
    config.init_method = 'kmeans++'
    config.convergence_threshold = 1e-4

    return config


def create_orl_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.dataset_name = 'orl'
    config.num_samples = 400
    config.num_views = 3
    config.feature_dims = [4096, 3304, 6750]
    config.num_clusters = 40
    config.num_clients = 5
    config.client_fraction = 0.6
    config.is_iid = False
    config.fuzzy_index = 1.3
    config.local_epochs = 5
    config.global_rounds = 100
    config.local_learning_rate = 0.1
    config.server_learning_rate = 0.2
    config.init_method = 'kmeans++'
    config.convergence_threshold = 1e-4

    return config


def create_handwritten_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.dataset_name = 'handwritten'
    config.num_samples = 2000
    config.num_views = 6
    config.feature_dims = [216, 76, 64, 6, 240, 47]
    config.num_clusters = 10
    config.num_clients = 5
    config.client_fraction = 0.6
    config.is_iid = False
    config.fuzzy_index = 1.5
    config.local_epochs = 5
    config.global_rounds = 100
    config.local_learning_rate = 0.1
    config.server_learning_rate = 0.2
    config.init_method = 'kmeans++'
    config.convergence_threshold = 1e-4

    return config


def create_youtubeface50_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.dataset_name = 'youtubeface50'
    config.num_samples = 126054
    config.num_views = 4
    config.feature_dims = [944, 576, 512, 640]
    config.num_clusters = 50
    config.num_clients = 5
    config.client_fraction = 1.0
    config.is_iid = False
    config.fuzzy_index = 1.5
    config.local_epochs = 5
    config.global_rounds = 100
    config.local_learning_rate = 0.1
    config.server_learning_rate = 0.2
    config.init_method = 'kmeans++'
    config.convergence_threshold = 1e-4

    return config


def create_rgbd_config() -> ExperimentConfig:
    config = ExperimentConfig()
    config.dataset_name = 'rgbd'
    config.num_samples = 10335
    config.num_views = 2
    config.feature_dims = [4096, 4096]
    config.num_clusters = 45
    config.num_clients = 5
    config.client_fraction = 1.0
    config.is_iid = False
    config.fuzzy_index = 1.5
    config.local_epochs = 5
    config.global_rounds = 100
    config.local_learning_rate = 0.1
    config.server_learning_rate = 0.2
    config.init_method = 'kmeans++'
    config.convergence_threshold = 1e-4

    return config



def main():
    parser = argparse.ArgumentParser(description="FedMVFCM-CV")

    parser.add_argument('--dataset', type=str, default='handwritten',
                       choices=['coil20', 'mnist_10k', 'orl', 'handwritten',  'youtubeface50', 'rgbd'],
                       help='数据集')
    parser.add_argument('--num_clients', type=int, default=5,
                       help='客户端数量')
    parser.add_argument('--num_clusters', type=int, default=10,
                       help='聚类数量')
    parser.add_argument('--global_rounds', type=int, default=100,
                       help='全局训练轮数')
    parser.add_argument('--fuzzy_index', type=float, default=1.3,
                       help='模糊指数')
    parser.add_argument('--local_learning_rate', type=float, default=0.1,
                       help='局部学习率（客户端聚类中心更新）')
    parser.add_argument('--server_learning_rate', type=float, default=0.2,
                       help='服务器学习率（全局模型聚合）')
    parser.add_argument('--is_iid', action='store_true',
                       help='是否使用IID数据分割')
    parser.add_argument('--num_runs', type=int, default=20,
                       help='实验运行次数(用于计算平均结果)')
    
    args = parser.parse_args()
    

    if args.dataset == 'coil20':
        config = create_coil20_config()
    elif args.dataset == 'mnist_10k':
        config = create_mnist_10k_config()
    elif args.dataset == 'orl':
        config = create_orl_config()
    elif args.dataset == 'handwritten':
        config = create_handwritten_config()
    elif args.dataset == 'youtubeface50':
        config = create_youtubeface50_config()
    elif args.dataset == 'rgbd':
        config = create_rgbd_config()


    config.num_clients = args.num_clients
    config.num_clusters = args.num_clusters
    config.global_rounds = args.global_rounds
    config.fuzzy_index = args.fuzzy_index
    config.local_learning_rate = args.local_learning_rate
    config.is_iid = args.is_iid
    
    if args.num_runs == 1:
        # print("运行单个实验...")
        results = run_experiment(config)
        print(f"\n实验结果:")
        print(f"准确率: {results['accuracy']:.4f}")
        print(f"NMI: {results['nmi']:.4f}")
        print(f"Purity: {results['purity']:.4f}")
        # print(f"ARI: {results['ari']:.4f}")
        print(f"总时间: {results['total_time']:.2f}s")
    else:
        print(f"运行{args.num_runs}次实验，计算平均结果...")
        results = run_multiple_experiments(config, args.num_runs)
        print(f"\n平均实验结果:")
        print(f"准确率: {results['accuracy_mean']:.4f} ± {results['accuracy_std']:.4f}")
        print(f"NMI: {results['nmi_mean']:.4f} ± {results['nmi_std']:.4f}")
        print(f"Purity: {results['purity_mean']:.4f} ± {results['purity_std']:.4f}")
        # print(f"ARI: {results['ari_mean']:.4f} ± {results['ari_std']:.4f}")
        print(f"平均时间: {results['total_time_mean']:.2f} ± {results['total_time_std']:.2f}s")


if __name__ == "__main__":
    main()