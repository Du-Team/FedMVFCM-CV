import os
import sys
import warnings
import numpy as np
import random
import time
from typing import List, Dict, Tuple, Optional

os.environ['LOKY_MAX_CPU_COUNT'] = str(os.cpu_count())
os.environ['OMP_NUM_THREADS'] = str(min(4, os.cpu_count()))
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
from sklearn.cluster import KMeans
from federated_multiview_fcm import MultiViewFuzzyClient, MultiViewFuzzyServer, init_clustering_centers
from utils.data_utils import MultiViewDataLoader, calculate_clustering_metrics, save_results, ExperimentConfig


class SCFedMVFCMTrainer:
    
    def __init__(self, config: ExperimentConfig):

        self.config = config
        self.setup_random_seed()
        
        self.data_loader = MultiViewDataLoader()
        
        self.multi_view_data, self.true_labels = self._load_data()
        
        self.config.num_views = len(self.multi_view_data)
        self.config.feature_dims = [view.shape[0] for view in self.multi_view_data]
        
        self.client_data, self.client_labels = self._split_data()
        
        self.feature_dims = self.config.feature_dims
        
        self.clients = self._initialize_clients()
        
        global_init_centers = self._aggregate_client_centers()
        
        self.server = MultiViewFuzzyServer(
            num_views=self.config.num_views,
            cluster_num=self.config.num_clusters,
            feature_dims=self.feature_dims,
            num_clients=self.config.num_clients,
            server_learning_rate=self.config.server_learning_rate,
            init_centers=global_init_centers
        )
        
        self.training_history = {
            'global_round': [],
            'accuracy': [],
            'nmi': [],
            'ari': [],
            'purity': [],
            'objective': [],
            'time': []
        }
        

    def setup_random_seed(self):
        np.random.seed(self.config.random_seed)
        random.seed(self.config.random_seed)
        

    def _load_data(self) -> Tuple[List[np.ndarray], np.ndarray]:
        if self.config.dataset_name.lower() == 'coil20':
            return self.data_loader.load_coil20_dataset()
        elif self.config.dataset_name == 'mnist_10k':
            return self.data_loader.load_mnist_10k_dataset()
        elif self.config.dataset_name == 'orl':
            return self.data_loader.load_orl_dataset()
        elif self.config.dataset_name == 'handwritten':
            return self.data_loader.load_handwritten_dataset()
        elif self.config.dataset_name == 'youtubeface50':
            return self.data_loader.load_YoutubeFace50_dataset()
        elif self.config.dataset_name == 'rgbd':
            return self.data_loader.load_RGBD_dataset()
        else:
            return self.data_loader.load_handwritten_dataset()
            

    def _split_data(self) -> Tuple[List[List[np.ndarray]], List[np.ndarray]]:
        return self.data_loader.split_data_federated(
            self.multi_view_data,
            self.true_labels,
            num_clients=self.config.num_clients,
            iid=self.config.is_iid
        )
        

    def _initialize_clients(self) -> List[MultiViewFuzzyClient]:
        init_alpha = np.ones(self.config.num_views) / self.config.num_views
        
        clients = []
        for i in range(self.config.num_clients):
            local_init_centers = init_clustering_centers(
                self.client_data[i],
                self.config.num_clusters,
                method=self.config.init_method
            )
            
            client = MultiViewFuzzyClient(
                multi_view_data=self.client_data[i],
                cluster_num=self.config.num_clusters,
                init_centers=local_init_centers,
                init_alpha=init_alpha,
                local_epochs=self.config.local_epochs,
                fuzzy_index=self.config.fuzzy_index,
                local_learning_rate=self.config.local_learning_rate,
                client_id=i
            )
            clients.append(client)
        return clients
    

    def _aggregate_client_centers(self) -> List[np.ndarray]:
        global_centers = []
        
        for view_idx in range(self.config.num_views):
            all_client_centers = []
            for client in self.clients:
                client_center = client.centers[view_idx]
                all_client_centers.append(client_center)

            combined_centers = np.vstack(all_client_centers)
            
            if combined_centers.shape[0] >= self.config.num_clusters:
                kmeans = KMeans(
                    n_clusters=self.config.num_clusters, 
                    init='k-means++', 
                    n_init=10, 
                )
                kmeans.fit(combined_centers)
                global_center = kmeans.cluster_centers_
            else:
                # print(f"视图{view_idx+1}的客户端中心点数量不足，使用加权平均")
                client_weights = []
                for i in range(self.config.num_clients):
                    client_size = self.client_data[i][0].shape[1]
                    client_weights.append(client_size)
                
                total_weight = sum(client_weights)
                client_weights = [w / total_weight for w in client_weights]
                
                feature_dim = self.feature_dims[view_idx]
                global_center = np.zeros((self.config.num_clusters, feature_dim))
                
                for client_idx, client in enumerate(self.clients):
                    client_center = client.centers[view_idx]
                    weight = client_weights[client_idx]
                    global_center += weight * client_center
            
            global_centers.append(global_center)
        
        return global_centers
    

    def select_clients(self) -> List[int]:
        num_selected = max(1, int(self.config.num_clients * self.config.client_fraction))
        return random.sample(range(self.config.num_clients), num_selected)
    
    
    def global_evaluation(self) -> Dict[str, float]:
        global_centers, global_controls, global_alpha = self.server.get_global_model()
        
        eval_client = MultiViewFuzzyClient(
            multi_view_data=self.multi_view_data,
            cluster_num=self.config.num_clusters,
            init_centers=global_centers,
            init_alpha=global_alpha,
            local_epochs=1,
            fuzzy_index=self.config.fuzzy_index,
            local_learning_rate=self.config.local_learning_rate,
            client_id=-1
        )
        
        eval_client.update_fuzzy_matrix()
        eval_client.update_view_weights()
        
        predicted_labels = eval_client.get_cluster_labels()
        
        metrics = calculate_clustering_metrics(self.true_labels, predicted_labels)

        for client in self.clients:
            client.set_global_model(global_centers, global_alpha)
            client.update_fuzzy_matrix()
            client.update_view_weights()
        
        total_objective = sum(client.compute_objective() for client in self.clients)

        metrics['objective'] = total_objective
        
        return metrics
    

    def train(self) -> Dict:
        print(f"开始训练")
        print(f"数据集: {self.config.dataset_name}")
        print(f"客户端数量: {self.config.num_clients}")
        print(f"聚类数量: {self.config.num_clusters}")
        print(f"视图数量: {self.config.num_views}")
        print(f"特征维度: {self.feature_dims}")
        print(f"全局轮数: {self.config.global_rounds}")
        print("-" * 50)
        
        start_time = time.time()
        
        round_start_time = time.time()
        initial_metrics = self.global_evaluation()
        round_time = time.time() - round_start_time
        
        self.training_history['global_round'].append(0)
        self.training_history['accuracy'].append(initial_metrics['accuracy'])
        self.training_history['nmi'].append(initial_metrics['nmi'])
        self.training_history['ari'].append(initial_metrics['ari'])
        self.training_history['purity'].append(initial_metrics['purity'])
        self.training_history['objective'].append(initial_metrics['objective'])
        self.training_history['time'].append(round_time)
        
        print(f"Round   0: "
            f"ACC={initial_metrics['accuracy']:.4f}, "
            f"NMI={initial_metrics['nmi']:.4f}, "
            # f"ARI={initial_metrics['ari']:.4f}, "
            f"Purity={initial_metrics['purity']:.4f}, "
        )
        
        for round_idx in range(self.config.global_rounds):
            round_start_time = time.time()
            
            selected_clients = self.select_clients()
            
            client_deltas = []
            client_controls = []
            client_view_objectives = []
            
            for i, client_idx in enumerate(selected_clients):
                client = self.clients[client_idx]
                
                global_centers, server_controls, global_alpha = self.server.get_global_model()

                client.set_global_model(global_centers, global_alpha)
                
                client.set_server_control(server_controls)
                
                client.local_training()
                
                deltas, controls, view_objectives = client.get_updates()
                client_deltas.append(deltas)
                client_controls.append(controls)
                client_view_objectives.append(view_objectives)

            self.server.aggregate_updates(
                client_deltas=client_deltas,
                client_controls=client_controls,
                client_view_objectives=client_view_objectives
            )

            # 评估
            if round_idx % 10 == 0 or round_idx == self.config.global_rounds - 1:
                metrics = self.global_evaluation()
                round_time = time.time() - round_start_time
                        
                self.training_history['global_round'].append(round_idx + 1)
                self.training_history['accuracy'].append(metrics['accuracy'])
                self.training_history['nmi'].append(metrics['nmi'])
                self.training_history['ari'].append(metrics['ari'])
                self.training_history['purity'].append(metrics['purity'])
                        
                print(f"Round {round_idx+1:3d}: "
                    f"ACC={metrics['accuracy']:.4f}, "
                    f"NMI={metrics['nmi']:.4f}, "
                    # f"ARI={metrics['ari']:.4f}, "
                    f"Purity={metrics['purity']:.4f}, "
                )
        
        total_time = time.time() - start_time
        print(f"\n训练完成，总时间: {total_time:.2f}s")
        
        final_metrics = self.global_evaluation()
        final_metrics['total_time'] = total_time
        final_metrics['converged_round'] = len(self.training_history['global_round'])
        
        return final_metrics


def run_experiment(config: Optional[ExperimentConfig] = None) -> Dict:
    if config is None:
        config = ExperimentConfig()
    
    trainer = SCFedMVFCMTrainer(config)
    results = trainer.train()
    return results


def run_multiple_experiments(config: Optional[ExperimentConfig] = None, num_runs: int = 30) -> Dict:
    if config is None:
        config = ExperimentConfig()
    
    # print(f"开始运行{num_runs}次实验，计算平均结果...")
    # print(f"数据集: {config.dataset_name}")
    # print(f"客户端数量: {config.num_clients}")
    # print(f"聚类数量: {config.num_clusters}")
    # print(f"模糊指数: {config.fuzzy_index}")
    # print("=" * 60)
    
    all_results = {
        'accuracy': [],
        'nmi': [],
        'ari': [],
        'purity': [],
        'total_time': []
    }
    
    for run_id in range(num_runs):
        print(f"\n 第 {run_id + 1}/{num_runs} 次运行...")
        
        current_config = ExperimentConfig.from_dict(config.to_dict())
        if config.random_seed is not None:
            current_config.random_seed = config.random_seed + run_id
        else:
            current_config.random_seed = None
        
        try:
            start_time = time.time()
            trainer = SCFedMVFCMTrainer(current_config)
            results = trainer.train()
            elapsed_time = time.time() - start_time
            
            all_results['accuracy'].append(results['accuracy'])
            all_results['nmi'].append(results['nmi'])
            all_results['ari'].append(results['ari'])
            all_results['purity'].append(results['purity'])
            all_results['total_time'].append(results['total_time'])
            
            print(f"完成 - ACC: {results['accuracy']:.4f}, NMI: {results['nmi']:.4f}, Purity: {results['purity']:.4f}, 时间: {elapsed_time:.1f}s")
            
        except Exception as e:
            print(f"第{run_id + 1}次运行失败: {e}")
            continue
    
    print(f"\n统计结果 (基于 {len(all_results['accuracy'])} 次成功运行):")
    print("=" * 60)
    
    final_results = {}
    metrics = ['accuracy', 'nmi', 'ari', 'purity', 'total_time']
    
    for metric in metrics:
        values = np.array(all_results[metric])
        if len(values) > 0:
            mean_val = np.mean(values)
            std_val = np.std(values)
            min_val = np.min(values)
            max_val = np.max(values)
            
            final_results[f'{metric}_mean'] = mean_val
            final_results[f'{metric}_std'] = std_val
            final_results[f'{metric}_min'] = min_val
            final_results[f'{metric}_max'] = max_val
            
            if metric == 'total_time':
                print(f"{metric.upper():>12}: {mean_val:.2f}±{std_val:.2f}s (范围: [{min_val:.2f}, {max_val:.2f}])")
            else:
                print(f"{metric.upper():>12}: {mean_val:.4f}±{std_val:.4f} (范围: [{min_val:.4f}, {max_val:.4f}])")
        else:
            final_results[f'{metric}_mean'] = 0.0
            final_results[f'{metric}_std'] = 0.0
            final_results[f'{metric}_min'] = 0.0
            final_results[f'{metric}_max'] = 0.0
            print(f"{metric.upper():>12}: 没有成功的实验数据")
    
    return final_results
