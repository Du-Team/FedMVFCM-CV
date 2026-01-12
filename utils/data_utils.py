import numpy as np
import random
from typing import List, Tuple, Dict, Optional
import csv
import os
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score
from scipy.optimize import linear_sum_assignment
import scipy.io


class MultiViewDataLoader:
    
    def __init__(self, data_path: str = None):
        self.data_path = data_path
    
    
    def load_coil20_dataset(self) -> Tuple[List[np.ndarray], np.ndarray]:
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_file_dir)
        data_path = os.path.join(project_root, 'datasets', 'Coil20.mat')
        mat_data = scipy.io.loadmat(data_path)
        
        X = mat_data['X']
        Y = mat_data['Y'].flatten()
        
        multi_view_data = self._extract_multiview_data(X)
        
        multi_view_data = self._normalize_multiview_data(multi_view_data)
        
        labels = Y - 1
        
        return multi_view_data, labels
    
    
    def load_mnist_10k_dataset(self) -> Tuple[List[np.ndarray], np.ndarray]:
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_file_dir)
        data_path = os.path.join(project_root, 'datasets', 'MNIST-10k.mat')
        mat_data = scipy.io.loadmat(data_path)

        X = mat_data['X']
        Y = mat_data['Y'].flatten()

        multi_view_data = self._extract_multiview_data(X)

        multi_view_data = self._normalize_multiview_data(multi_view_data)

        labels = Y - 1

        return multi_view_data, labels


    def load_orl_dataset(self) -> Tuple[List[np.ndarray], np.ndarray]:

        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_file_dir)
        data_path = os.path.join(project_root, 'datasets', 'ORL.mat')
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"File not found: {data_path}")
        
        mat_data = scipy.io.loadmat(data_path)
        
        X = mat_data['X']
        Y = mat_data['Y'].flatten()
        
        multi_view_data = self._extract_multiview_data(X)
        
        multi_view_data = self._normalize_multiview_data(multi_view_data)
        
        labels = Y - 1
        
        return multi_view_data, labels
    

    def load_handwritten_dataset(self) -> Tuple[List[np.ndarray], np.ndarray]:

        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_file_dir)
        data_path = os.path.join(project_root, 'datasets', 'Handwritten.mat')
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"File not found: {data_path}")
        
        mat_data = scipy.io.loadmat(data_path)
        
        X = mat_data['X']
        Y = mat_data['Y'].flatten()
        
        multi_view_data = self._extract_multiview_data(X)
        
        multi_view_data = self._normalize_multiview_data(multi_view_data)
        
        labels = Y - 1
        
        return multi_view_data, labels


    def load_YoutubeFace50_dataset(self) -> Tuple[List[np.ndarray], np.ndarray]:
        try:
            import h5py
        except ImportError:
            raise ImportError("Need to install h5py to load YoutubeFace dataset.")
        
        # 加载.mat文件
        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_file_dir)
        data_path = os.path.join(project_root, 'datasets', 'YoutubeFace50.mat')
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"File not found: {data_path}")
        
        with h5py.File(data_path, 'r') as f:
            X_ref = f['X']
            Y = np.array(f['Y']).flatten()
            multi_view_data = []
            
            if len(X_ref.shape) == 2:
                if X_ref.shape[0] == 1:
                    num_views = X_ref.shape[1]
                    for i in range(num_views):
                        view_ref = X_ref[0, i]
                        view_data = np.array(f[view_ref])
                        if view_data.shape[0] > view_data.shape[1]:
                            view_data = view_data.T
                        multi_view_data.append(view_data)
                elif X_ref.shape[1] == 1:
                    num_views = X_ref.shape[0]
                    for i in range(num_views):
                        view_ref = X_ref[i, 0]
                        view_data = np.array(f[view_ref])
                        if view_data.shape[0] > view_data.shape[1]:
                            view_data = view_data.T
                        multi_view_data.append(view_data)
                else:
                    raise ValueError(f"Error: {X_ref.shape}")
            else:
                raise ValueError(f"Error: {X_ref.shape}")
        
        multi_view_data = self._normalize_multiview_data(multi_view_data)
        
        labels = Y - 1
        
        return multi_view_data, labels
    

    def load_RGBD_dataset(self) -> Tuple[List[np.ndarray], np.ndarray]:

        current_file_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(current_file_dir)
        data_path = os.path.join(project_root, 'datasets', 'RGBD.mat')
        
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"File not found: {data_path}")
        
        mat_data = scipy.io.loadmat(data_path)
        X = mat_data['X']
        Y = mat_data['Y'].flatten()
        
        multi_view_data = self._extract_multiview_data(X)
        
        multi_view_data = self._normalize_multiview_data(multi_view_data)
        
        labels = Y - 1
        
        return multi_view_data, labels
    

    def _extract_multiview_data(self, X):
        multi_view_data = []
        
        if X.dtype != 'object':
            multi_view_data.append(X)
        else:
            if len(X.shape) == 1:
                for i in range(X.shape[0]):
                    view_data = X[i]
                    multi_view_data.append(view_data)
            elif X.shape[0] == 1:
                for i in range(X.shape[1]):
                    view_data = X[0, i]
                    multi_view_data.append(view_data)
            elif X.shape[1] == 1:
                for i in range(X.shape[0]):
                    view_data = X[i, 0]
                    multi_view_data.append(view_data)
            else:
                flat_X = X.flatten()
                for view_data in flat_X:
                    if hasattr(view_data, 'shape') and len(view_data.shape) == 2:
                        multi_view_data.append(view_data)
        
        return multi_view_data
    
    def _normalize_multiview_data(self, multi_view_data: List[np.ndarray]) -> List[np.ndarray]:
        normalized_data = []
        
        for i, view_data in enumerate(multi_view_data):
            if hasattr(view_data, 'toarray'):
                view_data = view_data.toarray()
                
            view_data = np.asarray(view_data)
            
            min_vals = np.min(view_data, axis=1, keepdims=True)
            max_vals = np.max(view_data, axis=1, keepdims=True)
            
            range_vals = max_vals - min_vals
            range_vals[range_vals == 0] = 1.0
            
            normalized_view = (view_data - min_vals) / range_vals
            normalized_data.append(normalized_view)
                    
        return normalized_data


    def split_data_federated(self, 
                            multi_view_data: List[np.ndarray],
                            labels: np.ndarray,
                            num_clients: int = 5,
                            iid: bool = False) -> Tuple[List[List[np.ndarray]], List[np.ndarray]]:

        num_samples = multi_view_data[0].shape[1]
        num_views = len(multi_view_data)
        
        if iid:
            indices = np.random.permutation(num_samples)
            split_indices = np.array_split(indices, num_clients)
            for i, client_indices in enumerate(split_indices):
                client_labels = labels[client_indices]
                unique_client_labels, counts = np.unique(client_labels, return_counts=True)
                label_distribution = dict(zip(unique_client_labels.astype(int), counts))
        
        else:
            unique_labels = np.unique(labels)
            num_classes = len(unique_labels)
            class_assignments = [[] for _ in range(num_clients)]
            for idx, label in enumerate(unique_labels):
                client_id = idx % num_clients
                class_assignments[client_id].append(label)

            split_indices = []
            for i in range(num_clients):
                client_idx = []
                for label_val in class_assignments[i]:
                    label_indices = np.where(labels == label_val)[0]
                    client_idx.extend(label_indices.tolist())
                split_indices.append(np.array(client_idx, dtype=np.int64))

            for i, client_indices in enumerate(split_indices):
                client_labels = labels[client_indices]
                unique_client_labels, counts = np.unique(client_labels, return_counts=True)
                label_distribution = dict(zip(unique_client_labels.astype(int), counts))
        
        client_multi_view_data = []
        client_labels = []
        
        for client_id in range(num_clients):
            client_idx = split_indices[client_id]
                
            if len(client_idx) == 0:
                client_idx = np.random.choice(num_samples, max(1, num_samples // (num_clients * 2)), replace=False)
            
            client_views = []
            for v in range(num_views):
                client_views.append(multi_view_data[v][:, client_idx])
                
            client_multi_view_data.append(client_views)
            client_labels.append(labels[client_idx])
            
        return client_multi_view_data, client_labels
    

def calculate_clustering_metrics(true_labels: np.ndarray, 
                               predicted_labels: np.ndarray) -> Dict[str, float]:
    # ACC
    accuracy = calculate_accuracy(true_labels, predicted_labels)
    
    # NMI
    nmi = normalized_mutual_info_score(true_labels, predicted_labels)
    
    # ARI  
    ari = adjusted_rand_score(true_labels, predicted_labels)
    
    # Purity
    purity = calculate_purity(true_labels, predicted_labels)
    
    return {
        'accuracy': accuracy,
        'nmi': nmi,
        'ari': ari,
        'purity': purity
    }


def calculate_purity(true_labels: np.ndarray, predicted_labels: np.ndarray) -> float:
    true_labels = true_labels.astype(np.int64)
    predicted_labels = predicted_labels.astype(np.int64)
    
    clusters = np.unique(predicted_labels)
    total_samples = len(true_labels)
    
    correct_samples = 0
    
    for cluster in clusters:
        cluster_mask = predicted_labels == cluster
        cluster_true_labels = true_labels[cluster_mask]
        
        if len(cluster_true_labels) > 0:
            unique_labels, counts = np.unique(cluster_true_labels, return_counts=True)
            max_count = np.max(counts)
            correct_samples += max_count
    
    purity = correct_samples / total_samples
    return purity


def calculate_accuracy(true_labels: np.ndarray, predicted_labels: np.ndarray) -> float:    
    true_labels = true_labels.astype(np.int64)
    predicted_labels = predicted_labels.astype(np.int64)
    
    D = max(predicted_labels.max(), true_labels.max()) + 1
    w = np.zeros((D, D), dtype=np.int64)
    
    for i in range(predicted_labels.size):
        w[predicted_labels[i], true_labels[i]] += 1
    
    ind = linear_sum_assignment(w.max() - w)
    accuracy = sum([w[i, j] for i, j in zip(ind[0], ind[1])]) / predicted_labels.size
    
    return accuracy


def save_results(results: Dict, filename: str, output_dir: str = "./results"):
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    
    with open(filepath, 'w', newline='', encoding='utf-8') as csvfile:
        if results:
            fieldnames = results[0].keys() if isinstance(results, list) else results.keys()
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            
            if isinstance(results, list):
                for result in results:
                    writer.writerow(result)
            else:
                writer.writerow(results)


class ExperimentConfig:    
    def __init__(self):
        self.dataset_name = 'Handwritten'
        self.num_samples = 2000
        self.num_views = 6
        self.feature_dims = [216, 76, 64, 6, 240, 47]
        self.num_clusters = 10
        self.num_clients = 5
        self.client_fraction = 1.0
        self.is_iid = False
        self.fuzzy_index = 1.3
        self.local_epochs = 10
        self.global_rounds = 100
        self.local_learning_rate = 0.1
        self.server_learning_rate = 0.2
        self.init_method = 'kmeans++'
        self.convergence_threshold = 1e-6
        self.max_iterations = 100
        self.random_seed = None
        
        
    def to_dict(self) -> Dict:
        """转换为字典"""
        return {
            key: value for key, value in self.__dict__.items()
            if not key.startswith('_')
        }
    
    @classmethod
    def from_dict(cls, config_dict: Dict):
        """从字典创建配置"""
        config = cls()
        for key, value in config_dict.items():
            if hasattr(config, key):
                setattr(config, key, value)
        return config