import os
import copy
import numpy as np
import pandas as pd
from typing import List, Dict, Tuple, Optional
import random
import math
from sklearn import metrics
from sklearn.cluster import KMeans
from scipy.spatial.distance import cdist

os.environ['OMP_NUM_THREADS'] = str(min(4, os.cpu_count()))

class MultiViewFuzzyClient:    
    def __init__(self, 
                 multi_view_data: List[np.ndarray], 
                 cluster_num: int,
                 init_centers: List[np.ndarray],
                 init_alpha: np.ndarray,
                 local_epochs: int = 50,
                 fuzzy_index: float = 2.0,
                 local_learning_rate: float = 0.2,
                 client_id: int = 0):

        self.multi_view_data = multi_view_data
        self.num_views = len(multi_view_data)
        self.cluster_num = cluster_num
        self.num_samples = multi_view_data[0].shape[1]
        self.local_epochs = local_epochs
        self.fuzzy_index = fuzzy_index
        self.local_learning_rate = local_learning_rate
        self.client_id = client_id
        self.centers = [center.copy() for center in init_centers]
        self.init_centers = [center.copy() for center in init_centers]
        self.alpha = init_alpha.copy()
        self.fuzzy_matrix = self._init_fuzzy_matrix()
        self.client_control = [np.zeros_like(center) for center in init_centers]
        self.server_control = [np.zeros_like(center) for center in init_centers]
        self.client_control_after = [np.zeros_like(center) for center in init_centers]
        
        self.gradients = [np.zeros_like(center) for center in init_centers]

        
    def _init_fuzzy_matrix(self) -> np.ndarray:
        fuzzy_matrix = np.zeros((self.cluster_num, self.num_samples))
        
        for i in range(self.num_samples):
            random_values = np.random.random(self.cluster_num)
            random_values = random_values / np.sum(random_values)
            
            max_idx = np.argmax(random_values)
            hard_assignment = np.zeros(self.cluster_num)
            hard_assignment[max_idx] = 1.0
            
            fuzzy_matrix[:, i] = hard_assignment
            
        return fuzzy_matrix
    
    def update_fuzzy_matrix(self):
        distances = []
        for v in range(self.num_views):
            from scipy.spatial.distance import cdist
            dist_matrix = cdist(
                self.multi_view_data[v].T,
                self.centers[v],
                metric='euclidean'
            )
            distances.append(dist_matrix)
        
        weighted_distances = np.zeros((self.num_samples, self.cluster_num))
        for v in range(self.num_views):
            weighted_distances += (self.alpha[v] ** 2) * (distances[v] ** 2)
        
        exponent = 2.0 / (self.fuzzy_index - 1)
        
        with np.errstate(divide='ignore', invalid='ignore'):
            distances_ratio = weighted_distances[:, :, np.newaxis] / weighted_distances[:, np.newaxis, :]
            distances_ratio_powered = np.power(distances_ratio, exponent)
            denominator = np.sum(distances_ratio_powered, axis=2)
            
            self.fuzzy_matrix = (1.0 / denominator).T
            
            invalid_mask = ~np.isfinite(self.fuzzy_matrix)
            if np.any(invalid_mask):
                for i in range(self.num_samples):
                    if np.any(invalid_mask[:, i]):
                        min_dist_idx = np.argmin(weighted_distances[i, :])
                        self.fuzzy_matrix[:, i] = 0.0
                        self.fuzzy_matrix[min_dist_idx, i] = 1.0
        
        col_sums = np.sum(self.fuzzy_matrix, axis=0, keepdims=True)
        col_sums = np.maximum(col_sums, 1e-10)
        self.fuzzy_matrix = self.fuzzy_matrix / col_sums
    
    def compute_view_objectives(self) -> np.ndarray:
        view_objectives = np.zeros(self.num_views)
        
        u_m = self.fuzzy_matrix ** self.fuzzy_index
        
        for v in range(self.num_views):
            dist_mat = cdist(self.multi_view_data[v].T, self.centers[v], metric='sqeuclidean')
            
            term = u_m * dist_mat.T
            
            view_objectives[v] = np.sum(term)
        
        return view_objectives
        
    def update_view_weights(self):
        view_objectives = self.compute_view_objectives()
        inv_objectives = 1.0 / view_objectives
        self.alpha = inv_objectives / np.sum(inv_objectives)

        
    def compute_gradients(self):
        u_m = self.fuzzy_matrix ** self.fuzzy_index
        
        for v in range(self.num_views):
            weighted_sum_x = u_m @ self.multi_view_data[v].T
            
            sum_u_m = np.sum(u_m, axis=1).reshape(-1, 1)
            
            weighted_sum_v = sum_u_m * self.centers[v]
            

            weighted_diff = weighted_sum_x - weighted_sum_v

            self.gradients[v] = -2 * (self.alpha[v] ** 2) * (weighted_diff / self.num_samples)
    
    def local_training(self):

        training_start_centers = [center.copy() for center in self.centers]
        
        self.init_centers = [center.copy() for center in self.centers]
        
        for epoch in range(self.local_epochs):
            self.update_fuzzy_matrix()
            
            self.update_view_weights()
            
            self.compute_gradients()
            
            for v in range(self.num_views):
                update = self.gradients[v] - self.client_control[v] + self.server_control[v]
                
                self.centers[v] = self.centers[v] - self.local_learning_rate * update

        for v in range(self.num_views):
            self.client_control_after[v] = (
                self.client_control[v] - self.server_control[v] + 
                (1 / (self.local_epochs * self.local_learning_rate)) * 
                (training_start_centers[v] - self.centers[v])
            )
    
    def get_updates(self) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:

        center_deltas = []
        for v in range(self.num_views):
            delta = self.centers[v] - self.init_centers[v]
            center_deltas.append(delta.copy())
        
        control_deltas = []
        for v in range(self.num_views):
            control_delta = self.client_control_after[v] - self.client_control[v]
            control_deltas.append(control_delta.copy())
        
        final_view_objectives = self.compute_view_objectives()
        
        return (
            center_deltas,
            control_deltas,
            final_view_objectives
        )
    
    def set_server_control(self, server_controls: List[np.ndarray]):
        self.server_control = [control.copy() for control in server_controls]
    
    def set_global_model(self, global_centers: List[np.ndarray], global_alpha: np.ndarray):
        
        self.centers = [center.copy() for center in global_centers]
        self.init_centers = [center.copy() for center in global_centers]
        self.alpha = global_alpha.copy()
    
    def get_cluster_labels(self) -> np.ndarray:
        return np.argmax(self.fuzzy_matrix, axis=0)
    
    def compute_objective(self) -> float:
        objective = 0.0
        u_m = self.fuzzy_matrix ** self.fuzzy_index
        
        for t in range(self.num_views):
            dist_mat = cdist(self.multi_view_data[t].T, self.centers[t], metric='sqeuclidean')
            weighted_dist = (self.alpha[t] ** 2) * dist_mat
            term = u_m.T * weighted_dist       
            objective += np.sum(term)
            
        return objective


class MultiViewFuzzyServer:
    def __init__(self, 
                 num_views: int,
                 cluster_num: int, 
                 feature_dims: List[int],
                 num_clients: int,
                 server_learning_rate: float = 0.5,
                 init_centers: Optional[List[np.ndarray]] = None):
        self.num_views = num_views
        self.cluster_num = cluster_num
        self.feature_dims = feature_dims
        self.num_clients = num_clients
        self.server_learning_rate = server_learning_rate
        
        if init_centers is not None:
            self.global_centers = [center.copy() for center in init_centers]
        else:
            self.global_centers = []
            for v in range(num_views):
                centers = np.random.randn(cluster_num, feature_dims[v]) * 0.1
                self.global_centers.append(centers)
            
        self.global_alpha = np.ones(num_views) / num_views
        
        self.server_controls = [np.zeros_like(center) for center in self.global_centers]
        
    def aggregate_updates(self, 
                         client_deltas: List[List[np.ndarray]], 
                         client_controls: List[List[np.ndarray]],
                         client_view_objectives: List[np.ndarray],
                         ):
        
        num_clients = len(client_deltas)
        for v in range(self.num_views):
            delta_sum = np.zeros_like(self.global_centers[v])
            for i in range(num_clients):
                if v >= len(client_deltas[i]):
                    print(f"Error")
                    continue
                delta_sum += client_deltas[i][v]
            
            avg_delta = delta_sum / num_clients
            self.global_centers[v] = self.global_centers[v] + self.server_learning_rate * avg_delta
            
        total_view_objectives = np.zeros(self.num_views)
        for i in range(num_clients):
            total_view_objectives += client_view_objectives[i]
        
        inv_objectives = 1.0 / (total_view_objectives)
        self.global_alpha = inv_objectives / np.sum(inv_objectives)
        
        for v in range(self.num_views):
            control_delta_sum = np.zeros_like(self.server_controls[v])
            valid_clients = 0
            
            for i in range(num_clients):
                if v >= len(client_controls[i]):
                    print(f"Error")
                    continue
                
                control_delta_sum += client_controls[i][v]
                valid_clients += 1
            
            if valid_clients > 0:
                avg_control_delta = control_delta_sum / valid_clients
                self.server_controls[v] = self.server_controls[v] + avg_control_delta
    
    def get_global_model(self) -> Tuple[List[np.ndarray], List[np.ndarray], np.ndarray]:
        return (
            [center.copy() for center in self.global_centers],
            [control.copy() for control in self.server_controls], 
            self.global_alpha.copy()
        )


def init_clustering_centers(data_list: List[np.ndarray], 
                           cluster_num: int, 
                           method: str = 'kmeans++') -> List[np.ndarray]:
    centers = []
    
    for view_idx, view_data in enumerate(data_list):
        if method == 'kmeans++':
            kmeans = KMeans(n_clusters=cluster_num, init='k-means++', n_init=10, random_state=None)
            kmeans.fit(view_data.T)
            view_centers = kmeans.cluster_centers_ 
            centers.append(view_centers)
            assert view_centers.shape[0] == cluster_num, f"Error"
        elif method == 'random':
            feature_dim = view_data.shape[0]
            random_centers = np.random.randn(cluster_num, feature_dim) * 0.1
            centers.append(random_centers)
            assert random_centers.shape[0] == cluster_num, f"Error"
        else:
            raise ValueError(f"Error: Unknown initialization method '{method}'")
            
    return centers