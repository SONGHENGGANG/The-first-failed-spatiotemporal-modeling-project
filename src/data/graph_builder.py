"""
节点图构建器
负责构建节点间的邻接关系和计算节点特征
"""

import numpy as np
import networkx as nx
from typing import Dict, List, Tuple, Optional
import torch
from scipy.spatial import KDTree


class GraphBuilder:
    """节点图构建器"""
    
    def __init__(self, 
                 node_coords: np.ndarray,
                 neighbor_k: int = 5,
                 distance_threshold_km: float = 500.0):
        """
        初始化图构建器
        
        参数:
        - node_coords: 节点坐标数组，形状为 (n_nodes, 2) [纬度, 经度]
        - neighbor_k: 每个节点的邻居数量
        - distance_threshold_km: 距离阈值（公里）
        """
        self.node_coords = node_coords
        self.n_nodes = len(node_coords)
        self.neighbor_k = neighbor_k
        self.distance_threshold_km = distance_threshold_km
        
        # 计算距离矩阵
        self.distance_matrix = self._calculate_distance_matrix()
        
        # 图结构
        self.graph = None
        self.edge_index = None
        self.edge_weights = None
        
        # 构建图
        self.build_graph()
        
    def _calculate_distance_matrix(self) -> np.ndarray:
        """计算节点间距离矩阵（公里）"""
        # 使用Haversine公式计算球面距离
        lat1 = np.deg2rad(self.node_coords[:, 0])
        lon1 = np.deg2rad(self.node_coords[:, 1])
        
        lat2 = lat1[:, None]
        lon2 = lon1[:, None]
        
        # Haversine公式
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        c = 2 * np.arcsin(np.sqrt(a))
        r = 6371  # 地球半径（公里）
        
        distance_matrix = r * c
        return distance_matrix
    
    def build_graph(self):
        """构建图结构"""
        # 创建networkx图
        self.graph = nx.Graph()
        
        # 添加节点
        for i in range(self.n_nodes):
            self.graph.add_node(i, coords=self.node_coords[i])
        
        # 添加边
        edges = []
        edge_weights = []
        
        for i in range(self.n_nodes):
            # 获取距离在阈值内的节点
            distances = self.distance_matrix[i]
            valid_indices = np.where((distances > 0) & (distances <= self.distance_threshold_km))[0]
            
            if len(valid_indices) > 0:
                # 选择最近的k个节点
                k = min(self.neighbor_k, len(valid_indices))
                nearest_indices = valid_indices[np.argsort(distances[valid_indices])[:k]]
                
                for j in nearest_indices:
                    if i != j:  # 避免自环
                        # 添加边
                        self.graph.add_edge(i, j, 
                                          distance=distances[j],
                                          weight=1.0)
                        
                        edges.append((i, j))
                        
                        # 计算边权重（基于距离）
                        weight = np.exp(-distances[j] / 100.0)
                        edge_weights.append(weight)
        
        # 转换为PyTorch格式
        if edges:
            self.edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
            self.edge_weights = torch.tensor(edge_weights, dtype=torch.float32)
        else:
            self.edge_index = torch.zeros((2, 0), dtype=torch.long)
            self.edge_weights = torch.zeros((0,), dtype=torch.float32)
        
        print(f"图构建完成:")
        print(f"  节点数: {self.n_nodes}")
        print(f"  边数: {len(edges)}")
        print(f"  平均度数: {np.mean([d for n, d in self.graph.degree()]) if self.graph.number_of_edges() > 0 else 0:.2f}")
        print(f"  图密度: {nx.density(self.graph):.4f}")
    
    def get_neighbors(self, node_id: int) -> List[int]:
        """获取指定节点的邻居"""
        if self.graph and node_id in self.graph:
            return list(self.graph.neighbors(node_id))
        return []
    
    def get_k_nearest_neighbors(self, node_id: int, k: Optional[int] = None) -> List[int]:
        """获取最近的k个邻居"""
        if k is None:
            k = self.neighbor_k
        
        distances = self.distance_matrix[node_id]
        # 排除自身（距离为0）
        valid_indices = np.where(distances > 0)[0]
        
        if len(valid_indices) > 0:
            k = min(k, len(valid_indices))
            nearest_indices = valid_indices[np.argsort(distances[valid_indices])[:k]]
            return nearest_indices.tolist()
        
        return []
    
    def get_edge_weight(self, src: int, dst: int) -> float:
        """获取边权重"""
        if self.graph and self.graph.has_edge(src, dst):
            return self.graph[src][dst].get('weight', 1.0)
        return 0.0
    
    def update_edge_weights(self, new_weights: Dict[Tuple[int, int], float]):
        """更新边权重"""
        for (src, dst), weight in new_weights.items():
            if self.graph.has_edge(src, dst):
                self.graph[src][dst]['weight'] = weight
    
    def get_subgraph(self, node_ids: List[int]) -> 'GraphBuilder':
        """获取子图"""
        sub_coords = self.node_coords[node_ids]
        
        # 创建映射：原节点ID -> 子图节点ID
        id_map = {orig_id: new_id for new_id, orig_id in enumerate(node_ids)}
        
        # 创建子图构建器
        sub_builder = GraphBuilder(
            node_coords=sub_coords,
            neighbor_k=self.neighbor_k,
            distance_threshold_km=self.distance_threshold_km
        )
        
        # 更新子图的边权重（基于原图）
        sub_edges = []
        sub_weights = []
        
        for i, src in enumerate(node_ids):
            for j, dst in enumerate(node_ids):
                if src != dst and self.graph.has_edge(src, dst):
                    sub_edges.append((i, j))
                    weight = self.graph[src][dst].get('weight', 1.0)
                    sub_weights.append(weight)
        
        if sub_edges:
            sub_builder.edge_index = torch.tensor(sub_edges, dtype=torch.long).t().contiguous()
            sub_builder.edge_weights = torch.tensor(sub_weights, dtype=torch.float32)
        
        return sub_builder
    
    def get_community_structure(self) -> Dict:
        """获取社区结构"""
        if self.graph.number_of_edges() == 0:
            return {}
        
        # 使用Louvain算法检测社区
        try:
            import community as community_louvain
            partition = community_louvain.best_partition(self.graph)
            
            # 统计社区信息
            communities = {}
            for node, comm_id in partition.items():
                if comm_id not in communities:
                    communities[comm_id] = []
                communities[comm_id].append(node)
            
            return {
                'partition': partition,
                'communities': communities,
                'n_communities': len(communities),
                'modularity': community_louvain.modularity(partition, self.graph)
            }
        except ImportError:
            print("社区检测需要安装python-louvain包")
            return {}
    
    def calculate_node_centrality(self) -> Dict:
        """计算节点中心性"""
        if self.graph.number_of_edges() == 0:
            return {}
        
        centrality = {}
        
        # 度中心性
        degree_centrality = nx.degree_centrality(self.graph)
        
        # 接近中心性
        try:
            closeness_centrality = nx.closeness_centrality(self.graph)
        except:
            closeness_centrality = {node: 0.0 for node in self.graph.nodes()}
        
        # 介数中心性
        try:
            betweenness_centrality = nx.betweenness_centrality(self.graph)
        except:
            betweenness_centrality = {node: 0.0 for node in self.graph.nodes()}
        
        for node in self.graph.nodes():
            centrality[node] = {
                'degree': degree_centrality.get(node, 0.0),
                'closeness': closeness_centrality.get(node, 0.0),
                'betweenness': betweenness_centrality.get(node, 0.0),
                'combined': (degree_centrality.get(node, 0.0) + 
                           closeness_centrality.get(node, 0.0) + 
                           betweenness_centrality.get(node, 0.0)) / 3.0
            }
        
        return centrality
    
    def get_spatial_clusters(self, 
                           radius_km: float = 50.0,
                           min_cluster_size: int = 3) -> List[List[int]]:
        """
        获取空间聚类
        
        参数:
        - radius_km: 聚类半径（公里）
        - min_cluster_size: 最小聚类大小
        
        返回:
        - 聚类列表，每个聚类是节点ID列表
        """
        # 使用DBSCAN进行空间聚类
        from sklearn.cluster import DBSCAN
        
        # 将坐标转换为米（近似）
        # 纬度每度约111公里，经度每度约111*cos(lat)公里
        lat_scale = 111000  # 米/度
        mean_lat = np.mean(self.node_coords[:, 0])
        lon_scale = 111000 * np.cos(np.deg2rad(mean_lat))  # 米/度
        
        # 缩放坐标
        scaled_coords = np.zeros_like(self.node_coords)
        scaled_coords[:, 0] = self.node_coords[:, 0] * lat_scale
        scaled_coords[:, 1] = self.node_coords[:, 1] * lon_scale
        
        # DBSCAN聚类
        radius_meters = radius_km * 1000
        dbscan = DBSCAN(eps=radius_meters, min_samples=min_cluster_size)
        labels = dbscan.fit_predict(scaled_coords)
        
        # 组织聚类
        clusters = {}
        for node_id, label in enumerate(labels):
            if label == -1:  # 噪声点
                continue
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(node_id)
        
        return list(clusters.values())
    
    def save_graph(self, save_path: str):
        """保存图"""
        import os
        os.makedirs(save_path, exist_ok=True)
        
        # 保存节点坐标
        np.save(os.path.join(save_path, 'node_coords.npy'), self.node_coords)
        
        # 保存边索引和权重
        torch.save({
            'edge_index': self.edge_index,
            'edge_weights': self.edge_weights
        }, os.path.join(save_path, 'edges.pt'))
        
        # 保存networkx图
        import pickle
        with open(os.path.join(save_path, 'graph.pkl'), 'wb') as f:
            pickle.dump(self.graph, f)
        
        print(f"图已保存到: {save_path}")
    
    def load_graph(self, load_path: str):
        """加载图"""
        import os
        
        # 加载节点坐标
        coords_path = os.path.join(load_path, 'node_coords.npy')
        if os.path.exists(coords_path):
            self.node_coords = np.load(coords_path)
            self.n_nodes = len(self.node_coords)
        
        # 加载边
        edges_path = os.path.join(load_path, 'edges.pt')
        if os.path.exists(edges_path):
            edges_data = torch.load(edges_path)
            self.edge_index = edges_data.get('edge_index')
            self.edge_weights = edges_data.get('edge_weights')
        
        # 加载networkx图
        graph_path = os.path.join(load_path, 'graph.pkl')
        if os.path.exists(graph_path):
            import pickle
            with open(graph_path, 'rb') as f:
                self.graph = pickle.load(f)
        
        print(f"图已从 {load_path} 加载")
    
    def visualize(self, node_labels: Optional[Dict] = None):
        """可视化图"""
        try:
            import matplotlib.pyplot as plt
            
            plt.figure(figsize=(12, 10))
            
            # 节点位置
            pos = {i: (self.node_coords[i, 1], self.node_coords[i, 0]) 
                  for i in range(self.n_nodes)}  # 经度, 纬度
            
            # 绘制边
            nx.draw_networkx_edges(self.graph, pos, alpha=0.3, width=1.0)
            
            # 绘制节点
            if node_labels:
                # 根据标签着色
                colors = []
                for i in range(self.n_nodes):
                    if i in node_labels:
                        if node_labels[i] == 'anomaly':
                            colors.append('red')
                        elif node_labels[i] == 'central':
                            colors.append('blue')
                        else:
                            colors.append('green')
                    else:
                        colors.append('gray')
                
                nx.draw_networkx_nodes(self.graph, pos, 
                                      node_color=colors,
                                      node_size=50,
                                      alpha=0.8)
            else:
                nx.draw_networkx_nodes(self.graph, pos, 
                                      node_color='lightblue',
                                      node_size=50,
                                      alpha=0.8)
            
            plt.title(f"节点图 (节点数: {self.n_nodes}, 边数: {self.graph.number_of_edges()})")
            plt.xlabel("经度")
            plt.ylabel("纬度")
            plt.grid(True, alpha=0.3)
            plt.show()
            
        except ImportError:
            print("可视化需要安装matplotlib包")


if __name__ == "__main__":
    # 测试图构建器
    print("测试图构建器...")
    
    # 创建测试节点坐标
    n_nodes = 20
    test_coords = np.random.randn(n_nodes, 2) * 0.5 + np.array([31.0, 118.0])
    
    # 创建图构建器
    builder = GraphBuilder(
        node_coords=test_coords,
        neighbor_k=4,
        distance_threshold_km=200.0
    )
    
    # 测试邻居获取
    print(f"\n节点0的邻居: {builder.get_neighbors(0)}")
    print(f"节点0的最远3个邻居: {builder.get_k_nearest_neighbors(0, k=3)}")
    
    # 测试边权重
    if builder.edge_index.shape[1] > 0:
        src, dst = builder.edge_index[0, 0].item(), builder.edge_index[1, 0].item()
        print(f"边 ({src}, {dst}) 的权重: {builder.get_edge_weight(src, dst):.4f}")
    
    # 测试社区检测
    community_structure = builder.get_community_structure()
    if community_structure:
        print(f"社区数量: {community_structure['n_communities']}")
        print(f"模块度: {community_structure['modularity']:.4f}")
    
    # 测试节点中心性
    centrality = builder.calculate_node_centrality()
    if centrality:
        print(f"节点0的中心性:")
        for metric, value in centrality[0].items():
            print(f"  {metric}: {value:.4f}")
    
    # 测试空间聚类
    clusters = builder.get_spatial_clusters(radius_km=30.0, min_cluster_size=2)
    print(f"空间聚类数量: {len(clusters)}")
    for i, cluster in enumerate(clusters):
        print(f"  聚类{i}: {len(cluster)} 个节点")
    
    print("图构建器测试完成!")