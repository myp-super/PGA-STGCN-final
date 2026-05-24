# utils/graph.py
import numpy as np
import torch
from typing import Tuple, Optional

def get_physical_adjacency(num_nodes: int, normalize: bool = True) -> torch.Tensor:
    """
    生成固定物理拓扑的严格三对角邻接矩阵
    
    物理拓扑：线性链状结构（车厢依次相连）
    - 自环：每个车厢连接自己 (A[i,i] = 1)
    - 相邻连接：车厢 i 与车厢 i+1 和 i-1 相连 (A[i,i±1] = 1)
    - 非相邻连接：A[i,j] = 0 (当 |i-j| > 1)
    
    Args:
        num_nodes: 节点数量（车厢数量）
        normalize: 是否进行对称归一化 (D^{-1/2} A D^{-1/2})
    
    Returns:
        A: (num_nodes, num_nodes) 三对角邻接矩阵（稠密或稀疏格式）
    
    Example (num_nodes=6):
        A = [[1, 1, 0, 0, 0, 0],
             [1, 1, 1, 0, 0, 0],
             [0, 1, 1, 1, 0, 0],
             [0, 0, 1, 1, 1, 0],
             [0, 0, 0, 1, 1, 1],
             [0, 0, 0, 0, 1, 1]]
    """
    # 初始化三对角矩阵
    A = np.zeros((num_nodes, num_nodes), dtype=np.float32)
    
    # 1. 自环：每个节点连接自己
    np.fill_diagonal(A, 1.0)
    
    # 2. 相邻连接：节点 i 与节点 i+1 和 i-1 相连（双向）
    for i in range(num_nodes - 1):
        A[i, i + 1] = 1.0  # 前向连接
        A[i + 1, i] = 1.0  # 后向连接
    
    if normalize:
        # 对称归一化: D^{-1/2} A D^{-1/2}
        # D: 度矩阵（每个节点的连接数）
        D = np.sum(A, axis=1)  # 每行的度
        D_sqrt_inv = np.zeros_like(A)
        for i in range(num_nodes):
            if D[i] > 0:
                D_sqrt_inv[i, i] = D[i] ** (-0.5)
        A_normalized = D_sqrt_inv @ A @ D_sqrt_inv
        return torch.from_numpy(A_normalized).float()
    else:
        return torch.from_numpy(A).float()


def get_physical_adjacency_sparse(num_nodes: int, normalize: bool = True, device: Optional[torch.device] = None) -> torch.sparse.FloatTensor:
    """
    生成固定物理拓扑的稀疏三对角邻接矩阵（使用 PyTorch 稀疏张量）
    
    优势：
    - 内存效率：只存储非零元素 (O(3N) vs O(N²))
    - 计算效率：稀疏矩阵乘法更快
    - 梯度保证：非物理连接处梯度自动为0（因为值为0）
    
    Args:
        num_nodes: 节点数量
        normalize: 是否归一化
        device: 设备（CPU/GPU）
    
    Returns:
        A_sparse: 稀疏张量格式的邻接矩阵
    """
    # 构建稀疏矩阵的索引和值
    indices = []
    values = []
    
    # 1. 自环
    for i in range(num_nodes):
        indices.append([i, i])
        values.append(1.0)
    
    # 2. 相邻连接
    for i in range(num_nodes - 1):
        indices.append([i, i + 1])
        values.append(1.0)
        indices.append([i + 1, i])
        values.append(1.0)
    
    indices = torch.tensor(indices, dtype=torch.long).t().contiguous()
    values = torch.tensor(values, dtype=torch.float32)
    
    # 创建稀疏张量
    A_sparse = torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes), device=device)
    
    if normalize:
        # 对称归一化（在稀疏格式上操作）
        # 计算度矩阵
        A_dense = A_sparse.to_dense()
        D = torch.sum(A_dense, dim=1)
        D_sqrt_inv = torch.zeros_like(A_dense)
        for i in range(num_nodes):
            if D[i] > 0:
                D_sqrt_inv[i, i] = D[i] ** (-0.5)
        A_normalized = D_sqrt_inv @ A_dense @ D_sqrt_inv
        # 转换回稀疏格式（只保留非零元素）
        A_normalized_sparse = A_normalized.to_sparse()
        return A_normalized_sparse
    else:
        return A_sparse


class Graph:
    """
    图结构类（向后兼容）
    
    注意：推荐直接使用 get_physical_adjacency() 或 get_physical_adjacency_sparse()
    来生成固定物理拓扑的邻接矩阵。
    """
    def __init__(self, num_node: int):
        self.num_node = num_node
        self.A = self.get_adjacency_matrix()

    def get_adjacency_matrix(self) -> torch.Tensor:
        # 使用新的工具函数生成三对角矩阵
        return get_physical_adjacency(self.num_node, normalize=True)

    def normalize_digraph(self, A: np.ndarray) -> torch.Tensor:
        # 图卷积的标准归一化: D^{-1/2} A D^{-1/2}
        # 注意：此方法已由 get_physical_adjacency() 内部处理
        Dl = np.sum(A, 0)
        num_node = A.shape[0]
        Dn = np.zeros((num_node, num_node))
        for i in range(num_node):
            if Dl[i] > 0:
                Dn[i, i] = Dl[i]**(-0.5)
        DAD = np.dot(np.dot(Dn, A), Dn)
        return torch.from_numpy(DAD).float()