import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn
import numpy as np


class GNNCorrelation(nn.Module):
    def __init__(self, node_feature_dim=10, hidden_dim=64, output_dim=1):
        super(GNNCorrelation, self).__init__()

        self.node_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.conv1 = gnn.GCNConv(hidden_dim, hidden_dim)
        self.conv2 = gnn.GCNConv(hidden_dim, hidden_dim)

        self.fusion_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Tanh()
        )

    def forward(self, node_features, edge_index=None, edge_weight=None):
        x = self.node_encoder(node_features)

        if edge_index is None:
            edge_index = self._create_fully_connected_edges(node_features.size(0))
        edge_index = edge_index.to(node_features.device)

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        fusion_weights = self.fusion_predictor(x)

        return fusion_weights

    def _create_fully_connected_edges(self, num_nodes):
        edges = []
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i != j:
                    edges.append([i, j])
        return torch.tensor(edges, dtype=torch.long).t().contiguous()


class LSTMNode(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, output_dim=1, num_layers=2, dropout=0.2):
        super(LSTMNode, self).__init__()
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0,
            bidirectional=True
        )

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.Tanh(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim)
        )

    def forward(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        output = self.fc(lstm_out[:, -1, :])
        return output

    def get_hidden_state(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        return lstm_out[:, -1, :]
