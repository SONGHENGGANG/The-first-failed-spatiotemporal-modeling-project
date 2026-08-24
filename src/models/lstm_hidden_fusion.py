import torch
import torch.nn as nn
import torch.nn.functional as F
import torch_geometric.nn as gnn


class LSTMNodeWithHiddenFusion(nn.Module):
    def __init__(self, input_dim=1, hidden_dim=64, output_dim=1, num_layers=2, dropout=0.2):
        super(LSTMNodeWithHiddenFusion, self).__init__()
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

        self.hidden_compress = nn.Linear(hidden_dim * 2, hidden_dim)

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

    def get_fusable_hidden(self, x):
        lstm_out, (hidden, cell) = self.lstm(x)
        last_hidden = lstm_out[:, -1, :]
        compressed = self.hidden_compress(last_hidden)
        return compressed[-1, :]


class GNNHiddenFusion(nn.Module):
    def __init__(self, node_feature_dim=74, hidden_dim=64, output_dim=1):
        super(GNNHiddenFusion, self).__init__()

        self.node_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.gat_conv1 = gnn.GATConv(hidden_dim, hidden_dim, heads=4, concat=True)
        self.gat_conv2 = gnn.GATConv(hidden_dim * 4, hidden_dim, heads=1, concat=False)

        self.fusion_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, output_dim),
            nn.Tanh()
        )

    def forward(self, node_features, edge_index=None):
        x = self.node_encoder(node_features)

        if edge_index is None:
            edge_index = self._create_fully_connected_edges(node_features.size(0))
        edge_index = edge_index.to(node_features.device)

        x = self.gat_conv1(x, edge_index)
        x = F.relu(x)
        x = self.gat_conv2(x, edge_index)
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

    def fuse_predictions(self, lstm_outputs, fusion_weights):
        fused = torch.zeros_like(lstm_outputs)
        for i in range(lstm_outputs.size(0)):
            self_weight = 1.0 - fusion_weights[i].sum()
            fused[i] = self_weight * lstm_outputs[i]
            for j in range(lstm_outputs.size(0)):
                if i != j:
                    fused[i] = fused[i] + fusion_weights[i] * lstm_outputs[j]
        return fused

    def fuse_node_losses(self, node_losses, gnn_weights):
        fused = torch.zeros_like(node_losses)
        for i in range(node_losses.size(0)):
            self_weight = 1.0 - gnn_weights[i].sum()
            fused[i] = self_weight * node_losses[i]
            for j in range(node_losses.size(0)):
                if i != j:
                    fused[i] = fused[i] + gnn_weights[i] * node_losses[j]
        return fused


class SimpleGNNFusion(nn.Module):
    def __init__(self, node_feature_dim=74, hidden_dim=64, output_dim=1):
        super(SimpleGNNFusion, self).__init__()

        self.node_encoder = nn.Sequential(
            nn.Linear(node_feature_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

        self.conv1 = gnn.GCNConv(hidden_dim, hidden_dim)
        self.conv2 = gnn.GCNConv(hidden_dim, hidden_dim)

        self.weight_predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
            nn.Tanh()
        )

    def forward(self, node_features, edge_index=None):
        x = self.node_encoder(node_features)

        if edge_index is None:
            edge_index = self._create_fully_connected_edges(node_features.size(0))
        edge_index = edge_index.to(node_features.device)

        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x)

        weights = self.weight_predictor(x)

        return weights

    def _create_fully_connected_edges(self, num_nodes):
        edges = []
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i != j:
                    edges.append([i, j])
        return torch.tensor(edges, dtype=torch.long).t().contiguous()

    def fuse_predictions(self, lstm_outputs, fusion_weights):
        fused = torch.zeros_like(lstm_outputs)
        for i in range(lstm_outputs.size(0)):
            self_weight = 1.0 - fusion_weights[i].sum()
            fused[i] = self_weight * lstm_outputs[i]
            for j in range(lstm_outputs.size(0)):
                if i != j:
                    fused[i] = fused[i] + fusion_weights[i] * lstm_outputs[j]
        return fused

    def fuse_node_losses(self, node_losses, gnn_weights):
        fused = torch.zeros_like(node_losses)
        for i in range(node_losses.size(0)):
            self_weight = 1.0 - gnn_weights[i].sum()
            fused[i] = self_weight * node_losses[i]
            for j in range(node_losses.size(0)):
                if i != j:
                    fused[i] = fused[i] + gnn_weights[i] * node_losses[j]
        return fused
