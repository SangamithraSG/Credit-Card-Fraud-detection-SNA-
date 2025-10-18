
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, SAGEConv, GATConv, to_hetero
from torch_geometric.data import Data, HeteroData
import torch_geometric.transforms as T
from torch_geometric.loader import DataLoader
import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import roc_auc_score, classification_report
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')

class GraphConvNet(nn.Module):
    """
    Graph Convolutional Network for fraud detection

    Based on research: "Semi-Supervised Classification with Graph Convolutional Networks"
    Adapted for fraud detection in financial networks
    """

    def __init__(self, input_dim, hidden_dim=64, output_dim=2, num_layers=2, dropout=0.5):
        super(GraphConvNet, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout

        # Graph convolutional layers
        self.convs = nn.ModuleList()
        self.convs.append(GCNConv(input_dim, hidden_dim))

        for _ in range(num_layers - 2):
            self.convs.append(GCNConv(hidden_dim, hidden_dim))

        if num_layers > 1:
            self.convs.append(GCNConv(hidden_dim, hidden_dim))

        # Classification head
        self.classifier = nn.Linear(hidden_dim, output_dim)

        # Batch normalization
        self.batch_norms = nn.ModuleList()
        for _ in range(num_layers):
            self.batch_norms.append(nn.BatchNorm1d(hidden_dim))

    def forward(self, x, edge_index, edge_weight=None):
        # Apply graph convolutions
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index, edge_weight)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)

        # Final classification
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)

class GraphSAGE(nn.Module):
    """
    GraphSAGE implementation for inductive fraud detection

    Based on research: "Inductive Representation Learning on Large Graphs"
    Suitable for detecting fraud on new, unseen nodes
    """

    def __init__(self, input_dim, hidden_dim=64, output_dim=2, num_layers=2, dropout=0.5):
        super(GraphSAGE, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout

        # SAGE layers
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(input_dim, hidden_dim))

        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))

        if num_layers > 1:
            self.convs.append(SAGEConv(hidden_dim, hidden_dim))

        # Classification layer
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        # Apply SAGE convolutions
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            if i < self.num_layers - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        # Final classification
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)

class GraphAttentionNet(nn.Module):
    """
    Graph Attention Network for fraud detection

    Based on research: "Graph Attention Networks"
    Uses attention mechanism to focus on important neighbors
    """

    def __init__(self, input_dim, hidden_dim=64, output_dim=2, num_layers=2, 
                 heads=4, dropout=0.5):
        super(GraphAttentionNet, self).__init__()

        self.num_layers = num_layers
        self.dropout = dropout

        # GAT layers
        self.convs = nn.ModuleList()

        # First layer
        self.convs.append(GATConv(input_dim, hidden_dim // heads, heads=heads, dropout=dropout))

        # Hidden layers
        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_dim, hidden_dim // heads, heads=heads, dropout=dropout))

        # Last layer
        if num_layers > 1:
            self.convs.append(GATConv(hidden_dim, hidden_dim, heads=1, dropout=dropout))

        # Classification head
        self.classifier = nn.Linear(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        # Apply attention-based convolutions
        for i in range(self.num_layers):
            x = self.convs[i](x, edge_index)
            if i < self.num_layers - 1:
                x = F.elu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)

        # Final classification
        x = self.classifier(x)
        return F.log_softmax(x, dim=1)

class HeteroGraphNet(nn.Module):
    """
    Heterogeneous Graph Neural Network for multi-type entity fraud detection

    Handles user nodes, merchant nodes, and device nodes simultaneously
    Based on research in heterogeneous graph neural networks
    """

    def __init__(self, metadata, hidden_dim=64, num_layers=2):
        super(HeteroGraphNet, self).__init__()

        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            conv = nn.ModuleDict()
            for edge_type in metadata[1]:
                src_type, _, dst_type = edge_type
                conv[f'{src_type}_to_{dst_type}'] = SAGEConv(hidden_dim, hidden_dim)
            self.convs.append(conv)

        # Node type specific transformations
        self.node_transforms = nn.ModuleDict()
        for node_type in metadata[0]:
            self.node_transforms[node_type] = nn.Linear(hidden_dim, hidden_dim)

        # Final classifier
        self.classifier = nn.Linear(hidden_dim, 2)

    def forward(self, x_dict, edge_index_dict):
        # Transform node features
        for node_type in x_dict.keys():
            x_dict[node_type] = self.node_transforms[node_type](x_dict[node_type])

        # Apply heterogeneous convolutions
        for conv_dict in self.convs:
            x_dict_new = {}
            for edge_type, edge_index in edge_index_dict.items():
                src_type, relation, dst_type = edge_type
                conv_key = f'{src_type}_to_{dst_type}'
                if conv_key in conv_dict:
                    if dst_type not in x_dict_new:
                        x_dict_new[dst_type] = []

                    h = conv_dict[conv_key](x_dict[src_type], edge_index)
                    x_dict_new[dst_type].append(h)

            # Aggregate messages for each node type
            for node_type in x_dict_new.keys():
                if len(x_dict_new[node_type]) > 1:
                    x_dict[node_type] = torch.stack(x_dict_new[node_type]).mean(dim=0)
                else:
                    x_dict[node_type] = x_dict_new[node_type][0]

                x_dict[node_type] = F.relu(x_dict[node_type])

        return x_dict

class GNNFraudDetector:
    """
    Complete Graph Neural Network pipeline for fraud detection

    Integrates data preparation, model training, and evaluation
    """

    def __init__(self, model_type='gcn', device=None):
        """
        Initialize GNN fraud detector

        Args:
            model_type: 'gcn', 'sage', 'gat', or 'hetero'
            device: torch device (cpu/cuda)
        """
        self.model_type = model_type
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.data = None

        print(f"Initialized GNN Fraud Detector with {model_type.upper()} on {self.device}")

    def prepare_graph_data(self, transactions_df, user_features=None, merchant_features=None):
        """
        Convert transaction data to PyTorch Geometric format

        Creates homogeneous or heterogeneous graph based on model type
        """
        print("Preparing graph data for GNN...")

        # Create node mappings
        users = sorted(transactions_df['user_id'].unique())
        merchants = sorted(transactions_df['merchant_id'].unique())

        user_to_idx = {user: i for i, user in enumerate(users)}
        merchant_to_idx = {merchant: i + len(users) for i, merchant in enumerate(merchants)}

        # Prepare node features
        num_users = len(users)
        num_merchants = len(merchants)
        total_nodes = num_users + num_merchants

        # Simple node features (can be enhanced with actual user/merchant attributes)
        if user_features is None:
            user_features = torch.randn(num_users, 10)  # 10-dim random features
        if merchant_features is None:
            merchant_features = torch.randn(num_merchants, 8)  # 8-dim random features

        # Combine features (pad to same dimension)
        max_dim = max(user_features.shape[1], merchant_features.shape[1])
        if user_features.shape[1] < max_dim:
            user_features = F.pad(user_features, (0, max_dim - user_features.shape[1]))
        if merchant_features.shape[1] < max_dim:
            merchant_features = F.pad(merchant_features, (0, max_dim - merchant_features.shape[1]))

        node_features = torch.cat([user_features, merchant_features], dim=0)

        # Prepare edges and edge features
        edge_list = []
        edge_features = []
        edge_labels = []  # For transaction-level fraud detection

        for _, row in transactions_df.iterrows():
            user_idx = user_to_idx[row['user_id']]
            merchant_idx = merchant_to_idx[row['merchant_id']]

            # Add bidirectional edges
            edge_list.extend([[user_idx, merchant_idx], [merchant_idx, user_idx]])

            # Edge features: [amount, normalized_amount, is_weekend, hour_of_day]
            amount = row['amount']
            timestamp = pd.to_datetime(row['timestamp'])
            is_weekend = 1 if timestamp.weekday() >= 5 else 0
            hour = timestamp.hour if hasattr(timestamp, 'hour') else 12

            edge_feat = [amount, amount / 1000.0, is_weekend, hour / 24.0]  # Normalized features
            edge_features.extend([edge_feat, edge_feat])  # Bidirectional

            # Edge labels (for transaction classification)
            edge_labels.extend([row['is_fraud'], row['is_fraud']])

        edge_index = torch.tensor(edge_list, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_features, dtype=torch.float)

        # Node labels (aggregate from transactions)
        node_labels = torch.zeros(total_nodes, dtype=torch.long)

        # Set user labels based on fraud history
        user_fraud_counts = transactions_df.groupby('user_id')['is_fraud'].sum()
        for user_id, fraud_count in user_fraud_counts.items():
            if fraud_count > 0:  # If user has any fraudulent transactions
                node_labels[user_to_idx[user_id]] = 1

        # Create PyTorch Geometric data object
        if self.model_type == 'hetero':
            # Create heterogeneous data
            data = HeteroData()

            data['user'].x = user_features
            data['merchant'].x = merchant_features
            data['user'].y = node_labels[:num_users]
            data['merchant'].y = node_labels[num_users:]

            # Add edges (only user-merchant interactions)
            user_merchant_edges = []
            for _, row in transactions_df.iterrows():
                user_merchant_edges.append([user_to_idx[row['user_id']], 
                                           merchant_to_idx[row['merchant_id']] - num_users])

            if user_merchant_edges:
                edge_index_hetero = torch.tensor(user_merchant_edges, dtype=torch.long).t()
                data['user', 'transacts', 'merchant'].edge_index = edge_index_hetero
                data['merchant', 'receives', 'user'].edge_index = edge_index_hetero.flip(0)

            self.data = data

        else:
            # Create homogeneous data
            data = Data(x=node_features, 
                       edge_index=edge_index,
                       edge_attr=edge_attr,
                       y=node_labels)

            # Add train/val/test masks
            num_nodes = node_features.size(0)
            train_ratio, val_ratio = 0.6, 0.2

            indices = torch.randperm(num_nodes)
            train_size = int(train_ratio * num_nodes)
            val_size = int(val_ratio * num_nodes)

            data.train_mask = torch.zeros(num_nodes, dtype=torch.bool)
            data.val_mask = torch.zeros(num_nodes, dtype=torch.bool)
            data.test_mask = torch.zeros(num_nodes, dtype=torch.bool)

            data.train_mask[indices[:train_size]] = True
            data.val_mask[indices[train_size:train_size + val_size]] = True
            data.test_mask[indices[train_size + val_size:]] = True

            self.data = data

        print(f"Created graph with {total_nodes} nodes and {edge_index.size(1)} edges")
        print(f"Fraud ratio: {node_labels.float().mean():.3f}")

        return data

    def create_model(self, input_dim, hidden_dim=64, num_layers=2):
        """Create GNN model based on specified type"""

        if self.model_type == 'gcn':
            model = GraphConvNet(input_dim, hidden_dim, 2, num_layers)
        elif self.model_type == 'sage':
            model = GraphSAGE(input_dim, hidden_dim, 2, num_layers)
        elif self.model_type == 'gat':
            model = GraphAttentionNet(input_dim, hidden_dim, 2, num_layers)
        elif self.model_type == 'hetero':
            # For heterogeneous graphs, we need metadata
            metadata = (['user', 'merchant'], 
                       [('user', 'transacts', 'merchant'), 
                        ('merchant', 'receives', 'user')])
            model = HeteroGraphNet(metadata, hidden_dim, num_layers)
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")

        return model.to(self.device)

    def train_model(self, epochs=200, lr=0.01, weight_decay=5e-4):
        """
        Train the GNN model for fraud detection
        """
        if self.data is None:
            raise ValueError("No data prepared. Call prepare_graph_data first.")

        # Create model
        if self.model_type == 'hetero':
            input_dim = self.data['user'].x.size(1)
        else:
            input_dim = self.data.x.size(1)

        self.model = self.create_model(input_dim)

        # Move data to device
        data = self.data.to(self.device)

        # Optimizer and loss
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.CrossEntropyLoss()

        # Training loop
        self.model.train()
        train_losses = []
        val_accuracies = []

        print(f"Training {self.model_type.upper()} model for {epochs} epochs...")

        for epoch in range(epochs):
            optimizer.zero_grad()

            if self.model_type == 'hetero':
                # Heterogeneous forward pass
                out_dict = self.model(data.x_dict, data.edge_index_dict)
                # For simplicity, we'll focus on user fraud detection
                out = out_dict['user']
                target = data['user'].y

                # Use all nodes for training in this example
                loss = criterion(out, target)

            else:
                # Homogeneous forward pass
                out = self.model(data.x, data.edge_index)
                loss = criterion(out[data.train_mask], data.y[data.train_mask])

            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

            # Validation
            if epoch % 50 == 0:
                self.model.eval()
                with torch.no_grad():
                    if self.model_type == 'hetero':
                        val_out = self.model(data.x_dict, data.edge_index_dict)['user']
                        val_pred = val_out.argmax(dim=1)
                        val_acc = (val_pred == data['user'].y).float().mean()
                    else:
                        val_out = self.model(data.x, data.edge_index)
                        val_pred = val_out[data.val_mask].argmax(dim=1)
                        val_acc = (val_pred == data.y[data.val_mask]).float().mean()

                    val_accuracies.append(val_acc.item())

                print(f'Epoch {epoch:3d}, Loss: {loss:.4f}, Val Acc: {val_acc:.4f}')
                self.model.train()

        print("Training completed!")
        return train_losses, val_accuracies

    def evaluate_model(self):
        """
        Evaluate the trained model on test data
        """
        if self.model is None:
            raise ValueError("No trained model. Call train_model first.")

        self.model.eval()
        data = self.data.to(self.device)

        with torch.no_grad():
            if self.model_type == 'hetero':
                out_dict = self.model(data.x_dict, data.edge_index_dict)
                out = out_dict['user']
                target = data['user'].y.cpu()
                pred = out.argmax(dim=1).cpu()
                prob = F.softmax(out, dim=1)[:, 1].cpu()
            else:
                out = self.model(data.x, data.edge_index)
                target = data.y[data.test_mask].cpu()
                pred = out[data.test_mask].argmax(dim=1).cpu()
                prob = F.softmax(out[data.test_mask], dim=1)[:, 1].cpu()

        # Calculate metrics
        accuracy = (pred == target).float().mean()
        auc_score = roc_auc_score(target.numpy(), prob.numpy())

        print("\n=== GNN Model Evaluation ===")
        print(f"Test Accuracy: {accuracy:.4f}")
        print(f"AUC Score: {auc_score:.4f}")
        print("\nClassification Report:")
        print(classification_report(target.numpy(), pred.numpy(), 
                                  target_names=['Normal', 'Fraud']))

        return {
            'accuracy': accuracy.item(),
            'auc_score': auc_score,
            'predictions': pred.numpy(),
            'probabilities': prob.numpy(),
            'true_labels': target.numpy()
        }

    def get_node_embeddings(self):
        """
        Extract learned node embeddings for analysis
        """
        if self.model is None:
            raise ValueError("No trained model available.")

        self.model.eval()
        data = self.data.to(self.device)

        with torch.no_grad():
            if self.model_type == 'hetero':
                # Get embeddings before final classification layer
                x_dict = data.x_dict
                for conv_dict in self.model.convs:
                    x_dict_new = {}
                    for edge_type, edge_index in data.edge_index_dict.items():
                        src_type, relation, dst_type = edge_type
                        conv_key = f'{src_type}_to_{dst_type}'
                        if conv_key in conv_dict:
                            if dst_type not in x_dict_new:
                                x_dict_new[dst_type] = []
                            h = conv_dict[conv_key](x_dict[src_type], edge_index)
                            x_dict_new[dst_type].append(h)

                    for node_type in x_dict_new.keys():
                        if len(x_dict_new[node_type]) > 1:
                            x_dict[node_type] = torch.stack(x_dict_new[node_type]).mean(dim=0)
                        else:
                            x_dict[node_type] = x_dict_new[node_type][0]
                        x_dict[node_type] = F.relu(x_dict[node_type])

                embeddings = x_dict
            else:
                # Get embeddings before final classification
                x = data.x
                for conv in self.model.convs:
                    x = conv(x, data.edge_index)
                    x = F.relu(x)

                embeddings = x.cpu().numpy()

        return embeddings

# Example usage and integration function
def run_gnn_fraud_detection(transactions_df, model_type='gcn'):
    """
    Complete pipeline for GNN-based fraud detection
    """
    print(f"\n=== Running GNN Fraud Detection ({model_type.upper()}) ===")

    # Initialize GNN detector
    gnn_detector = GNNFraudDetector(model_type=model_type)

    # Prepare graph data
    data = gnn_detector.prepare_graph_data(transactions_df)

    # Train model
    train_losses, val_accuracies = gnn_detector.train_model(epochs=200, lr=0.01)

    # Evaluate model
    results = gnn_detector.evaluate_model()

    # Get node embeddings for analysis
    embeddings = gnn_detector.get_node_embeddings()

    print(f"\n✅ GNN {model_type.upper()} training completed!")
    print(f"📊 Final AUC Score: {results['auc_score']:.4f}")

    return gnn_detector, results, embeddings

if __name__ == "__main__":
    print("Graph Neural Networks for Fraud Detection - Advanced Implementation")
    print("This module implements state-of-the-art GNN architectures for financial fraud detection")
    print("\nSupported models:")
    print("- Graph Convolutional Networks (GCN)")
    print("- GraphSAGE for inductive learning")
    print("- Graph Attention Networks (GAT)")
    print("- Heterogeneous Graph Neural Networks")
