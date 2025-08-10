import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv


class GNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super(GNN, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)

        return x


class RLAgent(nn.Module):
    def __init__(self, gnn_output_dim, num_choices):
        super(RLAgent, self).__init__()
        self.fc = nn.Linear(gnn_output_dim, num_choices)

    def forward(self, gnn_output):
        return F.softmax(self.fc(gnn_output), dim=-1)

class CoordinatorAgentModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, out_choices):
        super(CoordinatorAgentModel, self).__init__()
        self.conv1 = GCNConv(input_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, output_dim)
        self.fc = nn.Linear(output_dim, out_choices)
        self.dtype = torch.double

    def forward(self, x, edge_index):
        x = x.to(dtype=self.dtype)
        edge_index = edge_index.to(dtype=torch.long)
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        return F.softmax(self.fc(x), dim=-1)


# 数据准备示例
def create_data(num_nodes, num_features_per_node, num_edges):
    x = []
    edge_index = []

    for i in range(num_nodes):
        num_features = torch.randint(1, num_features_per_node + 1, (1,)).item()  # 随机组数
        print(num_features)
        node_features = torch.rand(num_features, 8)

        if num_features < num_features_per_node:
            padding = torch.zeros(num_features_per_node - num_features, 8)
            node_features = torch.cat((node_features, padding), dim=0)

        x.append(node_features)

        if i < num_edges:
            edge_index.append((i, (i + 1) % num_nodes))

    x = torch.cat(x)
    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    return Data(x=x, edge_index=edge_index)


num_nodes = 3
num_features_per_node = 8
num_edges = num_nodes
input_dim = 8
hidden_dim = 16
output_dim = 8
num_choices = num_features_per_node

data = create_data(num_nodes, num_features_per_node, num_edges)

gnn = GNN(input_dim=input_dim, hidden_dim=hidden_dim, output_dim=output_dim)
agent = RLAgent(gnn_output_dim=output_dim, num_choices=num_choices)
print(data.x.dtype)
gnn_output = gnn(data.x, data.edge_index)
print(gnn_output.dtype)
probabilities = agent(gnn_output)
print("输出每个节点选择每组数据的概率:")
print(probabilities)
