import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.nn import GCNConv,GATConv, SAGEConv, MessagePassing, GatedGraphConv, EdgeConv

class Q_Actor(nn.Module):
    def __init__(self, n_states, n_actions, action_parameter_size, hidden_layers=(100, )):
        super(Q_Actor, self).__init__()
        if hidden_layers is None:
            hidden_layers = [256, 128, 64]
        self.action_parameter_size = action_parameter_size
        self.n_states = n_states
        self.n_actions = n_actions

        self.layers = nn.ModuleList()
        inputSize = self.n_states + action_parameter_size
        lastHiddenLayerSize = inputSize
        if hidden_layers is not None:
            num_hl = len(hidden_layers)
            self.layers.append(nn.Linear(inputSize, hidden_layers[0]))
            for i in range(1, num_hl):
                self.layers.append(nn.Linear(hidden_layers[i - 1], hidden_layers[i]))
            lastHiddenLayerSize = hidden_layers[num_hl - 1]
        self.layers.append(nn.Linear(lastHiddenLayerSize, self.n_actions))

    def forward(self, state, action_parameter):
        x = torch.cat((state, action_parameter), dim=1)
        num_layers = len(self.layers)
        for i in range(0, num_layers - 1):
            x = F.relu(self.layers[i](x))
        Q_value = self.layers[-1](x)
        return Q_value


class ParamNet(nn.Module):

    def __init__(self, n_state, n_action, action_parameter_size, hidden_layers):
        super(ParamNet, self).__init__()
        self.action_parameter_size = action_parameter_size
        self.n_action = n_action
        self.n_state = n_state
        self.layers = nn.ModuleList()
        inputSize = self.n_state
        lastHiddenSize = inputSize
        if hidden_layers is not None:
            num_hl = len(hidden_layers)
            self.layers.append(nn.Linear(inputSize, hidden_layers[0]))
            for i in range(1, num_hl):
                self.layers.append(nn.Linear(hidden_layers[i - 1], hidden_layers[i]))
            lastHiddenSize = hidden_layers[num_hl - 1]
        self.layers.append(nn.Linear(lastHiddenSize, action_parameter_size))

    def forward(self, state):
        x = state
        num_hl = len(self.layers)
        for i in range(0, num_hl - 1):
            x = F.relu(self.layers[i](x))

        action_params = self.layers[-1](x)

        return action_params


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

class CustomEdgeConv(MessagePassing):
    def __init__(self, input_dim, hidden_dim):
        super(CustomEdgeConv, self).__init__(aggr='softmax')
        self.mlp = nn.Sequential(
            nn.Linear(2 * input_dim + 1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )

    def forward(self, x, edge_index, edge_attr):
        return self.propagate(edge_index, x=x, edge_attr=edge_attr)

    def message(self, x_i, x_j, edge_attr):
        edge_feature = torch.cat([x_i, x_j, edge_attr], dim=1)
        return self.mlp(edge_feature)


class CustomGCNConv(MessagePassing):
    def __init__(self, input_dim, hidden_dim):
        super(CustomGCNConv, self).__init__(aggr='add')
        self.lin_node = nn.Linear(input_dim, hidden_dim)
        self.lin_edge = nn.Linear(input_dim, hidden_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(1, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        self.bias = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, x, edge_index, edge_attr):
        edge_weight = self.edge_mlp(edge_attr)
        return self.propagate(edge_index, x=x, edge_weight=edge_weight) + self.lin_node(x)

    def message(self, x_j, edge_weight):
        return self.lin_edge(x_j) * edge_weight

    def update(self, aggr_out):
        return aggr_out + self.bias


class CoordinatorAgentModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_targets):
        super(CoordinatorAgentModel, self).__init__()
        self.edge_conv1 = CustomEdgeConv(input_dim, hidden_dim)
        self.edge_conv2 = CustomEdgeConv(hidden_dim, hidden_dim)
        self.gcn_conv = CustomGCNConv(hidden_dim, hidden_dim)

        self.fc = nn.Sequential(
            nn.Linear(hidden_dim, num_targets),
            nn.Softmax(dim=-1)
        )

    def forward(self, data):
        x, edge_index, edge_attr = data.x, data.edge_index, data.edge_attr

        x = self.edge_conv1(x, edge_index, edge_attr)
        x = self.edge_conv2(x, edge_index, edge_attr)
        x = self.gcn_conv(x, edge_index, edge_attr)
        cam_nodes = x[:3]
        target_nodes = x[3:]

        attention_scores = torch.matmul(cam_nodes, target_nodes.T)
        attention_probs = F.softmax(attention_scores, dim=-1)

        return attention_probs

class MLPCoordinatorModel(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim_per_cam, num_cams=3):
        super(MLPCoordinatorModel, self).__init__()
        self.num_cams = num_cams
        self.output_dim_per_cam = output_dim_per_cam
        self.fc = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_cams * output_dim_per_cam)
        )

    def forward(self, x):
        out = self.fc(x)
        return out.view(-1, self.num_cams, self.output_dim_per_cam).squeeze(0)


if __name__ == '__main__':
    model = CoordinatorAgentModel(input_dim=8, hidden_dim=128, output_dim=8, num_cameras=3, num_targets_per_camera=3)
    num_nodes = 9
    input_dim = 8

    x = torch.rand(num_nodes, input_dim)
    edge_index = torch.randint(0, num_nodes, (2, 108))
    edge_weight = torch.rand(edge_index.size(1))
    node_weights = torch.ones(num_nodes)
    node_weights[3:6] = 0.5

    assert edge_index.max() < num_nodes, "edge_index 包含超出节点数量的索引"
    assert edge_index.size(1) == edge_weight.size(0), "edge_index 和 edge_weight 的长度不匹配"

    data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight, node_weights=node_weights)

    output = model(data)
    print(output)