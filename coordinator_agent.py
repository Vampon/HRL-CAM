import sys

import torch
import random
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.autograd import Variable
from model import GNN, CoordinatorAgentModel, MLPCoordinatorModel
from torch_geometric.data import Data, Batch
from memory import ReplayBuffer
import os
from scipy.spatial.distance import cdist


class CoordinatorAgent:
    def __init__(self, epsilon_start=1.0, epsilon_end=0.02, epsilon_decay=5000,
                 batch_size=256, gamma=0.90, replay_memory_size=5e3, coordinator_lr=1e-4, device="cuda" if torch.cuda.is_available() else "cpu",
                 seed=None, loss_function=F.smooth_l1_loss, num_nodes=3, num_features_per_node=5, num_edges=2,
                 input_dim=5, hidden_dim=256, output_dim=64):
        self.device = torch.device(device)
        self.seed = seed
        self.actions_count = 0
        self.epsilon = 0.1
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.coordinator_lr = coordinator_lr
        self.num_nodes = num_nodes
        self.num_features_per_node = num_features_per_node
        self.num_targets_per_camera = 3
        self.num_edges = num_edges
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim
        self.batch_size = batch_size
        self.gamma = gamma
        self.coordinator_agent = CoordinatorAgentModel(input_dim=2, hidden_dim=128, num_targets=9).to(self.device)
        self.coordinator_agent_target = CoordinatorAgentModel(input_dim=2, hidden_dim=128, num_targets=9).to(self.device)
        self.coordinator_agent_target.load_state_dict(self.coordinator_agent.state_dict())
        self.coordinator_agent_target.eval()  # 不启用 BatchNormalization 和 Dropout
        self.optimiser = optim.Adam(self.coordinator_agent.parameters(), lr=self.coordinator_lr)
        self.loss_func = loss_function
        self.memory = ReplayBuffer(capacity=replay_memory_size)
        self.clip_grad = 10
        self.update_count = 0
        self.set_seed(42)

    def __str__(self):
        desc = "Coordinator Agent\n"
        desc += "Gamma:{}\n".format(self.gamma) + \
                "Batch Size {}\n".format(self.batch_size) + \
                "Seed{}\n".format(self.seed)

        return desc

    def pad_and_flatten(self, data, target_len=3, pad_value=[-2, -2]):
        padded = []
        for group in data:
            group_data = group[:target_len]  # 截断
            while len(group_data) < target_len:
                group_data.append(pad_value)  # 补全
            padded.extend(group_data)  # 展平
        tensor = torch.tensor(padded, dtype=torch.float32).flatten().unsqueeze(0)  # 变成 1x18 tensor
        return tensor

    def choose_action(self, state, train=True):
        # 将 state 转化为图数据并送入模型
        data = self.create_data(self.num_nodes, self.num_targets_per_camera, self.num_features_per_node, state)
        # data = self.pad_and_flatten(state).to(self.device)
        if train and random.random() < self.epsilon:
            # 以 ε 概率随机选择
            action = torch.randint(0, 8, (self.num_nodes,)).to(self.device)
        else:
            with torch.no_grad():
                action_probs = self.coordinator_agent(data)
                with open('action_probs.log', 'a') as file:
                    file.write(f"{action_probs}\n")
                action = torch.argmax(action_probs, dim=1)
        return action.cpu().numpy()


    def update(self):
        if len(self.memory) < self.batch_size:
            return

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        state_data = [self.create_data(self.num_nodes,  self.num_targets_per_camera, self.num_features_per_node, s) for s in states]
        next_state_data = [self.create_data(self.num_nodes,  self.num_targets_per_camera, self.num_features_per_node, ns) for ns
                           in next_states]

        actions = torch.from_numpy(actions).long().to(self.device)
        rewards = torch.from_numpy(rewards).float().to(self.device)
        dones = torch.from_numpy(dones).float().to(self.device)


        state_qs = torch.stack(
            [self.coordinator_agent(sd) for sd in state_data])
        q_values = state_qs.gather(2, actions.unsqueeze(-1)).squeeze(-1)

        q_values = q_values.mean(dim=1, keepdim=True)
        with torch.no_grad():
            next_qs = torch.stack(
                [self.coordinator_agent_target(nsd) for nsd in
                 next_state_data])
            max_next_q_values, _ = next_qs.max(dim=2)
            max_next_q_values = max_next_q_values.mean(dim=1, keepdim=True)

        targets = rewards + (self.gamma * max_next_q_values * (1 - dones))

        loss = self.loss_func(q_values, targets)
        self.optimiser.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.coordinator_agent.parameters(), self.clip_grad)
        self.optimiser.step()
        print("[coordinator] updated")
        self.update_count += 1
        if self.update_count % 20 == 0:
            self.coordinator_agent_target.load_state_dict(self.coordinator_agent.state_dict())
            print("[coordinator] synchronized")

    def save(self, name):
        weight_path = 'COORDINATOR/weight/'
        os.mkdir(weight_path + name)
        # 保存模型文件
        pt_file = os.path.join(weight_path + name, 'coordinator_agent.pt')
        torch.save(self.coordinator_agent.state_dict(), pt_file)
        pt_file = os.path.join(weight_path + name, 'coordinator_agent_target.pt')
        torch.save(self.coordinator_agent_target.state_dict(), pt_file)
        print(name + 'net weights have been saved.')
        # 保存memory文件
        memory_path = 'COORDINATOR/memory/'
        os.mkdir(memory_path + name)
        memory_file = os.path.join(memory_path + name, 'replay_buffer_backup.pkl')
        self.memory.backup(memory_file)
        print(name + 'replay buffer have been saved.')

    def load(self, name):
        weight_path = 'COORDINATOR/weight/'
        pt_file = os.path.join(weight_path + name, 'coordinator_agent.pt')
        self.coordinator_agent.load_state_dict(torch.load(pt_file, map_location='cpu'))
        pt_file = os.path.join(weight_path + name, 'coordinator_agent_target.pt')
        self.coordinator_agent_target.load_state_dict(torch.load(pt_file, map_location='cpu'))
        print(name + 'net weights have been loaded.')

    def pad_data(self):
        pass

    def create_data(self, num_nodes, num_targets_per_camera, num_features_per_node, obs_vectors, camera_positions=None):
        num_cameras = len(obs_vectors)

        if camera_positions is None:
            camera_positions = [[i - (num_cameras // 2), 0] for i in range(num_cameras)]
        camera_positions_tensor = torch.tensor(camera_positions, dtype=torch.float32)

        padded_obs_vectors = []
        for sublist in obs_vectors:
            padded_sublist = sublist + [[-2.0, -2.0]] * (num_targets_per_camera - len(sublist))
            padded_obs_vectors.append(padded_sublist[:num_targets_per_camera])

        padded_obs_vectors = np.array(padded_obs_vectors)
        obs_vectors_tensor = torch.tensor(padded_obs_vectors, dtype=torch.float32)

        x = torch.cat([camera_positions_tensor, obs_vectors_tensor.view(-1, 2)], dim=0)

        edge_index = []
        edge_attr = []

        for cam in range(num_cameras):
            cam_idx = cam
            for tgt_idx in range(num_targets_per_camera):
                tgt_global_idx = num_cameras + cam * num_targets_per_camera + tgt_idx
                edge_index.append((cam_idx, tgt_global_idx))
                edge_attr.append(self.calculate_edge_state(obs_vectors_tensor[cam][tgt_idx]))

        for cam in range(num_cameras):
            start = num_cameras + cam * num_targets_per_camera
            end = start + num_targets_per_camera
            target_coords = obs_vectors_tensor[cam]
            dist_matrix = cdist(target_coords, target_coords, metric='euclidean')
            for i in range(num_targets_per_camera):
                for j in range(i + 1, num_targets_per_camera):
                    edge_index.append((start + i, start + j))
                    edge_weight = 1 / (1 + dist_matrix[i, j])
                    edge_attr.append([edge_weight])

        for cam in range(num_cameras - 1):
            edge_index.append((cam, cam + 1))
            edge_attr.append([0.5])

            targets_cam1 = obs_vectors_tensor[cam]
            targets_cam2 = obs_vectors_tensor[cam + 1]
            min_dist, min_pair = float('inf'), None

            for i, tgt1 in enumerate(targets_cam1):
                if torch.all(tgt1 == 0):
                    continue
                for j, tgt2 in enumerate(targets_cam2):
                    if torch.all(tgt2 == 0):
                        continue
                    dist = torch.norm(tgt1 - tgt2)
                    if dist < min_dist:
                        min_dist = dist
                        min_pair = (
                            num_cameras + cam * num_targets_per_camera + i,
                            num_cameras + (cam + 1) * num_targets_per_camera + j
                        )

            if min_pair:
                edge_index.append(min_pair)
                edge_attr.append([1 / (1 + min_dist)])

        edge_index = torch.tensor(edge_index, device=self.device, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attr, device=self.device, dtype=torch.float32)
        x = x.to(self.device)

        data = Data(x=x, edge_index=edge_index, edge_attr=edge_attr)
        return data


    def calculate_edge_state(self, coord):
        if coord[0] == 0 and coord[1] == 0:
            return [0]
        angle = np.arctan2(coord[1], coord[0])
        normalized_angle = (angle + np.pi) / (2 * np.pi)
        return [normalized_angle]

    def create_mask(self, num_nodes, total_targets, obs_vectors):
        view_mask = torch.zeros(num_nodes, total_targets)
        for cam_idx, obs_vector in enumerate(obs_vectors):
            obj_idx = 0
            for obs in obs_vector:
                if obj_idx >=3:
                    break
                view_mask[cam_idx, cam_idx*num_nodes+obj_idx] = 1
                obj_idx += 1
        return view_mask.to(self.device)

    def set_seed(self, seed):
        random.seed(seed)  # 设置Python的随机种子
        np.random.seed(seed)  # 设置NumPy的随机种子
        torch.manual_seed(seed)  # 设置PyTorch的CPU随机种子
        torch.cuda.manual_seed(seed)  # 设置当前GPU的随机种子（如果使用GPU）
        torch.cuda.manual_seed_all(seed)  # 设置所有GPU的随机种子（如果使用多个GPU）