import os
import numpy as np
import gym
import torch
import datetime
import argparse
from torch.utils.tensorboard import SummaryWriter
from agent import PDQNAgent
from coordinator_agent import CoordinatorAgent
# from coordinator_agentPPO import CoordinatorAgent

from utils import pad_action
from torch_geometric.data import Data
# from rl_control.UnityCameraControlEnv import UnityCameraControlEnv
# from rl_control.UnityCameraEnvironment_exp import UnityCameraControlEnv
# from rl_control.UnityCameraEnvironment_train import UnityCameraControlEnv  # UnityCameraEnvironment_test_3
from rl_control.UnityCameraEnvironment_multi import UnityCameraControlEnv
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

SEQUENCE = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
render = True
USE_TRAINED = True
backup = 0
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', default=True, type=bool, help="Train mode or not")
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--save_dir', default='results/RC2', type=str)
    parser.add_argument('--max_steps', default=128, type=int)
    parser.add_argument('--train_eps', default=2000, type=int)
    parser.add_argument('--eval_eps', default=1000, type=int)
    parser.add_argument('--device', default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument('--epsilon_start', default=0.95, type=float)
    parser.add_argument('--epsilon_decay', default=5000, type=int)
    parser.add_argument('--epsilon_end', default=0.02, type=float)
    parser.add_argument('--batch_size', default=512, type=int)
    parser.add_argument('--actor_lr', default=1e-3, type=float)
    parser.add_argument('--param_net_lr', default=1e-4, type=float)
    parser.add_argument('--gamma', default=0.90, type=float)
    parser.add_argument('--layer_actor', default=[128, 256, 128, 64])
    parser.add_argument('--layer_param', default=[128, 256, 128, 64])

    parser.add_argument('--coordinator_lr', default=1e-3, type=float)
    parser.add_argument('--num_nodes', default=3, type=int)
    parser.add_argument('--num_features_per_node', default=4, type=int)  # 每个节点最大组数
    parser.add_argument('--num_edges', default=2, type=int)  # 边的数量
    parser.add_argument('--input_dim', default=8, type=int)  # 特征维度
    parser.add_argument('--hidden_dim', default=16, type=int)  # 隐藏层维度
    parser.add_argument('--output_dim', default=8, type=int)  # 输出层维度，等于特征维度

    config = parser.parse_args()
    return config


def train(cfg):
    env = UnityCameraControlEnv(a_p=0, a_r=0, e_thres=0.5, interactive=False).unwrapped
    agent = PDQNAgent(state_space=env.observation_space, action_space=env.action_space,
                      epsilon_start=cfg.epsilon_start, epsilon_decay=cfg.epsilon_decay, epsilon_end=cfg.epsilon_end,
                      batch_size=cfg.batch_size, device=cfg.device, gamma=cfg.gamma,
                      actor_kwargs={"hidden_layers": cfg.layer_actor},
                      param_net_kwargs={"hidden_layers": cfg.layer_param}, seed=cfg.seed,
                      )
    agent.load('epoch_' + str(4060))
    agent.epsilon = 0
    coordinator_agent = CoordinatorAgent(input_dim=cfg.input_dim, hidden_dim=cfg.hidden_dim, output_dim=cfg.output_dim)
    rewards = []
    eps_steps = []
    log_dir = "COORDINATOR/logs/" + SEQUENCE
    writer = SummaryWriter(log_dir)
    global backup
    for i_eps in range(1, 1 + cfg.train_eps):
        global USE_TRAINED
        if USE_TRAINED:
            backup = 500
            coordinator_agent.load('epoch_' + str(backup))
            USE_TRAINED = False
        e = epsilon(i_eps + backup)
        coordinator_agent.epsilon = e
        state = env.reset_coordinator_env()
        if render: env.render()
        episode_reward = 0
        for i_step in range(cfg.max_steps):
            action = coordinator_agent.choose_action(state)
            next_state, reward, done, info = env.step_coordinator(action, agent)
            if render: env.render()
            if (len(state[0])==0 and len(state[1])==0 and len(state[2])==0) or (len(next_state[0])==0 and len(next_state[1])==0 and len(next_state[2])==0):
                print("[coordinator] Invalid Experience")
            else:
                coordinator_agent.memory.push(
                    state, action, reward, next_state, done)
            episode_reward += reward
            state = next_state
            if i_step % 5 == 0:
                coordinator_agent.update()
            if done:
                print("[coordinator] episode:{},episode_reward:{},step:{}".format(i_eps + backup, episode_reward, i_step + 1))
                break
        rewards.append(episode_reward)
        writer.add_scalar('episode_reward', episode_reward, i_eps+backup)
        if (i_eps+backup) % 10 == 0:
            coordinator_agent.save('epoch_' + str(i_eps+backup))

    writer.close()



def evaluation(cfg):
    env = UnityCameraControlEnv(a_p=0, a_r=0, e_thres=0.5, interactive=False).unwrapped
    agent = PDQNAgent(state_space=env.observation_space, action_space=env.action_space,
                      epsilon_start=cfg.epsilon_start, epsilon_decay=cfg.epsilon_decay, epsilon_end=cfg.epsilon_end,
                      batch_size=cfg.batch_size, device=cfg.device, gamma=cfg.gamma,
                      actor_kwargs={"hidden_layers": cfg.layer_actor},
                      param_net_kwargs={"hidden_layers": cfg.layer_param}, seed=cfg.seed,
                      )
    agent.load('epoch_' + str(4060))
    agent.epsilon = 0
    coordinator_agent = CoordinatorAgent(input_dim=cfg.input_dim, hidden_dim=cfg.hidden_dim, output_dim=cfg.output_dim)
    rewards = []
    global backup
    for i_eps in range(1, 1 + cfg.train_eps):
        coordinator_agent.load('epoch_' + str(1000))
        e = 0
        coordinator_agent.epsilon = e
        state = env.reset_coordinator_env()
        if render: env.render()
        episode_reward = 0
        for i_step in range(cfg.max_steps):
            action = coordinator_agent.choose_action(state)
            next_state, reward, done, info = env.step_coordinator(action, agent)
            if render: env.render()
            episode_reward += reward
            state = next_state
            if done:
                print("[coordinator] episode:{},episode_reward:{},step:{}".format(i_eps + backup, episode_reward,
                                                                                  i_step + 1))
                break


def epsilon(x):
    if x > 150:
        return 0.1
    else:
        return 0.9 - (0.8 / 150) * x


if __name__ == '__main__':
    cfg = get_args()
    if cfg.train:
        train(cfg)
    else:
        print("========Evaluation========")
        evaluation(cfg)
