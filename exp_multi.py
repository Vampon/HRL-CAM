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
import json
from utils import pad_action
from torch_geometric.data import Data
# from rl_control.UnityCameraControlEnv import UnityCameraControlEnv
# from rl_control.UnityCameraEnvironment_exp import UnityCameraControlEnv
# from rl_control.UnityCameraEnvironment_train import UnityCameraControlEnv  # UnityCameraEnvironment_test_3
from rl_control.UnityCameraEnvironment_multi_exp import UnityCameraControlEnv
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

SEQUENCE = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
render = True
USE_TRAINED = False
backup = 0
def get_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train', default=False, type=bool, help="Train mode or not")
    parser.add_argument('--seed', default=1, type=int)
    parser.add_argument('--save_dir', default='results/RC2', type=str)
    parser.add_argument('--max_steps', default=128, type=int)
    parser.add_argument('--train_eps', default=200, type=int)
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
    parser.add_argument('--hidden_dim', default=128, type=int)  # 隐藏层维度 16
    parser.add_argument('--output_dim', default=8, type=int)  # 输出层维度，等于特征维度

    config = parser.parse_args()
    return config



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
    main_directory = 'COORDINATOR/EXP/'
    os.makedirs(main_directory, exist_ok=True)
    global backup
    for i_eps in range(1, 1 + cfg.train_eps):
        coordinator_agent.load('epoch_' + str(1000))
        e = 0
        coordinator_agent.epsilon = e
        state = env.reset_coordinator_env()
        if render: env.render()
        episode_reward = 0
        step = 0
        for i_step in range(cfg.max_steps):
            action = coordinator_agent.choose_action(state)
            next_state, reward, done, info = env.step_coordinator(action, agent)
            if render: env.render()
            episode_reward += reward
            state = next_state
            step += 1
            if done:
                print("[coordinator] episode:{},episode_reward:{},step:{}".format(i_eps + backup, episode_reward,
                                                                                  i_step + 1))
                break

        experiment_directory = os.path.join(main_directory, f"exp{i_eps}")
        os.makedirs(experiment_directory, exist_ok=True)
        result = {"reward": episode_reward,
                  "step": step+1,
                  "car_num": env.car_num,
                  "coverage_rate": env.coverage_rate_list,
                  "init_confidence_list": env.init_confidence_list,
                  "end_confidence_list": env.end_confidence_list}
        result_file = os.path.join(experiment_directory, "result.json")
        print(result)
        print("====================")
        with open(result_file, "w") as file:
            json.dump(result, file)

        rewards.append(episode_reward)

if __name__ == '__main__':
    cfg = get_args()
    print("========Evaluation========")
    evaluation(cfg)
