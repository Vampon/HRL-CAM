import random
import time

import cv2
import numpy as np
import gym
import torch
import torch.nn.functional as F
from gym import spaces
from REID.Extractor import Extractor
from scipy.spatial.distance import cosine
from scipy.stats import spearmanr
from detector import detect
import UdpComms as U
import warnings
from collections import deque
import collections
from PIL import Image
import pickle
import sys
import numpy as np
import math
import tqdm
from torch.backends import cudnn

sys.path.append("..")
import argparse
import glob
import os
from scipy.spatial.distance import cosine, euclidean, cityblock, minkowski, correlation, jaccard
from fastreid.config import get_cfg
import json
from fastreid.utils.logger import setup_logger
from fastreid.utils.file_io import PathManager
from utils import pad_action
from fastreid.predictor import FeatureExtractionDemo
import base64
warnings.filterwarnings("ignore")

sock = U.UdpComms(udpIP="127.0.0.1", portTX=8001, portRX=8002, enableRX=True, suppressWarnings=True)
bbox_deque = collections.deque(maxlen=4)


def setup_cfg(args):
    # load config from file and command-line arguments
    cfg = get_cfg()
    # add_partialreid_config(cfg)
    cfg.merge_from_file(args.config_file)
    cfg.merge_from_list(args.opts)
    cfg.freeze()
    return cfg


class fakeCfg:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


# 模拟命令行参数
fake_args_dict = {
    "config_file": "fastreid/configs/VeRi/VeRi_sbs_R50-ibn.yml",
    "parallel": False,
    "input": [],
    "output": "reid_output_folder",
    "opts": []
}
# 创建Namespace对象来模拟命令行参数
args = fakeCfg(**fake_args_dict)


class targetInfo:
    def __init__(self, cameraIdx, objIdx, states):
        self.cameraIdx = cameraIdx
        self.objIdx = objIdx
        self.states = states
        self.forward_action_type = 0
        self.forward_action_time = 0
        self.forward_x = 0
        self.forward_y = 0


class UnityCameraControlEnv(gym.Env):

    def __init__(self, testing=False, interactive=False, a_p=0.15, a_r=0.1,
                 e_thres=0.6):
        self.target_info = None
        self.target_info_by_prefix = None
        self.target_features_list = [[], [] ,[]]
        self.forward_target_features_list = None
        self.action_dict = ['STAY', 'DOWN', 'UP', 'RIGHT', 'LEFT', 'ZOOMIN', 'ZOOMOUT']
        self.a_r = a_r
        self.a_p = a_p
        self.e_thres = e_thres
        self.reid_thres = 0.5
        self.gamma1 = 0.85
        self.gamma2 = 0.15
        # Size of the actual input to the CNN
        self.observation_size_h = 540  # 1920
        self.observation_size_w = 960  # 1080
        self.obs_vectors = []
        self.current_center = [self.observation_size_w / 2, self.observation_size_h / 2]

        # Create environment state
        self.observation = [
            np.zeros((self.observation_size_h, self.observation_size_w, 3,)),
            np.zeros((self.observation_size_h, self.observation_size_w, 3,)),
            np.zeros((self.observation_size_h, self.observation_size_w, 3,))
        ]
        self.detection_result = [
            np.zeros((self.observation_size_h, self.observation_size_w, 3,)),
            np.zeros((self.observation_size_h, self.observation_size_w, 3,)),
            np.zeros((self.observation_size_h, self.observation_size_w, 3,))
        ]
        self.visual_result = None
        self.observation_space = spaces.Discrete(8)  # 10
        low_angle = np.array([0.3], dtype=np.float32)
        high_angle = np.array([5], dtype=np.float32)
        self.action_space = spaces.Tuple((spaces.Discrete(7),
                                          spaces.Box(low=low_angle, high=high_angle, dtype=np.float32),
                                          spaces.Box(low=low_angle, high=high_angle, dtype=np.float32),
                                          spaces.Box(low=low_angle, high=high_angle, dtype=np.float32),
                                          spaces.Box(low=low_angle, high=high_angle, dtype=np.float32),
                                          spaces.Box(low=low_angle, high=high_angle, dtype=np.float32),
                                          spaces.Box(low=low_angle, high=high_angle, dtype=np.float32),
                                          spaces.Box(low=low_angle, high=high_angle, dtype=np.float32)))
        # self.action_space = spaces.Discrete(7)  # no action, left, right, up, down, zoom_in, zoom_out

        # Keep some statistics
        self.error_memory = []
        # Statistics for testing
        self.epoch_counter = -1
        self.confidence_list = []
        self.action_time_list = []
        self.action_list = []
        self.target_area_list = []  # add
        self.cam_fov_list = []  # add
        self.iteration_counter = 0
        self.end_iteration = 0
        self.current_state_text = ''
        self.forward_action = 0
        self.forward_action_time = 0
        self.forward_x = 0
        self.forward_y = 0
        self.forward_a = 0
        self.forward_c = 0
        self.forward_pos_punish = 0
        self.forward_area_punish = 0
        self.forward_con_punish = 0
        self.forward_inbox_punish = 0
        self.forward_final_confidence_reward = -1
        self.action_text = 'None'
        self.action_time_text = 'None'
        self.interactive = interactive
        self.score_thr = 0.3
        self.object_num = -1
        self.coverage_rate = 0.0
        self.car_num = 0
        self.init_confidence_list = []
        self.end_confidence_list = [0, 0, 0]
        self.coverage_rate_list = []
        self.coverage_rate_reward_list = []
        self.rtn_object_num = -1
        self.miss_target_num = 0
        self.deetection_bbox = []
        self.init_area_ratio = 0
        self.object_speed = -1
        self.envSeed = -2
        self.object_detect_num = 0
        self.discount_factor = 1.01
        self.in_bbox = False
        self.action_log_path = './action_log.txt'
        self.file_prefix = ["cam3", "cam1", "cam2"]  # from left to right
        self.control_table = {"cam3": {"status": 1, "action_type": "RESET", "action_time": 1.0, "iteration_counter": 0, "end_iteration": 0},
                              "cam1": {"status": 1, "action_type": "RESET", "action_time": 1.0, "iteration_counter": 0, "end_iteration": 0},
                              "cam2": {"status": 1, "action_type": "RESET", "action_time": 1.0, "iteration_counter": 0, "end_iteration": 0}}
        self.file_postfix = "_SavedScreen.jpg"
        self.file_path = './UnityCamSim/unity_camera_v3/Assets/image/'  # '/home/vam/.config/unity3d/vampon/unity_camera/image/SavedScreen.jpg'
        self.config = './mmdetection/configs/yolox/yolox_s_8x8_300e_coco_camera.py'  # './mmdetection/configs/yolox/yolox_s_8x8_300e_coco_camera.py'
        self.checkpoint = './mmdetection/yolox/weights/no_ema_100.pth'  # './mmdetection/yolox/weights/no_ema_100.pth'   './mmdetection/weights/retinanet_r50_nasfpn/epoch_50.pth'
        self.class_name = ('car',)
        self.observed_target_features = []
        self.observed_target_img = []
        self.forward_observed_target_feature = []
        self.forward_observed_target_feature_list = []
        # self.feature_extractor = Extractor("./REID/checkpoint/ckpt.t7")
        self.cfg = setup_cfg(args)
        self.feature_extractor = FeatureExtractionDemo(self.cfg, parallel=args.parallel)
        self.set_seed(3407)
        self.cam1_obj_idx = -1
        self.coordinator_reward = 0
        self.states_temp = []
        self.global_iteration = 0
        self.global_step = 0

    def reset_coordinator_env(self):
        # Reset statistics
        # os.remove(self.file_path)
        self.control_table = {"cam3": {"status": 0, "action_type": "RESET", "action_time": 1.0, "iteration_counter": 0, "end_iteration": 0, "uuid": 0},
                              "cam1": {"status": 0, "action_type": "RESET", "action_time": 1.0, "iteration_counter": 0, "end_iteration": 0, "uuid": 0},
                              "cam2": {"status": 0, "action_type": "RESET", "action_time": 1.0, "iteration_counter": 0, "end_iteration": 0, "uuid": 0}}
        message = json.dumps(self.control_table)
        # print(message)
        sock.SendData(message)
        # self.control_table['cam1']['status'] = 1
        # self.control_table['cam2']['status'] = 1
        # self.control_table['cam3']['status'] = 1
        self.error_memory = []
        self.confidence_list = []
        self.action_time_list = []
        self.target_area_list = []  # add
        self.cam_fov_list = []  # add
        self.cam_fov_list.append(60.0)  # add
        self.action_list = []
        self.obs_vectors = [[], [] ,[]]
        self.observed_target_features = []
        self.target_features_list = [[], [] ,[]]
        self.target_info = {}
        self.target_info_by_prefix = {}
        self.forward_target_features_list = {"cam3": [], "cam1": [], "cam2": []}
        self.observed_target_img = []
        self.forward_observed_target_feature = []
        self.forward_observed_target_feature_list = []
        self.current_center = [self.observation_size_w // 2, self.observation_size_h // 2]  # [1515, 1224]
        self.observation = [
            np.zeros((self.observation_size_h, self.observation_size_w, 3,)),
            np.zeros((self.observation_size_h, self.observation_size_w, 3,)),
            np.zeros((self.observation_size_h, self.observation_size_w, 3,))
        ]
        self.detection_result = [
            np.zeros((self.observation_size_h, self.observation_size_w, 3,)),
            np.zeros((self.observation_size_h, self.observation_size_w, 3,)),
            np.zeros((self.observation_size_h, self.observation_size_w, 3,))
        ]
        # Update statistics
        self.epoch_counter += 1
        self.iteration_counter = 0
        self.end_iteration = 0
        self.object_num = -1
        self.coverage_rate = 0.0
        self.car_num = 0
        self.init_confidence_list = []
        self.end_confidence_list = [0,0,0]
        self.coverage_rate_list = []
        self.coverage_rate_reward_list = []
        self.rtn_object_num = -1
        self.deetection_bbox = []
        self.miss_target_num = 0
        self.object_speed = -1
        self.init_area_ratio = 0
        self.object_detect_num = 0
        self.envSeed = -2
        reward = 0
        self.error_memory.append(reward)
        # Reset text
        self.current_state_text = '{0:.4f}'.format(reward)
        self.action_text = 'None'
        self.action_time_text = 'None'
        self.forward_action = 0
        self.forward_action_time = 0
        self.forward_x = 0
        self.forward_y = 0
        self.forward_a = 0
        self.forward_c = 0
        self.forward_final_confidence_reward = -1
        self.forward_pos_punish = 0
        self.forward_area_punish = 0
        self.forward_con_punish = 0
        self.forward_inbox_punish = 0
        self.cam1_obj_idx = -1
        self.coordinator_reward = 0
        self.states_temp = []
        self.global_iteration = 0
        # 遍历文件夹中的文件
        while 1:
            callback = sock.ReadReceivedData()
            # print("callback:{}".format(callback))
            if callback is not None and "ActionDone" in callback:
                # 使用split()方法拆分字符串
                parts = callback.split('|')
                if len(parts) == 2:
                    self.car_num = float(parts[1].split('&')[0])
                parts = callback.split('&')
                if len(parts) == 2:
                    self.coverage_rate = float(parts[1].split('%')[0])
                    self.coverage_rate_reward_list.append(self.coverage_rate)
                    self.coverage_rate_list.append(self.coverage_rate)
                parts = callback.split('%')
                if len(parts) == 2:
                    completeCameras = parts[1]
                    completeTag = completeCameras.split(',')
                    completeTag = [item.strip() for item in completeTag]
                    # print(completeTag)
                break

        for f in self.file_prefix:
            if f not in completeTag:
                self.control_table[f]['status'] = 2
            else:
                self.control_table[f]['status'] = 1
        load_img = None
        # make sure the image is ready
        while load_img is None:
            try:
                for index, file in enumerate(self.file_prefix):
                    load_img = cv2.imread(self.file_path + file + self.file_postfix)
                    self.observation[index] = load_img
            except:
                pass
        try:
            imgs = []
            for file in self.file_prefix:
                imgs.append(self.file_path + file + self.file_postfix)
            results = detect(imgs, self.config, self.checkpoint, out_file='./images/res.jpg')
            # print(results)
        except:
            e = cv2.imread(self.file_path)
            cv2.imwrite("error.jpg", e)
            return [[0.0, 0.0, 0.0, 0.0, 0.0],[0.0, 0.0, 0.0, 0.0, 0.0],[0.0, 0.0, 0.0, 0.0, 0.0]]
        # self.observation = self.observation - self.mean_vector
        self.detection_result = self.observation.copy()
        for index, result in enumerate(results):
            if isinstance(result, tuple):
                bbox_result, segm_result = result
                if isinstance(segm_result, tuple):
                    segm_result = segm_result[0]  # ms rcnn
            else:
                bbox_result, segm_result = result, None
            bboxes = np.vstack(bbox_result)
            labels = [
                np.full(bbox.shape[0], i, dtype=np.int32)
                for i, bbox in enumerate(bbox_result)
            ]
            labels = np.concatenate(labels)
            scores = bboxes[:, -1]
            inds = scores > self.score_thr
            bboxes = bboxes[inds, :]
            labels = labels[inds]
            # print(bboxes)
            # print(labels)
            feature = None
            label_max = -1
            bbox_max_idx = -1
            found = False
            found_forward_target = False
            # 执行者智能体还在运行，可以直接跳过
            # if self.control_table[self.file_prefix[index]]['status'] == 0:
            #     continue
            if bboxes is not None:
                obj_count = -1
                for i in range(0, bboxes.shape[0]):
                    bbox = bboxes[i]
                    label = labels[i]
                    # find the max
                    if label in [0]:
                        cv2.rectangle(self.detection_result[index], (int(bbox[0]), int(bbox[1])),
                                      (int(bbox[2]), int(bbox[3])),
                                      (0, 0, 255), 2)
                        obj_count += 1
                        x1, y1, x2, y2, c = bbox
                        self.init_confidence_list.append(float(c))
                        x1 = max(int(x1), 0)
                        x2 = min(int(x2), self.observation_size_w - 1)
                        y1 = max(int(y1), 0)
                        y2 = min(int(y2), self.observation_size_h - 1)
                        im = self.observation[index][y1:y2, x1:x2]
                        if im is None:
                            continue
                        feat = self.feature_extractor.run_on_image(im)
                        feature = self.postprocess(feat)[0]
                        self.target_features_list[index].append(feature)

                        self.confidence_list.append(c)
                        self.deetection_bbox.append(
                            [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])])
                        bbox_center_x = (bbox[2] - bbox[0]) / 2 + bbox[0]
                        bbox_center_y = (bbox[3] - bbox[1]) / 2 + bbox[1]
                        area_ratio = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / (
                                self.observation_size_w * self.observation_size_h)
                        self.target_area_list.append(area_ratio)  # add
                        if self.init_area_ratio == 0:
                            self.init_area_ratio = area_ratio
                        cv2.circle(self.detection_result[index],
                                   (int(self.observation_size_w / 2), int(self.observation_size_h / 2)), 3,
                                   (255, 0, 0), 3)
                        cv2.arrowedLine(self.detection_result[index],
                                        (int(self.observation_size_w / 2), int(self.observation_size_h / 2)),
                                        (int(bbox_center_x), int(bbox_center_y)), (255, 0, 0),
                                        thickness=3, line_type=cv2.LINE_4, shift=0, tipLength=0.2)
                        x = (bbox_center_x - self.current_center[0]) / (self.observation_size_w / 2)
                        y = (bbox_center_y - self.current_center[1]) / (self.observation_size_h / 2)
                        a = area_ratio * 100
                    else:
                        continue
                    self.forward_action = 0.0
                    self.forward_action_time = 0.0
                    bbox_trend_x = 0.0
                    bbox_trend_y = 0.0
                    if obj_count != -1:
                        obs_vector = [x, y, a, c, self.forward_action, self.forward_action_time, bbox_trend_x,
                                      bbox_trend_y]
                        self.obs_vectors[index].append(obs_vector)
                        if feature is not None:
                            self.target_info[feature.tobytes()] = targetInfo(index, obj_count, obs_vector)
                            self.target_info_by_prefix[self.file_prefix[index]] = self.target_info[feature.tobytes()]
                        else:
                            self.target_info_by_prefix[self.file_prefix[index]] = targetInfo(index, obj_count, [-2.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                if obj_count == -1:
                    self.target_info_by_prefix[self.file_prefix[index]] = targetInfo(index, obj_count, [-2.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        obs_coordinator = []
        for obs in self.obs_vectors:
            temp = []
            for index in range(len(obs)):
                temp.append([obs[index][0], obs[index][1]])
            obs_coordinator.append(temp)
        return obs_coordinator

    def seed(self, seed):
        np.random.seed(seed)



    def _xywh_to_xyxy(self, bbox_xywh):
        # print(bbox_xywh)
        x, y, w, h, c = bbox_xywh
        x1 = max(int(x - w / 2), 0)
        x2 = min(int(x + w / 2), self.observation_size_w - 1)
        y1 = max(int(y - h / 2), 0)
        y2 = min(int(y + h / 2), self.observation_size_h - 1)
        print(x, y, w, h)
        print("x1:{},y1:{},x2:{},y2:{}".format(x1, y1, x2, y2))
        return x1, y1, x2, y2

    def postprocess(self, features):
        # Normalize feature to compute cosine distance
        features = F.normalize(features)
        features = features.cpu().data.numpy()
        return features

    def return_zoom_error(self, area_ratio):
        if area_ratio >= 0.05:
            return np.exp(-(area_ratio - 0.05) / 0.1)
        elif area_ratio < 0.05:
            return 1 - (((area_ratio - 0.05) / 0.05) ** 2)

    def index_of_max_value(lst):
        return max(range(len(lst)), key=lst.__getitem__)

    def step_coordinator(self, actions, executor_agent):
        self.cam1_obj_idx = actions
        choose_zero_target = 0
        states = []
        coverage_rate_reward = 0
        final_confidence_reward = 0
        for index, action in enumerate(actions):
            if self.control_table[self.file_prefix[index]]['status'] == 1 or self.control_table[self.file_prefix[index]]['status'] == 0:
                self.control_table[self.file_prefix[index]]['status'] = 0
                try:
                    idx = int(action / 3)
                    chosen_obj_idx = action % 3
                    if self.target_features_list[idx][chosen_obj_idx] is not None:
                        # 1. each executor agent choose the target
                        self.forward_target_features_list[self.file_prefix[index]] = self.target_features_list[idx][chosen_obj_idx]
                        states.append(self.target_info[self.forward_target_features_list[self.file_prefix[index]].tobytes()].states)
                    else:
                        self.forward_target_features_list[self.file_prefix[index]] = []
                        states.append([-2.0, -2.0, -1.0, 0.0, 1.0, 0.05, 0.0, 0.0])
                        choose_zero_target += 1
                        continue
                except:
                    states.append([-2.0, -2.0, -1.0, 0.0, 1.0, 0.05, 0.0, 0.0])
                    continue
            else:
                states.append(self.states_temp[index])
        # 2. let the executor agents run depend on states
        states = np.array(states, dtype=np.float32)
        for i_step in range(64):
            actions = []
            for state in states:
                try:
                    act, act_param, all_action_param = executor_agent.choose_action(state)
                except:
                    print(state)
                action = pad_action(act, act_param)
                actions.append(action)
            next_states, rewards, dones, infos = self.step_executor(actions)
            self.render()
            next_states = np.array(next_states, dtype=np.float32)
            states = next_states
            self.states_temp = states
            if dones:
                coverage_rate_reward = sum(self.coverage_rate_reward_list) / len(self.coverage_rate_reward_list)
                self.coverage_rate_reward_list = []
                final_confidence_reward = (states[0][3] + states[1][3] + states[2][3])/3
                break
        load_img = None
        # make sure the image is ready
        while load_img is None:
            try:
                for index, file in enumerate(self.file_prefix):
                    load_img = cv2.imread(self.file_path + file + self.file_postfix)
                    self.observation[index] = load_img
            except:
                pass

        try:
            imgs = []
            for file in self.file_prefix:
                imgs.append(self.file_path + file + self.file_postfix)
            results = detect(imgs, self.config, self.checkpoint, out_file='./images/res.jpg')
        except:
            e = cv2.imread(self.file_path)
            cv2.imwrite("error.jpg", e)
        self.detection_result = self.observation.copy()
        self.target_features_list.clear()
        self.target_features_list = [[], [], []]
        self.obs_vectors = [[], [], []]
        for index, result in enumerate(results):
            if isinstance(result, tuple):
                bbox_result, segm_result = result
                if isinstance(segm_result, tuple):
                    segm_result = segm_result[0]  # ms rcnn
            else:
                bbox_result, segm_result = result, None
            bboxes = np.vstack(bbox_result)
            labels = [
                np.full(bbox.shape[0], i, dtype=np.int32)
                for i, bbox in enumerate(bbox_result)
            ]
            labels = np.concatenate(labels)
            scores = bboxes[:, -1]
            inds = scores > self.score_thr
            bboxes = bboxes[inds, :]
            labels = labels[inds]
            feature = None
            if bboxes is not None:
                obj_count = -1
                for i in range(0, bboxes.shape[0]):
                    bbox = bboxes[i]
                    label = labels[i]
                    if label in [0]:
                        cv2.rectangle(self.detection_result[index], (int(bbox[0]), int(bbox[1])),
                                      (int(bbox[2]), int(bbox[3])),
                                      (0, 0, 255), 2)
                        obj_count += 1
                        x1, y1, x2, y2, c = bbox
                        x1 = max(int(x1), 0)
                        x2 = min(int(x2), self.observation_size_w - 1)
                        y1 = max(int(y1), 0)
                        y2 = min(int(y2), self.observation_size_h - 1)
                        im = self.observation[index][y1:y2, x1:x2]
                        if im is None:
                            continue
                        feat = self.feature_extractor.run_on_image(im)
                        feature = self.postprocess(feat)[0]
                        self.target_features_list[index].append(feature)

                        self.confidence_list.append(c)
                        self.deetection_bbox.append(
                            [int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3])])
                        bbox_center_x = (bbox[2] - bbox[0]) / 2 + bbox[0]
                        bbox_center_y = (bbox[3] - bbox[1]) / 2 + bbox[1]
                        area_ratio = ((bbox[2] - bbox[0]) * (bbox[3] - bbox[1])) / (
                                self.observation_size_w * self.observation_size_h)
                        self.target_area_list.append(area_ratio)  # add
                        if self.init_area_ratio == 0:
                            self.init_area_ratio = area_ratio
                        cv2.circle(self.detection_result[index],
                                   (int(self.observation_size_w / 2), int(self.observation_size_h / 2)), 3,
                                   (255, 0, 0), 3)
                        cv2.arrowedLine(self.detection_result[index],
                                        (int(self.observation_size_w / 2), int(self.observation_size_h / 2)),
                                        (int(bbox_center_x), int(bbox_center_y)), (255, 0, 0),
                                        thickness=3, line_type=cv2.LINE_4, shift=0, tipLength=0.2)
                        x = (bbox_center_x - self.current_center[0]) / (self.observation_size_w / 2)
                        y = (bbox_center_y - self.current_center[1]) / (self.observation_size_h / 2)
                        a = area_ratio * 100
                    else:
                        continue
                    self.forward_action = 0
                    self.forward_action_time = 0
                    bbox_trend_x = 0
                    bbox_trend_y = 0
                    if obj_count != -1:
                        obs_vector = [x, y, a, c, self.forward_action, self.forward_action_time, bbox_trend_x,
                                      bbox_trend_y]
                        self.obs_vectors[index].append(obs_vector)
                        if feature is not None:
                            self.target_info[feature.tobytes()] = targetInfo(index, obj_count, obs_vector)
                            self.target_info_by_prefix[self.file_prefix[index]] = self.target_info[feature.tobytes()]
                        else:
                            self.target_info_by_prefix[self.file_prefix[index]] = targetInfo(index, obj_count, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
                if obj_count == -1:
                    self.target_info_by_prefix[self.file_prefix[index]] = targetInfo(index, obj_count, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        self.iteration_counter += 1
        reward = coverage_rate_reward*0.5 + final_confidence_reward*0.5
        self.forward_final_confidence_reward = final_confidence_reward
        self.coordinator_reward = reward
        if reward >= 0.80:
            self.end_iteration += 1
        else:
            self.end_iteration = 0
        done = False
        if self.iteration_counter >= 10:  # end_iteration = 8
            reward -= 50
            done = True
        elif self.end_iteration >= 2:
            reward += 20
            done = True

        obs_coordinator = []
        for obs in self.obs_vectors:
            temp = []
            for index in range(len(obs)):
                temp.append([obs[index][0], obs[index][1]])
            obs_coordinator.append(temp)
        return obs_coordinator, reward, done, {}


    def step_executor(self, actions):
        executor_states = []
        final_done = False
        # todo: change
        for index, action in enumerate(actions):
            if self.control_table[self.file_prefix[index]]['status'] == 0:
                # Perform an action
                # 'STAY', 'DOWN', 'UP', 'RIGHT', 'LEFT', 'ZOOMIN', 'ZOOMOUT'
                if action[0] == 0:
                    self.control_table[self.file_prefix[index]]['action_type'] = 'STAY'
                    self.control_table[self.file_prefix[index]]['action_time'] = action[1]/5
                elif action[0] == 1:  # down
                    self.control_table[self.file_prefix[index]]['action_type'] = 'DOWN'
                    self.control_table[self.file_prefix[index]]['action_time'] = action[2]/5
                elif action[0] == 2:  # up
                    self.control_table[self.file_prefix[index]]['action_type'] = 'UP'
                    self.control_table[self.file_prefix[index]]['action_time'] = action[3]/5
                elif action[0] == 3:  # right
                    self.control_table[self.file_prefix[index]]['action_type'] = 'RIGHT'
                    self.control_table[self.file_prefix[index]]['action_time'] = action[4]/5
                elif action[0] == 4:  # left
                    self.control_table[self.file_prefix[index]]['action_type'] = 'LEFT'
                    self.control_table[self.file_prefix[index]]['action_time'] = action[5]/5
                elif action[0] == 5:  # zoom in
                    self.control_table[self.file_prefix[index]]['action_type'] = 'ZOOMIN'
                    self.control_table[self.file_prefix[index]]['action_time'] = action[6]/5
                elif action[0] == 6:  # zoom out
                    self.control_table[self.file_prefix[index]]['action_type'] = 'ZOOMOUT'
                    self.control_table[self.file_prefix[index]]['action_time'] = action[7]/5
                else:
                    assert False
                self.control_table[self.file_prefix[index]]['uuid'] = random.randint(1, 10000)
        temp_table = self.control_table.copy()
        message = json.dumps(temp_table)
        sock.SendData(message)
        completeTag = []
        while 1:
            callback = sock.ReadReceivedData()
            if callback is not None and "ActionDone" in callback:
                parts = callback.split('|')
                if len(parts) == 2:
                    self.car_num = float(parts[1].split('&')[0])
                parts = callback.split('&')
                if len(parts) == 2:
                    self.coverage_rate = float(parts[1].split('%')[0])
                    self.coverage_rate_reward_list.append(self.coverage_rate)
                    self.coverage_rate_list.append(self.coverage_rate)
                parts = callback.split('%')
                if len(parts) == 2:
                    completeCameras = parts[1]
                    completeTag = completeCameras.split(',')
                    completeTag = [item.strip() for item in completeTag]
                break
        # three images
        # 0-executor can control, 2-is running,executor can not control, 1-coordinator can control
        for f in self.file_prefix:
            if f not in completeTag:
                self.control_table[f]['status'] = 0
            else:
                self.control_table[f]['status'] = 0
        for index, fp in enumerate(self.file_prefix):
            try:
                if self.control_table[fp]['status'] == 0:
                    self.observation[index] = cv2.imread(self.file_path + fp + self.file_postfix)
                    if self.observation[index] is None:
                      print(self.file_path + fp + self.file_postfix)
            except:
                return [[-2.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],[-2.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],[-2.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], 0, False, {}
        try:
            imgs = []
            for file in self.file_prefix:
                imgs.append(self.file_path + file + self.file_postfix)
            results = detect(imgs, self.config, self.checkpoint, out_file='./images/res.jpg')
        except:
            e = cv2.imread(self.file_path)
            return [[-2.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],[-2.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0],[-2.0, -2.0, -1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], 0, False, {}
        self.detection_result = self.observation.copy()
        for index, result in enumerate(results):
            if self.control_table[self.file_prefix[index]]['status'] == 2:
                continue
            if isinstance(result, tuple):
                bbox_result, segm_result = result
                if isinstance(segm_result, tuple):
                    segm_result = segm_result[0]  # ms rcnn
            else:
                bbox_result, segm_result = result, None
            bboxes = np.vstack(bbox_result)
            labels = [
                np.full(bbox.shape[0], i, dtype=np.int32)
                for i, bbox in enumerate(bbox_result)
            ]
            labels = np.concatenate(labels)
            scores = bboxes[:, -1]
            inds = scores > self.score_thr
            bboxes = bboxes[inds, :]
            labels = labels[inds]
            bbox_max = None
            label_max = -1
            bbox_max_idx = -1
            found = False
            found_forward_target = False
            forward_target_not_exist = False
            if bboxes is not None:
                for i in range(0, bboxes.shape[0]):
                    bbox = bboxes[i]
                    label = labels[i]
                    # find the max
                    if label in [0]:
                        x1, y1, x2, y2, c = bbox
                        x1 = max(int(x1), 0)
                        x2 = min(int(x2), self.observation_size_w - 1)
                        y1 = max(int(y1), 0)
                        y2 = min(int(y2), self.observation_size_h - 1)
                        # print(x1, y1, x2, y2)
                        try:
                            im = self.observation[index][y1:y2, x1:x2]
                        except:
                            print(x1)
                        if im is None:
                            continue
                        feat = self.feature_extractor.run_on_image(im)
                        feature_select = self.postprocess(feat)[0]
                        if len(self.forward_target_features_list[self.file_prefix[index]]) is not 0:
                            if (1 - cosine(feature_select, self.forward_target_features_list[self.file_prefix[index]])) < self.reid_thres:
                                # print(1 - cosine(feature_select, self.forward_target_features_list[self.file_prefix[index]]))
                                continue
                            else:
                                bbox_max = bbox
                                self.forward_target_features_list[self.file_prefix[index]] = feature_select * self.gamma1 + self.forward_target_features_list[self.file_prefix[index]] * self.gamma2
                                # self.forward_observed_target_feature_list.append(feature_select)
                                found_forward_target = True
                                cv2.imshow('[' + str(index) + ']' + 'Select bbox', im)
                        else:
                            forward_target_not_exist = True

                        if found_forward_target:
                            cv2.rectangle(self.detection_result[index], (int(bbox_max[0]), int(bbox_max[1])),
                                          (int(bbox_max[2]), int(bbox_max[3])),
                                          (0, 0, 255), 2)
                            break

            if not found_forward_target:
                bbox_max = None

            # Calculate and normalize reward
            if bbox_max is not None:
                con_punish = 1 - bbox_max[4]  # the highest confidence of the finding object
                c = 1 - con_punish
                self.end_confidence_list[index] = float(c)
                self.confidence_list.append(c)
                self.deetection_bbox.append([int(bbox_max[0]), int(bbox_max[1]), int(bbox_max[2]), int(bbox_max[3])])
                bbox_center_x = (bbox_max[2] - bbox_max[0]) / 2 + bbox[0]
                bbox_center_y = (bbox_max[3] - bbox_max[1]) / 2 + bbox[1]
                area_ratio = ((bbox_max[2] - bbox_max[0]) * (bbox_max[3] - bbox_max[1])) / (
                            self.observation_size_w * self.observation_size_h)
                self.target_area_list.append(area_ratio)  # add
                if self.init_area_ratio == 0:
                    print(area_ratio)
                    self.init_area_ratio = area_ratio
                # print("area_ratio:{},area_reward:{}".format(area_ratio, self.return_zoom_error(area_ratio)))
                cv2.circle(self.detection_result[index], (int(bbox_center_x), int(bbox_center_y)), 2, (0, 0, 255), 2)
                cv2.circle(self.detection_result[index],
                           (int(self.observation_size_w / 2), int(self.observation_size_h / 2)), 3, (255, 0, 0), 3)
                cv2.arrowedLine(self.detection_result[index],
                                (int(self.observation_size_w / 2), int(self.observation_size_h / 2)),
                                (int(bbox_center_x), int(bbox_center_y)), (255, 0, 0),
                                thickness=3, line_type=cv2.LINE_4, shift=0, tipLength=0.2)
                x = (bbox_center_x - self.current_center[0]) / (self.observation_size_w / 2)
                y = (bbox_center_y - self.current_center[1]) / (self.observation_size_h / 2)
                a = area_ratio * 100
                reward = 0
            else:
                if not forward_target_not_exist:
                    x = -2
                    y = -2
                    a = -1
                    c = 0

                else:
                    x = -2
                    y = -2
                    a = -1
                    c = 0

            if c > 0.9:
                self.control_table[self.file_prefix[index]]['end_iteration'] += 1
            else:
                self.control_table[self.file_prefix[index]]['end_iteration'] = 0

            self.control_table[self.file_prefix[index]]['iteration_counter'] += 1
            done = False

            if self.control_table[self.file_prefix[index]]['iteration_counter'] > 31:  # end_iteration = 8
                # todo: keep or delete
                done = True
                self.control_table[self.file_prefix[index]]['status'] = 1
                self.control_table[self.file_prefix[index]]['end_iteration'] = 0
                self.control_table[self.file_prefix[index]]['iteration_counter'] = 0
            elif self.control_table[self.file_prefix[index]]['end_iteration'] >= 10:
                # done condition should change ,like to time
                # self.observed_feature should add new feature
                done = True
                self.control_table[self.file_prefix[index]]['status'] = 1
                self.control_table[self.file_prefix[index]]['end_iteration'] = 0
                self.control_table[self.file_prefix[index]]['iteration_counter'] = 0

            forward_x = self.target_info_by_prefix[self.file_prefix[index]].forward_x
            forward_y = self.target_info_by_prefix[self.file_prefix[index]].forward_y
            forward_action = self.target_info_by_prefix[self.file_prefix[index]].forward_action_type
            forward_action_time = self.target_info_by_prefix[self.file_prefix[index]].forward_action_time
            bbox_trend_x = x - forward_x
            bbox_trend_y = y - forward_y
            obs_vector = [x, y, a, c, forward_action, forward_action_time, bbox_trend_x, bbox_trend_y]
            for i in range(len(obs_vector)):
                self.target_info_by_prefix[self.file_prefix[index]].states[i] = obs_vector[i]
            if self.control_table[self.file_prefix[index]]['action_type'] != "RESET":
                self.target_info_by_prefix[self.file_prefix[index]].forward_action_type = self.action_dict.index(
                    self.control_table[self.file_prefix[index]]['action_type']) / 6
                self.target_info_by_prefix[self.file_prefix[index]].forward_action_time = \
                    self.control_table[self.file_prefix[index]]['action_time'] / 5
            self.target_info_by_prefix[self.file_prefix[index]].forward_x = x
            self.target_info_by_prefix[self.file_prefix[index]].forward_y = y

            executor_states.append(obs_vector)
            final_done = final_done | done
        return executor_states, 0, final_done, {}

    def render(self, mode='Car', close=False):  # for img list

        for index, dr in enumerate(self.detection_result):
            try:
                cv2.putText(dr, "Confidence: " + str(
                    round(self.target_info_by_prefix[self.file_prefix[index]].states[3], 4)), (5, 50),
                            cv2.FONT_HERSHEY_TRIPLEX, 1, (255, 0, 0), 3)
            except:
                print(self.target_info_by_prefix)

        # 横向拼接矩阵
        self.visual_result = np.concatenate(self.detection_result, axis=1)

        # cv2.putText(self.visual_result, "Confidence: " + str(round(self.obs_vector[3], 4)), (5, 80),
        #             cv2.FONT_HERSHEY_TRIPLEX, 2, (255, 0, 0), 3)
        # cv2.putText(self.detection_result, "Action before: " + "[" + str(round(self.obs_vector[4], 2)) + "]", (5, 400),
        #             cv2.FONT_HERSHEY_TRIPLEX, 1, (255, 0, 0), 3)
        # cv2.putText(self.detection_result, "action_counter:" + str(self.iteration_counter), (3, 450), cv2.FONT_HERSHEY_TRIPLEX, 1, (255, 0, 0), 3)
        # cv2.putText(self.detection_result, "epoch_counter:" + str(self.epoch_counter), (3, 350), cv2.FONT_HERSHEY_TRIPLEX, 1, (255, 0, 0), 3)
        # Annotate current view
        cv2.namedWindow('Detection Result', 0)
        cv2.resizeWindow('Detection Result', 2880, 540)  # 自己设定窗口图片的大小
        cv2.imshow('Detection Result', self.visual_result)


        cv2.waitKey(10)

    def interactive_keyboard(self):
        if self.interactive:
            key = cv2.waitKey(0)
            return key
        else:
            cv2.waitKey(10)
            return 0

    def set_seed(self, seed):
        random.seed(seed)  # 设置Python的随机种子
        np.random.seed(seed)  # 设置NumPy的随机种子
        torch.manual_seed(seed)  # 设置PyTorch的CPU随机种子
        torch.cuda.manual_seed(seed)  # 设置当前GPU的随机种子（如果使用GPU）
        torch.cuda.manual_seed_all(seed)  # 设置所有GPU的随机种子（如果使用多个GPU）

    def __str__(self):
        return 'UnityCameraControlEnviroment'


if __name__ == '__main__':

    keyboard = {'w': 119, 's': 115, 'a': 97, 'd': 100, 'q': 113, 'e': 101}

    np.random.seed(1)
    env = UnityCameraControlEnv(a_p=0, a_r=0, e_thres=0, interactive=True)
    env.seed(1)
    env.reset()
    action = 0
    for i in range(1000):
        key = env.interactive_keyboard()
        # print(key)
        if key == keyboard['w']:  # 'Up'
            action = 2
        elif key == keyboard['s']:  # 'Down'
            action = 1
        elif key == keyboard['a']:  # 'Left'
            action = 4
        elif key == keyboard['d']:  # 'Right'
            action = 3
        elif key == keyboard['q']:  # 'Zoom in'
            action = 5
        elif key == keyboard['e']:  # 'Zoom out'
            action = 6
        else:
            action = 0
        env.step(action)
        env.render()
    env.close()
