<img src="https://raw.githubusercontent.com/JoshuaWenHIT/PicBed/master/UniversityPattern.png" height="150px" align="right">

# Multi-Agent Hierarchical Reinforcement Learning for PTZ Camera Control and Visual Enhancement

Information Countermeasure Technique Institute, Faculty of Computing, Harbin Institute of Technology

[//]: # (![DOI]&#40;https://img.shields.io/badge/DOI_10.3390%2Frs15205031-aa&#41;)
  <a href="https://img.shields.io/badge/version-v0.1.0-blue">
    <img alt="version" src="https://img.shields.io/badge/version-v0.0.1-blue?color=FF8000?color=009922" />
  </a>
<a >
     <img alt="Status-building" src="https://img.shields.io/badge/Status-building-blue" />
  </a>
<a >
     <img alt="PRs-Welcome" src="https://img.shields.io/badge/PRs-Welcome-red" />
  </a>
  <a href="https://github.com/Vampon/HRL-CAM/stargazers">
     <img alt="stars" src="https://img.shields.io/github/stars/JoshuaWenHIT/CV-RL" />
  </a>
  <a href="https://github.com/Vampon/HRL-CAM/network/members">
     <img alt="FORK" src="https://img.shields.io/github/forks/JoshuaWenHIT/CV-RL?color=FF8000" />
  </a>
  <a href="https://github.com/Vampon/HRL-CAM/issues">
    <img alt="Issues" src="https://img.shields.io/github.com/Vampon/HRL-CAM?color=0088ff"/>
  </a>
  <br />

<img src="./MISC/method1.png" alt="method1" style="zoom:50%;" />



<img src="./MISC/method2.png" alt="method2" style="zoom: 33%;" />




## CamSim

MultiCamSim is a simulation environment for multiple PTZ cameras, designed based on the Unity3D engine. It addresses the high training costs and difficulty reproducing scenes for multi-agent reinforcement learning on real-world hardware platforms. The platform supports multiple camera simulations, parameter customization, and dynamic environmental simulation. It also communicates with the algorithm side, providing a reliable experimental verification environment for the design, training, and performance evaluation of reinforcement learning algorithms.
![multicamsim](./MISC/multicamsim.png)

MultiCamSim is also open access and can be downloaded through the following link

链接: https://pan.baidu.com/s/1UL-Q6BC1CZSrnr8E5bsE8w 提取码: musg


At present, only the Windows version is available, and other operating system versions will be updated in the future

Before you use it, please ensure that you have read our [Open Source License Terms](./term/Open Source License Terms.md).



## Dataset

The detection dataset of targets in the simulation environment can be obtained through the following link

链接: https://pan.baidu.com/s/1Jp9MT9pKVt6XguyHGACauw 提取码: u7id



## Usage

1. **Launch the simulator and connect**
   Run `MultiCamSim`. In the GUI that appears, click the **Connect** button.

2. **Run the main script**
   In a new terminal, execute:

   ```bash
   python main_multi.py
   ```

   The script will automatically ingest data from the simulator and start processing. Real-time logs are printed to the terminal, and results are saved in the `COORDINATOR/` directory.



## Update

- [2025/08/10] The repo is created.



## Acknowledgements 

We would like to express our gratitude to the following open-source projects that have significantly contributed to the development of this project: 

- [MMDetection](https://github.com/open-mmlab/mmdetection): A powerful open-source object detection toolbox. 

- [FastReID](https://github.com/JDAI-CV/fast-reid): A strong, simple, and fast baseline for person re-identification. 

  

  Their contributions have been invaluable in shaping the development of our work.

