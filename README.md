# SC-VLA · 外参扰动与部分可观测下的物理残差自校准 VLA

本项目研究固定场景相机被挪动后，机械臂能否利用执行过程中已有的 RGB 图像和编码器读数，自动修正外参并持续完成指令。轻量桌面闭环、基于末端转移的 PyTorch 分支、官方 VLA-Δ 模型适配器及 LIBERO 客户端均在本仓库。独立桌面实验中，较大移位条件下，联合残差策略在 64 次中成功 61 次，固定外参成功 1 次，单用位置锚点成功 60 次。实验支持外参补偿的价值，运动残差的独立贡献仍待验证。

## 立项依据

| 原设想 | 原始证据及研究边界 |
|---|---|
| VLA-Δ 显式监督物理转移 | 成立。预训练监督含结构化转移槽、稠密光流和未来状态差异文本。下游动作专家读取差异查询和本体状态。在线使用新几何分支需要新增计算与训练。[论文](https://arxiv.org/abs/2610.21306) · [作者项目](https://zju-omniai.github.io/VLA-Delta/) |
| 相机轻微松动使成功率降至 0.23 | 数值属实，工况描述应改正。该数是 OpenVLA-OFT 在 LIBERO-Goal、相机位置第 4 级的任务成功率。视点偏移参数为 35°，半径乘以 1.4 或其倒数，并重新对准工作区。该组合在可见性审计中有零个盲方向。[原文附录 A、H](https://arxiv.org/html/2610.18843v1) |
| 下降源自动作记忆回放，现有策略均要求固定外参 | 两篇论文不足以证明该因果解释或普遍假设。作者指出，腕部相机仍可能提供信息。几何估计的依据是固定外参下的像素投影在相机移动后产生可测残差。[LIBERO-RIG 附录 H](https://arxiv.org/html/2610.18843v1) |
| FK 和视觉残差在线估外参具有首创性 | DREAM 已使用 RGB 关键点、FK 和 PnP 估计相机位姿。此处待检验的贡献是用因果估计的外参重投影 VLA 的转移监督并调节动作生成，以及在遮挡、激励不足和中途碰撞时衡量其增益。[DREAM](https://research.nvidia.com/publication/2020-05_camera-robot-pose-estimation-single-image) |

本文的“自校准”指部署中免人工重新测量外参。方法使用已知内参、机器人几何、同步读数及名义外参。相机在短窗内近似静止。FK 约束附着于机械臂的点。独立运动的物体、接触状态和被遮住的目标均需要额外观测才能推断。

## 本地复现

在项目根目录运行。已验证的桌面环境为 Windows、Python 3.13、NumPy 2.3、SciPy 1.18、OpenCV 5.0、PyTorch 2.13 CPU。已有相应依赖时可直接执行后两条命令。

```powershell
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python -m residual_vla.evaluate --seeds 64 --start-seed 2000 --out results/holdout
```

### 独立闭环结果

同一组 64 个新初始状态分别运行五个条件、五种方法，共 1,600 个回合。每种方法使用相同的逐帧检测噪声和丢点随机数，动作分歧后各自推进机械臂。成功判据为第 16 步结束时，指令指定圆盘与末端相距小于 15 mm。表中数值均为成功次数，分母均为 64。

| 场景 | 固定名义外参 | 位置锚点 | 运动残差 | 联合残差 | 真值外参 |
|---|---:|---:|---:|---:|---:|
| 名义机位 | 64 | 64 | 64 | 64 | 64 |
| 小幅移位，5°、半径因子 1.05 | 40 | 64 | 40 | 64 | 64 |
| 大幅移位，35°、半径因子 1.4 | 1 | 60 | 1 | 61 | 61 |
| 第 6 帧碰撞，12°、半径因子 1.10 | 13 | 64 | 13 | 64 | 64 |
| 启动即移位，随后连续 7 帧看不到机械臂特征 | 13 | 64 | 13 | 64 | 64 |

大幅移位下联合方法相对固定外参的配对成功率差为 +93.75 个百分点。按种子重采样的 95% 百分位区间为 +87.5 至 +98.4 个百分点。位置锚点与联合方法只差一次成功。在前期 32 个种子的大幅移位实验中，两者分别为 28/32 和 27/32，排序相反。当前证据不足以主张联合残差优于位置锚点。运动残差单独使用时，短程运动提供的约束经常无法通过可观测性门限。达标帧定义为旋转误差小于 2° 且相机中心偏差小于 20 mm；大幅移位下联合方法的首次达标帧中位数为 3，仅对曾达标回合统计。

逐回合记录含末端误差、相机中心误差、角度误差、实际执行步的末端投影位移误差、更新次数与求解耗时。两批种子分开保存。[独立逐回合记录](results/holdout/episodes.csv) · [独立统计](results/holdout/summary.json) · [开发集统计](results/tabletop/summary.json)

![合成桌面闭环任务成功率和相机中心误差](results/holdout/comparison.png)

审计更新次数后，独立集所有纯运动残差回合均触发了保留名义估计的门限，因此该组的成功率与固定外参相同。在另行设计的 16 帧轨迹中，1 cm 和 20 cm 两种幅度各测 64 个种子，仍均未获准更新。这反映当前短窗、丢点率和数值门限的组合，不能据此推断运动信息在所有条件下无用。[运动约束审计](results/excitation.csv)

### 试验实际测量的内容

桌面环境包含三关节臂、两条固定指令与两个目标圆盘。每帧渲染 RGB，受控颜色特征检测器从图像提取质心；渲染同时包含像素噪声、30% 独立丢点和前后遮挡。未看到目标时保留最近一次像素观测。训练使用 512 个独立名义场景的线性示范，学习未来末端的归一化像点、基座高度和连续位移读出。指令到颜色槽的映射预定义，目标高度固定。解析 IK 驱动末端到达，未模拟抓取接触、滑移或自然语言泛化。该实验验证几何与闭环接口，官方策略成功率需另外实测。

## 估计器与转移分支

令 $X_{ti}=FK_i(q_t)$ 为基座坐标系中的机器人特征点，$u_{ti}$ 为相同特征的像素位置，$T$ 为基座到相机的刚体变换。令 $e_{ti}=\pi_K(TX_{ti})-u_{ti}$。在最近 6 帧内对可见点的位置误差以及相邻两帧共同可见点的 $(e_{ti}-e_{t-1,i})/\sqrt{2}$ 使用 Huber 损失。图像和 FK 残差经投影后使用相同像素单位。联合模式中两种观测相关，目标函数是工程权重，不能将两项当作独立测量计算置信区间。

求解采用局部旋转向量、解析投影雅可比及稳健最小二乘。有效约束、雅可比奇异值、正深度或拟合误差检查失败时，保留最近估计。已有估计下，大批可见点同时出现明显位置跳变时重建短窗。阈值与成像分辨率、焦距及工作距离有关。时间不同步、编码器零偏、内参漂移以及机器人部分形变都可能产生投影残差，方法仅针对固定内参下的外参扰动。[估计器](residual_vla/calibration.py)

转移头从差异查询读出未来末端的归一化图像坐标与基座高度，以估计外参将图像射线还原到该高度，再计算基座位移、当前与名义视角中的末端位移。射线近平行或深度越界时屏蔽反馈。官方适配器把这些量经零初始化的线性层加回差异查询，沿用原 flow-matching 动作专家。训练使用实际未来 FK 作为监督；推理只用当前 FK 和截至当前的外参估计。这里实现的是末端稀疏转移，不对任意场景物体的稠密光流做无深度重投影。[转移头和动作适配器](residual_vla/transition.py)

## 官方策略及 LIBERO 接入

### Panda 自然图像几何实测

在官方 LIBERO-Goal 第 0 个任务的 MuJoCo 场景中，先通过名义视角的一段参考运动提取 249 个机器人连杆表面特征，再进行三次不同初始布置的 32 帧诊断运动。每次注入 5° 旋转和 15 mm 位移。测试时每帧只用原始 RGB 匹配特征和仿真机器人 FK 估外参；记录真值用于评分。三次运行的逐帧匹配数中位数为 21、22、28，均接受 32 次更新。

| 种子 | 最终旋转误差 | 最终相机中心误差 |
|---|---:|---:|
| 8 | 0.75° | 7.66 mm |
| 9 | 0.20° | 6.15 mm |
| 10 | 0.98° | 16.36 mm |

第三次的平移误差高于初始的 15 mm，说明通过局部更新门限仍可能得到较差的平移估计。这三次测量只评价相机位姿。[原始记录](results/libero_probe/geometry.json)

### 模型和数据

使用官方检查点冻结主干和动作专家，对两条移位示教训练适配器一轮，共 269 个样本，平均联合损失 0.327826，产物为 `checkpoints/panda_residual.pt`。在同一开抽屉任务的初始状态 20、21、22 上，开启 5° 和 15 mm 扰动，分别测试官方原策略、固定外参适配器、联合残差适配器。三种方法均依次成功、失败、成功。联合组各回合最终相机中心误差为 29.74、88.33、8.89 mm，前两次比名义值差。该小样本实验证实完整动作链路可运行，未显示任务成功率增益。这里使用自定义机位与单任务，完整 LIBERO-RIG 和真机表现尚未测量。[原策略](results/panda_original/episodes.jsonl) · [固定外参](results/panda_fixed/episodes.jsonl) · [联合残差](results/panda_combined/episodes.jsonl)

本机复现上述实验可用匿名管道直接连接两个进程。将 `combined` 换为 `original` 或 `fixed` 可运行对应对照，每次指定新的输出目录。

```powershell
./panda.ps1 sim eval --pipe-model .venv-model/Scripts/python.exe --mode combined --start 20 --count 3 --yaw-deg 5 --camera-x-m 0.015 --out results/repeat_combined
```

VLA-Δ 源码版本为 `446a2bf8f864efeda19bc98c13e866bb02fa88c1`，LIBERO 为 `8f1084e3132a39270c3a13ebe37270a43ece2a01`。模型端与仿真端应使用各自的环境，从本项目根目录启动。依照上游指南设置模型处理器、两视角图像、归一化统计、LIBERO 路径及渲染后端。[官方环境与模型](https://github.com/ZJU-OmniAI/VLA-Delta) · [模型权重](https://huggingface.co/t0rn0d0/VLA-Delta-libero) · [LIBERO HDF5 示教](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets)

当前工作区已有官方权重、项目内 CUDA 模型虚拟环境、Windows 离屏仿真依赖和三条示教的状态/动作子集。子集源文件为 `libero_goal/open_the_middle_drawer_of_the_cabinet_demo.hdf5`，选取 `demo_0` 至 `demo_2`，共 138、138、151 帧。本地子集 `data/open_drawer_states.hdf5` 的 SHA-256 为 `62be2d8fb5649aef6547f35f1cd286b7f7d795a554178739e5817c489b58da4b`。第一条建立 480 点的连杆特征库，后两条从偏移视角重渲染后导出至 `data/train_shift`。这份示教特征库与上面的诊断运动特征库独立。

在本机 PowerShell 中，`./panda.ps1 sim` 等价于选择仿真环境并调用 `python -m residual_vla.libero`，`./panda.ps1 model` 选择模型环境并调用 `python -m residual_vla.delta`。仿真使用 robosuite 1.4.0、MuJoCo 3.2.3 和 GLFW；项目私有 robosuite 副本将日志文件输出关闭，允许使用 GLFW，并从 MuJoCo 安装目录加载其 DLL。Linux 环境沿用上游安装方法。

以下示例使用 Goal 的第 0 个任务。先在仿真环境中从**训练示教**构建机器人连杆的视觉特征库，再用其他示教导出带动作的训练序列。图像描述子来自名义 RGB，离线利用深度、分割和 FK 将其定位到连杆表面。在部署侧，检测器只读取实时 RGB，使用双向匹配和比值筛选产生 2D 观测。无纹理、反光或严重遮挡都可能导致特征不足。几何图像使用 OpenCV 相机坐标，策略图像单独执行官方客户端的旋转与缩放。示例里的偏转和平移是自定义注入量。

```bash
python -m residual_vla.libero bank --demos data/open_drawer_demo.hdf5 --start 0 --count 4 --bank data/link_bank.npz
python -m residual_vla.libero export --demos data/open_drawer_demo.hdf5 --start 4 --count 8 --bank data/link_bank.npz --out data/train_shift --yaw-deg 5 --camera-x-m 0.015
```

每个 NPZ 是一条时序示教。字段包括当前 RGB 图像 `observation.images.image` 和 `observation.images.image2`、原始 `state`、`action`、`task`、相机内参 `K`、`nominal`、`xyz[T,N,3]`、`uv[T,N,2]` 及 `tip_index`。无检测的像素行使用 NaN。导出按相同的任务 XML 拓扑回放 MuJoCo 状态。自定义机器人可提供相同接口的 FK 与图像检测结果。模型端按执行顺序重算外参，输入动作与状态沿用官方的填充、掩码和归一化。

```bash
python -m residual_vla.delta train --checkpoint checkpoints/VLA-Delta-libero --episodes data/train_shift --adapter checkpoints/residual.pt --epochs 3
python -m residual_vla.delta serve --checkpoint checkpoints/VLA-Delta-libero --adapter checkpoints/residual.pt --port 8000
```

在仿真环境中运行以下命令。普通 VLA-Δ 基线使用上游原服务及 `--mode fixed`；训练后适配器可接收 `fixed`、`anchor`、`motion`、`combined`、`oracle` 五种几何输入。每次对照使用独立输出目录。评测输出中记录服务元数据、任务、初始状态、动作块长度和外参误差。

```bash
python -m residual_vla.libero eval --suite libero_goal --task 0 --start 20 --count 10 --chunk 10 --mode combined --yaw-deg 5 --camera-x-m 0.015 --out results/libero_goal_combined
```

对接 LIBERO-RIG 时，`--poses poses.json` 可为单一任务、扰动轴和强度传入按初始状态编号索引的 4×4 基座到相机矩阵。应从冻结清单解析方向、种子和机位，同时使用该清单规定的初始化、步数与动作配置。该入口负责机位注入，完整官方协议的等价性还须对照核验。名义、扰动、真值外参、冻结原策略及无运动残差消融应使用相同初始状态，按任务与严重度报告成对成功率、置信区间、更新覆盖率与推理延迟。部署中发生的碰撞和中段遮挡应单独报告，不能计入官方榜单。
