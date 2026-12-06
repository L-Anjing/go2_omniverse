# ThermalNav Isaac Sim

独立仿真工程，维护 **Scout Mini** 和 **Go2** 两条物理后端，共用 ROS2 传感器与控制接口。仿真只运行机器人、场景、传感器和 ROS2 适配节点；不启动、构建或配置探索算法、ROSE2、VLM、TherVideo 或导航栈。算法工程在自己的终端独立运行。

## 运行

复用现有 `env_isaaclab` 和 Isaac Sim 4.5。启动包装只加载已有安装的运行时路径，不创建 Conda 环境或重装软件。

```bash
conda activate env_isaaclab
bash start.sh sim --robot scout_mini --gpu 0 --scene office --auto-spawn --people 2
# 或使用 Go2，两个后端同时只启动一个：
bash start.sh sim --robot go2 --gpu 0 --scene office --auto-spawn --people 2
```

默认 Headless，保留 RTX 离屏渲染，不打开仿真 GUI、Livestream、Viewer 或 RViz。RViz 和算法均由算法侧独立管理。

默认 GPU0，可通过 `--gpu N` 或 `ISAAC_GPU=N` 覆盖。不会停止或迁移其他已有 GPU 进程。

`ISAAC_ROOT` 可指定已有 Isaac Sim 安装根目录，`ISAAC_PYTHON` / `ISAACLAB_PYTHON` 可指定已有 Isaac Lab Python。默认查找 Conda 安装中的 `env_isaaclab`。Scout 不依赖步态权重；Go2 复用原有 Isaac Lab 配置与本地 locomotion policy，不使用新感知模型。

`configs/scout_mini.yaml`、`configs/go2.yaml` 是仿真平台与传感器参数。Scout 的 URDF 和许可证随代码保存，mesh 使用已有官方描述包；Go2 使用已有公共 USD 和原有步态权重。启动不读取算法仓库的源码、配置或 install 目录。

## 外部资源

本分支只发布仿真主链路源码与配置。测试脚本、build/install/log、Isaac 缓存、USD、mesh、纹理和模型权重均不上传。已有服务器资源仍可在本地复用。

新检出目录连接已有安装与资源后即可启动，不需要重新构建整套 ROS2 工程：

```bash
conda activate env_isaaclab
export ISAAC_ROOT=/opt/isaac-sim-4.5
export ISAACLAB_PYTHON="$CONDA_PREFIX/bin/python"
export ISAAC_ASSETS_ROOT=/path/to/Assets/Isaac/4.5
export SCOUT_DESCRIPTION_ROOT=/path/to/scout_ros2/scout_description
# Go2 需要原有 45D/10-frame Lab student TorchScript 权重：
export GO2_POLICY_PATH=/path/to/policy.pt
bash start.sh setup
bash start.sh sim --robot scout_mini --gpu 0 --scene office --auto-spawn --people 2
```

`SCOUT_DESCRIPTION_ROOT` 指向 [AgileX scout_ros2 的 humble 描述包](https://github.com/agilexrobotics/scout_ros2/tree/humble/scout_description)，其中应有 `meshes/scout_mini_base_link.STL` 与 `meshes/wheel.dae`。若本地 `assets/robots/scout_mini/meshes/` 已存在，则优先复用本地文件。

`ISAAC_ASSETS_ROOT` 应包含 `Isaac/Environments/Office/office.usd`、相应 Hospital/Warehouse 资源和 Go2 USD。已有导航场景 overlay 可通过 `THERMALNAV_SCENE_ROOT` 指向其 `big_scene` 目录；也可用 `THERMALNAV_OFFICE_USD`、`THERMALNAV_HOSPITAL_USD`、`THERMALNAV_WAREHOUSE_USD` 单独指定场景。不提供 overlay 时使用公共场景并在内存中补充语义。

Go2 的部署元数据保存在 `checkpoints/go2/moe_cts/export/config.yaml`；可用 `GO2_DEPLOYMENT_CONFIG` 指向与外部权重匹配的原有配置。Scout 不需要此权重。宿主机需要 ROS2 Humble、`robot_state_publisher` 和 Python numpy/PyYAML/psutil；`setup` 只准备缺失的本地 Contacts 消息 overlay，不启动 Docker 或算法。

## ROS2 接口

共同接口：

| 接口 | 类型 / 语义 |
|---|---|
| `/cmd_vel` | 可靠 Twist；前向速度与偏航速度，限速、加速度限制、非有限值/横向指令拒绝 |
| `/odom` | 真实物理位姿及本体速度，目标 50 Hz；不是 LiDAR SLAM |
| `/livox/lidar` | 完整 XYZ PointCloud2，RTX 直接输出世界坐标，消息 frame 为 `odom`，360°三维 RTX，目标 10 Hz，不裁剪导航高度 |
| `/livox/imu` | 实际 IMU，比力含重力，目标 100 Hz |
| `/thermal/image_raw` | 320×240 mono16，0.01 K/count，目标 10 Hz |
| `/thermal/camera_info` | 从实际渲染模型读取内参，与热图同时间戳、optical frame |
| `/joint_states` | 平台真实关节状态 |
| `/sim/chassis_contacts` | 原 `ros_gz_interfaces/Contacts`，由真实底盘异常接触转换 |
| `/tf`, `/tf_static` | `odom→base_link→传感器` 及机器人关节/连杆 TF；静态 TF retained |
| `/clock` | 唯一仿真时钟发布者 |
| `/robot_description` | 机器人显示描述；Go2 显示 mesh 从原物理 USD 导出到临时目录 |
| `/sim/reset` | 仿真物理重置服务，清除失效指令 |

Scout 另外发布 `/wheel/odom`，由测量轮关节增量独立积分。Go2 没有车轮，不伪造 wheel odometry；主要传感器和控制契约保持一致。

指令租约为 0.35 仿真秒，另有墙钟失联停止。暂停/重置清除旧指令。底盘异常接触后停止约 0.5 仿真秒；正常轮胎/足端接地不算底盘异常。Scout 使用物理轮关节与实测速度反馈补偿 skid-steer 滑移；Go2 使用原物理关节及步态控制器。两者均不通过改写世界位姿执行运动。

原 Scout URDF 的轮胎碰撞体包含向外 0.03 m 偏移；导入后的碰撞包络约为 0.561×0.600 m，宽于配置中的 0.540 m 名义含轮宽度，但包含在原算法膨胀后的 0.720×0.640 m footprint 内。保留原模型，未修改算法安全参数。

Fast DDS 使用 `configs/fastdds_udp.xml` 的本机 UDP 配置。默认 `ROS_DOMAIN_ID=17`，可通过环境覆盖；算法侧应使用相同 domain 和兼容 DDS 配置，并启用 `use_sim_time`。Isaac Python 与系统 Humble Python 隔离，通过仅本机当前用户可访问的认证 IPC 传输传感器测量值。

`ROS_LOCALHOST_ONLY` 默认 0，与现有算法启动器一致；网络仍由 XML 的 127.0.0.1 白名单限制。启动终端会输出 DDS 配置、场景加载、传感器就绪、物理状态和每 5 秒的 `BRIDGE_STATUS`。其中 `subscribers` 表示传感器订阅数，`cmd_sources` 和 `cmd_received` 表示控制话题的发布者集合及已接收指令数；`received_twist`、`applied_v_w`、`measured_yaw_rate` 分别为最近收到的指令、经过租约/限速/接触保护后的执行指令和物理偏航速度。`BRIDGE_FIRST_MOTION` 记录每次启动/重置后的第一条非零指令，不表示发布者集合中的每个节点都发送了这条指令。详细 Isaac 日志保留在 `.runtime/sim.log`。算法测试使用其独立启动器与原 `pipeline.rviz`，仿真启动器不启动这些组件。

### 转动与点云对齐

普通仿真没有自动启动转圈；只有显式 `--motion-test` 才会生成测试转向，算法的 MOVE/ALIGN、LOOK 仍可发送转向指令。排查时先独立启动仿真，确认 `cmd_received=0`、`applied_v_w=[0,0]` 时是否发生物理偏航，再启动算法并对齐第一条非零指令与算法 EXEC 状态。

RTX 完整扫描缓冲区采用 `transformPoints=True`，由传感器输出世界坐标；桥接端以 `odom` 发布，避免把扫描再次乘以读取时刻的机器人姿态。物理安装坐标系 `base_link→livox_frame` 仍保留，供算法查询射线原点。点云头时间取同一 LiDAR render product 的 `IsaacReadTimes.simulationTime`，保留渲染延迟对应的采集时刻，不使用当前物理读取时间；零时间及重复采集时间不发布，LiDAR 读取独立于热相机频率。此时间表示扫描缓冲区的结束帧，不提供逐点去畸变时间。

Isaac Sim 4.5 的 `outputTimestamp=True` 缓冲区存在已确认的错误，异常值不限于 UINT64_MAX，不能通过过滤单一哨兵值修复。[NVIDIA 确认该问题在 5.1 修复](https://forums.developer.nvidia.com/t/timestamp-rtxsensorcpuisaaccreatertxlidarscanbuffer/342729)。因此 4.5 路径不启用该输出，改用同渲染产品的仿真时钟；缺失、非有限或超出物理时钟的采集时间仍明确报错。回归检查：`python3 scripts/test_scout_lidar.py`。

2026-12-06 已在 GPU 0 的 Isaac Sim 4.5 中复现原错误，并用 `scout_mini --scene office --auto-spawn --people 2 --seconds 10` 验证修复后达到 `SENSORS_READY` 和 `SCOUT_COMPLETED`。随后同场景的 ROS 传感器/TF 检查通过（`.runtime/ros_validation.json`），并验证 `/sim/reset` 前后各 10 帧 LiDAR 的有限 XYZ、严格递增采集时间及不超前于 `/clock`（`.runtime/lidar_reset_validation.json`）。本地 ROS 检查脚本的 LiDAR 预期 frame 同步改为接口约定的 `odom`。转动中墙面对齐及性能基准尚未验证。

实际连接测试记录在 `.runtime/connection_validation.json`：算法传感器 readiness 通过、ROSE2 响应成功、初始扫描完成，并有实际 MOVE/LOOK 执行。导航中的动态重规划失败仍按失败保留，连接通过不代表所有探索动作通过。LineFit 位于算法侧的地面/局部表面处理，仿真发布完整原始 XYZ，不复制或替代该算法。

## 场景与热相机

场景：`simple`、`office`、`hospital`、`warehouse`。`--spawn x y yaw` 指定初始位姿；`--auto-spawn` 从实际地面与障碍几何选择净空位置；`--people N` 在多房间场景的净空区域放置现有静态人物资产。场景布置文件只留在仿真临时目录，不作为算法输入。

`configs/scout_thermal.yaml` 配置类别温度、固定实例差异、轻量噪声及随机种子。通过真实渲染可见表面的 ID-to-label 映射生成温度，遮挡处不会透视显示。输出是 synthetic temperature proxy，不是真实辐射测温。原始语义、人物坐标和完整地图不发布给算法。

简单场景提供 `--thermal-scenario none|single|multi|partial|occluded|heat`，使用几何目标代理做传感器验证；可用 `--person-asset` 指定已有 USD 人物。`--scene-config` 接受仿真专用 JSON 静态物体布置。所有位置/真值仅用于场景生成。
