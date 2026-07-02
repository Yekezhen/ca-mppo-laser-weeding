"""
激光除草机器人仿真环境 —— 全局配置参数
"""
from dataclasses import dataclass


@dataclass
class EnvConfig:
    """所有物理参数和 RL 参数集中管理"""

    # ── 场景参数 ──────────────────────────────────────────────
    road_length: float = 10.0          # 前进路程 (m)
    scan_range: float = 0.4            # 扫描窗口半径 (m), x/y ∈ [-0.4, 0.4]

    # ── 运动控制参数 ─────────────────────────────────────────
    v_max_robot: float = 1.0           # 底盘最大速度 (m/s)
    v_min_robot: float = 0.1           # 底盘最小速度 (m/s)（不含停顿）
    v_default: float = 0.5             # 初始/默认速度 (m/s)
    delta_v: float = 0.2              # 每步速度增量 (m/s)
    v_eps: float = 0.01               # τ 计算的除零保护下限 (m/s)

    # ── 振镜参数 ──────────────────────────────────────────────
    v_max: float = 5.0                 # 振镜最大扫描速度 (m/s, 地面投影)
    t_settle: float = 0.005            # 振镜稳定时间 (s)
    t_fire: float = 0.03              # 单次激光照射时间 (s)
    t_cool_step: float = 0.5         # COOL 动作持续时间 (s)

    # ── 热量模型参数 ─────────────────────────────────────────
    t_ambient: float = 25.0            # 环境 / 初始温度 (°C)
    t_warn: float = 50.0              # 温度预警阈值 (°C)
    t_max: float = 60.0               # 温度上限 (°C)，超过则终止
    q_fire: float = 2               # 单次打击升温 (°C)
    q_cool: float = 1.5              # 自然冷却速率 (°C/s)


    # ── 杂草生成参数 ─────────────────────────────────────────
    num_weeds: int = 90                # 杂草总数（可波动）
    num_weeds_min: int = 30           # 杂草最少数量
    num_weeds_max: int = 90           # 杂草最多数量
    min_weed_spacing: float = 0.2     # 杂草间最小距离 (m), 避免完全重叠
    weight_min: float = 1.0            # 杂草权重下限
    weight_max: float = 10.0           # 杂草权重上限

    # ── 三类分布占比 ──────────────────────────────────────────
    sparse_ratio: float = 0.35          # 稀疏（均匀）占比
    cluster_ratio: float = 0.5         # 簇状（泊松簇）占比
    band_ratio: float = 0.15            # 密集带（条状区域）占比

    # ── 簇状分布参数 ──────────────────────────────────────────
    num_clusters_min: int = 3          # 泊松簇最少数量
    num_clusters_max: int = 6          # 泊松簇最多数量 
    cluster_radius: float = 0.10       # 簇内分布标准差 (m)

    # ── 密集带分布参数 ────────────────────────────────────────
    num_bands_min: int = 1             # 密集带最少数量
    num_bands_max: int = 3             # 密集带最多数量
    band_length: float = 0.6           # 密集带沿 y 方向长度 (m)
    band_width_ratio: float = 0.7      # 密集带 x 方向宽度占 scan_range 比例

    # ── RL 参数 ───────────────────────────────────────────────
    n_max: int = 16                    # 窗口内同时容纳的最大杂草数
    max_steps: int = 400               # 单个 episode 最大步数
    time_budget: float = 60.0         # episode 时间上限 (s)，宽松默认值

    # ── 奖励参数 ──────────────────────────────────────────
    miss_penalty_coeff: float = 1.5    # 错过惩罚系数（统一倍率）
    hit_weight_bonus: float = 0.5      # 命中奖励的权重加成系数
    miss_weight_bonus: float = 0.5     # 漏草惩罚的权重加成系数（调大可更严惩高k权重漏草）
    hit_gain: float = 10.0             # r_rate = hit_gain * r_task * v_factor
                                       # K=10 补偿旧版 1/(dt_avg+dt_ref) ≈ 1/0.10 的平均放大.
    v_hit_floor: float = 0.3           # r_rate 的速度加权下限. v_factor = v_hit_floor + (1-v_hit_floor)*v/v_max.
                                       # 在 v_min 时 hit reward 缩放到 v_hit_floor (0.37x), 在 v_max 时 1.0x.
                                       # 单一显式通道把 chassis 速度耦合进 hit reward, 消除 v_min 塌缩.
                                       # 设为 1.0 即关闭加权 (退化为纯 hit_gain * r_task), 用于消融.
                                       # 与旧版 r_task/(dt+dt_ref) 区别: 旧版耦合 dt (随 action type 变化),
                                       # 新版耦合 chassis speed (我们真正想约束的量).
    heat_risk_coeff: float = 2      # 温度惩罚系数
    dt_ref: float = 0.05              # 时间效率软归一化基准 (s) [[]]
    overheat_penalty: float = 50.0     # 过热终止惩罚
    reward_clip_low: float = -20.0      # 奖励裁剪下限 (放宽以区分终局漏草梯度)
    reward_clip_high: float = 20.0      # 奖励裁剪上限
    reward_scale: float = 10.0         # 奖励缩放因子

    # ── 运动控制奖励参数 ─────────────────────────────────────
    lambda_time: float = 3         # 时间代价系数 (per-step dt 惩罚).
                                   # 注意 dt 与 chassis 速度无关 (COOL=0.5s, STRIKE≈0.04s),
                                   # 故 lambda_time 不直接控制底盘速度, 只约束 COOL 频率和远跳转.
                                   # 速度压力由 r_rate 的 v_factor 承担 (见 v_hit_floor).
                                   # 历史: 曾尝试上调到 10 阻止 v_min 塌缩 (run_20260409_160218),
                                   # 但因 dt 与 v 解耦而无效, 已恢复 3.
    lambda_backlog: float = 1        # 剩余活草存量惩罚系数 (按剩余权重比例, 轻量 shaping)
    lambda_progress: float = 0        # DEPRECATED — 已被 reward_ablation_20260408_171135 证伪:
                                      # no_time_no_progress vs no_time 的对照表明 r_progress 不是低速安全网,
                                      # 反而对收敛策略有轻微负作用 (AvgReward 27.19 → 29.01, AvgSpeed 0.141 → 0.170).
                                      # 真正的低速安全网是 r_backlog. 详见 table4_reward_ablation.md §C.
                                      # 计算路径仍保留, 设为 0 即关闭, 便于历史复现.
    invalid_action_penalty: float = 40  # 无效动作惩罚 (mask[a]==0 时施加，仅影响非掩码算法)

    # ── 综合评分权重 (v3) ──────────────────────────────────
    eval_w_hit_rate: float = 0.25       # 加权命中率权重
    eval_w_temp_safety: float = 0.25    # 热安全权重
    eval_w_step_eff: float = 0.25       # 步数效率权重
    eval_w_time_eff: float = 0.25       # 时间效率权重


    # ── 运动控制常量 ─────────────────────────────────────────
    motion_dim: int = 3                # 运动动作维度: {ACCEL, KEEP, DECEL}

    # ── CropAndWeed 数据源参数 ─────────────────────────────
    cnw_session: str = ""              # CnW session 名称 (如 "ave-0037"), 空串则用合成数据
    cnw_bbox_dir: str = ""             # bbox CSV 目录, 空串则自动推断

    # ── 训练设备 ──────────────────────────────────────────────
    device: str = "cuda"                # 训练设备: "cpu" 或 "cuda"

    # ── 向后兼容 ─────────────────────────────────────────────
    @property
    
    def robot_speed(self) -> float:
        """向后兼容: 返回默认速度"""
        return self.v_default

    @robot_speed.setter
    def robot_speed(self, value: float) -> None:
        """向后兼容: 允许旧脚本通过 robot_speed 写入默认速度"""
        self.v_default = float(value)

    # ── 观测空间维度（自动计算） ─────────────────────────────
    @property
    def agent_obs_dim(self) -> int:
        """智能体观测维度: [spot_x, spot_y, T_L, T_margin, v_current, v_ratio, lookahead_density]"""
        return 7

    @property
    def weed_obs_dim(self) -> int:
        """单株杂草观测维度: [x, y, d, tau, T_jump, T_after, w]"""
        return 7

    @property
    def task_dim(self) -> int:
        """任务动作维度 = N_MAX + 1 (含 COOL 动作)"""
        return self.n_max + 1

    @property
    def action_dim(self) -> int:
        """动作空间维度 = motion_dim × task_dim = 3 × 17 = 51"""
        return self.motion_dim * self.task_dim

    @property
    def total_obs_dim(self) -> int:
        """总观测维度 = agent(7) + weeds(N_MAX*7) + mask(action_dim)"""
        return self.agent_obs_dim + self.n_max * self.weed_obs_dim + self.action_dim
