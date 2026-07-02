"""
启发式基线策略 —— 三种对比方法
====================================
提供三种不依赖 RL 训练的规则策略，与 RL 智能体进行性能对比:
  1. NearestNeighborPolicy  — 最邻近启发式
  2. DensityAwarePolicy     — 密度感知优先
  3. EDFMotionPolicy        — 最早截止时间优先 + 运动控制

所有策略:
  - 通过 env 内部状态做决策（非观测向量）
  - 输出 flat_action 与 LaserWeedingEnv.step() 兼容
  - 强制校验 action_masks, 非法时分层降级 (保留 task → 保留 motion → KEEP+COOL)
  - 滞回温控: T>=t_warn 进入冷却, T<=t_warn-COOL_HYSTERESIS 退出
  - 策略内使用 env.cfg 避免 cfg 错配
"""
import numpy as np
from typing import Optional, List, Tuple

from .config import EnvConfig
from .env import (
    LaserWeedingEnv,
    MOTION_ACCEL, MOTION_KEEP, MOTION_DECEL,
)
from .weed_generator import Weed


# ══════════════════════════════════════════════════════════════
# 基类
# ══════════════════════════════════════════════════════════════

class BaseHeuristic:
    """启发式策略基类"""

    COOL_HYSTERESIS: float = 10.0  # 滞回温差常量 (°C)

    def __init__(self, cfg: Optional[EnvConfig] = None):
        self.cfg = cfg or EnvConfig()
        self._cooling = False

    def reset(self):
        """每个 episode 开始时调用, 清除有状态变量"""
        self._cooling = False

    def select_action(self, env: LaserWeedingEnv) -> int:
        """给定环境, 返回 mask-safe 的 flat_action"""
        raise NotImplementedError

    # ── 滞回温控 ──────────────────────────────────────────────
    def _check_cooling(self, env: LaserWeedingEnv) -> None:
        """
        更新滞回温控状态。
        上限: t_max - q_fire (留出单次打击升温余量, 充分利用温度空间)
        下限: 上限 - COOL_HYSTERESIS (防止频繁切换)
        """
        t_cool_enter = env.cfg.t_max - env.cfg.q_fire
        if env._temp >= t_cool_enter:
            self._cooling = True
        elif env._temp <= t_cool_enter - self.COOL_HYSTERESIS:
            self._cooling = False

    # ── Action mask 校验 (分层降级) ────────────────────────────
    def _validate_action(self, flat_action: int, env: LaserWeedingEnv) -> int:
        """
        分层降级: 尽量保留策略语义。
          1. 原动作合法 → 直接返回
          2. 保留 task, motion 降为 KEEP → (KEEP, task)
          3. 保留 motion, task 降为 COOL → (motion, COOL)
          4. 全降级 → (KEEP, COOL)
          5. 极端兜底 → 第一个合法动作
        """
        cfg = env.cfg
        mask = env.action_masks()
        if mask[flat_action]:
            return flat_action

        task_dim = cfg.task_dim
        motion_idx = flat_action // task_dim
        task_idx = flat_action % task_dim

        # 层 2: 保留 task, motion→KEEP
        fb_keep_task = MOTION_KEEP * task_dim + task_idx
        if mask[fb_keep_task]:
            return fb_keep_task

        # 层 3: 保留 motion, task→COOL
        fb_motion_cool = motion_idx * task_dim + 0
        if mask[fb_motion_cool]:
            return fb_motion_cool

        # 层 4: KEEP + COOL
        fb_full = MOTION_KEEP * task_dim + 0
        if mask[fb_full]:
            return fb_full

        # 层 5: 极端兜底
        valid = np.where(mask)[0]
        return int(valid[0]) if len(valid) > 0 else 0

    # ── 辅助: 获取窗口内存活杂草 ─────────────────────────────
    def _get_alive_weeds_in_window(
        self, env: LaserWeedingEnv
    ) -> List[Tuple[int, Weed]]:
        """
        返回 [(slot_idx, weed), ...], 仅含存活且在窗口内的杂草。
        slot_idx 对应 task_idx = slot_idx + 1.
        使用 env.cfg 而非 self.cfg, 避免 cfg 错配。
        """
        result = []
        for i in range(env.cfg.n_max):
            weed = env._window_slots[i]
            if weed is not None and weed.alive and env._is_in_window(weed):
                result.append((i, weed))
        return result

    # ── 辅助: 编码 flat action ────────────────────────────────
    def _encode_action(self, motion_idx: int, task_idx: int, env: LaserWeedingEnv) -> int:
        """使用 env.cfg.task_dim 编码, 避免 cfg 错配"""
        return motion_idx * env.cfg.task_dim + task_idx

    @property
    def name(self) -> str:
        return self.__class__.__name__


# ══════════════════════════════════════════════════════════════
# 1. 最邻近启发式
# ══════════════════════════════════════════════════════════════

class NearestNeighborPolicy(BaseHeuristic):
    """
    最邻近启发式: 固定速度前进, 选距光斑最近的杂草打击。
    温度过高时进入冷却 (滞回温控)。
    """

    @property
    def name(self) -> str:
        return "Nearest-Neighbor"

    def select_action(self, env: LaserWeedingEnv) -> int:
        self._check_cooling(env)

        # 冷却模式 → 减速 + COOL (不打击)
        if self._cooling:
            return self._validate_action(
                self._encode_action(MOTION_DECEL, 0, env), env
            )

        # 获取窗口内存活杂草
        alive = self._get_alive_weeds_in_window(env)
        if not alive:
            return self._validate_action(
                self._encode_action(MOTION_KEEP, 0, env), env
            )

        # 选距光斑最近的
        best_slot = None
        best_dist = float("inf")
        for slot_idx, weed in alive:
            dx = env._get_rel_x(weed) - env._spot_x
            dy = env._get_rel_y(weed) - env._spot_y
            dist = dx * dx + dy * dy  # 用平方比较即可
            if dist < best_dist:
                best_dist = dist
                best_slot = slot_idx

        if best_slot is not None:
            task_idx = best_slot + 1
            # 还需检查打击后是否过热
            t_after = env._calc_t_after(env._window_slots[best_slot])
            if t_after >= env.cfg.t_max:
                # 打了就过热, 选 COOL
                return self._validate_action(
                    self._encode_action(MOTION_KEEP, 0, env), env
                )
            return self._validate_action(
                self._encode_action(MOTION_KEEP, task_idx, env), env
            )

        return self._validate_action(
            self._encode_action(MOTION_KEEP, 0, env), env
        )


# ══════════════════════════════════════════════════════════════
# 2. 密度感知优先
# ══════════════════════════════════════════════════════════════

class DensityAwarePolicy(BaseHeuristic):
    """
    密度感知: 固定速度前进, 优先打击局部密度最高的杂草。
    密度 = 半径 0.75×scan_range 内存活且在窗口内的邻居数量。
    Tie-break: 距光斑最近。
    """

    DENSITY_RADIUS_RATIO: float = 0.75  # 相对 scan_range 的密度统计半径

    @property
    def name(self) -> str:
        return "Density-Aware"

    def _compute_density(
        self, weed: Weed, alive_weeds: List[Tuple[int, Weed]], env: LaserWeedingEnv
    ) -> int:
        """计算杂草在窗口内存活邻居中的密度分数 (使用 env.cfg).

        Why 0.75*scan_range: 原 2*cluster_radius=0.20m 与 min_weed_spacing=0.20m
        撞线, 导致 ~95% 决策步全候选 density=0, DA 退化为按距离排序 (= NN).
        """
        radius = self.DENSITY_RADIUS_RATIO * env.cfg.scan_range
        r2 = radius * radius
        wx = env._get_rel_x(weed)
        wy = env._get_rel_y(weed)
        count = 0
        for _, other in alive_weeds:
            if other is weed:
                continue
            dx = env._get_rel_x(other) - wx
            dy = env._get_rel_y(other) - wy
            if dx * dx + dy * dy <= r2:
                count += 1
        return count

    def select_action(self, env: LaserWeedingEnv) -> int:
        self._check_cooling(env)

        # 冷却模式 → 减速 + COOL (不打击)
        if self._cooling:
            return self._validate_action(
                self._encode_action(MOTION_DECEL, 0, env), env
            )

        alive = self._get_alive_weeds_in_window(env)
        if not alive:
            return self._validate_action(
                self._encode_action(MOTION_KEEP, 0, env), env
            )

        # 计算密度 + 距离
        candidates = []
        for slot_idx, weed in alive:
            density = self._compute_density(weed, alive, env)
            dx = env._get_rel_x(weed) - env._spot_x
            dy = env._get_rel_y(weed) - env._spot_y
            dist_sq = dx * dx + dy * dy
            candidates.append((slot_idx, weed, density, dist_sq))

        # 按 (密度↓, 距离↑) 排序
        candidates.sort(key=lambda c: (-c[2], c[3]))

        for slot_idx, weed, _, _ in candidates:
            t_after = env._calc_t_after(weed)
            if t_after < env.cfg.t_max:
                task_idx = slot_idx + 1
                return self._validate_action(
                    self._encode_action(MOTION_KEEP, task_idx, env), env
                )

        # 所有候选打了都会过热, COOL
        return self._validate_action(
            self._encode_action(MOTION_KEEP, 0, env), env
        )


# ══════════════════════════════════════════════════════════════
# 3. EDF + 运动控制
# ══════════════════════════════════════════════════════════════

class EDFMotionPolicy(BaseHeuristic):
    """
    最早截止时间优先 (EDF) + 规则式运动控制。
    打击: 选 τ (剩余在视场时间) 最小的杂草。
    运动: 根据温度/密度/停顿状态决定加减速。
    """

    @property
    def name(self) -> str:
        return "EDF+Motion"

    # 稀疏 → ACCEL 的前瞻密度阈值 (归一化到 0~1, 见 env._compute_lookahead_density)
    LOOKAHEAD_SPARSE_THRESH: float = 0.15

    def _projected_speed(self, env: LaserWeedingEnv, motion_idx: int) -> float:
        """预测应用 motion_idx 后的底盘速度 (与 env._apply_motion 一致)"""
        v = env._current_speed
        cfg = env.cfg
        if motion_idx == MOTION_ACCEL:
            return min(v + cfg.delta_v, cfg.v_max_robot)
        if motion_idx == MOTION_DECEL:
            return max(v - cfg.delta_v, cfg.v_min_robot)
        return v

    def _compute_tau(self, weed: Weed, env: LaserWeedingEnv, v: float) -> float:
        """
        计算杂草的剩余视场时间 τ = (rel_y + scan_range) / v
        使用调用方传入的预测速度 (应已应用本步 motion)。
        """
        rel_y = env._get_rel_y(weed)
        v_safe = max(v, env.cfg.v_eps)
        return (rel_y + env.cfg.scan_range) / v_safe

    def _decide_motion(self, env: LaserWeedingEnv, n_alive: int) -> int:
        """
        规则式运动控制 (按优先级从高到低, 边界感知):
          1. 窗口内有草       → 若已高于默认巡航速度则 DECEL, 否则 KEEP
          2. 窗口空但前方将变密 → 回到默认巡航速度, 避免高速冲入草区
          3. 窗口空 + 前方稀疏 → ACCEL (v<v_max) 或 KEEP

        注意:
          - 冷却状态由 select_action 提前拦截。
          - 这里的目标不是长期低速, 而是限制 EDF 在有草阶段维持高于
            v_default 的高速推进, 否则容易把窗口尾部杂草快速甩出视野。
          - 稀疏区仅当窗口内确实无草可打 (n_alive==0) 且前方
            lookahead 也稀疏时才加速; 一旦前方将变密, 就先把速度收回
            到默认巡航值再进入草区。
        """
        v = env._current_speed
        cfg = env.cfg
        lookahead_density = env._compute_lookahead_density()

        # 有草阶段: 不允许继续以高于默认值的速度扫过窗口
        if n_alive > 0:
            return MOTION_DECEL if v > cfg.v_default else MOTION_KEEP

        # 空窗但前方不稀疏: 先回到默认巡航速度, 再进入下一段草区
        if lookahead_density >= self.LOOKAHEAD_SPARSE_THRESH:
            if v > cfg.v_default:
                return MOTION_DECEL
            if v < cfg.v_default:
                return MOTION_ACCEL
            return MOTION_KEEP

        # 空窗且前方稀疏: 可以利用空档提速赶路
        if n_alive == 0 and lookahead_density < self.LOOKAHEAD_SPARSE_THRESH:
            return MOTION_ACCEL if v < cfg.v_max_robot else MOTION_KEEP

        return MOTION_KEEP

    def select_action(self, env: LaserWeedingEnv) -> int:
        self._check_cooling(env)

        # 冷却模式 → 减速 + COOL (不打击)
        if self._cooling:
            return self._validate_action(
                self._encode_action(MOTION_DECEL, 0, env), env
            )

        alive = self._get_alive_weeds_in_window(env)
        n_alive = len(alive)

        # 决定运动动作
        motion_idx = self._decide_motion(env, n_alive)

        # 无草可打 → 按运动规则 + COOL
        if n_alive == 0:
            return self._validate_action(
                self._encode_action(motion_idx, 0, env), env
            )

        # τ 使用应用 motion 后的预测速度, 与本步实际动力学一致
        v_proj = self._projected_speed(env, motion_idx)

        # 按 (τ 升序, 距 spot 近) 排序, 跳过打后会过热的候选 (次优降级)
        # tie-break 距离适当加权: 仍以 EDF 为主, 但更积极地抑制大跨度来回跳转,
        # 提升路径效率并减少因追逐远端边缘目标带来的漏草。
        scan2 = env.cfg.scan_range * env.cfg.scan_range
        candidates = []
        for slot_idx, weed in alive:
            tau = self._compute_tau(weed, env, v_proj)
            dx = env._get_rel_x(weed) - env._spot_x
            dy = env._get_rel_y(weed) - env._spot_y
            dist_sq_norm = (dx * dx + dy * dy) / max(scan2, 1e-9)
            # tau 为主序, 距离归一化后作为弱二级项; 权重设得过大将退化为 nearest,
            # 过小则几乎不起作用。0.10 在当前环境下能减少无谓横跳, 同时保留 EDF 语义。
            candidates.append((tau + 0.10 * dist_sq_norm, slot_idx, weed))
        candidates.sort(key=lambda c: c[0])

        for _, slot_idx, weed in candidates:
            t_after = env._calc_t_after(weed)
            if t_after < env.cfg.t_max:
                task_idx = slot_idx + 1
                return self._validate_action(
                    self._encode_action(motion_idx, task_idx, env), env
                )

        # 所有候选打了都会过热 → COOL
        return self._validate_action(
            self._encode_action(motion_idx, 0, env), env
        )


# ══════════════════════════════════════════════════════════════
# 注册表
# ══════════════════════════════════════════════════════════════

BASELINE_REGISTRY = {
    "nearest": {
        "class": NearestNeighborPolicy,
        "description": "最邻近启发式: 固定速度, 选距离最近的杂草",
    },
    "density": {
        "class": DensityAwarePolicy,
        "description": "密度感知: 固定速度, 优先打击密集区域杂草",
    },
    "edf_motion": {
        "class": EDFMotionPolicy,
        "description": "EDF+运动控制: 优先处理即将离开视场的杂草, 动态调速",
    },
}


def get_baseline_names() -> list:
    return list(BASELINE_REGISTRY.keys())


def create_baseline(name: str, cfg: Optional[EnvConfig] = None) -> BaseHeuristic:
    """工厂函数: 根据名称创建基线策略实例"""
    if name not in BASELINE_REGISTRY:
        valid = ", ".join(BASELINE_REGISTRY.keys())
        raise ValueError(f"不支持的基线 '{name}'。可选: {valid}")
    return BASELINE_REGISTRY[name]["class"](cfg=cfg)
