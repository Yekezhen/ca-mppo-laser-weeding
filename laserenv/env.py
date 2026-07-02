"""
激光除草机器人 Gymnasium 环境（运动控制 + 任务分配）
====================================================
扩展动作空间: Flat Discrete(51) = 3 motion × 17 task
  motion: {0=ACCEL, 1=KEEP, 2=DECEL}
  task:   {0=COOL, 1~16=打击槽位}

智能体同时控制底盘速度和打击目标，实现运动规划与任务分配联合优化。
`action_masks()` 返回 flat mask, 供 envs/mask_wrapper 封装后进入 Tianshou。
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Optional, Dict, Any, Tuple, List

from .config import EnvConfig
from .weed_generator import Weed, generate_weeds


# ── 运动动作常量 ──────────────────────────────────────────────
MOTION_ACCEL = 0
MOTION_KEEP  = 1
MOTION_DECEL = 2


class LaserWeedingEnv(gym.Env):
    """
    激光除草机器人任务分配环境（含运动控制）。

    观测空间 (Box, 170维):
        - 智能体观测 (7): [spot_x, spot_y, T_L, T_margin, v_current, v_ratio, lookahead_density]
        - 杂草观测 (N_MAX * 7): 每株 [x, y, d, tau, T_jump, T_after, w]
        - 动作掩码 (51): flat mask

    动作空间 (Discrete, 51):
        - flat_action = motion_idx * task_dim + task_idx
        - motion_idx ∈ {0=ACCEL, 1=KEEP, 2=DECEL}
        - task_idx ∈ {0=COOL, 1~16=打击槽位}
    """

    metadata = {"render_modes": ["human"]}

    def __init__(self, cfg: Optional[EnvConfig] = None, seed: Optional[int] = None):
        super().__init__()
        self.cfg = cfg or EnvConfig()
        self._rng = np.random.default_rng(seed)

        # ── 空间定义 ──────────────────────────────────────────
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf,
            shape=(self.cfg.total_obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(self.cfg.action_dim)

        # ── 内部状态 ──────────────────────────────────────────
        self._all_weeds: List[Weed] = []
        self._window_slots: List[Optional[Weed]] = []
        self._spot_x: float = 0.0
        self._spot_y: float = 0.0
        self._temp: float = self.cfg.t_ambient
        self._robot_y: float = 0.0
        self._current_speed: float = self.cfg.v_default   # 底盘当前速度
        self._step_count: int = 0
        self._total_time: float = 0.0
        self._next_weed_idx: int = 0
        self._destroyed_count: int = 0
        self._missed_count: int = 0
        self._total_weed_count: int = 0
        self._total_miss_value_sum: float = 0.0
        self._invalid_action_count: int = 0
        self._thermal_integral: float = 0.0   # ∫(T - T_amb)dt (°C·s)


    # ══════════════════════════════════════════════════════════
    # reset
    # ══════════════════════════════════════════════════════════
    def reset(
        self,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)

        # 生成杂草
        if self.cfg.cnw_session:
            from .cnw_weed_loader import load_cnw_weeds
            self._all_weeds, actual_road_length = load_cnw_weeds(
                self.cfg.cnw_session, self.cfg, self._rng
            )
            # 短场景: 动态调整 road_length 以匹配实际场景长度
            if actual_road_length != self.cfg.road_length:
                self.cfg.road_length = actual_road_length
        else:
            self._all_weeds = generate_weeds(self.cfg, self._rng)
        self._total_weed_count = len(self._all_weeds)

        # 重置状态
        self._spot_x = 0.0
        self._spot_y = 0.0
        self._temp = self.cfg.t_ambient
        self._robot_y = 0.0
        self._current_speed = self.cfg.v_default
        self._step_count = 0
        self._total_time = 0.0
        self._next_weed_idx = 0
        self._destroyed_count = 0
        self._missed_count = 0
        self._total_spot_dist = 0.0
        self._invalid_action_count = 0
        self._thermal_integral = 0.0
        self._missed_weight_sum = 0.0
        self._total_weight_sum = sum(w.weight for w in self._all_weeds)
        self._total_miss_value_sum = sum(
            self._miss_value_weight(w.weight) for w in self._all_weeds
        )


        # 初始化窗口槽位
        self._window_slots = [None] * self.cfg.n_max

        # 更新窗口内的杂草
        self._update_window()

        obs = self._build_obs()
        info = self._build_info()
        info["action_masks"] = self.action_masks()
        return obs, info

    # ══════════════════════════════════════════════════════════
    # step
    # ══════════════════════════════════════════════════════════
    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self._step_count += 1
        hit_weeds: List[Weed] = []
        missed_weeds: List[Weed] = []

        # ── 无效动作判定 (在任何状态变更前捕获 mask) ────────
        is_invalid = bool(self.action_masks()[action] == 0)
        if is_invalid:
            self._invalid_action_count += 1

        # ── 解码 flat action ─────────────────────────────────
        motion_idx, task_idx = self._decode_action(action)

        if is_invalid:
            # ── 无效动作: KEEP + COOL fallback ────────────────
            # 不执行请求的 motion (强制 KEEP), 不执行 strike,
            # 仅推进 t_cool_step 时间 (自然冷却), 罚分在后面统一处理.
            dt = self.cfg.t_cool_step
            self._advance_time(dt)
            t_jump = 0.0
        else:
            # ── 1. 执行运动动作 → 更新 _current_speed ────────
            self._apply_motion(motion_idx)

            # ── 2. 执行任务动作 ──────────────────────────────
            if task_idx == 0:
                # COOL 动作
                dt = self.cfg.t_cool_step
                self._advance_time(dt)
                t_jump = 0.0
            else:
                # 打击动作
                slot_idx = task_idx - 1
                target = self._window_slots[slot_idx]

                if target is not None and target.alive:
                    # 计算跳转时间
                    dx = self._get_rel_x(target) - self._spot_x
                    dy = self._get_rel_y(target) - self._spot_y
                    dist = np.sqrt(dx**2 + dy**2)
                    self._total_spot_dist += dist
                    t_jump = max(dist / self.cfg.v_max, self.cfg.t_settle)

                    dt = t_jump + self.cfg.t_fire

                    # 更新光斑位置
                    self._spot_x = self._get_rel_x(target)
                    self._spot_y = self._get_rel_y(target)

                    # 推进时间
                    self._advance_time(dt)

                    # 温度更新: 打击升温
                    self._temp += self.cfg.q_fire

                    # 标记杂草已消灭
                    target.alive = False
                    hit_weeds.append(target)
                    self._destroyed_count += 1
                else:
                    # 空槽位 / 非存活 → COOL fallback
                    dt = self.cfg.t_cool_step
                    self._advance_time(dt)
                    t_jump = 0.0

        # ── 检测错过的杂草 ────────────────────────────────────
        missed_weeds = self._collect_missed_weeds()

        # ── 更新窗口 ─────────────────────────────────────────
        overflow_missed = self._update_window()
        missed_weeds.extend(overflow_missed)
        self._missed_count += len(missed_weeds)
        self._missed_weight_sum += sum(w.weight for w in missed_weeds)

        # ── 计算奖励 ─────────────────────────────────────────
        reward, raw_reward = self._compute_reward(
            hit_weeds, missed_weeds, task_idx,
            t_jump if task_idx != 0 else 0.0,
            dt,
        )

        # ── 无效动作惩罚 → 叠加到 raw_reward ────────────────
        if is_invalid:
            raw_reward -= self.cfg.invalid_action_penalty

        # ── 终止条件 ─────────────────────────────────────────
        terminated = False
        truncated = False

        # 过热终止
        if self._temp >= self.cfg.t_max:
            terminated = True
            raw_reward = -self.cfg.overheat_penalty
            if is_invalid:
                raw_reward -= self.cfg.invalid_action_penalty

        # 所有杂草处理完毕
        if not terminated and self._all_weeds_done():
            terminated = True

        # 机器人走完全程且无剩余未处理杂草
        if not terminated and self._robot_y >= self.cfg.road_length:
            if not self._has_active_weeds_in_window() and not self._has_pending_weeds():
                terminated = True

        # 时间预算截断
        if not terminated and self._total_time >= self.cfg.time_budget:
            truncated = True

        # 最大步数截断
        if not terminated and not truncated and self._step_count >= self.cfg.max_steps:
            truncated = True

        # ── 提前终止时，将所有未处理存活杂草计入 missed + 终局惩罚 ──
        if terminated or truncated:
            remaining = [w for w in self._all_weeds if w.alive]
            if remaining:
                self._missed_count += len(remaining)
                self._missed_weight_sum += sum(w.weight for w in remaining)

                # 终局时剩余存活杂草也应进入奖励，避免"拖到截断再漏草"漏洞
                remaining_penalty = sum(
                    self.cfg.miss_penalty_coeff * self._miss_value_weight(w.weight)
                    for w in remaining
                )
                raw_reward -= remaining_penalty

                for w in remaining:
                    w.alive = False

        # ── 统一裁剪 (所有路径只裁剪一次) ────────────────────
        reward = float(np.clip(
            raw_reward / self.cfg.reward_scale,
            self.cfg.reward_clip_low,
            self.cfg.reward_clip_high,
        ))

        obs = self._build_obs()
        info = self._build_info()
        info["action_masks"] = self.action_masks()

        return obs, float(reward), terminated, truncated, info

    # ══════════════════════════════════════════════════════════
    # action_masks  (flat mask, 供 mask_wrapper 转成 Tianshou obs["mask"])
    # ══════════════════════════════════════════════════════════
    def action_masks(self) -> np.ndarray:
        """
        返回 flat 动作掩码, shape=(action_dim,)
        = outer(motion_mask_3, task_mask_17).ravel()
        """
        motion_mask = self._motion_mask()
        task_mask = self._task_mask()
        flat_mask = np.outer(motion_mask, task_mask).ravel().astype(np.int8)
        return flat_mask

    # ══════════════════════════════════════════════════════════
    # 内部方法
    # ══════════════════════════════════════════════════════════

    def _decode_action(self, flat_action: int) -> Tuple[int, int]:
        """解码 flat action → (motion_idx, task_idx)"""
        task_dim = self.cfg.task_dim
        motion_idx = flat_action // task_dim
        task_idx = flat_action % task_dim
        return motion_idx, task_idx

    def _apply_motion(self, motion_idx: int):
        """应用运动动作, 更新 _current_speed"""
        if motion_idx == MOTION_ACCEL:
            self._current_speed = min(
                self._current_speed + self.cfg.delta_v, self.cfg.v_max_robot
            )
        elif motion_idx == MOTION_KEEP:
            pass  # 不变
        elif motion_idx == MOTION_DECEL:
            self._current_speed = max(
                self._current_speed - self.cfg.delta_v, self.cfg.v_min_robot
            )

    def _motion_mask(self) -> np.ndarray:
        """
        运动动作掩码 (3,):
          - ACCEL: 禁止当 v >= v_max_robot
          - KEEP:  始终可用
          - DECEL: 禁止当 v <= v_min_robot
        """
        mask = np.ones(self.cfg.motion_dim, dtype=np.int8)
        v = self._current_speed

        # ACCEL: 已在上限
        if v >= self.cfg.v_max_robot:
            mask[MOTION_ACCEL] = 0

        # DECEL: 已在下限
        if v <= self.cfg.v_min_robot:
            mask[MOTION_DECEL] = 0

        return mask

    def _task_mask(self) -> np.ndarray:
        """
        任务动作掩码 (task_dim,), 即原 17 维掩码逻辑。
        mask[0] = 1 : COOL 始终可选
        mask[k] = 1 : 槽位 k-1 有存活且在窗口内的杂草
        """
        mask = np.zeros(self.cfg.task_dim, dtype=np.int8)
        mask[0] = 1  # COOL 始终可用

        for i, weed in enumerate(self._window_slots):
            if weed is not None and weed.alive and self._is_in_window(weed):
                t_after = self._calc_t_after(weed)
                if t_after < self.cfg.t_max:
                    mask[i + 1] = 1

        return mask

    def _advance_time(self, dt: float):
        """推进时间: 使用 _current_speed 更新机器人位置、冷却激光器"""
        self._total_time += dt
        self._robot_y += self._current_speed * dt

        # 累积热积分 (梯形法: 冷却前后的 T-T_amb 面积)
        t_before = self._temp

        # 自然冷却 (不低于环境温度)
        self._temp = max(
            self._temp - self.cfg.q_cool * dt,
            self.cfg.t_ambient
        )

        self._thermal_integral += 0.5 * dt * (
            max(t_before - self.cfg.t_ambient, 0.0)
            + max(self._temp - self.cfg.t_ambient, 0.0)
        )

    def _get_rel_x(self, weed: Weed) -> float:
        """获取杂草在机器人坐标系的 x 坐标"""
        return weed.world_x

    def _get_rel_y(self, weed: Weed) -> float:
        """获取杂草在机器人坐标系的 y 坐标"""
        return weed.world_y - self._robot_y

    def _is_in_window(self, weed: Weed) -> bool:
        """判断杂草是否在扫描窗口内"""
        rel_x = self._get_rel_x(weed)
        rel_y = self._get_rel_y(weed)
        return (abs(rel_x) <= self.cfg.scan_range and
                abs(rel_y) <= self.cfg.scan_range)

    def _update_window(self) -> List[Weed]:
        """更新窗口内的杂草槽位。返回因槽位满而错过的杂草列表。"""
        overflow_missed: List[Weed] = []

        # 1. 清除已消灭或已离开窗口的杂草
        for i in range(self.cfg.n_max):
            weed = self._window_slots[i]
            if weed is not None:
                if not weed.alive or not self._is_in_window(weed):
                    self._window_slots[i] = None

        # 2. 检查新进入窗口的杂草
        while self._next_weed_idx < len(self._all_weeds):
            weed = self._all_weeds[self._next_weed_idx]
            rel_y = self._get_rel_y(weed)

            # 杂草尚未到达窗口前方
            if rel_y > self.cfg.scan_range:
                break

            # 杂草已经过了窗口后方
            if rel_y < -self.cfg.scan_range:
                if weed.alive:
                    weed.alive = False
                    overflow_missed.append(weed)
                self._next_weed_idx += 1
                continue

            # 杂草在窗口内且存活, 尝试放入空槽位
            if weed.alive and not self._is_already_in_slot(weed):
                empty_slot = self._find_empty_slot()
                if empty_slot is not None:
                    self._window_slots[empty_slot] = weed
                    weed.in_window = True
                else:
                    break

            self._next_weed_idx += 1

        return overflow_missed

    def _is_already_in_slot(self, weed: Weed) -> bool:
        """检查杂草是否已在槽位中"""
        return any(w is weed for w in self._window_slots if w is not None)

    def _find_empty_slot(self) -> Optional[int]:
        """找到第一个空槽位"""
        for i, w in enumerate(self._window_slots):
            if w is None:
                return i
        return None

    def _collect_missed_weeds(self) -> List[Weed]:
        """收集刚离开窗口且未被消灭的杂草"""
        missed = []
        for i in range(self.cfg.n_max):
            weed = self._window_slots[i]
            if weed is not None and weed.alive and not self._is_in_window(weed):
                missed.append(weed)
                weed.alive = False
        return missed

    def _all_weeds_done(self) -> bool:
        """检查是否所有杂草都已处理(消灭或错过)"""
        return all(not w.alive for w in self._all_weeds)

    def _has_active_weeds_in_window(self) -> bool:
        """窗口内是否还有存活杂草"""
        return any(
            w is not None and w.alive
            for w in self._window_slots
        )

    def _has_pending_weeds(self) -> bool:
        """是否还有未进入过窗口的存活杂草"""
        return any(
            w.alive
            for w in self._all_weeds[self._next_weed_idx:]
        )

    def _calc_t_after(self, weed: Weed) -> float:
        """计算打击某杂草后的激光器温度"""
        dx = self._get_rel_x(weed) - self._spot_x
        dy = self._get_rel_y(weed) - self._spot_y
        dist = np.sqrt(dx**2 + dy**2)
        t_jump = max(dist / self.cfg.v_max, self.cfg.t_settle)
        dt_total = t_jump + self.cfg.t_fire

        temp_after = max(self._temp - self.cfg.q_cool * dt_total, self.cfg.t_ambient)
        temp_after += self.cfg.q_fire
        return temp_after

    def _normalize_weight(self, w: float) -> float:
        """权重归一化: clip(log(1+w) / log(1+w_max), 0, 1)"""
        w_max = self.cfg.weight_max
        return np.clip(
            np.log(1 + w) / np.log(1 + w_max),
            0.0, 1.0
        )

    def _value_weight(self, w: float) -> float:
        """向后兼容: 默认返回命中奖励使用的价值权重"""
        return self._hit_value_weight(w)

    def _hit_value_weight(self, w: float) -> float:
        """命中奖励的价值权重"""
        return 1 + self.cfg.hit_weight_bonus * self._normalize_weight(w)

    def _miss_value_weight(self, w: float) -> float:
        """漏草惩罚的价值权重，可独立于命中奖励调节"""
        return 1 + self.cfg.miss_weight_bonus * self._normalize_weight(w)

    def _compute_lookahead_density(self) -> float:
        """计算前方 2×scan_range 内的杂草密度 (归一化到 0~1)"""
        count = 0
        lookahead = 2 * self.cfg.scan_range
        for w in self._all_weeds[self._next_weed_idx:]:
            rel_y = self._get_rel_y(w)
            if rel_y > lookahead:
                break
            if w.alive and rel_y >= -self.cfg.scan_range:
                count += 1
        return min(count / self.cfg.n_max, 1.0)

    def _compute_reward(
        self,
        hit_weeds: List[Weed],
        missed_weeds: List[Weed],
        task_action: int,
        t_jump: float,
        dt: float,
    ) -> Tuple[float, float]:
        """
        计算多分量奖励。

        Returns:
            (clipped_reward, raw_reward)
        """
        # ── 任务奖励 ──────────────────────────────────────────
        r_task = 0.0
        for w in hit_weeds:
            r_task += self._hit_value_weight(w.weight)
        for w in missed_weeds:
            r_task -= self.cfg.miss_penalty_coeff * self._miss_value_weight(w.weight)

        # ── 命中奖励 (速度加权版) ─────────────────────────────
        # 设计取舍: dt 在本环境中与 chassis 速度无关 (COOL=t_cool_step, STRIKE=t_jump+t_fire),
        # 因此 lambda_time*dt 不直接耦合 chassis 速度. 我们用 v_factor 在 hit reward 上
        # 显式挂一层速度权重: 慢速命中只值 v_hit_floor (~0.37x), 快速命中值 1.0x.
        # 这是单一显式通道, 与旧版 r_task/(dt+dt_ref) 区别:
        #   旧: 耦合 dt (随 action type 变, 不直接对应底盘速度)
        #   新: 耦合 chassis speed (我们真正约束的量)
        # 设 v_hit_floor=1.0 即退化为纯 hit_gain * r_task, 用于消融.
        # 历史依据: run_20260409_152647 (无加权) 与 run_20260409_160218 (lambda_time=10)
        # 都塌缩到 v_min, 证明无 v_factor 时低速攻击 hit-rate 优化策略稳定存在.
        v_norm = self._current_speed / self.cfg.v_max_robot
        v_factor = self.cfg.v_hit_floor + (1.0 - self.cfg.v_hit_floor) * v_norm
        r_rate = self.cfg.hit_gain * r_task * v_factor

        # ── 温度过热惩罚 ─────────────────────────────────────
        r_heat_risk = 0.0
        if self._temp > self.cfg.t_warn:
            g = np.clip(
                (self._temp - self.cfg.t_warn) / (self.cfg.t_max - self.cfg.t_warn),
                0.0, 1.0
            )
            r_heat_risk = -self.cfg.heat_risk_coeff * g ** 2

        # ── 时间代价 (运动控制) ───────────────────────────────
        r_time_cost = -self.cfg.lambda_time * dt

        # ── 剩余活草存量惩罚 (轻量 shaping) ───────────────────
        remaining_value = sum(
            self._miss_value_weight(w.weight) for w in self._all_weeds if w.alive
        )
        remaining_ratio = remaining_value / max(self._total_miss_value_sum, 1e-6)
        r_backlog = -self.cfg.lambda_backlog * remaining_ratio

        # ── 进度奖励 (运动控制: 走得越远越好) ───────────────
        r_progress = (
            self.cfg.lambda_progress
            * (self._current_speed * dt)
            / self.cfg.road_length
        )

        # ── 总奖励 ───────────────────────────────────────────
        r_raw = (
            r_rate
            + r_heat_risk
            + r_time_cost
            + r_backlog
            + r_progress
        )

        # ── 裁剪 ─────────────────────────────────────────────
        r_clipped = np.clip(
            r_raw / self.cfg.reward_scale,
            self.cfg.reward_clip_low,
            self.cfg.reward_clip_high,
        )

        return float(r_clipped), float(r_raw)

    def _build_obs(self) -> np.ndarray:
        """
        构建观测向量:
            [agent_obs(7)] + [weed_obs(N_MAX*7)] + [action_mask(51)]
        """
        obs = np.zeros(self.cfg.total_obs_dim, dtype=np.float32)

        # ── 智能体观测 (7维) ──────────────────────────────────
        t_margin = self.cfg.t_max - self._temp

        obs[0] = self._spot_x / self.cfg.scan_range
        obs[1] = self._spot_y / self.cfg.scan_range
        obs[2] = self._temp / self.cfg.t_max
        obs[3] = t_margin / self.cfg.t_max
        obs[4] = self._current_speed / self.cfg.v_max_robot
        obs[5] = np.clip(self._current_speed / self.cfg.v_default, 0.0, 2.0)
        obs[6] = self._compute_lookahead_density()

        # ── 杂草观测 ─────────────────────────────────────────
        offset = self.cfg.agent_obs_dim
        v_safe = max(self._current_speed, self.cfg.v_eps)

        for i in range(self.cfg.n_max):
            base = offset + i * self.cfg.weed_obs_dim
            weed = self._window_slots[i]
            if weed is not None and weed.alive:
                rel_x = self._get_rel_x(weed)
                rel_y = self._get_rel_y(weed)
                dist = np.sqrt(
                    (rel_x - self._spot_x)**2 + (rel_y - self._spot_y)**2
                )
                # τ 用 v_safe 保护除零
                tau = (rel_y - (-self.cfg.scan_range)) / v_safe
                t_jump = max(dist / self.cfg.v_max, self.cfg.t_settle)
                t_after = self._calc_t_after(weed)

                obs[base + 0] = rel_x / self.cfg.scan_range
                obs[base + 1] = rel_y / self.cfg.scan_range
                obs[base + 2] = dist / (2 * self.cfg.scan_range)
                obs[base + 3] = tau / (2 * self.cfg.scan_range / v_safe)
                obs[base + 4] = t_jump / 0.1
                obs[base + 5] = t_after / self.cfg.t_max
                obs[base + 6] = self._normalize_weight(weed.weight)

        # ── 动作掩码 (嵌入观测) ──────────────────────────────
        mask_offset = offset + self.cfg.n_max * self.cfg.weed_obs_dim
        mask = self.action_masks()
        obs[mask_offset: mask_offset + self.cfg.action_dim] = mask.astype(np.float32)

        return obs

    def _build_info(self) -> Dict[str, Any]:
        """构建 info 字典"""
        return {
            "step": self._step_count,
            "total_time": self._total_time,
            "robot_y": self._robot_y,
            "temperature": self._temp,
            "destroyed": self._destroyed_count,
            "missed": self._missed_count,
            "total_weeds": self._total_weed_count,
            "hit_rate": (
                self._destroyed_count / max(self._total_weed_count, 1)
            ),
            "total_spot_dist": self._total_spot_dist,
            "missed_weight_sum": self._missed_weight_sum,
            "total_weight_sum": self._total_weight_sum,
            "current_speed": self._current_speed,
            "invalid_actions": self._invalid_action_count,
            "thermal_integral": self._thermal_integral,
        }
