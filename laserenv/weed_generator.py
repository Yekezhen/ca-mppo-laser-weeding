"""
杂草生成模块 —— 三类混合分布
==========================================
按指定比例混合三种分布类型，模拟真实田间杂草场景：
  - 稀疏（均匀随机）: 孤立杂草
  - 簇状（泊松簇过程）: 杂草丛
  - 密集带（条状区域）: 成片杂草带
"""
import numpy as np
from dataclasses import dataclass
from typing import List

from .config import EnvConfig


@dataclass
class Weed:
    """单株杂草数据"""
    world_x: float      # 世界坐标 x
    world_y: float      # 世界坐标 y (沿前进方向)
    weight: float        # 杂草权重 (由簇大小决定)
    alive: bool = True   # 是否存活
    in_window: bool = False  # 是否在扫描窗口内


def _too_close(x: float, y: float, existing: List[Weed], min_dist: float) -> bool:
    """检查新杂草是否与已有杂草距离过近"""
    for w in existing:
        if (w.world_x - x) ** 2 + (w.world_y - y) ** 2 < min_dist ** 2:
            return True
    return False


def _try_place(
    x: float, y: float,
    existing: List[Weed],
    weight: float,
    cfg: EnvConfig,
    rng: np.random.Generator,
    max_retries: int = 15,
) -> Weed:
    """
    尝试放置杂草，若距离过近则微调位置重试。
    总是返回一株杂草（极端情况允许稍近）。
    """
    wx = np.clip(x, -cfg.scan_range, cfg.scan_range)
    wy = np.clip(y, 0.0, cfg.road_length)

    if not _too_close(wx, wy, existing, cfg.min_weed_spacing):
        return Weed(world_x=float(wx), world_y=float(wy), weight=float(weight))

    for _ in range(max_retries):
        jx = wx + rng.normal(0, cfg.min_weed_spacing * 2)
        jy = wy + rng.normal(0, cfg.min_weed_spacing * 2)
        jx = np.clip(jx, -cfg.scan_range, cfg.scan_range)
        jy = np.clip(jy, 0.0, cfg.road_length)
        if not _too_close(jx, jy, existing, cfg.min_weed_spacing):
            return Weed(world_x=float(jx), world_y=float(jy), weight=float(weight))

    return Weed(world_x=float(wx), world_y=float(wy), weight=float(weight))


# ═══════════════════════════════════════════════════════════════
# 三类分布生成器
# ═══════════════════════════════════════════════════════════════

def _gen_sparse(
    n: int, cfg: EnvConfig, rng: np.random.Generator, existing: List[Weed],
) -> List[Weed]:
    """
    稀疏（均匀）分布 —— 完全随机散落在整条路径上。
    权重偏低，模拟孤立生长的杂草。
    """
    weeds: List[Weed] = []
    for _ in range(n):
        x = rng.uniform(-cfg.scan_range, cfg.scan_range)
        y = rng.uniform(0.0, cfg.road_length)
        w = rng.uniform(cfg.weight_min, cfg.weight_min + 0.4 * (cfg.weight_max - cfg.weight_min))
        weed = _try_place(x, y, existing + weeds, float(w), cfg, rng)
        weeds.append(weed)
    return weeds


def _gen_clusters(
    n: int, cfg: EnvConfig, rng: np.random.Generator, existing: List[Weed],
) -> List[Weed]:
    """
    簇状（泊松簇）分布 —— 先生成簇中心（父过程），
    再在每个簇中心周围用高斯散布子杂草（子过程）。
    权重中高，模拟丛生杂草竞争旺盛。
    """
    num_clusters = rng.integers(cfg.num_clusters_min, cfg.num_clusters_max + 1)

    # 簇中心沿路径分段采样，避免簇间重叠
    margin = 0.3
    usable = cfg.road_length - 2 * margin
    seg = usable / num_clusters
    centers_y = [
        margin + i * seg + rng.uniform(0.15 * seg, 0.85 * seg)
        for i in range(num_clusters)
    ]
    centers_x = [
        rng.uniform(-cfg.scan_range * 0.85, cfg.scan_range * 0.85)
        for _ in range(num_clusters)
    ]

    # 每个簇的半径有 ±30% 随机缩放
    radii = [cfg.cluster_radius * rng.uniform(0.7, 1.3) for _ in range(num_clusters)]

    # 按 Dirichlet 分配杂草到各簇
    alloc = rng.dirichlet(np.ones(num_clusters)) * n
    alloc = np.maximum(alloc.astype(int), 1)
    diff = n - alloc.sum()
    if diff > 0:
        for _ in range(diff):
            alloc[rng.integers(num_clusters)] += 1
    elif diff < 0:
        for _ in range(-diff):
            cands = np.where(alloc > 1)[0]
            if len(cands) > 0:
                alloc[rng.choice(cands)] -= 1

    weeds: List[Weed] = []
    for ci in range(num_clusters):
        cx, cy, r = centers_x[ci], centers_y[ci], radii[ci]
        for _ in range(int(alloc[ci])):
            x = cx + rng.normal(0, r)
            y = cy + rng.normal(0, r)
            # 权重: 簇越大权重越高
            base = cfg.weight_min + (cfg.weight_max - cfg.weight_min) * 0.4
            w = np.clip(base + rng.normal(0, 1.5), cfg.weight_min, cfg.weight_max)
            weed = _try_place(x, y, existing + weeds, float(w), cfg, rng)
            weeds.append(weed)
    return weeds


def _gen_bands(
    n: int, cfg: EnvConfig, rng: np.random.Generator, existing: List[Weed],
) -> List[Weed]:
    """
    密集带（条状区域）分布 —— 在路径上随机放置 1~3 条横向密集带，
    带内杂草沿 y 方向紧密排列，模拟成片杂草区域。
    权重中高，模拟竞争激烈区域。
    """
    num_bands = rng.integers(cfg.num_bands_min, cfg.num_bands_max + 1)

    # 带中心沿路径分段放置
    margin = 0.5
    usable = cfg.road_length - 2 * margin
    seg = usable / num_bands
    band_centers_y = [
        margin + i * seg + rng.uniform(0.2 * seg, 0.8 * seg)
        for i in range(num_bands)
    ]

    # 分配杂草到各带
    alloc = rng.dirichlet(np.ones(num_bands)) * n
    alloc = np.maximum(alloc.astype(int), 2)
    diff = n - alloc.sum()
    if diff > 0:
        for _ in range(diff):
            alloc[rng.integers(num_bands)] += 1
    elif diff < 0:
        for _ in range(-diff):
            cands = np.where(alloc > 2)[0]
            if len(cands) > 0:
                alloc[rng.choice(cands)] -= 1

    weeds: List[Weed] = []
    half_len = cfg.band_length / 2.0
    half_w = cfg.scan_range * cfg.band_width_ratio

    for bi in range(num_bands):
        cy = band_centers_y[bi]
        for _ in range(int(alloc[bi])):
            # 带内均匀分布
            x = rng.uniform(-half_w, half_w)
            y = cy + rng.uniform(-half_len, half_len)
            w = np.clip(
                rng.uniform(cfg.weight_min + 0.3 * (cfg.weight_max - cfg.weight_min),
                            cfg.weight_max),
                cfg.weight_min, cfg.weight_max,
            )
            weed = _try_place(x, y, existing + weeds, float(w), cfg, rng)
            weeds.append(weed)
    return weeds


# ═══════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════

def generate_weeds(cfg: EnvConfig, rng: np.random.Generator = None) -> List[Weed]:
    """
    生成三类混合分布的杂草。

    分配逻辑:
        total_weeds × sparse_ratio  → 稀疏（均匀）
        total_weeds × cluster_ratio → 簇状（泊松簇）
        total_weeds × band_ratio    → 密集带（条状）

    Args:
        cfg: 环境配置
        rng: numpy 随机数生成器

    Returns:
        杂草列表, 按 world_y 排序
    """
    if rng is None:
        rng = np.random.default_rng()

    num_weeds = int(rng.integers(cfg.num_weeds_min, cfg.num_weeds_max + 1))

    # 按比例分配
    n_sparse = int(round(num_weeds * cfg.sparse_ratio))
    n_band = int(round(num_weeds * cfg.band_ratio))
    n_cluster = num_weeds - n_sparse - n_band  # 余数归给簇状

    all_weeds: List[Weed] = []

    # 1. 先放密集带 (最密集, 优先占位)
    if n_band > 0:
        all_weeds.extend(_gen_bands(n_band, cfg, rng, all_weeds))

    # 2. 再放簇状
    if n_cluster > 0:
        all_weeds.extend(_gen_clusters(n_cluster, cfg, rng, all_weeds))

    # 3. 最后放稀疏
    if n_sparse > 0:
        all_weeds.extend(_gen_sparse(n_sparse, cfg, rng, all_weeds))

    # 按 world_y 排序 (前方杂草先进入窗口)
    all_weeds.sort(key=lambda w: w.world_y)

    return all_weeds


if __name__ == "__main__":
    # 简单测试
    cfg = EnvConfig()
    rng = np.random.default_rng(seed=42)
    weeds = generate_weeds(cfg, rng)
    print(f"生成杂草数量: {len(weeds)}")
    for i, w in enumerate(weeds):
        print(f"  [{i:2d}] x={w.world_x:+.4f}  y={w.world_y:.4f}  w={w.weight:.2f}")

    # 统计 y 分布
    ys = [w.world_y for w in weeds]
    print(f"\n  y 范围: [{min(ys):.2f}, {max(ys):.2f}]")
    print(f"  y 均值: {np.mean(ys):.2f}, 标准差: {np.std(ys):.2f}")
