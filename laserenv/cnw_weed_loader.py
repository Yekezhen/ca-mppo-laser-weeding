"""
CropAndWeed 真实杂草分布加载器
================================
从 CropAndWeed 数据集的合成场景中加载真实杂草位置，
转换为 RL 环境可用的 List[Weed] 格式。

Usage:
    from cnw_weed_loader import load_cnw_weeds
    weeds, field_length = load_cnw_weeds("ave-0037", cfg, rng)
"""

import os
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np

from .config import EnvConfig
from .weed_generator import Weed
from .synthesize_field import (
    load_session_data,
    build_field_distribution,
    PATCH_W_M,
    PATCH_H_M,
)

_THIS_DIR = Path(__file__).resolve().parent
_CNW_DATA_DIR = _THIS_DIR / "cnw_data"


def _compute_density_weights(
    points: np.ndarray,
    weight_min: float,
    weight_max: float,
    radius: float = 0.10,
    saturation_count: int = 5,
) -> np.ndarray:
    """根据局部密度为每株杂草分配权重 (纯 numpy, 无 scipy 依赖)。

    在 radius 半径内的邻居数越多, 权重越高 (模拟竞争激烈区域)。

    Args:
        points: (N, 2) 杂草坐标
        weight_min: 最低权重
        weight_max: 最高权重
        radius: 邻域半径 (m)
        saturation_count: 邻居数达到此值时权重满额

    Returns:
        (N,) 权重数组
    """
    n = len(points)
    if n == 0:
        return np.array([], dtype=np.float64)
    if n == 1:
        return np.array([weight_min], dtype=np.float64)

    # 分块计算避免大 N 时内存爆炸 (每块 500 点)
    chunk_size = 500
    neighbor_counts = np.zeros(n, dtype=np.float64)
    for i in range(0, n, chunk_size):
        chunk = points[i:i + chunk_size]  # (C, 2)
        # 计算 chunk 中每个点到所有点的距离
        diff = chunk[:, np.newaxis, :] - points[np.newaxis, :, :]  # (C, N, 2)
        dists = np.sqrt(np.sum(diff ** 2, axis=2))  # (C, N)
        # 统计 radius 内的邻居数 (含自身, 所以减 1)
        counts = np.sum(dists <= radius, axis=1).astype(np.float64) - 1.0
        neighbor_counts[i:i + chunk_size] = counts

    # 归一化: 0 邻居 → weight_min, saturation_count 邻居 → weight_max
    ratio = np.clip(neighbor_counts / saturation_count, 0.0, 1.0)
    weights = weight_min + (weight_max - weight_min) * ratio
    return weights


def _resolve_bbox_dir(cnw_bbox_dir: str) -> str:
    """解析 bbox CSV 目录路径。

    优先级:
      1. 显式参数 cnw_bbox_dir (来自 CLI / YAML)
      2. 环境变量 CNW_BBOX_DIR
      3. 空字符串 (调用方会按 os.path.isdir 判断并给出清晰错误)
    """
    if cnw_bbox_dir:
        return cnw_bbox_dir
    return os.environ.get("CNW_BBOX_DIR", "")


def load_cnw_weeds(
    session: str,
    cfg: EnvConfig,
    rng: Optional[np.random.Generator] = None,
    bbox_dir: Optional[str] = None,
) -> Tuple[List[Weed], float]:
    """从 CropAndWeed 数据集加载指定 session 的真实杂草分布。

    Args:
        session: session 名称, e.g. "ave-0037"
        cfg: 环境配置 (使用 scan_range, road_length, weight_min/max)
        rng: numpy 随机数生成器 (用于截取片段时的随机起点)
        bbox_dir: bbox CSV 目录, None 则自动推断

    Returns:
        (weeds, actual_road_length):
            weeds: 按 world_y 排序的杂草列表, 坐标已适配环境
            actual_road_length: 实际使用的路径长度 (m)

    Raises:
        ValueError: 如果 session 不存在或无杂草数据
    """
    if rng is None:
        rng = np.random.default_rng()

    bbox_dir_resolved = _resolve_bbox_dir(bbox_dir or cfg.cnw_bbox_dir)

    if not os.path.isdir(bbox_dir_resolved):
        raise ValueError(
            f"[cnw_weed_loader] bbox 目录不存在: {bbox_dir_resolved!r}\n"
            f"请通过以下任一方式指向本地的 bboxes/CropAndWeed 目录:\n"
            f"  - CLI 参数 --cnw-bbox-dir /path/to/bboxes/CropAndWeed\n"
            f"  - YAML env_config.cnw_bbox_dir\n"
            f"  - 环境变量 CNW_BBOX_DIR"
        )

    # ── 1. 加载原始数据 ──────────────────────────────────────
    all_image_ids, annotations = load_session_data(session, bbox_dir_resolved)
    if not all_image_ids:
        raise ValueError(
            f"[cnw_weed_loader] 未找到 session '{session}' 的标注文件"
        )

    points, _weights, metadata = build_field_distribution(
        all_image_ids, annotations, return_metadata=True
    )

    if len(points) == 0:
        raise ValueError(
            f"[cnw_weed_loader] session '{session}' 无杂草标注数据"
        )

    field_height = metadata["total_field_height"]
    field_width = metadata["field_width"]  # ≈ 0.79m

    # ── 2. x 坐标居中 ───────────────────────────────────────
    # CnW: x ∈ [0, 0.79] → 居中到 [-0.395, 0.395]
    x_centered = points[:, 0] - field_width / 2.0
    y_raw = points[:, 1]

    # 裁剪 x 到 scan_range 范围
    x_clipped = np.clip(x_centered, -cfg.scan_range, cfg.scan_range)

    # ── 3. y 坐标: 截取或全场景 (含空片段重采样) ────────────────
    actual_road_length = cfg.road_length
    max_retries = 20  # 最多重试次数, 避免无限循环

    if field_height > cfg.road_length:
        # 场景比 road_length 长 → 随机截取片段, 确保截到有草区域
        x_sel = np.array([], dtype=np.float64)
        y_sel = np.array([], dtype=np.float64)

        for _attempt in range(max_retries):
            y_start = rng.uniform(0, field_height - cfg.road_length)
            y_end = y_start + cfg.road_length

            seg_mask = (y_raw >= y_start) & (y_raw < y_end)
            if seg_mask.any():
                x_sel = x_clipped[seg_mask]
                y_sel = y_raw[seg_mask] - y_start  # 归零
                break

        if len(x_sel) == 0:
            # 重采样耗尽仍无草 → 回退到全场景
            actual_road_length = field_height
            x_sel = x_clipped
            y_sel = y_raw
    else:
        # 场景比 road_length 短 → 使用全场景
        actual_road_length = field_height
        x_sel = x_clipped
        y_sel = y_raw

    # ── 4. 权重赋值 (基于局部密度) ───────────────────────────
    selected_points = np.column_stack([x_sel, y_sel])
    weights = _compute_density_weights(
        selected_points,
        weight_min=cfg.weight_min,
        weight_max=cfg.weight_max,
        radius=0.10,
        saturation_count=5,
    )

    # ── 5. 构建 Weed 列表 ────────────────────────────────────
    weeds: List[Weed] = []
    for i in range(len(x_sel)):
        weeds.append(Weed(
            world_x=float(x_sel[i]),
            world_y=float(y_sel[i]),
            weight=float(weights[i]),
        ))

    # 按 world_y 排序 (前方杂草先进入窗口)
    weeds.sort(key=lambda w: w.world_y)

    return weeds, actual_road_length


# ── 密度等级常量 (CnW 敏感性分析) ────────────────────────────
DENSITY_RANGES = {
    "low":    (10, 30),
    "medium": (30, 55),
    "high":   (55, 90),
}


def scan_session_densities(bbox_dir: str = None) -> dict:
    """扫描所有 session，返回 {session_name: weed_count} 映射。

    仅加载元数据级别信息（不构建完整 Weed 列表），速度较快。

    Args:
        bbox_dir: bbox CSV 目录, None 则自动推断

    Returns:
        dict: {session_name: weed_count}, 如 {"ave-0035": 42, ...}
    """
    bbox_dir_resolved = _resolve_bbox_dir(bbox_dir or "")
    if not os.path.isdir(bbox_dir_resolved):
        return {}

    from .synthesize_field import list_sessions, load_session_data, build_field_distribution

    sessions = list_sessions(bbox_dir_resolved)
    result = {}
    for session_name in sorted(sessions.keys()):
        all_image_ids, annotations = load_session_data(session_name, bbox_dir_resolved)
        if not all_image_ids:
            continue
        points, _weights = build_field_distribution(all_image_ids, annotations)
        result[session_name] = len(points)

    return result


def classify_sessions_by_density(bbox_dir: str = None) -> dict:
    """按杂草数量将 session 分为低/中/高密度三组。

    密度范围:
        low:    10–30 株
        medium: 30–55 株
        high:   55–90 株

    Args:
        bbox_dir: bbox CSV 目录, None 则自动推断

    Returns:
        dict: {"low": [(name, count), ...], "medium": [...], "high": [...]}
    """
    densities = scan_session_densities(bbox_dir)
    groups: dict = {level: [] for level in DENSITY_RANGES}

    for session_name, count in densities.items():
        for level, (lo, hi) in DENSITY_RANGES.items():
            if lo <= count <= hi:
                groups[level].append((session_name, count))
                break
        # 不在任何范围内的 session 被跳过（杂草数 < 10 或 > 90）

    # 每组内按杂草数排序
    for level in groups:
        groups[level].sort(key=lambda x: x[1])

    return groups


def list_available_sessions(bbox_dir: str = None) -> List[str]:
    """列出所有可用的 CnW session。

    Args:
        bbox_dir: bbox CSV 目录, None 则自动推断

    Returns:
        session 名称列表, 如 ["ave-0035", "ave-0037", ...]
    """
    bbox_dir_resolved = _resolve_bbox_dir(bbox_dir or "")

    if not os.path.isdir(bbox_dir_resolved):
        return []

    from .synthesize_field import list_sessions
    sessions = list_sessions(bbox_dir_resolved)
    return sorted(sessions.keys())


def load_density_sessions(density: str) -> List[str]:
    """从 cropandweed/{density}.txt 读取预分类的 session 列表。

    文件每行格式: ``    session_name      NN weeds``

    Args:
        density: "low" | "medium" | "high"

    Returns:
        session 名称列表, 如 ["ave-0083", "ave-0197", ...]

    Raises:
        FileNotFoundError: 如果对应 txt 文件不存在
    """
    txt_path = _CNW_DATA_DIR / f"{density}.txt"
    if not txt_path.is_file():
        raise FileNotFoundError(
            f"[cnw_weed_loader] 密度文件不存在: {txt_path}"
        )
    sessions: List[str] = []
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # 取第一个 token 作为 session 名称
            session_name = line.split()[0]
            sessions.append(session_name)
    return sessions


# ── 命令行测试入口 ───────────────────────────────────────────
if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="CnW 杂草加载器测试")
    parser.add_argument("--session", type=str, default="ave-0037",
                        help="session 名称")
    parser.add_argument("--list", action="store_true",
                        help="列出所有可用 session")
    args = parser.parse_args()

    if args.list:
        sessions = list_available_sessions()
        print(f"可用 session ({len(sessions)} 个):")
        for s in sessions:
            print(f"  {s}")
        sys.exit(0)

    cfg = EnvConfig()
    rng = np.random.default_rng(seed=42)

    print(f"[INFO] 加载 session: {args.session}")
    weeds, road_len = load_cnw_weeds(args.session, cfg, rng)

    print(f"[INFO] 杂草数量: {len(weeds)}")
    print(f"[INFO] 实际路径长度: {road_len:.2f}m")

    if weeds:
        xs = [w.world_x for w in weeds]
        ys = [w.world_y for w in weeds]
        ws = [w.weight for w in weeds]
        print(f"[INFO] x 范围: [{min(xs):.4f}, {max(xs):.4f}]")
        print(f"[INFO] y 范围: [{min(ys):.4f}, {max(ys):.4f}]")
        print(f"[INFO] weight 范围: [{min(ws):.2f}, {max(ws):.2f}]")
        print(f"[INFO] weight 均值: {np.mean(ws):.2f}")

        print(f"\n前 10 株杂草:")
        for i, w in enumerate(weeds[:10]):
            print(f"  [{i:2d}] x={w.world_x:+.4f}  y={w.world_y:.4f}  w={w.weight:.2f}")
