"""
CropAndWeed 田间杂草分布合成与可视化工具

从 CropAndWeed 数据集的 bbox CSV 标注中提取杂草中心点 (Stem X, Stem Y),
将像素坐标映射到米制物理坐标, 按 session 将多张图 patch 沿 y 方向拼接,
构建真实田间杂草分布的合成场景并可视化。

Usage:
    python synthesize_field.py --list                               # 列出所有可用 session
    python synthesize_field.py --session ave-0035                   # 合成并弹窗显示
    python synthesize_field.py --session ave-0035 --output fig.png  # 保存到文件
"""

import argparse
import csv
import os
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# --- 物理参数 ---
PATCH_W_M = 0.79   # 单张图宽度 (米)
PATCH_H_M = 0.53   # 单张图高度 (米)
IMG_W_PX = 1920     # 图像宽度 (像素)
IMG_H_PX = 1088     # 图像高度 (像素)
PX_TO_M_X = PATCH_W_M / IMG_W_PX
PX_TO_M_Y = PATCH_H_M / IMG_H_PX

# --- CropOrWeed2 Label 映射 (Weed-only) ---
WEED_LABELS = {
    31, 48, 62, 65, 68, 69, 74, 75, 81, 84, 86, 32, 29, 33, 37, 49,
    30, 44, 66, 87, 89, 91, 61, 79, 34, 41, 52, 35, 36, 78, 38, 39,
    71, 72, 88, 42, 45, 70, 47, 51, 54, 58, 60, 80, 83, 96, 22, 63,
    85, 56, 57, 64, 77, 50, 59, 67, 76
}


def is_weed(raw_label: int) -> bool:
    """判断原始 label 是否为杂草。"""
    return raw_label in WEED_LABELS


def parse_filename(filename: str):
    """解析文件名, 提取 prefix, session, image_id。

    Args:
        filename: e.g. 'ave-0035-0008.csv'

    Returns:
        (prefix, session_str, image_id) or None
    """
    m = re.match(r'^(ave|vwg)-(\d{4})-(\d{4})\.csv$', filename)
    if m:
        prefix = m.group(1)
        session_str = f"{prefix}-{m.group(2)}"
        image_id = int(m.group(3))
        return prefix, session_str, image_id
    return None


def list_sessions(bbox_dir: str) -> dict:
    """列出所有可用 session 及其图片数量和 image_id 范围。

    Returns:
        {session_str: {'count': N, 'min_id': min, 'max_id': max, 'ids': [...]}}
    """
    sessions = defaultdict(lambda: {"count": 0, "ids": []})

    for fname in sorted(os.listdir(bbox_dir)):
        parsed = parse_filename(fname)
        if parsed is None:
            continue
        _, session_str, image_id = parsed
        sessions[session_str]["count"] += 1
        sessions[session_str]["ids"].append(image_id)

    # 计算统计信息
    for info in sessions.values():
        ids = sorted(info["ids"])
        info["ids"] = ids
        info["min_id"] = ids[0]
        info["max_id"] = ids[-1]
        gaps = [ids[i+1] - ids[i] for i in range(len(ids)-1)]
        info["max_gap"] = max(gaps) if gaps else 0
        info["has_gaps"] = any(g > 1 for g in gaps)

    return dict(sessions)


def load_session_data(session_filter: str, bbox_dir: str):
    """加载指定 session 的所有文件, 包含空标注的 patch。

    Args:
        session_filter: e.g. 'ave-0035'
        bbox_dir: bbox CSV 目录路径

    Returns:
        all_image_ids: set of all image_ids belonging to this session
        annotations: dict {image_id: [(stem_x_px, stem_y_px, weight), ...]} (weed only)
            weight 由 bbox 面积 (x2-x1)*(y2-y1) 计算
    """
    all_image_ids = set()
    annotations = defaultdict(list)

    for fname in sorted(os.listdir(bbox_dir)):
        parsed = parse_filename(fname)
        if parsed is None:
            continue

        _, session_str, image_id = parsed
        if session_str != session_filter:
            continue

        # 记录这个 image_id 存在 (即使 CSV 为空)
        all_image_ids.add(image_id)

        filepath = os.path.join(bbox_dir, fname)
        with open(filepath, 'r') as f:
            reader = csv.reader(f)
            for row in reader:
                row = [x.strip() for x in row]
                if len(row) < 7 or not row[0]:
                    continue
                try:
                    x1 = int(row[0])
                    y1 = int(row[1])
                    x2 = int(row[2])
                    y2 = int(row[3])
                    raw_label = int(row[4])
                    stem_x = int(row[5])
                    stem_y = int(row[6])
                except (ValueError, IndexError):
                    continue

                if is_weed(raw_label):
                    # 权重 = bbox 面积 (像素²)
                    bbox_area = max((x2 - x1) * (y2 - y1), 1)
                    annotations[image_id].append((stem_x, stem_y, bbox_area))

    return all_image_ids, dict(annotations)


def build_field_distribution(all_image_ids, annotations, return_metadata=False):
    """将像素坐标转换为物理坐标 (米), 构建田间分布。

    坐标系: x 向右, y 向上 (物理田间坐标)。
    最小 image_id 在底部 (y=0 附近), 最大 image_id 在顶部。
    使用 image_id 计算 y 偏移, 保留跳号产生的间距。

    Args:
        all_image_ids: set of all image_ids (包含空标注的 patch)
        annotations: {image_id: [(stem_x_px, stem_y_px, weight), ...]}
        return_metadata: 是否返回额外元数据

    Returns:
        points: np.ndarray of shape (N, 2) — [x_m, y_m]
        weights: np.ndarray of shape (N,) — 每株杂草的权重 (bbox 面积)
        metadata: dict (if return_metadata=True)
    """
    if not all_image_ids:
        if return_metadata:
            return np.empty((0, 2)), np.empty((0,)), {}
        return np.empty((0, 2)), np.empty((0,))

    sorted_ids = sorted(all_image_ids)
    min_id = sorted_ids[0]
    max_id = sorted_ids[-1]
    total_field_height = (max_id - min_id + 1) * PATCH_H_M

    points = []
    weights = []
    patch_boundaries = []

    for img_id in sorted_ids:
        # 最小 id 在底部: y_offset 从 0 开始递增
        y_offset = (img_id - min_id) * PATCH_H_M
        patch_y_bottom = y_offset
        patch_boundaries.append({
            "image_id": img_id,
            "y_bottom": patch_y_bottom,
            "y_top": patch_y_bottom + PATCH_H_M,
        })

        if img_id not in annotations:
            continue

        for stem_x_px, stem_y_px, w in annotations[img_id]:
            x_m = stem_x_px * PX_TO_M_X
            # 图像 y 向下 -> 物理 y 向上: patch 内翻转
            y_m = y_offset + (PATCH_H_M - stem_y_px * PX_TO_M_Y)
            points.append([x_m, y_m])
            weights.append(w)

    points = np.array(points) if points else np.empty((0, 2))
    weights = np.array(weights, dtype=float) if weights else np.empty((0,))

    if return_metadata:
        metadata = {
            "min_id": min_id,
            "max_id": max_id,
            "total_field_height": total_field_height,
            "field_width": PATCH_W_M,
            "num_patches": len(sorted_ids),
            "num_slots": max_id - min_id + 1,
            "patch_boundaries": patch_boundaries,
        }
        return points, weights, metadata

    return points, weights


def visualize_field(points: np.ndarray, weights: np.ndarray,
                    metadata: dict, session_name: str,
                    output_path: str = None, dark_bg: bool = True):
    """可视化田间杂草分布。

    Args:
        points: (N, 2) array [x_m, y_m]
        weights: (N,) array — 每株杂草的权重 (bbox 面积)
        metadata: build_field_distribution 返回的元数据
        session_name: session 名称
        output_path: 保存路径, None 则弹窗显示
    """
    field_h = metadata["total_field_height"]
    field_w = metadata["field_width"]

    # --- 图幅设置 ---
    aspect = field_h / field_w if field_w > 0 else 1
    fig_w = 10
    fig_h = max(6, min(fig_w * aspect * 0.6, 40))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))

    # --- 深色背景设置 ---
    if dark_bg:
        _bg = '#1e1e2e'
        _text = '#e0e0e0'
        _boundary = '#555555'
        _label = '#aaaaaa'
        fig.patch.set_facecolor(_bg)
        ax.set_facecolor(_bg)
        ax.tick_params(colors=_text)
        for spine in ax.spines.values():
            spine.set_edgecolor('#444444')
    else:
        _text = 'black'
        _boundary = '#dddddd'
        _label = '#999999'

    # --- 绘制 patch 边界虚线 ---
    for pb in metadata["patch_boundaries"]:
        ax.axhline(y=pb["y_bottom"], color=_boundary, linestyle="--", linewidth=0.5)
        ax.axhline(y=pb["y_top"], color=_boundary, linestyle="--", linewidth=0.5)
        ax.text(field_w + 0.01, (pb["y_bottom"] + pb["y_top"]) / 2,
                f"#{pb['image_id']:04d}", fontsize=6, va="center",
                color=_label, family="monospace")

    # --- 绘制散点 (weed only, 大小按权重缩放) ---
    n_weeds = len(points)
    if n_weeds > 0:
        # 将 bbox 面积线性映射到散点大小 [S_MIN, S_MAX]
        S_MIN, S_MAX = 80, 400
        w_min, w_max = weights.min(), weights.max()
        if w_max > w_min:
            sizes = S_MIN + (weights - w_min) / (w_max - w_min) * (S_MAX - S_MIN)
        else:
            sizes = np.full_like(weights, (S_MIN + S_MAX) / 2)

        ax.scatter(
            points[:, 0], points[:, 1],
            c="#e74c3c",
            marker="o",
            s=sizes,
            alpha=0.7,
            label=f"Weed ({n_weeds})",
            edgecolors="none",
            zorder=3,
        )

    # --- 田间边界 ---
    ax.set_xlim(-0.02, field_w + 0.08)
    ax.set_ylim(-0.02, field_h + 0.02)
    ax.set_xlabel("x (m)", fontsize=10, color=_text)
    ax.set_ylabel("y (m) — travel direction →", fontsize=10, color=_text)
    ax.set_aspect("equal")

    # --- 标题和统计 ---
    title = (
        f"Weed Distribution: {session_name}\n"
        f"Patches: {metadata['num_patches']}/{metadata['num_slots']} slots | "
        f"Field: {field_w:.2f}m × {field_h:.2f}m | "
        f"Weeds: {n_weeds}"
    )
    ax.set_title(title, fontsize=10, pad=12, color=_text)
    if n_weeds > 0 and metadata["num_patches"] > 1:
        leg = ax.legend(loc="upper left", fontsize=8, framealpha=0.9)
        if dark_bg:
            leg.get_frame().set_facecolor("#2a2a3e")
            for t in leg.get_texts():
                t.set_color(_text)
    ax.grid(True, alpha=0.15, color=_boundary)

    plt.tight_layout()
    if output_path:
        out_dir = os.path.dirname(output_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight",
                    facecolor=fig.get_facecolor(), edgecolor="none")
        print(f"[OK] 可视化已保存到: {output_path}")
    else:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="CropAndWeed 田间杂草分布合成与可视化")
    parser.add_argument("--list", action="store_true",
                        help="列出所有可用 session")
    parser.add_argument("--session", type=str, default=None,
                        help="指定要合成的 session, e.g. ave-0035")
    parser.add_argument("--output", type=str, default=None,
                        help="输出图片路径 (不指定则弹窗显示)")
    parser.add_argument("--bbox-dir", type=str, default=None,
                        help="bbox CSV 目录 (默认: data/bboxes/CropAndWeed)")
    parser.add_argument("--patch", type=str, default=None,
                        help="导出单个 patch, e.g. ave-0035-0006")
    parser.add_argument("--no-dark", action="store_true",
                        help="使用白色背景 (默认深色)")

    args = parser.parse_args()

    # 自动推断 bbox 目录
    script_dir = Path(__file__).parent
    if args.bbox_dir:
        bbox_dir = args.bbox_dir
    else:
        bbox_dir = str(script_dir / "data" / "bboxes" / "CropAndWeed")

    if not os.path.isdir(bbox_dir):
        print(f"[ERROR] bbox 目录不存在: {bbox_dir}")
        sys.exit(1)

    # --list: 列出所有 session
    if args.list:
        sessions = list_sessions(bbox_dir)
        print(f"\n{'Session':<15} {'Images':>6} {'ID Range':>12} {'Gaps':>5} {'MaxGap':>7}")
        print("-" * 50)
        for name in sorted(sessions.keys()):
            info = sessions[name]
            gap_flag = "YES" if info["has_gaps"] else ""
            id_range = f"{info['min_id']:04d}-{info['max_id']:04d}"
            print(f"{name:<15} {info['count']:>6} {id_range:>12} {gap_flag:>5} {info['max_gap']:>7}")
        print(f"\nTotal: {len(sessions)} sessions")
        return

    # --session: 合成指定 session
    if args.session is None:
        parser.print_help()
        return

    session_name = args.session
    print(f"[INFO] 加载 session: {session_name}")

    all_image_ids, annotations = load_session_data(session_name, bbox_dir)
    if not all_image_ids:
        print(f"[ERROR] 未找到 session '{session_name}' 的标注文件")
        sys.exit(1)

    sorted_ids = sorted(all_image_ids)
    total_weeds = sum(len(v) for v in annotations.values())
    annotated_patches = len(annotations)
    print(f"[INFO] 找到 {len(all_image_ids)} 个图片 ({annotated_patches} 含杂草), "
          f"{total_weeds} 个杂草标注")
    print(f"[INFO] Image ID 范围: {sorted_ids[0]:04d} - {sorted_ids[-1]:04d}")

    # 检测跳号
    gaps = [(sorted_ids[i+1], sorted_ids[i+1] - sorted_ids[i])
            for i in range(len(sorted_ids)-1)
            if sorted_ids[i+1] - sorted_ids[i] > 1]
    if gaps:
        print(f"[INFO] 检测到 {len(gaps)} 处跳号:")
        for gid, gdist in gaps[:5]:
            print(f"       → ID {gid:04d} (间距 {gdist})")
        if len(gaps) > 5:
            print(f"       ... 还有 {len(gaps)-5} 处")

    points, weights, metadata = build_field_distribution(
        all_image_ids, annotations, return_metadata=True)
    print(f"[INFO] 合成场景: {metadata['field_width']:.2f}m × "
          f"{metadata['total_field_height']:.2f}m")
    print(f"[INFO] 杂草总数: {len(points)}")

    # 坐标范围验证
    if len(points) > 0:
        print(f"[INFO] 坐标范围: x=[{points[:,0].min():.4f}, {points[:,0].max():.4f}]m, "
              f"y=[{points[:,1].min():.4f}, {points[:,1].max():.4f}]m")
        print(f"[INFO] 权重范围: [{weights.min():.0f}, {weights.max():.0f}] px²")

    # --- --patch: 导出单个 patch ---
    if args.patch:
        patch_parsed = parse_filename(args.patch + '.csv')
        if patch_parsed is None:
            print(f"[ERROR] 无法解析 patch 名称: {args.patch}")
            sys.exit(1)
        _, patch_session, patch_img_id = patch_parsed
        if patch_session != session_name:
            print(f"[WARN] --patch session ({patch_session}) != --session ({session_name})")
        if patch_img_id not in all_image_ids:
            print(f"[ERROR] Image ID {patch_img_id:04d} 不在 session {session_name} 中")
            sys.exit(1)
        single_ids = {patch_img_id}
        single_ann = {patch_img_id: annotations[patch_img_id]} if patch_img_id in annotations else {}
        p, w, m = build_field_distribution(single_ids, single_ann, return_metadata=True)
        print(f"[INFO] 单 patch {args.patch}: {len(p)} 个杂草")
        out = args.output or f"{args.patch}.png"
        visualize_field(p, w, m, args.patch, out, dark_bg=not args.no_dark)
        return

    visualize_field(points, weights, metadata, session_name, args.output,
                    dark_bg=not args.no_dark)


if __name__ == "__main__":
    main()
