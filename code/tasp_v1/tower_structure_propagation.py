"""以高度连续性和已有截面约束同一批距离候选。"""
import numpy as np


def structure_scores(z, component, components, distance, gap, horizontal, section, radius, cfg):
    """分量表按 ID 索引。缺失的截面只留作分组证据，保持 DH 判定。"""
    assert np.all((component >= 0) & (component < len(components)))
    assert all(row["component"] == i and row["kind"] == "tower" for i, row in enumerate(components))
    lower = np.array([r["z_min"] for r in components])[component]
    upper = np.array([r["z_max"] for r in components])[component]
    above = z > upper
    below = z < lower
    vertical = np.where(below, -1, np.where(above, 1, 0)).astype(np.int8)

    # DH 的分数表示首次满足距离与高度约束时所需的尺度倍数。
    assert np.all(np.isfinite(gap) & (gap >= 0))
    dh = np.maximum(distance, gap / (radius * cfg["height_gap_fraction_of_distance"]))
    suitable = np.array([r["points"] >= cfg["structure_min_points"]
                         and r["occupied_layers"] >= cfg["structure_min_occupied_layers"]
                         for r in components], dtype=bool)[component]
    axis = np.array([r["axis_valid"] for r in components], dtype=bool)[component]
    section_known = np.isfinite(section)
    check = suitable & section_known & np.isfinite(horizontal)
    section_ok = section <= cfg["section_margin_m"]
    horizontal_ok = horizontal <= radius * cfg["horizontal_multiplier_of_component_radius"]
    # 截面来自实测分层范围，轴拟合状态仅记录，供分组检查使用。
    dhs = np.where(check & ~(section_ok & horizontal_ok), np.inf, dh)
    return dict(dh=dh, dhs=dhs, vertical=vertical, section_known=section_known, structure_suitable=suitable,
                section_applied=check, axis_valid=axis, section_pass=check & section_ok,
                horizontal_pass=check & horizontal_ok)
