import argparse
import os

import numpy as np
import torch
import trimesh as tm
from plotly import graph_objects as go

import utils.visualize_plotly
from utils.URDFHandModel import URDFHandModel


def _str2bool(value):
    # 解析布尔类型命令行输入
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value")


def _parse_package_map(value):
    # 解析 package:// 的映射 "name=path"
    mapping = {}
    if not value:
        return mapping
    for item in value.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise argparse.ArgumentTypeError("package map must be name=path pairs")
        name, path = item.split("=", 1)
        mapping[name.strip()] = path.strip()
    return mapping


def _make_identity_hand_code(code_length, root_rot_mode="ortho6d", device="cuda"):
    # 构建初始手势（零平移 + 单位旋转）
    z = torch.zeros([1, code_length], device=device, dtype=torch.float32)
    z[0, 0:3] = 0.0
    if root_rot_mode == "axisang":
        z[0, 3:6] = 0.0
    else:
        z[0, 3:9] = torch.tensor([1.0, 0.0, 0.0, 0.0, 1.0, 0.0], device=device)
    return z


parser = argparse.ArgumentParser()
parser.add_argument("--urdf_path", default="data/urdf_right_with_sensor/urdf_right_with_force_sensor.urdf", type=str)
parser.add_argument("--urdf_package_map", default="urdf_right_with_force_sensor=data/urdf_right_with_sensor", type=str)
parser.add_argument("--urdf_scale", default=1.0, type=float)
parser.add_argument("--pc_points_per_link", default=512, type=int)
parser.add_argument("--include_sensor_links", default=True, type=_str2bool)
parser.add_argument("--include_internal_links", default=False, type=_str2bool)
parser.add_argument("--pc_output_dir", default="synthesis/pc_debug", type=str)
parser.add_argument("--pc_output_formats", default="npz,ply", type=str)
parser.add_argument("--pc_viz", default=True, type=_str2bool)
args = parser.parse_args()

package_map = _parse_package_map(args.urdf_package_map)
hand_model = URDFHandModel(
    urdf_path=args.urdf_path,
    package_map=package_map,
    n_contact=5,
    root_rot_mode="ortho6d",
    points_per_link=args.pc_points_per_link,
    include_sensor_links=args.include_sensor_links,
    include_internal_links=args.include_internal_links,
    scale=args.urdf_scale,
)

os.makedirs(args.pc_output_dir, exist_ok=True)
pc_formats = [f.strip().lower() for f in args.pc_output_formats.split(",") if f.strip()]

z = _make_identity_hand_code(hand_model.code_length, root_rot_mode=hand_model.root_rot_mode, device=hand_model.device)
points = hand_model.get_vertices(z)[0].detach().cpu().numpy()
normals = hand_model.get_surface_normals(z=z)[0].detach().cpu().numpy()
meta = hand_model.get_pointcloud_metadata()
sensor_mask = meta["point_sensor_mask"]

if "npz" in pc_formats:
    np.savez_compressed(
        os.path.join(args.pc_output_dir, "hand_pc.npz"),
        points=points,
        normals=normals,
        link_ids=meta["point_link_ids"],
        link_names=np.array(meta["link_names"], dtype=object),
        sensor_mask=sensor_mask,
    )

if "ply" in pc_formats:
    colors = np.zeros([points.shape[0], 3], dtype=np.uint8)
    colors[:] = np.array([255, 182, 193], dtype=np.uint8)
    colors[sensor_mask] = np.array([105, 105, 105], dtype=np.uint8)
    pc = tm.PointCloud(points, colors=colors)
    pc.export(os.path.join(args.pc_output_dir, "hand_pc.ply"))

if args.pc_viz:
    colors = np.zeros([points.shape[0], 3], dtype=np.uint8)
    colors[:] = np.array([255, 182, 193], dtype=np.uint8)
    colors[sensor_mask] = np.array([105, 105, 105], dtype=np.uint8)
    fig = go.Figure([utils.visualize_plotly.plot_point_cloud(points, colors=colors, size=2)])
    fig.write_html(os.path.join(args.pc_output_dir, "hand_pc.html"))
