import argparse
import json
import os
import random

import numpy as np
import torch
import trimesh as tm
from plotly import graph_objects as go

import utils.visualize_plotly


def _str2bool(value):
    # 解析常见的布尔类型命令行输入
    if isinstance(value, bool):
        return value
    value = value.lower()
    if value in ("true", "1", "yes", "y"):
        return True
    if value in ("false", "0", "no", "n"):
        return False
    raise argparse.ArgumentTypeError("Expected a boolean value")


def _parse_package_map(value):
    # 解析 "name=path,name2=path2" 为字典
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


parser = argparse.ArgumentParser()
parser.add_argument("--batch_size", default=1024, type=int)
parser.add_argument("--n_contact", default=5, type=int)
parser.add_argument("--max_physics", default=10000, type=int)
parser.add_argument("--max_refine", default=1000, type=int)
parser.add_argument("--hand_model", default="mano", type=str)
parser.add_argument("--obj_model", default="sphere", type=str)
parser.add_argument("--obj_scale", default=1.0, type=float)
parser.add_argument("--langevin_probability", default=0.85, type=float)
parser.add_argument("--hprior_weight", default=1, type=float)
parser.add_argument("--noise_size", default=0.1, type=float)
parser.add_argument("--mano_path", default="data/mano", type=str)
parser.add_argument("--output_dir", default="synthesis", type=str)
parser.add_argument("--urdf_path", default="data/urdf_right_with_sensor/urdf_right_with_force_sensor.urdf", type=str)
parser.add_argument("--urdf_package_map", default="urdf_right_with_force_sensor=data/urdf_right_with_sensor", type=str)
parser.add_argument("--urdf_scale", default=1.0, type=float)
parser.add_argument("--urdf_init_z_offset", default=0.05, type=float)
parser.add_argument("--exclude_links_json", default="", type=str)
parser.add_argument("--pc_points_per_link", default=512, type=int)
parser.add_argument("--include_sensor_links", default=True, type=_str2bool)
parser.add_argument("--include_internal_links", default=False, type=_str2bool)
parser.add_argument("--pc_output_formats", default="npz,ply", type=str)
parser.add_argument("--pc_viz", default=True, type=_str2bool)
parser.add_argument("--pc_output_dir", default="synthesis/pc", type=str)
parser.add_argument("--penetration_reduce", default="max", type=str)
parser.add_argument("--penetration_weight", default=10.0, type=float)
parser.add_argument("--th_force_closure", default=0.5, type=float)
parser.add_argument("--th_penetration", default=0.02, type=float)
parser.add_argument("--th_surface_distance", default=0.02, type=float)
parser.add_argument("--log_interval", default=10, type=int)
args = parser.parse_args()

# set random seeds
np.seterr(all="raise")
random.seed(0)
np.random.seed(0)
torch.manual_seed(0)

from utils.HandModel import HandModel
from utils.Losses import FCLoss
from utils.ObjectModel import DeepSDFModel, SphereModel
from utils.PenetrationModel import PenetrationModel
from utils.PhysicsGuide import PhysicsGuide
from utils.URDFHandModel import URDFHandModel

# prepare models
if args.obj_model == "bottle":
    object_model = DeepSDFModel(
        predict_normal=False,
        state_dict_path="data/DeepSDF/2000.pth",
        code_path="data/DeepSDF/Reconstructions/2000/Codes/ShapeNetCore.v2/02876657",
        mesh_path="data/DeepSDF/Reconstructions/2000/Meshes/ShapeNetCore.v2/02876657",
    )
    object_code, object_idx = object_model.get_obj_code_random(args.batch_size)
elif args.obj_model == "sphere":
    object_model = SphereModel()
    # 球体半径（米），再乘以 obj_scale
    object_code = (torch.rand(args.batch_size, 1, device="cuda", dtype=torch.float) * 0.2 + 0.1) * args.obj_scale
else:
    raise NotImplementedError()

if args.hand_model == "urdf":
    # 基于 URDF 的手模型（网格采样 + 正向运动学）
    package_map = _parse_package_map(args.urdf_package_map)
    exclude_links = []
    if args.exclude_links_json:
        with open(args.exclude_links_json, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            exclude_links = data.get("links", [])
        elif isinstance(data, list):
            exclude_links = data
        else:
            raise ValueError("exclude_links_json 必须是 list 或包含 links 字段的 dict")
    hand_model = URDFHandModel(
        urdf_path=args.urdf_path,
        package_map=package_map,
        n_contact=args.n_contact,
        root_rot_mode="ortho6d",
        points_per_link=args.pc_points_per_link,
        include_sensor_links=args.include_sensor_links,
        include_internal_links=args.include_internal_links,
        scale=args.urdf_scale,
        penetration_reduce=args.penetration_reduce,
        exclude_link_names=exclude_links,
    )
else:
    # 基于 MANO 的手模型
    hand_model = HandModel(
        n_handcode=45,
        root_rot_mode="ortho6d",
        robust_rot=False,
        flat_hand_mean=False,
        mano_path=args.mano_path,
        n_contact=args.n_contact,
    )
    hand_model.penetration_reduce = args.penetration_reduce

fc_loss_model = FCLoss(object_model=object_model)
penetration_model = PenetrationModel(hand_model=hand_model, object_model=object_model)

physics_guide = PhysicsGuide(hand_model, object_model, penetration_model, fc_loss_model, args)

accept_history = []

# initialize hand code and contact points
# 初始化手势隐变量
z = torch.normal(
    0,
    1,
    [args.batch_size, hand_model.code_length],
    device="cuda",
    dtype=torch.float32,
    requires_grad=True,
)
if args.hand_model == "urdf":
    # 将手沿 +Z 方向偏移，避免一开始就完全在物体内部
    z = z.detach()
    if args.obj_model == "sphere":
        z[:, 2] = object_code[:, 0] + args.urdf_init_z_offset
    else:
        z[:, 2] = args.urdf_init_z_offset
    z.requires_grad_(True)
contact_point_indices = hand_model.sample_contact_indices(args.batch_size, args.n_contact)

# optimize hand pose and contact map using physics guidance
energy, grad, verbose_energy = physics_guide.initialize(object_code, z, contact_point_indices)
linear_independence, force_closure, surface_distance, penetration, z_norm, normal_alignment = verbose_energy
accept = (
    (force_closure < args.th_force_closure)
    * (penetration < args.th_penetration)
    * (surface_distance < args.th_surface_distance)
).float()
for physics_step in range(args.max_physics):
    energy, grad, z, contact_point_indices, verbose_energy = physics_guide.optimize(
        energy, grad, object_code, z, contact_point_indices, verbose_energy
    )
    linear_independence, force_closure, surface_distance, penetration, z_norm, normal_alignment = verbose_energy
    accept = (
        (force_closure < args.th_force_closure)
        * (penetration < args.th_penetration)
        * (surface_distance < args.th_surface_distance)
    ).float()
    _accept = accept.sum().detach().cpu().numpy()
    accept_history.append(_accept)
    if physics_step % args.log_interval == 0:
        # 打印能量项均值，便于诊断接受率问题
        lin = linear_independence.mean().item()
        fc = force_closure.mean().item()
        sd = surface_distance.mean().item()
        pen = penetration.mean().item()
        zn = z_norm.mean().item()
        na = normal_alignment.mean().item()
        print(
            f"optimize {physics_step} accept={_accept} "
            f"lin={lin:.4f} fc={fc:.4f} sd={sd:.4f} pen={pen:.4f} "
            f"z={zn:.4f} na={na:.4f}"
        )

for refinement_step in range(args.max_refine):
    energy, grad, z, contact_point_indices, verbose_energy = physics_guide.refine(
        energy, grad, object_code, z, contact_point_indices, verbose_energy
    )
    linear_independence, force_closure, surface_distance, penetration, z_norm, normal_alignment = verbose_energy
    accept = (
        (force_closure < args.th_force_closure)
        * (penetration < args.th_penetration)
        * (surface_distance < args.th_surface_distance)
    ).float()
    _accept = accept.sum().detach().cpu().numpy()
    accept_history.append(_accept)
    if refinement_step % args.log_interval == 0:
        # 精修阶段能量项日志
        lin = linear_independence.mean().item()
        fc = force_closure.mean().item()
        sd = surface_distance.mean().item()
        pen = penetration.mean().item()
        zn = z_norm.mean().item()
        na = normal_alignment.mean().item()
        print(
            f"refine {refinement_step} accept={_accept} "
            f"lin={lin:.4f} fc={fc:.4f} sd={sd:.4f} pen={pen:.4f} "
            f"z={zn:.4f} na={na:.4f}"
        )

out_dir = f"{args.output_dir}/{args.hand_model}-{args.obj_model}-{args.n_contact}-{args.batch_size}"
os.makedirs(out_dir, exist_ok=True)

pc_out_dir = f"{args.pc_output_dir}/{args.hand_model}-{args.obj_model}-{args.n_contact}-{args.batch_size}"
pc_formats = [f.strip().lower() for f in args.pc_output_formats.split(",") if f.strip()]
if args.hand_model == "urdf" and pc_formats:
    os.makedirs(pc_out_dir, exist_ok=True)

for a in torch.where(accept)[0]:
    a = int(a.detach().cpu().numpy())

    if args.hand_model == "urdf":
        # 导出 URDF 点云 + Plotly 可视化
        z_i = z[a : a + 1]
        hand_points = hand_model.get_vertices(z_i)[0].detach().cpu().numpy()
        hand_normals = hand_model.get_surface_normals(z=z_i)[0].detach().cpu().numpy()
        meta = hand_model.get_pointcloud_metadata()
        link_ids = meta["point_link_ids"]
        sensor_mask = meta["point_sensor_mask"]
        link_names = meta["link_names"]

        if "npz" in pc_formats:
            np.savez_compressed(
                os.path.join(pc_out_dir, f"pc-{a}.npz"),
                points=hand_points,
                normals=hand_normals,
                link_ids=link_ids,
                link_names=np.array(link_names, dtype=object),
                sensor_mask=sensor_mask,
            )
        if "ply" in pc_formats:
            colors = np.zeros([hand_points.shape[0], 3], dtype=np.uint8)
            colors[:] = np.array([255, 182, 193], dtype=np.uint8)
            colors[sensor_mask] = np.array([105, 105, 105], dtype=np.uint8)
            pc = tm.PointCloud(hand_points, colors=colors)
            pc.export(os.path.join(pc_out_dir, f"pc-{a}.ply"))

        traces = []
        if args.pc_viz:
            colors = np.zeros([hand_points.shape[0], 3], dtype=np.uint8)
            colors[:] = np.array([255, 182, 193], dtype=np.uint8)
            colors[sensor_mask] = np.array([105, 105, 105], dtype=np.uint8)
            traces.append(utils.visualize_plotly.plot_point_cloud(hand_points, colors=colors, size=2))
        if args.obj_model == "sphere":
            sphere = tm.primitives.Sphere(radius=object_code[a].detach().cpu().numpy())
            traces.append(utils.visualize_plotly.plot_obj(sphere))
        else:
            mesh = object_model.get_obj_mesh(object_idx[[a]].detach().cpu().numpy())
            traces.append(utils.visualize_plotly.plot_obj(mesh))
        if traces:
            fig = go.Figure(traces)
            fig.write_html(os.path.join(out_dir, f"fig-{a}.html"))
    else:
        hand_verts = physics_guide.hand_model.get_vertices(z)[a].detach().cpu().numpy()
        hand_faces = physics_guide.hand_model.faces
        if args.obj_model == "sphere":
            sphere = tm.primitives.Sphere(radius=object_code[a].detach().cpu().numpy())
            fig = go.Figure([utils.visualize_plotly.plot_hand(hand_verts, hand_faces), utils.visualize_plotly.plot_obj(sphere)])
        else:
            mesh = object_model.get_obj_mesh(object_idx[[a]].detach().cpu().numpy())
            fig = go.Figure([utils.visualize_plotly.plot_hand(hand_verts, hand_faces), utils.visualize_plotly.plot_obj(mesh)])
        fig.write_html(os.path.join(out_dir, f"fig-{a}.html"))
