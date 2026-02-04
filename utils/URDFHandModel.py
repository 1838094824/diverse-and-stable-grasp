import math
import os

import numpy as np
import torch
import torch.nn.functional as F
import trimesh as tm

from .urdf_parser import parse_urdf


def _rpy_to_matrix(rpy):
    # rpy 转旋转矩阵
    roll, pitch, yaw = rpy
    cr = math.cos(roll)
    sr = math.sin(roll)
    cp = math.cos(pitch)
    sp = math.sin(pitch)
    cy = math.cos(yaw)
    sy = math.sin(yaw)

    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float32)
    return rz @ ry @ rx


def _make_transform(origin_xyz, origin_rpy):
    # 根据 xyz + rpy 构造 4x4 变换矩阵
    rot = _rpy_to_matrix(origin_rpy)
    transform = np.eye(4, dtype=np.float32)
    transform[:3, :3] = rot
    transform[:3, 3] = np.array(origin_xyz, dtype=np.float32)
    return transform


def _rot6d_to_matrix(x):
    # 6D 旋转表示转 3x3 矩阵（Zhou 等）
    a1 = x[:, 0:3]
    a2 = x[:, 3:6]
    b1 = F.normalize(a1, dim=1)
    b2 = a2 - (b1 * a2).sum(dim=1, keepdim=True) * b1
    b2 = F.normalize(b2, dim=1)
    b3 = torch.cross(b1, b2, dim=1)
    return torch.stack([b1, b2, b3], dim=-1)


def _axis_angle_to_matrix(axis, angle):
    # 固定轴 + 角度批量的 Rodrigues 公式
    axis = axis / (torch.norm(axis) + 1e-8)
    ax, ay, az = axis[0], axis[1], axis[2]
    zeros = torch.tensor(0.0, device=angle.device, dtype=angle.dtype)
    K = torch.stack(
        [
            torch.stack([zeros, -az, ay]),
            torch.stack([az, zeros, -ax]),
            torch.stack([-ay, ax, zeros]),
        ],
        dim=0,
    )
    outer = axis.view(3, 1) * axis.view(1, 3)
    eye = torch.eye(3, device=angle.device, dtype=angle.dtype).unsqueeze(0)
    cos = torch.cos(angle).view(-1, 1, 1)
    sin = torch.sin(angle).view(-1, 1, 1)
    return cos * eye + (1.0 - cos) * outer + sin * K


def _axis_angle_vec_to_matrix(vec):
    # 轴角向量（批量）转旋转矩阵
    angle = torch.norm(vec, dim=1, keepdim=True).clamp(min=1e-8)
    axis = vec / angle
    angle = angle.squeeze(-1)
    ax = axis[:, 0]
    ay = axis[:, 1]
    az = axis[:, 2]
    zeros = torch.zeros_like(ax)
    K = torch.stack(
        [
            torch.stack([zeros, -az, ay], dim=1),
            torch.stack([az, zeros, -ax], dim=1),
            torch.stack([-ay, ax, zeros], dim=1),
        ],
        dim=1,
    )
    outer = axis.unsqueeze(2) * axis.unsqueeze(1)
    eye = torch.eye(3, device=vec.device, dtype=vec.dtype).unsqueeze(0)
    cos = torch.cos(angle).view(-1, 1, 1)
    sin = torch.sin(angle).view(-1, 1, 1)
    return cos * eye + (1.0 - cos) * outer + sin * K


def _allocate_counts(total, areas):
    # 按网格表面积分配采样点数
    if len(areas) == 1:
        return [total]
    areas = np.array(areas, dtype=np.float64)
    if areas.sum() <= 0:
        base = total // len(areas)
        counts = [base] * len(areas)
        counts[0] += total - sum(counts)
        return counts
    raw = areas / areas.sum() * total
    counts = np.floor(raw).astype(np.int64)
    remainder = int(total - counts.sum())
    if remainder > 0:
        frac = raw - counts
        for idx in np.argsort(-frac)[:remainder]:
            counts[idx] += 1
    return counts.tolist()


class URDFHandModel:
    def __init__(
        self,
        urdf_path,
        package_map=None,
        n_contact=5,
        root_rot_mode="ortho6d",
        points_per_link=512,
        include_sensor_links=True,
        include_internal_links=False,
        internal_link_names=None,
        sensor_keyword="force_sensor",
        scale=1.0,
        penetration_reduce="max",
        exclude_link_names=None,
    ):
        if package_map is None:
            package_map = {}
        if internal_link_names is None:
            internal_link_names = []
        if exclude_link_names is None:
            exclude_link_names = []

        self.device = torch.device("cuda")
        self.n_contact = n_contact
        self.scale = scale
        self.root_rot_mode = root_rot_mode
        self.points_per_link = points_per_link
        self.include_sensor_links = include_sensor_links
        self.include_internal_links = include_internal_links
        self.internal_link_names = set(internal_link_names)
        self.exclude_link_names = set(exclude_link_names)
        self.sensor_keyword = sensor_keyword
        self.penetration_reduce = penetration_reduce

        self.urdf = parse_urdf(urdf_path, package_map=package_map)
        self.links = self.urdf["links"]
        self.joints = self.urdf["joints"]

        self._build_kinematics()
        self._build_point_clouds()

    def _build_kinematics(self):
        # 构建关节拓扑与自由度顺序
        child_links = {j["child"] for j in self.joints.values()}
        root_link = None
        for j in self.joints.values():
            if j["parent"] == "world":
                root_link = j["child"]
                break
        if root_link is None:
            for link_name in self.links.keys():
                if link_name not in child_links:
                    root_link = link_name
                    break
        if root_link is None:
            raise ValueError("Failed to determine root link")

        self.root_link = root_link

        self.parent_to_children = {}
        self.child_to_joint = {}
        for j in self.joints.values():
            self.child_to_joint[j["child"]] = j["name"]
            self.parent_to_children.setdefault(j["parent"], []).append(j["child"])

        self.joint_order = []
        queue = [self.root_link]
        while queue:
            parent = queue.pop(0)
            for child in self.parent_to_children.get(parent, []):
                joint_name = self.child_to_joint[child]
                self.joint_order.append(joint_name)
                queue.append(child)

        self.dof_joint_names = []
        self.dof_index = {}
        for joint_name in self.joint_order:
            j = self.joints[joint_name]
            if j["type"] in ("revolute", "continuous") and j["mimic"] is None:
                self.dof_index[joint_name] = len(self.dof_joint_names)
                self.dof_joint_names.append(joint_name)

        if self.root_rot_mode == "axisang":
            self.code_length = 3 + 3 + len(self.dof_joint_names)
        else:
            self.code_length = 3 + 6 + len(self.dof_joint_names)

    def _is_sensor_link(self, link_name):
        # 基于关键字的传感器 link 判断
        return self.sensor_keyword in link_name

    def _include_link(self, link_name):
        # 根据传感器/内部 link 规则过滤
        if link_name in self.exclude_link_names:
            return False
        if (not self.include_internal_links) and (link_name in self.internal_link_names):
            return False
        if (not self.include_sensor_links) and self._is_sensor_link(link_name):
            return False
        return True

    def _load_meshes_for_link(self, link_desc):
        # 加载 collision 网格（无则用 visual），并应用原点与缩放
        geoms = link_desc["collisions"] if link_desc["collisions"] else link_desc["visuals"]
        meshes = []
        for geom in geoms:
            if geom["type"] == "mesh":
                mesh = tm.load(geom["filename"], force="mesh")
                scale = geom.get("scale", [1.0, 1.0, 1.0])
                if mesh.is_empty:
                    continue
                if not np.allclose(scale, [1.0, 1.0, 1.0]):
                    mesh.apply_scale(scale)
                if self.scale != 1.0:
                    mesh.apply_scale(self.scale)
            elif geom["type"] == "box":
                size = np.array(geom["size"], dtype=np.float32) * self.scale
                mesh = tm.creation.box(extents=size)
            elif geom["type"] == "sphere":
                mesh = tm.creation.icosphere(subdivisions=3, radius=geom["radius"] * self.scale)
            elif geom["type"] == "cylinder":
                mesh = tm.creation.cylinder(
                    radius=geom["radius"] * self.scale, height=geom["length"] * self.scale
                )
            else:
                continue

            scaled_origin = [v * self.scale for v in geom["origin_xyz"]]
            transform = _make_transform(scaled_origin, geom["origin_rpy"])
            mesh.apply_transform(transform)
            meshes.append(mesh)
        return meshes

    def _build_point_clouds(self):
        # 逐 link 采样点云并缓存元数据
        self.link_names = []
        self.link_sensor_flags = []
        self.link_point_counts = []
        self.link_points_local = []
        self.link_normals_local = []

        for link_name, link_desc in self.links.items():
            if link_name == "world":
                continue
            if not self._include_link(link_name):
                continue
            meshes = self._load_meshes_for_link(link_desc)
            if not meshes:
                continue

            areas = [mesh.area for mesh in meshes]
            counts = _allocate_counts(self.points_per_link, areas)
            points_list = []
            normals_list = []
            for mesh, count in zip(meshes, counts):
                if count <= 0:
                    continue
                points, face_idx = tm.sample.sample_surface(mesh, count)
                normals = mesh.face_normals[face_idx]
                points_list.append(points)
                normals_list.append(normals)

            if not points_list:
                continue

            points = np.concatenate(points_list, axis=0).astype(np.float32)
            normals = np.concatenate(normals_list, axis=0).astype(np.float32)

            self.link_names.append(link_name)
            self.link_sensor_flags.append(self._is_sensor_link(link_name))
            self.link_point_counts.append(points.shape[0])
            self.link_points_local.append(torch.from_numpy(points).to(self.device))
            self.link_normals_local.append(torch.from_numpy(normals).to(self.device))

        self.num_links = len(self.link_names)
        self.num_points = int(np.sum(self.link_point_counts))

        link_ids = []
        sensor_mask = []
        link_offsets = []
        offset = 0
        for link_id, count in enumerate(self.link_point_counts):
            link_offsets.append(offset)
            link_ids.append(np.full([count], link_id, dtype=np.int32))
            sensor_mask.append(np.full([count], self.link_sensor_flags[link_id], dtype=bool))
            offset += count
        self.link_offsets = link_offsets
        self.point_link_ids = np.concatenate(link_ids, axis=0) if link_ids else np.zeros([0], dtype=np.int32)
        self.point_sensor_mask = np.concatenate(sensor_mask, axis=0) if sensor_mask else np.zeros([0], dtype=bool)
        # 点到 link 的索引映射（GPU 侧）
        self.point_link_ids_t = torch.from_numpy(self.point_link_ids).to(self.device, dtype=torch.long)
        self.link_offsets_t = torch.tensor(self.link_offsets, device=self.device, dtype=torch.long)
        self.link_counts_t = torch.tensor(self.link_point_counts, device=self.device, dtype=torch.long)

        self.contact_candidate_indices = torch.arange(self.num_points, device=self.device, dtype=torch.long)

        # 按手指/掌部分组（基于 link 名称）
        self._build_contact_groups()

        # 缓存关节的原点变换与轴
        self.joint_origin_R = {}
        self.joint_origin_t = {}
        self.joint_axis = {}
        for joint_name in self.joint_order:
            j = self.joints[joint_name]
            self.joint_origin_R[joint_name] = torch.from_numpy(_rpy_to_matrix(j["origin_rpy"])).to(self.device)
            scaled_origin = [v * self.scale for v in j["origin_xyz"]]
            self.joint_origin_t[joint_name] = torch.tensor(scaled_origin, device=self.device, dtype=torch.float32)
            axis = torch.tensor(j["axis"], device=self.device, dtype=torch.float32)
            self.joint_axis[joint_name] = axis / (torch.norm(axis) + 1e-8)

    def prior(self, z):
        # URDF 模型不使用手势先验
        return torch.zeros([z.shape[0]], device=z.device, dtype=z.dtype)

    def sample_contact_indices(self, batch_size, n_contact):
        # 每个接触点来自不同分组（尽量不重复）
        if self.num_groups == 0:
            return torch.zeros([batch_size, n_contact], device=self.device, dtype=torch.long)
        if n_contact <= self.num_groups:
            group_ids = torch.stack(
                [torch.randperm(self.num_groups, device=self.device)[:n_contact] for _ in range(batch_size)], dim=0
            )
        else:
            # 接触点数超过分组数量时，允许重复
            group_ids = torch.randint(0, self.num_groups, [batch_size, n_contact], device=self.device)
        return self._sample_points_from_groups(group_ids)

    def sample_contact_updates(self, contact_point_indices):
        # 更新时尽量选择当前未覆盖的分组
        batch_size = contact_point_indices.shape[0]
        if self.num_groups == 0:
            return torch.zeros([batch_size], device=self.device, dtype=torch.long)
        current_groups = self.point_group_ids_t[contact_point_indices]
        if contact_point_indices.shape[1] >= self.num_groups:
            group_ids = torch.randint(0, self.num_groups, [batch_size], device=self.device)
        else:
            group_ids = torch.randint(0, self.num_groups, [batch_size], device=self.device)
            for _ in range(5):
                conflict = (group_ids.unsqueeze(1) == current_groups).any(1)
                if not conflict.any():
                    break
                group_ids[conflict] = torch.randint(0, self.num_groups, [conflict.sum()], device=self.device)
        return self._sample_points_from_groups(group_ids)

    def _build_contact_groups(self):
        # 依据 link 名称自动分组
        group_rules = [
            ("thumb", ["thumb"]),
            ("index", ["index"]),
            ("middle", ["middle"]),
            ("ring", ["ring"]),
            ("little", ["little", "pinky"]),
            ("palm", ["palm", "base", "hand"]),
        ]
        group_names = []
        group_link_ids = {}
        for link_id, name in enumerate(self.link_names):
            group = "other"
            lower = name.lower()
            for g, keys in group_rules:
                if any(k in lower for k in keys):
                    group = g
                    break
            if group not in group_link_ids:
                group_names.append(group)
                group_link_ids[group] = []
            group_link_ids[group].append(link_id)

        self.group_names = group_names
        self.group_link_ids = group_link_ids
        self.num_groups = len(self.group_names)

        # 点索引到组的映射
        point_group_ids = np.zeros([self.num_points], dtype=np.int32)
        group_point_indices = []
        for gid, gname in enumerate(self.group_names):
            link_ids = self.group_link_ids[gname]
            idx_list = []
            for link_id in link_ids:
                start = self.link_offsets[link_id]
                count = self.link_point_counts[link_id]
                idx_list.append(np.arange(start, start + count, dtype=np.int32))
            if idx_list:
                indices = np.concatenate(idx_list, axis=0)
            else:
                indices = np.zeros([0], dtype=np.int32)
            point_group_ids[indices] = gid
            group_point_indices.append(torch.from_numpy(indices).to(self.device, dtype=torch.long))
        self.point_group_ids = point_group_ids
        self.point_group_ids_t = torch.from_numpy(point_group_ids).to(self.device, dtype=torch.long)
        self.group_point_indices = group_point_indices

    def _sample_points_from_groups(self, group_ids):
        # 从给定的分组 ID 采样点
        flat = group_ids.reshape(-1)
        out = torch.empty_like(flat)
        unique_groups = torch.unique(flat)
        for g in unique_groups.tolist():
            g = int(g)
            mask = flat == g
            idx = mask.nonzero(as_tuple=False).squeeze(1)
            pool = self.group_point_indices[g]
            if pool.numel() == 0:
                out[idx] = 0
            else:
                rand = torch.randint(0, pool.shape[0], [idx.shape[0]], device=self.device)
                out[idx] = pool[rand]
        return out.reshape(group_ids.shape)

    def _get_joint_angle(self, z, joint_name, cache):
        # 计算关节角度（含 mimic 与关节限位）
        if joint_name in cache:
            return cache[joint_name]
        j = self.joints[joint_name]
        if j["type"] not in ("revolute", "continuous"):
            angle = torch.zeros([z.shape[0]], device=z.device, dtype=z.dtype)
        elif j["mimic"] is not None:
            ref = j["mimic"]["joint"]
            ref_angle = self._get_joint_angle(z, ref, cache)
            angle = ref_angle * j["mimic"]["multiplier"] + j["mimic"]["offset"]
        else:
            dof_idx = self.dof_index[joint_name]
            if self.root_rot_mode == "axisang":
                offset = 6
            else:
                offset = 9
            raw = z[:, offset + dof_idx]
            lower = j["limit_lower"]
            upper = j["limit_upper"]
            angle = lower + (torch.tanh(raw) + 1.0) * 0.5 * (upper - lower)
        cache[joint_name] = angle
        return angle

    def _forward_kinematics(self, z):
        # 正向运动学计算各 link 变换
        trans = z[:, 0:3]
        if self.root_rot_mode == "axisang":
            root_rot = z[:, 3:6]
            R_root = _axis_angle_vec_to_matrix(root_rot)
        else:
            root_rot6d = z[:, 3:9]
            R_root = _rot6d_to_matrix(root_rot6d)

        R_world = {self.root_link: R_root}
        t_world = {self.root_link: trans}

        angle_cache = {}
        for joint_name in self.joint_order:
            j = self.joints[joint_name]
            parent = j["parent"]
            child = j["child"]
            R_parent = R_world[parent]
            t_parent = t_world[parent]

            R_origin = self.joint_origin_R[joint_name]
            t_origin = self.joint_origin_t[joint_name]

            if j["type"] in ("revolute", "continuous"):
                angle = self._get_joint_angle(z, joint_name, angle_cache)
                R_axis = _axis_angle_to_matrix(self.joint_axis[joint_name], angle)
            else:
                R_axis = torch.eye(3, device=z.device, dtype=z.dtype).unsqueeze(0).repeat(z.shape[0], 1, 1)

            R_child = torch.matmul(torch.matmul(R_parent, R_origin), R_axis)
            t_child = t_parent + torch.matmul(R_parent, t_origin.view(3, 1)).squeeze(-1)
            R_world[child] = R_child
            t_world[child] = t_child

        return R_world, t_world

    def get_vertices(self, hand_code):
        # 返回世界坐标系下的拼接点云
        R_world, t_world = self._forward_kinematics(hand_code)
        points_world = []
        for link_name, points_local in zip(self.link_names, self.link_points_local):
            R = R_world.get(link_name)
            t = t_world.get(link_name)
            if R is None or t is None:
                continue
            pts = torch.einsum("bij,pj->bpi", R, points_local) + t.unsqueeze(1)
            points_world.append(pts)
        return torch.cat(points_world, dim=1)

    def get_surface_normals(self, z=None, verts=None):
        # 返回世界坐标系下的拼接法向
        if z is None:
            raise ValueError("URDF normals require z to compute link transforms")
        R_world, _ = self._forward_kinematics(z)
        normals_world = []
        for link_name, normals_local in zip(self.link_names, self.link_normals_local):
            R = R_world.get(link_name)
            if R is None:
                continue
            nrm = torch.einsum("bij,pj->bpi", R, normals_local)
            normals_world.append(nrm)
        return torch.cat(normals_world, dim=1)

    def get_pointcloud_metadata(self):
        # 点云输出所需的元数据（颜色/保存）
        return {
            "link_names": self.link_names,
            "point_link_ids": self.point_link_ids,
            "point_sensor_mask": self.point_sensor_mask,
        }
