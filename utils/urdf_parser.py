import math
import os
import xml.etree.ElementTree as ET


def _parse_floats(text, n, default=0.0):
    # 解析固定长度的浮点数列表
    if text is None:
        return [default] * n
    parts = text.strip().split()
    values = [float(p) for p in parts[:n]]
    if len(values) < n:
        values.extend([default] * (n - len(values)))
    return values


def _parse_origin(elem):
    # 解析 link/joint 的 origin xyz/rpy
    if elem is None:
        return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
    xyz = _parse_floats(elem.get("xyz"), 3, 0.0)
    rpy = _parse_floats(elem.get("rpy"), 3, 0.0)
    return xyz, rpy


def _resolve_mesh_filename(filename, urdf_dir, package_map):
    # 解析 package:// 或相对路径
    if filename.startswith("package://"):
        pkg_and_path = filename[len("package://") :]
        pkg_name, rel_path = pkg_and_path.split("/", 1)
        if pkg_name not in package_map:
            raise ValueError(f"Package '{pkg_name}' not in package_map")
        return os.path.join(package_map[pkg_name], rel_path)
    if os.path.isabs(filename):
        return filename
    return os.path.join(urdf_dir, filename)


def _parse_geometry(geom_elem, origin_xyz, origin_rpy, urdf_dir, package_map):
    # 解析支持的几何类型为描述字典
    mesh_elem = geom_elem.find("mesh")
    if mesh_elem is not None:
        filename = mesh_elem.get("filename")
        scale = _parse_floats(mesh_elem.get("scale"), 3, 1.0)
        return {
            "type": "mesh",
            "filename": _resolve_mesh_filename(filename, urdf_dir, package_map),
            "scale": scale,
            "origin_xyz": origin_xyz,
            "origin_rpy": origin_rpy,
        }

    box_elem = geom_elem.find("box")
    if box_elem is not None:
        size = _parse_floats(box_elem.get("size"), 3, 1.0)
        return {
            "type": "box",
            "size": size,
            "origin_xyz": origin_xyz,
            "origin_rpy": origin_rpy,
        }

    sphere_elem = geom_elem.find("sphere")
    if sphere_elem is not None:
        radius = float(sphere_elem.get("radius"))
        return {
            "type": "sphere",
            "radius": radius,
            "origin_xyz": origin_xyz,
            "origin_rpy": origin_rpy,
        }

    cyl_elem = geom_elem.find("cylinder")
    if cyl_elem is not None:
        radius = float(cyl_elem.get("radius"))
        length = float(cyl_elem.get("length"))
        return {
            "type": "cylinder",
            "radius": radius,
            "length": length,
            "origin_xyz": origin_xyz,
            "origin_rpy": origin_rpy,
        }

    return None


def parse_urdf(urdf_path, package_map=None):
    # 解析 URDF 为 links/joints 字典
    if package_map is None:
        package_map = {}
    urdf_dir = os.path.dirname(os.path.abspath(urdf_path))

    tree = ET.parse(urdf_path)
    root = tree.getroot()

    links = {}
    for link_elem in root.findall("link"):
        link_name = link_elem.get("name")
        collisions = []
        visuals = []

        for col in link_elem.findall("collision"):
            origin_xyz, origin_rpy = _parse_origin(col.find("origin"))
            geom = col.find("geometry")
            if geom is None:
                continue
            geom_desc = _parse_geometry(geom, origin_xyz, origin_rpy, urdf_dir, package_map)
            if geom_desc is not None:
                collisions.append(geom_desc)

        for vis in link_elem.findall("visual"):
            origin_xyz, origin_rpy = _parse_origin(vis.find("origin"))
            geom = vis.find("geometry")
            if geom is None:
                continue
            geom_desc = _parse_geometry(geom, origin_xyz, origin_rpy, urdf_dir, package_map)
            if geom_desc is not None:
                visuals.append(geom_desc)

        links[link_name] = {
            "name": link_name,
            "collisions": collisions,
            "visuals": visuals,
        }

    joints = {}
    for joint_elem in root.findall("joint"):
        joint_name = joint_elem.get("name")
        joint_type = joint_elem.get("type")
        parent = joint_elem.find("parent").get("link")
        child = joint_elem.find("child").get("link")
        origin_xyz, origin_rpy = _parse_origin(joint_elem.find("origin"))
        axis_elem = joint_elem.find("axis")
        if axis_elem is not None:
            axis = _parse_floats(axis_elem.get("xyz"), 3, 0.0)
        else:
            axis = [1.0, 0.0, 0.0]

        limit_elem = joint_elem.find("limit")
        if limit_elem is not None:
            lower = float(limit_elem.get("lower", "-3.1415926"))
            upper = float(limit_elem.get("upper", "3.1415926"))
        else:
            lower = -math.pi
            upper = math.pi

        mimic_elem = joint_elem.find("mimic")
        mimic = None
        if mimic_elem is not None:
            mimic = {
                "joint": mimic_elem.get("joint"),
                "multiplier": float(mimic_elem.get("multiplier", "1.0")),
                "offset": float(mimic_elem.get("offset", "0.0")),
            }

        joints[joint_name] = {
            "name": joint_name,
            "type": joint_type,
            "parent": parent,
            "child": child,
            "origin_xyz": origin_xyz,
            "origin_rpy": origin_rpy,
            "axis": axis,
            "limit_lower": lower,
            "limit_upper": upper,
            "mimic": mimic,
        }

    return {
        "links": links,
        "joints": joints,
    }
