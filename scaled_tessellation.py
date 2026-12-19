"""Scaled Tessellation - IngeTrazo plugin.

Creates repeated filled cells by projecting selected loose faces
onto a selected mesh surface. Source geometry and target geometry are preserved.

Distribution modes: Grid and Normal place regular cells; Randomize varies
cell position and angle; Scale treats every target face as one surface cell
and scales/aligns the source reference to it. Hidden source boundary edges
(IngeTrazo ``edge.hidden``, for example the bridge edge of a keyhole/frame
face that carves an island) are preserved as hidden edges on the generated
cells, both for surface patches and extruded solids.

One or more selected Group objects can also be captured as the source motif
and copied in the pattern: flat/coplanar objects feed the normal cell extrusion
and boolean pipeline, while 3D objects have their full geometry projected onto
the target as relief copies (one output Group per source material).

Cells are grouped by source material (IngeTrazo ``face.attrs["mat"]``, colour
or texture), one Group per material. Same-material cells are boolean-added
into a single solid; each later material is boolean-subtracted against the
volumes already claimed by earlier materials, so subcells of different
materials never occupy the same space. Earlier materials in source order win
overlaps. Zero extrusion keeps a surface-only result per material.
"""
from __future__ import annotations

import colorsys
import math
import random
import traceback

import numpy as np

from PySide6.QtGui import QBrush, QColor, QVector3D
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QDoubleSpinBox, QFormLayout, QLabel, QMessageBox, QPushButton,
    QVBoxLayout, QWidget, QTableWidget, QTableWidgetItem,
    QHeaderView, QHBoxLayout, QComboBox, QColorDialog,
)

try:
    from core.group import Group, iter_placements
    from core.mesh import Mesh
    CORE_OK = True
    CORE_ERROR = None
except Exception as exc:
    CORE_OK = False
    CORE_ERROR = exc

PLUGIN_NAME = "Scaled Tessellation"
EPS = 1.0e-7
KEY_DIGITS = 6
MAX_CELLS = 20000
# Boolean results above these triangle counts (huge grids) are left as
# triangles: dissolving massive coplanar regions with thousands of holes
# would dominate the generation time for no visual gain.
MAX_CLEAN_FACES = 20000
MAX_CLEAN_COMPONENT = 4000


def _normalize_distribution_mode(mode):
    """Accept only the four supported modes (plus legacy 'Random')."""
    key = str(mode or "").strip().lower()
    if key == "grid":
        return "Grid"
    if key == "normal":
        return "Normal"
    if key in ("randomize", "random"):
        return "Randomize"
    if key == "scale":
        return "Scale"
    raise ValueError("Choose a valid distribution mode.")


def _v(value):
    if isinstance(value, QVector3D):
        return value
    for attr in ("position", "pos"):
        inner = getattr(value, attr, None)
        if inner is not None and inner is not value:
            return _v(inner() if callable(inner) else inner)
    def coord(name):
        item = getattr(value, name, 0.0)
        return float(item() if callable(item) else item)
    return QVector3D(coord("x"), coord("y"), coord("z"))


def _key(point):
    return (round(point.x(), KEY_DIGITS),
            round(point.y(), KEY_DIGITS),
            round(point.z(), KEY_DIGITS))


def _unit(vector):
    length = float(vector.length())
    if length <= EPS:
        raise ValueError("A zero-length direction was found in the selected cells.")
    return QVector3D(vector) / length


def _dot(a, b):
    return float(QVector3D.dotProduct(a, b))


def _cross(a, b):
    return QVector3D.crossProduct(a, b)


def _newell(points):
    x = y = z = 0.0
    for index, point in enumerate(points):
        other = points[(index + 1) % len(points)]
        x += (point.y() - other.y()) * (point.z() + other.z())
        y += (point.z() - other.z()) * (point.x() + other.x())
        z += (point.x() - other.x()) * (point.y() + other.y())
    return QVector3D(x, y, z)


def _face_points(face, matrix=None):
    """Read an IngeTrazo polygon face as an ordered boundary vertex loop."""
    vertices = list(getattr(face, "vertices", None) or [])
    points = [_v(vertex) for vertex in vertices]
    if matrix is not None:
        points = [_v(matrix.map(point)) for point in points]
    # Remove consecutive duplicate vertices and an optional repeated closure.
    clean = []
    for point in points:
        if not clean or (point - clean[-1]).length() > EPS:
            clean.append(point)
    if len(clean) > 2 and (clean[0] - clean[-1]).length() <= EPS:
        clean.pop()
    return clean


def _edge_is_hidden(mesh, v0, v1, pos0, pos1):
    """Whether the mesh edge joining two loop vertices is marked hidden."""
    try:
        edge = mesh.find_edge(v0, v1)
    except Exception:
        edge = None
    if edge is not None:
        return bool(getattr(edge, "hidden", False))
    # Fallback for rebuilt vertex references: match by endpoints.
    for edge in list(getattr(mesh, "edges", None) or []):
        try:
            a = _v(getattr(edge, "v0").position)
            b = _v(getattr(edge, "v1").position)
        except Exception:
            continue
        if ((a - pos0).length() <= EPS and (b - pos1).length() <= EPS) or \
                ((a - pos1).length() <= EPS and (b - pos0).length() <= EPS):
            return bool(getattr(edge, "hidden", False))
    return False


def _face_hidden_flags(mesh, face):
    """Hidden flag per boundary segment, aligned with ``_face_points``.

    Keyhole/bridge loops (for example a frame face whose island is carved by
    a seam edge) keep one flag per cleaned loop point, where entry ``i``
    describes the edge from point ``i`` to point ``(i + 1) % n``. Returns
    ``None`` when no boundary edge of the face is hidden.
    """
    loop = list(getattr(face, "loop", None) or [])
    if mesh is None or len(loop) < 3:
        return None
    positions = []
    for vertex in loop:
        try:
            position = getattr(vertex, "position", vertex)
            positions.append(_v(position))
        except Exception:
            return None
    clean_positions = []
    kept = []
    for index, point in enumerate(positions):
        if not clean_positions or (point - clean_positions[-1]).length() > EPS:
            clean_positions.append(point)
            kept.append(index)
    if len(clean_positions) > 2 and \
            (clean_positions[0] - clean_positions[-1]).length() <= EPS:
        clean_positions.pop()
        kept.pop()
    if len(kept) < 3:
        return None
    flags = []
    count = len(loop)
    for index in kept:
        nxt = (index + 1) % count
        guard = 0
        while guard < count and (positions[nxt] - positions[index]).length() <= EPS:
            nxt = (nxt + 1) % count
            guard += 1
        if (positions[nxt] - positions[index]).length() <= EPS:
            flags.append(False)
            continue
        flags.append(_edge_is_hidden(mesh, loop[index], loop[nxt],
                                     positions[index], positions[nxt]))
    return flags if any(flags) else None


def _mark_face_hidden_edges(mesh, face, flags):
    """Copy source hidden-edge flags onto a freshly added output face."""
    if not flags or not any(flags):
        return 0
    loop = list(getattr(face, "loop", None) or [])
    if len(loop) != len(flags):
        return 0
    marked = 0
    count = len(loop)
    for index, hidden in enumerate(flags):
        if not hidden:
            continue
        nxt = (index + 1) % count
        try:
            edge = mesh.find_edge(loop[index], loop[nxt])
        except Exception:
            edge = None
        if edge is not None:
            try:
                if not getattr(edge, "hidden", False):
                    edge.hidden = True
                    marked += 1
            except Exception:
                pass
    return marked


def _point(vertex):
    pos = getattr(vertex, "pos", None) or getattr(vertex, "position", None) or vertex
    def coord(name):
        value = getattr(pos, name, 0.0)
        return float(value() if callable(value) else value)
    return (round(coord("x"), 4), round(coord("y"), 4),
            round(coord("z"), 4))


def _point_on_segment(point, a, b, tolerance=1.0e-4):
    ab = b - a
    length_sq = _dot(ab, ab)
    if length_sq <= EPS * EPS:
        return False
    t = _dot(point - a, ab) / length_sq
    if t < -1.0e-5 or t > 1.0 + 1.0e-5:
        return False
    clamped = max(0.0, min(1.0, t))
    closest = a + ab * clamped
    return (point - closest).length() <= tolerance


def _projected_hidden_chains(points, flags):
    """Merge consecutive collinear hidden subsegments into full segments."""
    count = len(points)
    if not flags or len(flags) != count or not any(flags):
        return []
    chains = []
    starts = [index for index in range(count)
              if flags[index] and not flags[(index - 1) % count]]
    if not starts:
        for index in range(count):
            end = (index + 1) % count
            if (points[end] - points[index]).length() > EPS:
                chains.append((points[index], points[end]))
        return chains
    for start_edge in starts:
        edge = start_edge
        segment_start = points[edge]
        current_end = points[(edge + 1) % count]
        edge = (edge + 1) % count
        while edge != start_edge and flags[edge]:
            next_end = points[(edge + 1) % count]
            direction = current_end - segment_start
            following = next_end - current_end
            if following.length() <= EPS:
                edge = (edge + 1) % count
                continue
            if direction.length() <= EPS:
                segment_start = current_end
                current_end = next_end
            elif _cross(direction, following).length() <= \
                    1.0e-6 * max(1.0, direction.length() * following.length()):
                current_end = next_end
            else:
                if (current_end - segment_start).length() > EPS:
                    chains.append((segment_start, current_end))
                segment_start = current_end
                current_end = next_end
            edge = (edge + 1) % count
        if (current_end - segment_start).length() > EPS:
            chains.append((segment_start, current_end))
    return chains


def _mark_hidden_segments(mesh, segments):
    """Hide output edges lying on projected source hidden-edge segments."""
    if not segments:
        return 0
    marked = 0
    for edge in list(getattr(mesh, "edges", None) or []):
        if getattr(edge, "hidden", False):
            continue
        try:
            start = _v(getattr(edge, "v0").position)
            end = _v(getattr(edge, "v1").position)
        except Exception:
            continue
        for first, second in segments:
            tolerance = max(1.0e-5, 1.0e-5 * (second - first).length())
            if _point_on_segment(start, first, second, tolerance) and \
                    _point_on_segment(end, first, second, tolerance):
                try:
                    edge.hidden = True
                    marked += 1
                except Exception:
                    pass
                break
    return marked


def _rgb(color):
    """Normalise an IngeTrazo paint colour to an (r, g, b) float tuple."""
    if color is None:
        return None
    try:
        if hasattr(color, "redF"):
            return (float(color.redF()), float(color.greenF()),
                    float(color.blueF()))
        values = [max(0.0, min(1.0, float(c)))
                  for c in tuple(color)[:3]]
        if len(values) == 3:
            return tuple(values)
    except Exception:
        pass
    return None


def _color_label(color):
    if color is None:
        return "Unnamed material"
    return "Color #%02X%02X%02X" % tuple(
        int(round(max(0.0, min(1.0, c)) * 255)) for c in color[:3])


COLOR_MODES = ("original", "random", "smooth", "contrast")


def _normalize_color_mode(mode):
    key = str(mode or "original").strip().lower()
    if key.startswith("gradient"):
        return "smooth"
    for name in COLOR_MODES:
        if key.startswith(name):
            return name
    return "original"


DEFAULT_GRADIENT_COLORS = ((0.10, 0.40, 0.90), (0.90, 0.20, 0.10))


def _gradient_pair(gradient_colors):
    pair = list(gradient_colors or ())
    start = _rgb(pair[0]) if len(pair) > 0 else None
    end = _rgb(pair[1]) if len(pair) > 1 else None
    return (start or DEFAULT_GRADIENT_COLORS[0],
            end or DEFAULT_GRADIENT_COLORS[1])


def _mode_color(base, mode, bucket_index=0, bucket_count=1,
                instance_index=0, instance_count=1, seed=0,
                gradient_colors=None):
    """Colour for one material bucket / cell instance under a colour mode.

    Random and gradient vary per cell instance on surface results (and per
    material bucket on boolean solids, where per-cell colour cannot survive
    the union). Smooth gradient interpolates continuously between the two
    colours chosen in the panel across the instances; contrast gradient
    draws a seeded random position for each cell inside its material
    segment of the same start/end range and quantises it into a few
    stepped bands pushed away from the segment midpoint, for a scattered
    high-contrast banded field. Each material bucket
    traverses its own segment of that range, so a frame and its subcell
    stay distinguishable while both follow the chosen gradient.
    """
    mode = _normalize_color_mode(mode)
    base = _rgb(base) or (0.75, 0.75, 0.75)
    if mode == "original":
        return base
    if mode == "random":
        rng = random.Random(
            "%d:%d:%d" % (int(seed), int(bucket_index),
                          int(instance_index)))
        hue = (rng.random() + bucket_index * 0.61803398875) % 1.0
        return colorsys.hsv_to_rgb(hue, 0.65, 0.95)
    # gradient between the user-chosen start and end colours
    start, end = _gradient_pair(gradient_colors)
    if instance_count > 1:
        t = instance_index / float(instance_count - 1)
        if bucket_count > 1:
            t = (bucket_index + t) / float(bucket_count)
    elif bucket_count > 1:
        t = bucket_index / float(bucket_count - 1)
    else:
        t = 0.0
    t = max(0.0, min(1.0, t))
    if mode == "contrast":
        # Random contrast: each cell draws a seeded random position
        # inside its material segment of the start/end range (the whole
        # range for a single material), so neighbouring cells scatter
        # across the gradient instead of marching along it. The draw is
        # pushed away from the segment midpoint and quantised into four
        # bands, keeping the stepped high-contrast feel. The seed is
        # fixed for one generation run, so a cell keeps its colour
        # within that run; generating again reshuffles the field.
        if bucket_count > 1:
            low = bucket_index / float(bucket_count)
            high = (bucket_index + 1.0) / float(bucket_count)
        else:
            low, high = 0.0, 1.0
        rng = random.Random(
            "contrast:%d:%d:%d" % (int(seed), int(bucket_index),
                                   int(instance_index)))
        local = rng.random()
        local = max(0.0, min(1.0, 0.5 + (local - 0.5) * 1.6))
        local = min(1.0, int(local * 4.0) / 3.0) if local < 1.0 else 1.0
        t = low + (high - low) * local
    return tuple(start[i] + (end[i] - start[i]) * t for i in range(3))


def _apply_material_colors(records, color_mode="original",
                           color_overrides=None):
    """Return record copies with panel colour choices applied.

    Overrides (double-click a material row) replace the paint colour and
    drop any named-material attribute, so the chosen colour is what
    IngeTrazo renders instead of the named recipe. Bucket identity is
    kept: merging the buckets would boolean-fill the frame hole and bury
    the subcell under the frame.
    """
    mode = _normalize_color_mode(color_mode)
    overrides = {}
    for key, color in dict(color_overrides or {}).items():
        rgb = _rgb(color)
        if rgb is not None:
            overrides[key] = rgb
            overrides[str(key)] = rgb
    result = []
    for record in records:
        record = dict(record)
        attrs = dict(record.get("attrs") or {})
        override = overrides.get(record.get("material_key"))
        if override is None:
            override = overrides.get(str(record.get("material_key")))
        color = _rgb(record.get("color"))
        if override is not None:
            color = override
        if color is not None:
            record["color"] = color
            attrs["color"] = color
            if override is not None or mode != "original":
                for field in ("mat", "material", "material_name",
                              "mat_name", "material_ref", "material_data"):
                    attrs.pop(field, None)
        record["attrs"] = attrs
        result.append(record)
    return result


def _face_material(face, scene):
    """Return (stable material key, readable label, paint colour) for a face.

    IngeTrazo stamps named materials on ``face.attrs["mat"]`` (see
    core.materials.Material.face_attrs) and resolves their recipe in
    ``scene.materials``. Older or hand-built geometry may still carry the
    material under one of the descriptive attribute spellings accepted below.
    """
    attrs = getattr(face, "attrs", None) or {}
    materials = getattr(scene, "materials", None)

    def lookup(name):
        if isinstance(materials, dict):
            return materials.get(name)
        try:
            for entry in materials or []:
                if getattr(entry, "name", None) == name:
                    return entry
        except Exception:
            pass
        return None

    def entry_color(entry):
        if entry is None:
            return None
        if isinstance(entry, dict):
            return _rgb(entry.get("color"))
        return _rgb(getattr(entry, "color", None))

    def attr(name):
        if isinstance(attrs, dict):
            return attrs.get(name, getattr(face, name, None))
        return getattr(face, name, None)

    material = None
    name = None
    # Named material: IngeTrazo's native key comes first.
    for field in ("mat", "material_name", "mat_name"):
        value = attr(field)
        if isinstance(value, str) and value.strip():
            name = value.strip()
            break
    if name is None:
        for field in ("material", "material_ref", "material_data"):
            value = attr(field)
            if value is not None:
                material = value
                break
    if name is None and isinstance(material, str) and material.strip():
        name = material.strip()
    if name is None and isinstance(material, dict):
        name = str(material.get("name") or material.get("label") or
                   material.get("title") or material.get("id") or "").strip() or None
    if name is None and material is not None and \
            not isinstance(material, (str, dict)):
        name = str(getattr(material, "name", None) or
                   getattr(material, "label", None) or "").strip() or None
    if name is None:
        for field in ("material_index", "material_id", "material_slot",
                      "mat_index"):
            value = attr(field)
            if value is None:
                continue
            entry = lookup(value)
            if entry is not None:
                material = entry
                name = str(value)
                break
            if material is None and not isinstance(value, (dict, str)):
                material = value
                name = str(value)
                break

    color = _rgb(attr("color"))
    texture = attr("texture")
    if name is not None:
        entry = material
        if entry is None or isinstance(entry, str):
            entry = lookup(name)
        registry_color = entry_color(entry)
        return ("material", name), name, color or registry_color

    if material is not None and not isinstance(material, str):
        if isinstance(material, dict):
            label = str(material.get("name") or material.get("label") or
                        material.get("title") or "Material")
            identity = material.get("id", material.get("uuid", label))
            return (("material", str(identity)), label,
                    color or _rgb(material.get("color")))
        label = str(getattr(material, "name", None) or
                    getattr(material, "label", None) or "Material")
        identity = (getattr(material, "id", None) or
                    getattr(material, "uuid", None) or label)
        return (("material", str(identity)), label,
                color or _rgb(getattr(material, "color", None)))

    if color is not None:
        key = ("color", tuple(round(c, 4) for c in color))
        return key, _color_label(color), color
    if texture:
        if isinstance(texture, dict):
            identity = str(texture.get("path") or texture.get("name") or
                           texture.get("file") or texture)
        else:
            identity = str(getattr(texture, "path", None) or texture)
        return ("texture", identity), "Unnamed material", None
    return ("unassigned", ""), "No material (default)", None


def _selected_face_records(scene):
    """Collect selected loose polygon faces with their material assignment.

    Faces are returned in the loose mesh's own order so the material order
    (and therefore overlap priority) stays stable between runs.
    """
    loose_mesh = getattr(scene, "loose_mesh", None)
    loose_faces = list(getattr(loose_mesh, "faces", None) or [])
    selected = list(getattr(scene, "selection", None) or [])
    selected_ids = set()
    for item in selected:
        if hasattr(item, "vertices") and not hasattr(item, "v0"):
            selected_ids.add(id(item))
        for face in list(getattr(item, "faces", None) or []):
            selected_ids.add(id(face))
    edge_keys = set()
    for item in selected:
        v0, v1 = getattr(item, "v0", None), getattr(item, "v1", None)
        if v0 is not None and v1 is not None:
            edge_keys.add(tuple(sorted((_point(v0), _point(v1)))))
    edge_points = {point for key in edge_keys for point in key}
    for face in loose_faces:
        verts = list(getattr(face, "vertices", None) or [])
        if any(_point(vertex) in edge_points for vertex in verts):
            selected_ids.add(id(face))
    # A face with a slot is missed by window selection: include
    # coplanar loose faces whose bounds contain a selected face.
    selected_faces = [face for face in loose_faces
                      if id(face) in selected_ids]
    for face in loose_faces:
        if id(face) in selected_ids:
            continue
        verts = [_point(v) for v in
                 list(getattr(face, "vertices", None) or [])]
        if not verts:
            continue
        for chosen in selected_faces:
            points = [_point(v) for v in
                      list(getattr(chosen, "vertices", None) or [])]
            if points and all(
                    min(v[j] for v in verts) - 1e-4 <= p[j]
                    <= max(v[j] for v in verts) + 1e-4
                    for p in points for j in range(3)):
                selected_ids.add(id(face))
                break

    result, seen = [], set()
    for face in loose_faces:
        if id(face) not in selected_ids and \
                not bool(getattr(face, "selected", False)):
            continue
        if id(face) in seen:
            continue
        try:
            points = _face_points(face)
        except Exception:
            continue
        if len(points) < 3:
            continue
        extent = max(
            max(float(getattr(point, axis)()) for point in points) -
            min(float(getattr(point, axis)()) for point in points)
            for axis in "xyz"
        )
        if extent <= EPS or _newell(points).length() <= max(
                EPS * EPS, extent * extent * 1.0e-10):
            continue
        key, label, color = _face_material(face, scene)
        seen.add(id(face))
        result.append({"points": points, "material_key": key,
                       "material_label": label, "color": color,
                       "attrs": dict(getattr(face, "attrs", None) or {}),
                       "hidden_segments": _face_hidden_flags(loose_mesh, face)})
    return result


def _selected_faces(scene):
    """Compatibility helper returning only the selected face boundaries."""
    return [record["points"] for record in _selected_face_records(scene)]


def _group_in_scene(scene, target):
    """True when ``target`` is still attached to the scene tree."""
    for top in list(getattr(scene, "groups", None) or []):
        if top is target:
            return True
        try:
            for placement, _matrix in iter_placements(top):
                if placement is target:
                    return True
        except Exception:
            continue
    return False


def _order_groups_in_scene(scene, groups):
    """Order selected groups by their depth-first position in the scene tree."""
    wanted = {id(group) for group in groups}
    ordered = []
    seen = set()
    for top in list(getattr(scene, "groups", None) or []):
        try:
            placements = list(iter_placements(top))
        except Exception:
            continue
        for placement, _matrix in placements:
            identity = id(placement)
            if identity in wanted and identity not in seen:
                seen.add(identity)
                ordered.append(placement)
    for group in groups:
        if id(group) not in seen:
            ordered.append(group)
    return ordered


def _object_face_records(source_groups, scene):
    """Collect the world-space faces of selected Group objects as source cells.

    Instances/components are expanded with ``iter_placements`` and each face
    keeps its own material and attributes. The returned records use the same
    shape as ``_selected_face_records`` so planar objects can feed the regular
    tessellation/boolean pipeline.
    """
    records = []
    for source_group in source_groups:
        for placement, matrix in iter_placements(source_group):
            mesh = getattr(placement, "mesh", None)
            if mesh is None:
                continue
            for face in list(getattr(mesh, "faces", None) or []):
                if getattr(face, "interior", False):
                    continue
                try:
                    points = _face_points(face, matrix)
                except Exception:
                    continue
                if len(points) < 3:
                    continue
                extent = max(
                    max(float(getattr(point, axis)()) for point in points) -
                    min(float(getattr(point, axis)()) for point in points)
                    for axis in "xyz"
                )
                if extent <= EPS or _newell(points).length() <= max(
                        EPS * EPS, extent * extent * 1.0e-10):
                    continue
                key, label, color = _face_material(face, scene)
                if key == ("unassigned", ""):
                    # Fall back to the object's own paint colour when the face
                    # itself carries no material/colour attributes.
                    for owner in (placement, source_group):
                        paint = getattr(owner, "material", None)
                        if isinstance(paint, dict):
                            paint_color = _rgb(paint.get("color"))
                        else:
                            paint_color = _rgb(getattr(paint, "color", None))
                        if paint_color is not None:
                            color = paint_color
                            key = ("color", tuple(round(c, 4) for c in color))
                            label = _color_label(color)
                            break
                records.append({
                    "points": points,
                    "material_key": key,
                    "material_label": label,
                    "color": color,
                    "attrs": dict(getattr(face, "attrs", None) or {}),
                    "hidden_segments": _face_hidden_flags(mesh, face),
                })
    return records


def _records_are_coplanar(records):
    """Whether every source record lies on one source plane (flat object)."""
    if not records:
        return False
    try:
        _cell_frame([record["points"] for record in records])
        return True
    except (ValueError, IndexError):
        return False


def _object_frame_axes(source_groups):
    """World-space local X/Y/Z axes of the first placed source mesh.

    Objects normally keep their geometry in local XY with Z as thickness/up;
    a component/array placement matrix exposes that local frame in world
    space. Identity placements use the world Z-up frame.
    """
    for source_group in source_groups:
        for placement, matrix in iter_placements(source_group):
            mesh = getattr(placement, "mesh", None)
            if mesh is None or not (getattr(mesh, "faces", None) or []):
                continue
            if matrix is None:
                return (QVector3D(1.0, 0.0, 0.0), QVector3D(0.0, 1.0, 0.0),
                        QVector3D(0.0, 0.0, 1.0))
            try:
                x_axis = matrix.mapVector(QVector3D(1.0, 0.0, 0.0))
                z_axis = matrix.mapVector(QVector3D(0.0, 0.0, 1.0))
            except Exception:
                continue
            if x_axis.length() <= EPS or z_axis.length() <= EPS:
                continue
            normal = _unit(z_axis)
            try:
                u = _unit(x_axis - normal * _dot(x_axis, normal))
            except ValueError:
                continue
            v = _unit(_cross(normal, u))
            return u, v, normal
    return (QVector3D(1.0, 0.0, 0.0), QVector3D(0.0, 1.0, 0.0),
            QVector3D(0.0, 0.0, 1.0))


def _object_pattern_frame(records, source_groups):
    """Fit the pattern placement frame around a 3D object.

    The base plane is the object's local XY plane (world XY for unrotated
    meshes), moved along its normal to the lowest point of the object so its
    base rests on the receiving surface and the full geometry copies as relief
    along the local surface normal.
    """
    all_points = []
    for record in records:
        all_points.extend(record["points"])
    array = np.asarray(
        [(float(point.x()), float(point.y()), float(point.z()))
         for point in all_points], dtype=np.float64)
    centre = array.mean(axis=0)
    u, v, normal = _object_frame_axes(source_groups)
    origin = QVector3D(float(centre[0]), float(centre[1]), float(centre[2]))
    lowest = min(_dot(point - origin, normal) for point in all_points)
    origin = origin + normal * lowest
    return origin, u, v, normal


def _validate_source_faces(faces):
    if not faces:
        raise ValueError(
            "Select one or more polygon faces as source cells. The source faces "
            "must be loose geometry outside groups.")
    for index, points in enumerate(faces, 1):
        if len(points) < 3 or _newell(points).length() <= EPS * EPS:
            raise ValueError(f"Source face {index} has fewer than three valid corners or zero area.")
    return faces


def _selected_target_cells(scene, exclude=None):
    """Collect the target Group polygon faces as world-space surface cells.

    Groups listed in ``exclude`` (a captured source object that is still
    selected) are ignored so the remaining selected Group is the target.
    Each returned cell stores its own polygon frame (origin/u/v/normal),
    in-plane bounds and fan triangles; in Scale mode every target face is
    one surface cell.
    """
    selected = list(getattr(scene, "selection", None) or [])
    excluded = {id(group) for group in (exclude or [])}
    selected_groups = [item for item in selected
                       if isinstance(item, Group) and id(item) not in excluded]
    if len(selected_groups) != 1:
        if excluded:
            raise ValueError(
                "Select exactly one Group containing the receiving surface "
                "(different from the source object).")
        raise ValueError(
            "Select exactly one Group containing the receiving surface. "
            "The source cell faces must remain loose geometry outside groups.")
    target_group = selected_groups[0]

    cells = []
    seen_faces = set()
    for placement, matrix in iter_placements(target_group):
        mesh = getattr(placement, "mesh", None)
        if mesh is None:
            continue
        for face in list(getattr(mesh, "faces", None) or []):
            if getattr(face, "interior", False):
                continue
            # Some faces expose their boundary only through ``loop``
            # (Vertex objects) and not through ``vertices``; reading
            # only ``vertices`` silently dropped those target faces.
            raw_vertices = list(getattr(face, "vertices", None) or [])
            if len(raw_vertices) < 3:
                raw_vertices = list(getattr(face, "loop", None) or [])
            points = []
            try:
                for vertex in raw_vertices:
                    point = _v(vertex)
                    if matrix is not None:
                        point = _v(matrix.map(point))
                    if not points or (point - points[-1]).length() > EPS:
                        points.append(point)
            except Exception:
                continue
            if len(points) > 2 and (points[0] - points[-1]).length() <= EPS:
                points.pop()
            if len(points) < 3:
                continue
            normal_vector = _newell(points)
            if normal_vector.length() <= EPS * EPS:
                continue
            face_key = tuple(sorted(_key(point) for point in points))
            if face_key in seen_faces:
                continue
            try:
                normal = _unit(normal_vector)
                # Frame u follows the target object's local X axis (world
                # X for identity placements), not the face's first edge:
                # face loops start at arbitrary corners, and a first-edge
                # frame rotates the reference from cell to cell.
                preferred = []
                if matrix is not None:
                    for axis in ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0),
                                 (0.0, 0.0, 1.0)):
                        try:
                            preferred.append(
                                _v(matrix.mapVector(QVector3D(*axis))))
                        except Exception:
                            pass
                preferred.extend([QVector3D(1.0, 0.0, 0.0),
                                  QVector3D(0.0, 1.0, 0.0),
                                  QVector3D(0.0, 0.0, 1.0)])
                u = None
                for axis in preferred:
                    projected = axis - normal * _dot(axis, normal)
                    if projected.length() > 0.3 * max(axis.length(), EPS):
                        u = _unit(projected)
                        break
                if u is None:
                    u = _unit(points[1] - points[0])
                v = _unit(_cross(normal, u))
            except ValueError:
                continue
            origin = points[0]
            local_points = []
            for point in points:
                delta = point - origin
                local_points.append((_dot(delta, u), _dot(delta, v)))
            xs = [point[0] for point in local_points]
            ys = [point[1] for point in local_points]
            min_x, max_x = min(xs), max(xs)
            min_y, max_y = min(ys), max(ys)
            if max_x - min_x <= EPS or max_y - min_y <= EPS:
                continue
            triangles = []
            for index in range(1, len(points) - 1):
                tri = (points[0], points[index], points[index + 1])
                if _cross(tri[1] - tri[0], tri[2] - tri[0]).length() <= EPS:
                    continue
                triangles.append(tri)
            if not triangles:
                continue
            seen_faces.add(face_key)
            cells.append({
                "points": points,
                "origin": origin,
                "u": u,
                "v": v,
                "normal": normal,
                "local_points": local_points,
                "bounds": (min_x, max_x, min_y, max_y),
                "triangles": triangles,
                "tolerance": 1.0e-6 * max(
                    1.0, max_x - min_x, max_y - min_y,
                    abs(origin.x()), abs(origin.y()), abs(origin.z())),
            })

    if not cells:
        raise ValueError("The selected Group contains no usable receiving surface faces.")
    return cells


def _cells_to_triangles(cells):
    """Flatten surface-cell fan triangles, removing duplicates."""
    triangles = []
    seen = set()
    for cell in cells:
        for tri in cell["triangles"]:
            key = tuple(sorted(_key(point) for point in tri))
            if key not in seen:
                seen.add(key)
                triangles.append(tri)
    return triangles


def _selected_target_triangles(scene, exclude=None, cells=None):
    """Collect target triangles from exactly one selected surface Group."""
    if cells is None:
        cells = _selected_target_cells(scene, exclude=exclude)
    triangles = _cells_to_triangles(cells)
    if not triangles:
        raise ValueError("The selected Group contains no usable receiving surface faces.")
    return triangles


def _point_in_polygon_2d(x, y, polygon, tolerance=1.0e-6):
    """Boundary-inclusive point-in-polygon test for a 2D loop."""
    inside = False
    count = len(polygon)
    for index in range(count):
        ax, ay = polygon[index]
        bx, by = polygon[(index + 1) % count]
        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy
        if length_sq <= EPS * EPS:
            continue
        t = ((x - ax) * dx + (y - ay) * dy) / length_sq
        if -1.0e-9 <= t <= 1.0 + 1.0e-9:
            px = ax + dx * max(0.0, min(1.0, t))
            py = ay + dy * max(0.0, min(1.0, t))
            if math.hypot(x - px, y - py) <= tolerance:
                return True
        if (ay > y) != (by > y):
            crossing_x = ax + (y - ay) * dx / dy
            if crossing_x > x:
                inside = not inside
    return inside


def _reference_scale_mapper(pattern, cell):
    """Return a mapper from the reference source plane to one target cell.

    The reference bounding rectangle is fitted into the target face frame:
    quadrilateral cells use bilinear mapping to the four face corners
    (alignment follows the face boundary), other polygons map into their
    oriented bounding box. ``Cell scale`` shrinks/grows the fitted reference
    around the cell centre (1.0 exactly fills the cell).
    """
    min_x, max_x, min_y, max_y = pattern["bounds"]
    width = max_x - min_x
    height = max_y - min_y
    factor = float(pattern.get("reference_scale", 1.0))
    local_points = _simplify_collinear(cell["local_points"])
    if len(local_points) == 4:
        corners = list(local_points)
        # A quad loop may start at any corner and run either way round.
        # Bilinear mapping assumes (min,min) -> (max,min) -> (max,max) ->
        # (min,max); without canonicalising, the reference rotates or
        # mirrors from cell to cell. Force counter-clockwise order, then
        # rotate cyclically so the first edge best matches the reference
        # aspect (wide reference onto the wide cell edge).
        signed = sum(
            corners[i][0] * corners[(i + 1) % 4][1]
            - corners[(i + 1) % 4][0] * corners[i][1]
            for i in range(4))
        if signed < 0.0:
            corners = [corners[0], corners[3], corners[2], corners[1]]
        # Start at the corner nearest the cell frame's min/min corner, so
        # the reference min/min lands there whichever corner the face loop
        # happened to start from.
        start = min(range(4), key=lambda i: corners[i][0] + corners[i][1])
        corners = corners[start:] + corners[:start]
        ref_aspect = width / height if height > EPS else 1.0
        best_rotation = 0
        best_error = None
        for rotation in range(4):
            a = corners[rotation]
            b = corners[(rotation + 1) % 4]
            c = corners[(rotation + 2) % 4]
            edge_x = math.hypot(b[0] - a[0], b[1] - a[1])
            edge_y = math.hypot(c[0] - b[0], c[1] - b[1])
            if edge_x <= EPS or edge_y <= EPS:
                continue
            error = abs(math.log((edge_x / edge_y) / ref_aspect))
            if best_error is None or error < best_error - 1.0e-9:
                best_error = error
                best_rotation = rotation
        corners = corners[best_rotation:] + corners[:best_rotation]
        p0, p1, p2, p3 = corners

        def mapper(x, y):
            s = (x - min_x) / width
            t = (y - min_y) / height
            s = 0.5 + (s - 0.5) * factor
            t = 0.5 + (t - 0.5) * factor
            inv_s, inv_t = 1.0 - s, 1.0 - t
            return (
                p0[0] * inv_s * inv_t + p1[0] * s * inv_t +
                p2[0] * s * t + p3[0] * inv_s * t,
                p0[1] * inv_s * inv_t + p1[1] * s * inv_t +
                p2[1] * s * t + p3[1] * inv_s * t,
            )
    else:
        cell_min_x, cell_max_x, cell_min_y, cell_max_y = cell["bounds"]
        cell_width = cell_max_x - cell_min_x
        cell_height = cell_max_y - cell_min_y

        def mapper(x, y):
            s = (x - min_x) / width
            t = (y - min_y) / height
            s = 0.5 + (s - 0.5) * factor
            t = 0.5 + (t - 0.5) * factor
            return (cell_min_x + s * cell_width,
                    cell_min_y + t * cell_height)
    if factor <= 1.0:
        mapper = _fit_mapper_inside(mapper, pattern, cell)
    return mapper


def _simplify_collinear(points):
    """Drop collinear boundary points from a 2D polygon loop.

    A large target face whose long edge is subdivided where smaller
    neighbouring faces meet carries extra collinear vertices, so it
    arrives with more than four points. Treating it as a generic
    polygon mapped the reference into its oriented bounding box,
    whose corners fall outside the (rotated) face, and the whole
    cell was then skipped as invalid. Removing the collinear points
    restores the quadrilateral and the bilinear boundary mapping.
    """
    points = list(points)
    if len(points) <= 4:
        return points
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    diag = math.hypot(max(xs) - min(xs), max(ys) - min(ys)) or 1.0
    changed = True
    while changed and len(points) > 3:
        changed = False
        kept = []
        count = len(points)
        for index in range(count):
            ax, ay = points[index - 1]
            bx, by = points[index]
            cx, cy = points[(index + 1) % count]
            edge1 = math.hypot(bx - ax, by - ay)
            edge2 = math.hypot(cx - bx, cy - by)
            cross = abs((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
            between = ((bx - ax) * (bx - cx) + (by - ay) * (by - cy)) <= 0.0
            if between and cross <= 1.0e-9 * diag * max(edge1, edge2, EPS):
                changed = True
                continue
            kept.append(points[index])
        points = kept
    return points


def _polygon_interior_point(polygon, bounds):
    """A point well inside the polygon (grid search, max edge distance)."""
    min_x, max_x, min_y, max_y = bounds
    best = None
    best_distance = -1.0
    steps = 24
    for i in range(steps + 1):
        x = min_x + (max_x - min_x) * i / steps
        for j in range(steps + 1):
            y = min_y + (max_y - min_y) * j / steps
            if not _point_in_polygon_2d(x, y, polygon, 0.0):
                continue
            distance = None
            count = len(polygon)
            for index in range(count):
                ax, ay = polygon[index]
                bx, by = polygon[(index + 1) % count]
                dx, dy = bx - ax, by - ay
                length_sq = dx * dx + dy * dy
                if length_sq <= EPS * EPS:
                    continue
                t = max(0.0, min(1.0, ((x - ax) * dx + (y - ay) * dy)
                                 / length_sq))
                dist = math.hypot(x - (ax + dx * t), y - (ay + dy * t))
                if distance is None or dist < distance:
                    distance = dist
            if distance is not None and distance > best_distance:
                best_distance = distance
                best = (x, y)
    if best is None:
        best = ((min_x + max_x) * 0.5, (min_y + max_y) * 0.5)
    return best


def _fit_mapper_inside(mapper, pattern, cell):
    """Shrink a mapped reference until it lies inside the target face.

    Non-quadrilateral target faces map into their bounding box, whose
    corners can fall outside the face; the instance was then rejected
    whole and that face received no tessellation at all. Shrinking
    the mapped reference around an interior point of the face keeps
    the face read, with the largest motif that fits inside it.
    Quadrilateral cells already map onto their boundary and are
    returned unchanged.
    """
    polygon = cell["local_points"]
    tolerance = float(cell.get("tolerance", 1.0e-6))
    min_x, max_x, min_y, max_y = pattern["bounds"]
    samples = []
    divisions = 16
    for i in range(divisions + 1):
        fx = min_x + (max_x - min_x) * i / divisions
        fy = min_y + (max_y - min_y) * i / divisions
        samples.extend([(fx, min_y), (fx, max_y),
                        (min_x, fy), (max_x, fy)])
    for i in range(1, 8):
        for j in range(1, 8):
            samples.append((min_x + (max_x - min_x) * i / 8.0,
                            min_y + (max_y - min_y) * j / 8.0))
    mapped = [mapper(x, y) for x, y in samples]
    if all(_point_in_polygon_2d(x, y, polygon, tolerance)
           for x, y in mapped):
        return mapper
    centre = _polygon_interior_point(polygon, cell["bounds"])

    def fits(shrink):
        return all(
            _point_in_polygon_2d(
                centre[0] + (x - centre[0]) * shrink,
                centre[1] + (y - centre[1]) * shrink,
                polygon, tolerance)
            for x, y in mapped)

    low, high = 0.0, 1.0
    for _ in range(40):
        middle = (low + high) * 0.5
        if fits(middle):
            low = middle
        else:
            high = middle
    shrink = low
    base_mapper = mapper

    def fitted(x, y):
        mapped_x, mapped_y = base_mapper(x, y)
        return (centre[0] + (mapped_x - centre[0]) * shrink,
                centre[1] + (mapped_y - centre[1]) * shrink)

    return fitted


def _cell_local_point(cell, lx, ly):
    return cell["origin"] + cell["u"] * lx + cell["v"] * ly


def _ray_triangle(origin, direction, triangle):
    """Moller-Trumbore ray intersection; returns positive distance or None."""
    a, b, c = triangle
    edge1, edge2 = b - a, c - a
    h = _cross(direction, edge2)
    determinant = _dot(edge1, h)
    if abs(determinant) <= EPS:
        return None
    inverse = 1.0 / determinant
    s = origin - a
    u = inverse * _dot(s, h)
    if u < -EPS or u > 1.0 + EPS:
        return None
    q = _cross(s, edge1)
    v = inverse * _dot(direction, q)
    if v < -EPS or u + v > 1.0 + EPS:
        return None
    distance = inverse * _dot(edge2, q)
    return distance if distance > EPS else None


def _project(point, normal, triangles):
    """Project along both directions; return hit point and oriented surface normal."""
    best = None
    for direction in (normal, -normal):
        for triangle in triangles:
            distance = _ray_triangle(point, direction, triangle)
            if distance is not None and (best is None or distance < best[0]):
                best = (distance, point + direction * distance, triangle)
    if best is None:
        return None
    projected, hit_triangle = best[1], best[2]
    surface_normal = _unit(_cross(hit_triangle[1] - hit_triangle[0],
                                  hit_triangle[2] - hit_triangle[0]))
    return projected, surface_normal


def _add_filled_cell(mesh, points, normals, extrusion):
    """Create a filled cell; a nonzero extrusion adds a capped side wall.

    The loop is oriented counter-clockwise around the average surface normal
    before extruding, so both positive and negative heights produce closed,
    outward-facing solids for the boolean kernel.
    """
    clean = []
    clean_normals = []
    for point, normal in zip(points, normals):
        if not clean or (point - clean[-1]).length() > EPS:
            clean.append(point)
            clean_normals.append(normal)
    if len(clean) > 2 and (clean[0] - clean[-1]).length() <= EPS:
        clean.pop()
        clean_normals.pop()
    if len(clean) < 3:
        return
    average = QVector3D(0.0, 0.0, 0.0)
    for normal in clean_normals:
        average += normal
    average = _unit(average)
    if _dot(_newell(clean), average) < 0.0:
        clean = list(reversed(clean))
    height = float(extrusion)
    if abs(height) <= EPS:
        mesh.add_face(clean)
        return
    # Mesh.add_face is the native IngeTrazo polygon-face constructor.
    top = [point + average * height for point in clean]
    upward = height > 0.0
    mesh.add_face(list(reversed(clean)) if upward else clean)
    mesh.add_face(top if upward else list(reversed(top)))
    for index, point in enumerate(clean):
        nxt = (index + 1) % len(clean)
        # Split each wall quad into planar triangles for robust mesh topology.
        if upward:
            mesh.add_face([point, clean[nxt], top[nxt]])
            mesh.add_face([point, top[nxt], top[index]])
        else:
            mesh.add_face([point, top[nxt], clean[nxt]])
            mesh.add_face([point, top[index], top[nxt]])



def _cell_frame(loops):
    """Source-plane frame for the whole reference motif.

    The axes come from the minimum-area bounding rectangle of every loop
    together, never from the first edge of the first loop: when the first
    subcell is a circle, its first chord is an arbitrary tangent and the
    square frame around it lands rotated inside every target cell.
    """
    # Normal from the largest loop (the frame, not an inner subcell).
    base = max(loops, key=lambda loop: _newell(loop).length())
    normal = _unit(_newell(base))
    all_points = [point for loop in loops for point in loop]
    origin = QVector3D(0.0, 0.0, 0.0)
    for point in all_points:
        origin += point
    origin /= float(len(all_points))

    # Arbitrary in-plane basis, then rotating calipers on the convex hull
    # of all points projected into that basis.
    seed = None
    for loop in loops:
        for index in range(len(loop)):
            delta = loop[(index + 1) % len(loop)] - loop[index]
            delta = delta - normal * _dot(delta, normal)
            if delta.length() > EPS and (
                    seed is None or delta.length() > seed.length()):
                seed = delta
    if seed is None:
        raise ValueError("The selected cells have no usable boundary edge.")
    u0 = _unit(seed)
    v0 = _unit(_cross(normal, u0))
    projected = sorted({(round(_dot(point - origin, u0), 9),
                         round(_dot(point - origin, v0), 9))
                        for point in all_points})

    def hull(points):
        if len(points) <= 1:
            return points
        def turn(o, a, b):
            return ((a[0] - o[0]) * (b[1] - o[1])
                    - (a[1] - o[1]) * (b[0] - o[0]))
        lower = []
        for point in points:
            while len(lower) >= 2 and turn(lower[-2], lower[-1], point) <= 0:
                lower.pop()
            lower.append(point)
        upper = []
        for point in reversed(points):
            while len(upper) >= 2 and turn(upper[-2], upper[-1], point) <= 0:
                upper.pop()
            upper.append(point)
        return lower[:-1] + upper[:-1]

    outline = hull(projected)
    best = None
    if len(outline) >= 2:
        for index in range(len(outline)):
            a = outline[index]
            b = outline[(index + 1) % len(outline)]
            angle = math.atan2(b[1] - a[1], b[0] - a[0])
            cosine, sine = math.cos(angle), math.sin(angle)
            xs = [x * cosine + y * sine for x, y in projected]
            ys = [-x * sine + y * cosine for x, y in projected]
            area = (max(xs) - min(xs)) * (max(ys) - min(ys))
            if best is None or area < best[0] - 1.0e-12:
                best = (area, angle)
    angle = best[1] if best else 0.0
    if outline:
        # Centre on the hull, not the vertex average: keyhole loops repeat
        # bridge vertices and would shift the motif off centre.
        origin = (origin
                  + u0 * (sum(q[0] for q in outline) / len(outline))
                  + v0 * (sum(q[1] for q in outline) / len(outline)))
    u = _unit(u0 * math.cos(angle) + v0 * math.sin(angle))
    v = _unit(_cross(normal, u))
    # Require all source loops to share one plane and orientation.
    for loop in loops:
        loop_normal = _unit(_newell(loop))
        if abs(_dot(loop_normal, normal)) < 0.98:
            raise ValueError("All selected closed cells must be approximately coplanar.")
        if any(abs(_dot(point - origin, normal)) > 1.0e-4 for point in loop):
            raise ValueError("Selected cells must lie in the same source plane.")
    return origin, u, v, normal


def _clip_voronoi_cell(seed, other_seeds, bounds):
    """Clip a rectangular polygon against perpendicular bisectors."""
    x0, x1, y0, y1 = bounds
    polygon = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    sx, sy = seed
    for ox, oy in other_seeds:
        # Points closer to seed than to the competing seed satisfy A*x+B*y<=C.
        a, b = 2.0 * (ox - sx), 2.0 * (oy - sy)
        c = ox * ox + oy * oy - sx * sx - sy * sy
        if abs(a) + abs(b) <= EPS:
            continue
        clipped = []
        for i, current in enumerate(polygon):
            following = polygon[(i + 1) % len(polygon)]
            fc = a * current[0] + b * current[1] - c
            fn = a * following[0] + b * following[1] - c
            inside_c, inside_n = fc <= EPS, fn <= EPS
            if inside_c:
                clipped.append(current)
            if inside_c != inside_n:
                denom = fc - fn
                if abs(denom) > EPS:
                    t = fc / denom
                    clipped.append((current[0] + (following[0] - current[0]) * t,
                                    current[1] + (following[1] - current[1]) * t))
        polygon = clipped
        if len(polygon) < 3:
            return []
    return polygon


def _procedural_cells(mode, bounds, pitch_x, pitch_y, rng):
    """Generate genuinely new hexagonal or Voronoi cells in source-plane UV."""
    x0, x1, y0, y1 = bounds
    polygons = []
    if mode == "Hexagonal":
        radius = min(pitch_x, pitch_y) * 0.5
        dx, dy = 1.5 * radius, math.sqrt(3.0) * radius
        row = 0
        y = y0 - dy
        while y <= y1 + dy:
            x = x0 - 2.0 * radius + (0.75 * radius if row % 2 else 0.0)
            while x <= x1 + 2.0 * radius:
                polygons.append([(x + radius * math.cos(math.radians(60 * k)),
                                  y + radius * math.sin(math.radians(60 * k)))
                                 for k in range(6)])
                x += dx
            y += dy
            row += 1
        return polygons
    if mode == "Voronoi":
        spacing = max(min(pitch_x, pitch_y) * 0.8, EPS * 10)
        seeds = []
        y = y0 - spacing
        while y <= y1 + spacing:
            x = x0 - spacing
            while x <= x1 + spacing:
                seeds.append((x + rng.uniform(-0.28, 0.28) * spacing,
                              y + rng.uniform(-0.28, 0.28) * spacing))
                x += spacing
            y += spacing
        clip_bounds = (x0, x1, y0, y1)
        for seed in seeds:
            polygon = _clip_voronoi_cell(seed, seeds, clip_bounds)
            if len(polygon) >= 3:
                polygons.append(polygon)
        return polygons
    return polygons



def _triangulate_face_polygons(face, loop_points=None):
    """Triangulate a polygon face (outer loop plus optional hole loops).

    IngeTrazo's ``Face.triangulate`` can leave T-junctions on loops with
    holes or with dense collinear/keyhole points, which makes the solid
    invalid for the boolean kernel. Project the face onto its own plane and
    let manifold3d's robust earcut triangulate outer + holes.
    """
    if loop_points is not None:
        loop = list(loop_points)
    else:
        loop = [_v(point) for point in (getattr(face, "loop", None) or [])]
    holes = []
    for hole in list(getattr(face, "holes", None) or []):
        cleaned = [_v(point) for point in (hole or [])]
        if len(cleaned) >= 3:
            holes.append(cleaned)
    if len(loop) < 3:
        return None
    normal_vector = _newell(loop)
    if normal_vector.length() <= EPS:
        return None
    # Fast path: convex polygons without holes (most cell caps and walls).
    # Corners are fanned, then every corner-to-corner border is subdivided
    # again at its collinear sample points so the cap keeps sharing all the
    # small segments of the adjacent walls.
    if not holes and len(loop) <= 512:
        try:
            unit_normal = _unit(normal_vector)
        except ValueError:
            unit_normal = None
        if unit_normal is not None:
            count = len(loop)
            max_edge = 0.0
            for index in range(count):
                length = (loop[(index + 1) % count] - loop[index]).length()
                if length > max_edge:
                    max_edge = length
            turn_tolerance = max(1.0e-12, 1.0e-9 * max_edge * max_edge)
            corner_indices = []
            convex = True
            for index in range(count):
                a = loop[index - 1]
                b = loop[index]
                c = loop[(index + 1) % count]
                turn = _dot(_cross(b - a, c - b), unit_normal)
                if turn < -turn_tolerance:
                    convex = False
                    break
                if abs(turn) > turn_tolerance:
                    corner_indices.append(index)
            if convex and len(corner_indices) >= 3:
                corner_count = len(corner_indices)
                chains = {}
                for index in range(corner_count):
                    start = corner_indices[index]
                    end = corner_indices[(index + 1) % corner_count]
                    if (end - start) % count <= 1:
                        continue
                    chain = [loop[start]]
                    cursor = (start + 1) % count
                    while True:
                        chain.append(loop[cursor])
                        if cursor == end:
                            break
                        cursor = (cursor + 1) % count
                    chains[(_key(loop[start]), _key(loop[end]))] = chain
                corners = [loop[index] for index in corner_indices]
                if not chains:
                    return [[corners[0], corners[index], corners[index + 1]]
                            for index in range(1, corner_count - 1)]
                result = []
                stack = [(corners[0], corners[index], corners[index + 1])
                         for index in range(corner_count - 2, 0, -1)]
                while stack:
                    a, b, c = stack.pop()
                    split = False
                    for x, y, z in ((a, b, c), (b, c, a), (c, a, b)):
                        chain = chains.get((_key(x), _key(y)))
                        if not chain:
                            continue
                        for index in range(len(chain) - 1):
                            stack.append((chain[index], chain[index + 1], z))
                        split = True
                        break
                    if not split and _cross(b - a, c - a).length() > EPS:
                        result.append([a, b, c])
                if result:
                    return result
    base = loop[0]
    u = None
    for point in loop[1:]:
        delta = point - base
        if delta.length() > EPS:
            try:
                u = _unit(delta)
            except ValueError:
                u = None
            break
    if u is None:
        return None
    try:
        normal = _unit(normal_vector)
        w = _unit(_cross(normal, u))
    except ValueError:
        return None

    def project(points):
        return [(_dot(point - base, u), _dot(point - base, w))
                for point in points]

    def signed_area(points):
        total = 0.0
        for index in range(len(points)):
            a = points[index]
            b = points[(index + 1) % len(points)]
            total += a[0] * b[1] - a[1] * b[0]
        return total * 0.5

    outer_2d = project(loop)
    if signed_area(outer_2d) < 0.0:
        loop = list(reversed(loop))
        outer_2d = list(reversed(outer_2d))
    polygons = [outer_2d]
    all_points = list(loop)
    for hole in holes:
        hole_2d = project(hole)
        if signed_area(hole_2d) > 0.0:
            hole = list(reversed(hole))
            hole_2d = list(reversed(hole_2d))
        polygons.append(hole_2d)
        all_points.extend(hole)
    try:
        from manifold3d import triangulate
        indices = np.asarray(triangulate(polygons), dtype=np.int64)
    except Exception:
        return None
    if indices.ndim != 2 or indices.shape[1] != 3:
        return None
    valid_rows = []
    for row in indices:
        try:
            corners = [all_points[int(index)] for index in row]
        except (IndexError, ValueError):
            continue
        if len({_key(point) for point in corners}) == 3:
            valid_rows.append([int(index) for index in row])
    if not valid_rows:
        return None

    # manifold3d.triangulate drops collinear vertices on polygon borders.
    # Those vertices are real corners of the adjacent walls of a cell cap,
    # so restore them by splitting triangle edges at any boundary point that
    # lies between their endpoints. Without this the caps and walls meet at
    # T-junctions and the solid is rejected as non-manifold.
    coords_2d = []
    for polygon in polygons:
        coords_2d.extend(polygon)
    split_cache = {}

    def edge_splits(first, second):
        key = (first, second)
        cached = split_cache.get(key)
        if cached is not None:
            return cached
        ax, ay = coords_2d[first]
        bx, by = coords_2d[second]
        dx, dy = bx - ax, by - ay
        length_sq = dx * dx + dy * dy
        if length_sq <= EPS * EPS:
            split_cache[key] = ()
            return ()
        length = math.sqrt(length_sq)
        tolerance = 1.0e-6 * max(1.0, length)
        found = []
        for index, (px, py) in enumerate(coords_2d):
            if index == first or index == second:
                continue
            vx, vy = px - ax, py - ay
            cross = dx * vy - dy * vx
            if abs(cross) > tolerance * length:
                continue
            t = (vx * dx + vy * dy) / length_sq
            if t <= 1.0e-9 or t >= 1.0 - 1.0e-9:
                continue
            if math.hypot(vx - dx * t, vy - dy * t) > tolerance:
                continue
            found.append((t, index))
        found.sort()
        result = tuple(index for _, index in found)
        split_cache[key] = result
        return result

    refined = []
    stack = [tuple(row) for row in valid_rows]
    while stack:
        a, b, c = stack.pop()
        split_done = False
        for first, second, opposite in ((a, b, c), (b, c, a), (c, a, b)):
            extra = edge_splits(first, second)
            if extra:
                chain = [first] + list(extra) + [second]
                for index in range(len(chain) - 1):
                    stack.append((chain[index], chain[index + 1], opposite))
                split_done = True
                break
        if not split_done:
            refined.append((a, b, c))
    result = []
    for row in refined:
        corners = [all_points[index] for index in row]
        if len({_key(point) for point in corners}) == 3:
            result.append(corners)
    return result or None


def _merge_coplanar_faces(mesh, keep_segments=None):
    """Merge coplanar, edge-connected boolean triangles into clean faces.

    Manifold3D returns a triangle soup after every union/subtraction. Left
    that way the generated cells look exploded/triangulated in IngeTrazo.
    Each coplanar connected component is dissolved back into one polygon
    (holes included); edges on ``keep_segments`` stay as free hidden lines.
    """
    dissolve = getattr(mesh, "dissolve_coplanar_region", None)
    if not callable(dissolve):
        return 0
    faces = list(getattr(mesh, "faces", None) or [])
    if len(faces) < 2 or len(faces) > MAX_CLEAN_FACES:
        return 0

    def face_keys(face):
        points = [_v(vertex)
                  for vertex in (getattr(face, "vertices", None) or [])]
        return [_key(point) for point in points]

    normals, offsets, face_edge_keys = [], [], []
    edge_faces = {}
    for face_index, face in enumerate(faces):
        keys = face_keys(face)
        points = [_v(vertex)
                  for vertex in (getattr(face, "vertices", None) or [])]
        normal = None
        offset = 0.0
        if len(points) >= 3:
            newell = _newell(points)
            if newell.length() > EPS:
                try:
                    normal = _unit(newell)
                    offset = _dot(normal, points[0])
                except ValueError:
                    normal = None
        normals.append(normal)
        offsets.append(offset)
        keys_for_edges = []
        if normal is not None:
            for index in range(len(keys)):
                a, b = keys[index], keys[(index + 1) % len(keys)]
                key = (a, b) if a <= b else (b, a)
                keys_for_edges.append(key)
                edge_faces.setdefault(key, []).append(face_index)
        face_edge_keys.append(keys_for_edges)

    keep_edges = []
    if keep_segments:
        for edge in list(getattr(mesh, "edges", None) or []):
            try:
                start = _v(edge.v0.position)
                end = _v(edge.v1.position)
            except Exception:
                continue
            for first, second in keep_segments:
                tolerance = max(1.0e-5, 1.0e-5 * (second - first).length())
                if _point_on_segment(start, first, second, tolerance) and \
                        _point_on_segment(end, first, second, tolerance):
                    keep_edges.append(edge)
                    break

    visited = set()
    merged = 0
    for seed in range(len(faces)):
        if seed in visited or normals[seed] is None:
            continue
        seed_normal = normals[seed]
        seed_offset = offsets[seed]
        stack = [seed]
        visited.add(seed)
        component = []
        while stack:
            current = stack.pop()
            component.append(current)
            for key in face_edge_keys[current]:
                for other in edge_faces.get(key, ()):
                    if other in visited or normals[other] is None:
                        continue
                    if _dot(seed_normal, normals[other]) < 1.0 - 1.0e-5:
                        continue
                    if abs(seed_offset - offsets[other]) > \
                            max(1.0e-4, 1.0e-5 * abs(seed_offset)):
                        continue
                    visited.add(other)
                    stack.append(other)
        if len(component) < 2 or len(component) > MAX_CLEAN_COMPONENT:
            continue
        component_faces = [faces[index] for index in component]
        component_keep = []
        if keep_edges:
            wanted = {id(face) for face in component_faces}
            for edge in keep_edges:
                try:
                    linked = list(getattr(edge, "faces", None) or [])
                except Exception:
                    linked = []
                if any(id(face) in wanted for face in linked):
                    component_keep.append(edge)
        try:
            if component_keep:
                try:
                    result = dissolve(component_faces, keep=component_keep)
                except TypeError:
                    result = dissolve(component_faces)
            else:
                result = dissolve(component_faces)
        except Exception:
            result = None
        if result is not None:
            merged += len(component) - 1
    return merged


def _repair_t_junctions(mesh, split_points):
    """Split face edges that pass over another face's existing vertices.

    Boolean kernels can return zero-area fan triangles along collinear
    borders where coplanar caps meet. Dropping those slivers removes the
    boundary segmentation, leaving the dissolved cap with long edges while
    the adjacent walls still have the intermediate vertices (a T-junction).
    Re-split the edges at those existing vertices so the mesh stays watertight.
    """
    if not split_points:
        return 0
    split_at = getattr(mesh, "split_edge_at", None)
    find_edge = getattr(mesh, "find_edge", None)
    if not callable(split_at) or not callable(find_edge):
        return 0
    edges = list(getattr(mesh, "edges", None) or [])
    if not edges:
        return 0
    candidates = []
    seen_vertices = set()
    for point in split_points:
        try:
            vertex = mesh.vertex_at(point)
        except Exception:
            vertex = None
        if vertex is None:
            continue
        try:
            position = _v(vertex.position)
        except Exception:
            continue
        vertex_key = _key(position)
        if vertex_key in seen_vertices:
            continue
        seen_vertices.add(vertex_key)
        candidates.append((position, vertex))
    if not candidates:
        return 0

    a_points = np.empty((len(edges), 3), dtype=np.float64)
    b_points = np.empty((len(edges), 3), dtype=np.float64)
    for index, edge in enumerate(edges):
        try:
            a = _v(edge.v0.position)
            b = _v(edge.v1.position)
        except Exception:
            a = b = QVector3D(0.0, 0.0, 0.0)
        a_points[index] = (a.x(), a.y(), a.z())
        b_points[index] = (b.x(), b.y(), b.z())
    vectors = b_points - a_points
    lengths_sq = np.einsum("ij,ij->i", vectors, vectors)
    valid = lengths_sq > 1.0e-12
    safe_lengths = np.where(valid, lengths_sq, 1.0)
    tolerance = 1.0e-5
    per_edge = {}
    for position, vertex in candidates:
        point = np.array((position.x(), position.y(), position.z()),
                         dtype=np.float64)
        relative = point[None, :] - a_points
        t = np.einsum("ij,ij->i", relative, vectors) / safe_lengths
        clamped = np.clip(t, 0.0, 1.0)
        closest = a_points + vectors * clamped[:, None]
        delta = point[None, :] - closest
        distance_sq = np.einsum("ij,ij->i", delta, delta)
        inside = (valid & (distance_sq <= tolerance * tolerance) &
                  (t > 1.0e-6) & (t < 1.0 - 1.0e-6))
        for index in np.nonzero(inside)[0]:
            edge_index = int(index)
            if (position - _v(edges[edge_index].v0.position)).length() <= tolerance \
                    or (position - _v(edges[edge_index].v1.position)).length() <= tolerance:
                continue
            per_edge.setdefault(edge_index, []).append(
                (float(t[index]), vertex))
    repaired = 0
    for edge_index, matches in per_edge.items():
        edge = edges[edge_index]
        left_vertex, right_vertex = edge.v0, edge.v1
        matches.sort(key=lambda item: item[0])
        for _, vertex in matches:
            current = find_edge(left_vertex, right_vertex)
            if current is None:
                continue
            try:
                result = split_at(current, vertex)
            except Exception:
                continue
            if result is not None:
                repaired += 1
                left_vertex = vertex
    return repaired


def _mesh_to_manifold(mesh):
    """Convert an IngeTrazo mesh into a Manifold3D solid.

    Polygon faces are triangulated for the boolean kernel. The source
    IngeTrazo mesh is not modified.
    """
    from manifold3d import Manifold, Mesh as ManifoldMesh

    vertices = []
    vertex_lookup = {}
    triangles = []

    def vertex_index(point):
        key = _key(point)
        found = vertex_lookup.get(key)
        if found is not None:
            return found
        index = len(vertices)
        vertices.append((float(point.x()), float(point.y()), float(point.z())))
        vertex_lookup[key] = index
        return index

    for face in list(getattr(mesh, "faces", None) or []):
        points = [_v(point) for point in (getattr(face, "vertices", None) or [])]
        if len(points) < 3:
            continue
        if len(points) == 3 and not getattr(face, "holes", None):
            indices = [vertex_index(point) for point in points]
            if len(set(indices)) == 3:
                triangles.append(tuple(indices))
            continue
        # Triangulate the polygon (outer loop + optional holes) in its own
        # plane; manifold3d's earcut handles concave outlines, keyhole/bridge
        # loops with collinear samples and separate holes without leaving
        # T-junctions that would make the cell solid non-manifold.
        triangles_from_face = _triangulate_face_polygons(face, points)
        if triangles_from_face is None:
            # Fallback for older manifold3d builds without ``triangulate``:
            # use IngeTrazo's own polygon triangulator, then a plain fan.
            triangulate = getattr(face, "triangulate", None)
            if callable(triangulate):
                try:
                    raw_triangles = triangulate()
                except Exception:
                    raw_triangles = None
                if raw_triangles:
                    triangles_from_face = []
                    for tri in raw_triangles:
                        try:
                            corners = [_v(point) for point in tri]
                        except Exception:
                            continue
                        if len(corners) == 3:
                            triangles_from_face.append(corners)
                    if not triangles_from_face:
                        triangles_from_face = None
        if triangles_from_face:
            for corners in triangles_from_face:
                if len(corners) != 3:
                    continue
                indices = [vertex_index(point) for point in corners]
                if len(set(indices)) == 3:
                    triangles.append(tuple(indices))
            continue
        ring = [vertex_index(point) for point in points]
        for i in range(1, len(ring) - 1):
            if len({ring[0], ring[i], ring[i + 1]}) == 3:
                triangles.append((ring[0], ring[i], ring[i + 1]))

    if not vertices or not triangles:
        raise ValueError("A cell produced no faces for boolean union.")
    solid = Manifold(ManifoldMesh(
        vert_properties=np.asarray(vertices, dtype=np.float64),
        tri_verts=np.asarray(triangles, dtype=np.uint32),
    ))
    if solid.is_empty():
        raise ValueError(
            "A cell is not a valid closed solid. Boolean union requires "
            "non-zero extrusion and watertight cell geometry.")
    return solid


def _manifold_to_mesh(solid, keep_segments=None):
    """Convert a boolean result back to an IngeTrazo Mesh.

    Boolean kernels return triangles; coplanar, edge-connected triangles are
    merged back into clean polygonal faces (with holes) so the result is a
    proper solid instead of a triangulated fragment soup. Edges lying on
    ``keep_segments`` (projected hidden keyhole bridges) are kept through the
    merge so ``_mark_hidden_segments`` can still hide them.
    """
    from core.mesh import Mesh

    data = solid.to_mesh()
    vertices = np.asarray(data.vert_properties, dtype=np.float64)[:, :3]
    triangles = np.asarray(data.tri_verts, dtype=np.uint32)
    output = Mesh()
    split_points = []
    split_seen = set()

    def remember_split_points(points):
        for point in points:
            key = _key(point)
            if key in split_seen:
                continue
            split_seen.add(key)
            split_points.append(point)

    for tri in triangles:
        points = [QVector3D(float(vertices[i][0]),
                            float(vertices[i][1]),
                            float(vertices[i][2])) for i in tri]
        # Boolean kernels can leave zero-area slivers where two materials
        # touch; those would show up as broken loose triangles.
        edges = [points[1] - points[0], points[2] - points[1],
                 points[0] - points[2]]
        longest = max(edge.length() for edge in edges)
        # Mesh.add_face welds vertices closer than ~1e-5 m, collapsing those
        # slivers into broken faces with repeated corners; drop them first.
        if longest <= 1.0e-5 or min(edge.length() for edge in edges) <= 1.0e-5:
            remember_split_points(points)
            continue
        if _cross(points[1] - points[0],
                  points[2] - points[0]).length() <= EPS * longest:
            remember_split_points(points)
            continue
        output.add_face(points)
    if not getattr(output, "faces", None):
        raise ValueError("Boolean union returned an empty mesh.")
    try:
        _merge_coplanar_faces(output, keep_segments=keep_segments)
    except Exception:
        pass
    try:
        _repair_t_junctions(output, split_points)
    except Exception:
        pass
    return output


def _batch_boolean(solids, operation):
    """Run manifold3d's batch boolean; raises AttributeError/ImportError on old builds."""
    from manifold3d import Manifold, OpType
    op = OpType.Add if operation == "add" else OpType.Subtract
    batch = getattr(Manifold, "batch_boolean")
    return batch(list(solids), op)


def _union_solids(solids):
    """Boolean addition of solids, removing internal walls and shared voids."""
    solids = list(solids)
    if not solids:
        raise ValueError("There are no valid cell solids to unite.")
    if len(solids) == 1:
        return solids[0]
    try:
        fused = _batch_boolean(solids, "add")
        if fused.is_empty():
            raise ValueError("Boolean union failed and returned an empty solid.")
        return fused
    except (ImportError, AttributeError):
        pass
    fused = solids[0]
    for solid in solids[1:]:
        fused = fused + solid
        if fused.is_empty():
            raise ValueError("Boolean union failed and returned an empty solid.")
    return fused


def _subtract_solids(base, cutters):
    """Boolean difference removing every cutter volume from ``base``."""
    cutters = [cutter for cutter in cutters if cutter is not None]
    if not cutters:
        return base
    try:
        return _batch_boolean([base] + cutters, "subtract")
    except (ImportError, AttributeError):
        pass
    result = base
    for cutter in cutters:
        if result.is_empty():
            break
        result = result - cutter
    return result


def _boolean_union_cells(cell_solids):
    """Fuse all cell volumes, removing internal walls and shared voids."""
    return _union_solids(cell_solids)


def _material_buckets(records):
    """Group source subcells by material, preserving first-appearance order."""
    buckets = {}
    for index, record in enumerate(records):
        key = record["material_key"]
        bucket = buckets.get(key)
        if bucket is None:
            bucket = {
                "key": key,
                "label": record.get("material_label") or "Material",
                "color": record.get("color"),
                "indices": [],
            }
            buckets[key] = bucket
        bucket["indices"].append(index)
        if bucket["color"] is None and record.get("color") is not None:
            bucket["color"] = tuple(record["color"])[:3]
    return list(buckets.values())


def _prepare_pattern(loops, scale, distribution_mode):
    """Build the shared cell pattern in source-plane UV coordinates.

    All selected subcells (whatever their material) define one cell together,
    so every material's cells land on the same grid and subcells align.
    """
    origin, u, v, normal = _cell_frame(loops)
    scale = float(scale)
    distribution_mode = _normalize_distribution_mode(distribution_mode)
    if scale <= EPS:
        raise ValueError("Scale must be greater than zero.")
    # Scale mode fits the unscaled reference to every target face; the Cell
    # scale value then acts as a relative multiplier around the cell centre.
    coordinate_scale = 1.0 if distribution_mode == "Scale" else scale

    local_loops = []
    all_local = []
    for loop in loops:
        local = []
        for point in loop:
            delta = point - origin
            x, y = (_dot(delta, u) * coordinate_scale,
                    _dot(delta, v) * coordinate_scale)
            local.append((x, y))
            all_local.append((x, y))
        local_loops.append(local)

    min_x = min(point[0] for point in all_local)
    max_x = max(point[0] for point in all_local)
    min_y = min(point[1] for point in all_local)
    max_y = max(point[1] for point in all_local)
    pitch_x, pitch_y = max_x - min_x, max_y - min_y
    if pitch_x <= EPS or pitch_y <= EPS:
        raise ValueError("The selected cell pattern has zero width or height.")

    return {
        "origin": origin, "u": u, "v": v, "normal": normal,
        "local_loops": local_loops, "bounds": (min_x, max_x, min_y, max_y),
        "pitch": (pitch_x, pitch_y), "mode": distribution_mode,
        "reference_scale": scale,
        "target_origin": (origin, u, v),
    }


def _plan_instances(pattern, triangles):
    """Return cell loops, whether the mode is procedural, and transform tuples.

    Each non-procedural transform is
    ``(shift_x, shift_y, cell_scale, angle_degrees, centre_x, centre_y)`` in
    the pattern's local plane coordinates, so mesh/object copies can be placed
    with exactly the same distribution as projected face cells.
    """
    origin = pattern["origin"]
    u, v = pattern["u"], pattern["v"]
    mode = pattern["mode"]
    local_loops = pattern["local_loops"]
    min_x, max_x, min_y, max_y = pattern["bounds"]
    pitch_x, pitch_y = pattern["pitch"]

    # Determine the target's footprint in the cell's projection plane.
    target_points = [point for triangle in triangles for point in triangle]
    target_uv = [(_dot(point - origin, u), _dot(point - origin, v))
                 for point in target_points]
    low_x = min(p[0] for p in target_uv) - pitch_x
    high_x = max(p[0] for p in target_uv) + pitch_x
    low_y = min(p[1] for p in target_uv) - pitch_y
    high_y = max(p[1] for p in target_uv) + pitch_y
    columns = int(math.ceil((high_x - low_x) / pitch_x))
    rows = int(math.ceil((high_y - low_y) / pitch_y))
    if columns * rows > MAX_CELLS:
        raise ValueError(
            f"The requested pattern exceeds the {MAX_CELLS:,} cell safety limit. "
            "Increase Cell scale.")

    import random
    jitter = random.Random(7319)

    instances = []
    transforms = []
    cx, cy = (min_x + max_x) * 0.5, (min_y + max_y) * 0.5
    for row in range(rows + 1):
        for column in range(columns + 1):
            shift_x = low_x + column * pitch_x - min_x
            shift_y = low_y + row * pitch_y - min_y
            cell_scale = 1.0
            angle = 0.0
            if mode == "Randomize":
                shift_x += jitter.uniform(-0.18, 0.18) * pitch_x
                shift_y += jitter.uniform(-0.18, 0.18) * pitch_y
                angle = jitter.uniform(-12.0, 12.0)
            transformed = []
            radians = math.radians(angle)
            cosine, sine = math.cos(radians), math.sin(radians)
            for loop in local_loops:
                transformed_loop = []
                for x, y in loop:
                    x, y = (x - cx) * cell_scale, (y - cy) * cell_scale
                    rx, ry = x * cosine - y * sine, x * sine + y * cosine
                    transformed_loop.append((rx + cx + shift_x,
                                             ry + cy + shift_y))
                transformed.append(transformed_loop)
            instances.append(transformed)
            transforms.append((shift_x, shift_y, cell_scale, angle, cx, cy))
            if len(instances) > MAX_CELLS:
                raise ValueError(
                    f"The requested pattern exceeds the {MAX_CELLS:,} cell safety limit.")
    return instances, False, transforms


def _inset_loop(loop, gap):
    if gap <= EPS or len(loop) < 3:
        return loop
    centre = QVector3D(0.0, 0.0, 0.0)
    for point in loop:
        centre += point
    centre /= float(len(loop))
    radius = max((point - centre).length() for point in loop)
    factor = max(0.05, 1.0 - gap / max(radius, EPS))
    return [centre + (point - centre) * factor for point in loop]


def _generate_groups(scene, records, scale, distribution_mode, edge_step,
                     cell_gap, extrusion, material_configs=None,
                     triangles=None, source_kind="faces", source_names=(),
                     target_cells=None, color_mode="original",
                     gradient_colors=None):
    """Generate one Group per source material with non-overlapping volumes.

    Same-material cells are boolean-added into one solid per material. Solids
    of different materials are then boolean-subtracted from each other in
    material order, so two subcells with different materials never occupy the
    same space.

    In Scale mode each target face is one surface cell: the reference is
    fitted and aligned to every face instead of being placed by a grid.
    """
    loops = _validate_source_faces([record["points"] for record in records])
    requested_mode = _normalize_distribution_mode(distribution_mode)
    if target_cells is None and requested_mode == "Scale":
        target_cells = _selected_target_cells(scene)
    if triangles is None:
        triangles = _selected_target_triangles(scene, cells=target_cells)
    pattern = _prepare_pattern(loops, scale, distribution_mode)
    distribution_mode = pattern["mode"]
    if distribution_mode == "Scale":
        if not target_cells:
            raise ValueError(
                "Scale mode requires at least one target surface face as a cell.")
        instances = [pattern["local_loops"] for _ in target_cells]
        mappers = [_reference_scale_mapper(pattern, cell)
                   for cell in target_cells]
        cell_frames = list(target_cells)
        procedural = False
    else:
        instances, procedural, _transforms = _plan_instances(pattern, triangles)
        mappers = None
        cell_frames = None
    origin = pattern["origin"]
    u, v, normal = pattern["u"], pattern["v"], pattern["normal"]

    buckets = _material_buckets(records)
    if procedural and buckets:
        # Generated Hexagonal/Voronoi cells are new shapes, not copies of
        # selected subcells; the first material's extrusion/paint styles them.
        first = dict(buckets[0])
        first["indices"] = None
        buckets = [first]

    configs = material_configs or {}
    default_extrusion = float(extrusion)

    def config_for(bucket):
        config = configs.get(bucket["key"])
        if config is None:
            config = configs.get(str(bucket["key"]))
        if config is None:
            config = configs.get(bucket["label"])
        return dict(config or {})

    color_mode = _normalize_color_mode(color_mode)
    color_seed = random.randrange(1 << 30)
    styles = []
    for bucket_index, bucket in enumerate(buckets):
        config = config_for(bucket)
        try:
            height = float(config.get("extrusion", default_extrusion))
        except Exception:
            height = default_extrusion
        solid = abs(height) > EPS
        styles.append({
            "bucket": bucket,
            "bucket_index": bucket_index,
            "extrusion": height,
            "solid": solid,
            "solids": [],
            "surface_mesh": None if solid else Mesh(),
            "surface_faces": 0,
            "hidden_segments": [],
        })

    step = max(float(edge_step), 0.02)
    gap = max(0.0, float(cell_gap))
    created = 0
    skipped = 0

    for instance_index, instance in enumerate(instances):
        cell = cell_frames[instance_index] if cell_frames is not None else None
        mapper = mappers[instance_index] if mappers is not None else None
        projected_loops = []
        projected_normals = []
        projected_flags = []
        valid = True
        for loop_index, local_loop in enumerate(instance):
            projected_loop = []
            projected_loop_normals = []
            projected_loop_flags = []
            record_flags = None
            if not procedural and loop_index < len(records):
                record_flags = records[loop_index].get("hidden_segments")
            mapped_vertices = None
            if cell is not None:
                mapped_vertices = [mapper(point_x, point_y)
                                   for point_x, point_y in local_loop]
            for index, (x, y) in enumerate(local_loop):
                next_x, next_y = local_loop[(index + 1) % len(local_loop)]
                if cell is not None:
                    first = _cell_local_point(cell, *mapped_vertices[index])
                    second = _cell_local_point(
                        cell, *mapped_vertices[(index + 1) % len(local_loop)])
                    length = (second - first).length()
                else:
                    length = math.hypot(next_x - x, next_y - y)
                divisions = max(1, int(math.ceil(length / step)))
                hidden_edge = bool(
                    record_flags and index < len(record_flags) and
                    record_flags[index])
                for sample in range(divisions):
                    t = sample / divisions
                    sx = x + (next_x - x) * t
                    sy = y + (next_y - y) * t
                    if cell is not None:
                        local_x, local_y = mapper(sx, sy)
                        if not _point_in_polygon_2d(
                                local_x, local_y, cell["local_points"],
                                cell["tolerance"]):
                            valid = False
                            break
                        projected_loop.append(
                            _cell_local_point(cell, local_x, local_y))
                        projected_loop_normals.append(cell["normal"])
                        projected_loop_flags.append(hidden_edge)
                    else:
                        source_point = origin + u * sx + v * sy
                        hit = _project(source_point, normal, triangles)
                        if hit is None:
                            valid = False
                            break
                        projected_loop.append(hit[0])
                        projected_loop_normals.append(hit[1])
                        projected_loop_flags.append(hidden_edge)
                if not valid:
                    break
            if not valid or len(projected_loop) < 3:
                valid = False
                break
            projected_loops.append(projected_loop)
            projected_normals.append(projected_loop_normals)
            projected_flags.append(projected_loop_flags)
        if not valid:
            skipped += 1
            continue
        created += 1

        for style in styles:
            bucket = style["bucket"]
            indices = bucket["indices"]
            if indices is None:
                picks = list(range(len(projected_loops)))
            else:
                picks = [index for index in indices
                         if index < len(projected_loops)]
            if not picks:
                continue
            if style["solid"]:
                for loop_index in picks:
                    loop = _inset_loop(projected_loops[loop_index], gap)
                    loop_normals = projected_normals[loop_index]
                    flags = (projected_flags[loop_index]
                             if loop_index < len(projected_flags) else None)
                    if flags and len(flags) == len(loop):
                        height = float(style["extrusion"])
                        cap_average = QVector3D(0.0, 0.0, 0.0)
                        for loop_normal in loop_normals:
                            cap_average += loop_normal
                        try:
                            cap_average = _unit(cap_average)
                        except ValueError:
                            cap_average = normal
                        cap_offsets = [QVector3D(0.0, 0.0, 0.0)]
                        if abs(height) > EPS:
                            cap_offsets.append(cap_average * height)
                        for start, end in _projected_hidden_chains(loop, flags):
                            for cap_offset in cap_offsets:
                                style["hidden_segments"].append(
                                    (start + cap_offset, end + cap_offset))
                    # Each subcell becomes its own closed solid so the boolean
                    # kernel can safely add touching or overlapping subcells
                    # without relying on a non-manifold combined mesh.
                    cell_mesh = Mesh()
                    _add_filled_cell(cell_mesh, loop, loop_normals,
                                     style["extrusion"])
                    if not getattr(cell_mesh, "faces", None):
                        continue
                    try:
                        style["solids"].append(_mesh_to_manifold(cell_mesh))
                    except Exception as exc:
                        raise ValueError(
                            f"Cell {created} could not be prepared for boolean union "
                            f"(material '{bucket['label']}'): {exc}") from exc
            else:
                out_mesh = style["surface_mesh"]
                color = _mode_color(
                    bucket.get("color"), color_mode,
                    style["bucket_index"], len(styles),
                    instance_index, len(instances), color_seed,
                    gradient_colors)
                for loop_index in picks:
                    loop = _inset_loop(projected_loops[loop_index], gap)
                    points = [_v(point) for point in loop]
                    if len(points) < 3:
                        continue
                    out_mesh.add_face(points)
                    style["surface_faces"] += 1
                    if getattr(out_mesh, "faces", None):
                        flags = (projected_flags[loop_index]
                                 if loop_index < len(projected_flags) else None)
                        _mark_face_hidden_edges(out_mesh, out_mesh.faces[-1], flags)
                        record = (records[loop_index]
                                  if loop_index < len(records) else None)
                        attrs = dict(record.get("attrs") or {}) if record else {}
                        if color is not None:
                            attrs["color"] = tuple(color)[:3]
                            if color_mode != "original":
                                for field in ("mat", "material",
                                              "material_name", "mat_name",
                                              "material_ref", "material_data"):
                                    attrs.pop(field, None)
                        try:
                            out_mesh.faces[-1].attrs.update(attrs)
                        except Exception:
                            pass

    if created == 0:
        raise ValueError(
            "No cells could be projected onto the selected surface. Check the "
            "projection direction and selections.")

    groups = []
    # Volumes already claimed by earlier materials. Later materials are
    # trimmed against them so different materials never share space.
    occupied = []
    for style in styles:
        bucket = style["bucket"]
        trimmed = False
        if style["solid"]:
            if not style["solids"]:
                continue
            try:
                solid = _union_solids(style["solids"])
            except Exception as exc:
                raise ValueError(
                    "Boolean union between tessellation cells failed. Check that "
                    "the cells have non-zero extrusion and form closed solids. "
                    f"Material '{bucket['label']}': {exc}") from exc
            if solid.is_empty():
                continue
            if occupied:
                volume_before = solid.volume()
                solid = _subtract_solids(solid, occupied)
                if solid.is_empty():
                    continue
                trimmed = abs(volume_before - solid.volume()) > 1.0e-9
            occupied.append(solid)
            mesh = _manifold_to_mesh(solid,
                                     keep_segments=style["hidden_segments"])
            _mark_hidden_segments(mesh, style["hidden_segments"])
            boolean_state = True
        else:
            mesh = style["surface_mesh"]
            if not getattr(mesh, "faces", None):
                continue
            boolean_state = False

        label = bucket["label"]
        color = _mode_color(
            bucket.get("color"), color_mode, style["bucket_index"],
            len(styles), 0, 1, color_seed, gradient_colors)
        suffix = f" - {label}" if label else ""
        group = Group(mesh, name=f"{PLUGIN_NAME}{suffix}")
        if color is not None:
            try:
                group.material = {"color": tuple(color)[:3]}
            except Exception:
                pass
            # Surface faces already carry their per-instance colour in
            # random/gradient modes; only solids (one colour per bucket)
            # and original results are painted uniformly here.
            if style["solid"] or color_mode == "original":
                for face in list(getattr(mesh, "faces", None) or []):
                    try:
                        face.attrs["color"] = tuple(color)[:3]
                        if color_mode != "original":
                            for field in ("mat", "material",
                                          "material_name", "mat_name",
                                          "material_ref", "material_data"):
                                face.attrs.pop(field, None)
                    except Exception:
                        pass
        group.ext = {"scaled_tessellation": {
            "material": label or "No material (default)",
            "material_key": str(bucket["key"]),
            "color_mode": color_mode,
            "source_kind": source_kind,
            "source_object": ", ".join(source_names),
            "source_face_count": len(records),
            "created_instances": created,
            "skipped_instances": skipped,
            "scale": float(scale),
            "distribution_mode": str(distribution_mode),
            "edge_step": step,
            "cell_gap": gap,
            "boolean_union": boolean_state,
            "extrusion": style["extrusion"],
            "overlap_trimmed": trimmed,
            "hidden_edges": sum(
                1 for edge in list(getattr(mesh, "edges", None) or [])
                if getattr(edge, "hidden", False)),
        }}
        groups.append(group)
    return groups, created, skipped


def _generate_object_groups(scene, records, triangles, source_groups,
                            scale, distribution_mode, edge_step, cell_gap,
                            material_configs=None, source_names=(),
                            target_cells=None, color_mode="original",
                            gradient_colors=None):
    """Copy a 3D Group object as projected relief copies on the target.

    Every vertex of the source object is mapped from the object's local XY
    footprint through the same pattern transform used for face cells, its
    footprint is projected onto the target surface along both directions of
    the object's base normal, and its height above the base plane is added
    along the hit surface normal. Faces keep their source attributes and are
    collected into one output Group per material.

    In Scale mode each target face is one surface cell: the object's local
    footprint is fitted and aligned to every face and its height scales with
    the cell, instead of being repeated in a grid.
    """
    _validate_source_faces([record["points"] for record in records])
    scale = float(scale)
    distribution_mode = _normalize_distribution_mode(distribution_mode)
    if scale <= EPS:
        raise ValueError("Scale must be greater than zero.")
    if distribution_mode == "Scale" and target_cells is None:
        target_cells = _selected_target_cells(scene, exclude=source_groups)
    step = max(float(edge_step), 0.02)
    gap = max(0.0, float(cell_gap))
    origin, u, v, normal = _object_pattern_frame(records, source_groups)

    object_offsets = {}
    raw_local_points = []
    for record in records:
        for point in record["points"]:
            key = _key(point)
            if key in object_offsets:
                continue
            delta = point - origin
            offset = (_dot(delta, u), _dot(delta, v), _dot(delta, normal))
            object_offsets[key] = offset
            raw_local_points.append((offset[0], offset[1]))
    raw_min_x = min(point[0] for point in raw_local_points)
    raw_max_x = max(point[0] for point in raw_local_points)
    raw_min_y = min(point[1] for point in raw_local_points)
    raw_max_y = max(point[1] for point in raw_local_points)
    raw_width, raw_height = raw_max_x - raw_min_x, raw_max_y - raw_min_y
    if raw_width <= EPS or raw_height <= EPS:
        raise ValueError("The source object has zero width or height in its base plane.")

    mappers = None
    cell_metrics = None
    transforms = None
    if distribution_mode == "Scale":
        if not target_cells:
            raise ValueError(
                "Scale mode requires at least one target surface face as a cell.")
        pattern = {
            "origin": origin, "u": u, "v": v, "normal": normal,
            "local_loops": [],
            "bounds": (raw_min_x, raw_max_x, raw_min_y, raw_max_y),
            "pitch": (raw_width, raw_height), "mode": distribution_mode,
            "reference_scale": scale,
        }
        mappers = [_reference_scale_mapper(pattern, cell)
                   for cell in target_cells]
        cell_metrics = []
        for cell in target_cells:
            cell_min_x, cell_max_x, cell_min_y, cell_max_y = cell["bounds"]
            fit_x = (cell_max_x - cell_min_x) / raw_width
            fit_y = (cell_max_y - cell_min_y) / raw_height
            height_scale = scale * math.sqrt(max(0.0, fit_x * fit_y))
            cell_cx = (cell_min_x + cell_max_x) * 0.5
            cell_cy = (cell_min_y + cell_max_y) * 0.5
            radius = 0.5 * math.hypot((cell_max_x - cell_min_x) * scale,
                                      (cell_max_y - cell_min_y) * scale)
            gap_factor = 1.0
            if gap > EPS:
                gap_factor = max(0.05, 1.0 - gap / max(radius, EPS))
            cell_metrics.append((cell_cx, cell_cy, gap_factor, height_scale))
    else:
        local_points = [(x * scale, y * scale) for x, y in raw_local_points]
        min_x = min(point[0] for point in local_points)
        max_x = max(point[0] for point in local_points)
        min_y = min(point[1] for point in local_points)
        max_y = max(point[1] for point in local_points)
        pitch_x, pitch_y = max_x - min_x, max_y - min_y
        if pitch_x <= EPS or pitch_y <= EPS:
            raise ValueError("The source object has zero width or height in its base plane.")
        pattern = {
            "origin": origin, "u": u, "v": v, "normal": normal,
            "local_loops": [], "bounds": (min_x, max_x, min_y, max_y),
            "pitch": (pitch_x, pitch_y), "mode": str(distribution_mode),
            "reference_scale": scale,
        }
        instances, procedural, transforms = _plan_instances(pattern, triangles)
        if procedural or not transforms:
            raise ValueError(
                "No cells could be projected onto the selected surface. Check the "
                "projection direction and selections.")
        radius = max(math.hypot(x - (min_x + max_x) * 0.5,
                                y - (min_y + max_y) * 0.5)
                     for x, y in local_points)
        gap_factor = 1.0
        if gap > EPS:
            gap_factor = max(0.05, 1.0 - gap * scale / max(radius, EPS))

    color_mode = _normalize_color_mode(color_mode)
    color_seed = random.randrange(1 << 30)
    buckets = _material_buckets(records)
    out_meshes = {bucket["key"]: Mesh() for bucket in buckets}
    created = 0
    skipped = 0

    def mapped_instances():
        nonlocal skipped
        if distribution_mode == "Scale":
            for cell, mapper, metrics in zip(target_cells, mappers, cell_metrics):
                cell_cx, cell_cy, cell_gap_factor, height_scale = metrics
                mapped_cache = {}
                valid = True
                for key, (raw_x, raw_y, raw_h) in object_offsets.items():
                    local_x, local_y = mapper(raw_x, raw_y)
                    if not _point_in_polygon_2d(
                            local_x, local_y, cell["local_points"],
                            cell["tolerance"]):
                        valid = False
                        break
                    if cell_gap_factor != 1.0:
                        local_x = cell_cx + (local_x - cell_cx) * cell_gap_factor
                        local_y = cell_cy + (local_y - cell_cy) * cell_gap_factor
                    base = _cell_local_point(cell, local_x, local_y)
                    mapped_cache[key] = (
                        base + cell["normal"] * (raw_h * height_scale),
                        cell["normal"])
                if not valid:
                    skipped += 1
                    continue
                yield mapped_cache
            return
        for transform in transforms:
            shift_x, shift_y, cell_scale, angle, cx, cy = transform
            radians = math.radians(angle)
            cosine, sine = math.cos(radians), math.sin(radians)
            mapped_cache = {}
            valid = True
            for key, (raw_x, raw_y, raw_h) in object_offsets.items():
                x = raw_x * scale
                y = raw_y * scale
                height = raw_h * scale
                if gap_factor != 1.0:
                    x = cx + (x - cx) * gap_factor
                    y = cy + (y - cy) * gap_factor
                x = (x - cx) * cell_scale
                y = (y - cy) * cell_scale
                rx = x * cosine - y * sine + cx + shift_x
                ry = x * sine + y * cosine + cy + shift_y
                base = origin + u * rx + v * ry
                hit = _project(base, normal, triangles)
                if hit is None:
                    valid = False
                    break
                projected, surface_normal = hit
                mapped_cache[key] = (
                    projected + surface_normal * (height * cell_scale),
                    surface_normal)
            if not valid:
                skipped += 1
                continue
            yield mapped_cache

    instance_total = (len(target_cells) if distribution_mode == "Scale"
                      and target_cells else max(1, len(transforms or [])))
    for instance_index, mapped_cache in enumerate(mapped_instances()):
        created += 1

        for bucket_index, bucket in enumerate(buckets):
            out_mesh = out_meshes[bucket["key"]]
            color = _mode_color(
                bucket.get("color"), color_mode, bucket_index,
                len(buckets), instance_index, instance_total, color_seed,
                gradient_colors)
            for index in bucket["indices"]:
                record = records[index]
                points = record["points"]
                mapped = [mapped_cache[_key(point)][0] for point in points]
                if len(mapped) < 3:
                    continue
                first_normal = mapped_cache[_key(points[0])][1]
                flags = record.get("hidden_segments")
                try:
                    source_side = _dot(_unit(_newell(points)), normal)
                    mapped_normal = _unit(_newell(mapped))
                    if abs(source_side) > 0.2 and \
                            _dot(mapped_normal, first_normal) * source_side < 0.0:
                        mapped = list(reversed(mapped))
                        if flags:
                            count = len(flags)
                            flags = [flags[(count - 2 - position) % count]
                                     for position in range(count)]
                except Exception:
                    pass
                out_mesh.add_face(mapped)
                if getattr(out_mesh, "faces", None):
                    _mark_face_hidden_edges(out_mesh, out_mesh.faces[-1], flags)
                    attrs = dict(record.get("attrs") or {})
                    if color is not None:
                        attrs["color"] = tuple(color)[:3]
                        if color_mode != "original":
                            for field in ("mat", "material",
                                          "material_name", "mat_name",
                                          "material_ref", "material_data"):
                                attrs.pop(field, None)
                    try:
                        out_mesh.faces[-1].attrs.update(attrs)
                    except Exception:
                        pass

    if created == 0:
        raise ValueError(
            "No cells could be projected onto the selected surface. Check the "
            "projection direction and selections.")

    groups = []
    for bucket_index, bucket in enumerate(buckets):
        mesh = out_meshes[bucket["key"]]
        if not getattr(mesh, "faces", None):
            continue
        label = bucket["label"]
        color = _mode_color(
            bucket.get("color"), color_mode, bucket_index,
            len(buckets), 0, 1, color_seed, gradient_colors)
        suffix = f" - {label}" if label else ""
        group = Group(mesh, name=f"{PLUGIN_NAME}{suffix}")
        if color is not None:
            try:
                group.material = {"color": tuple(color)[:3]}
            except Exception:
                pass
        group.ext = {"scaled_tessellation": {
            "material": label or "No material (default)",
            "material_key": str(bucket["key"]),
            "source_kind": "object",
            "source_object": ", ".join(source_names),
            "source_face_count": len(records),
            "bucket_face_count": len(bucket["indices"]),
            "created_instances": created,
            "skipped_instances": skipped,
            "scale": scale,
            "distribution_mode": str(distribution_mode),
            "edge_step": step,
            "cell_gap": gap,
            "boolean_union": False,
            "geometry_copy": True,
            "object_relief": True,
            "extrusion": 0.0,
            "overlap_trimmed": False,
            "hidden_edges": sum(
                1 for edge in list(getattr(mesh, "edges", None) or [])
                if getattr(edge, "hidden", False)),
        }}
        groups.append(group)
    if not groups:
        raise ValueError(
            "No source object faces could be copied onto the selected surface.")
    return groups, created, skipped


def _run_single(app, scale=1.0, distribution_mode="Grid",
                edge_step=0.25, cell_gap=0.0, extrusion=0.0,
                source_faces=None, material_label="", material_color=None,
                loop_colors=None, color_mode="original",
                color_overrides=None, gradient_colors=None):
    """Single-material compatibility entry point; returns (created, skipped)."""
    scene = app.scene
    loops = _validate_source_faces(source_faces if source_faces is not None
                                   else _selected_faces(scene))
    records = []
    for index, loop in enumerate(loops):
        color = (loop_colors[index]
                 if loop_colors and index < len(loop_colors) else material_color)
        records.append({
            "points": loop,
            "material_key": ("module", ""),
            "material_label": material_label or "Module",
            "color": color,
        })
    records = _apply_material_colors(records, color_mode, color_overrides)
    cells = _selected_target_cells(scene)
    triangles = _cells_to_triangles(cells)
    groups, created, skipped = _generate_groups(
        scene, records, scale, distribution_mode, edge_step, cell_gap,
        extrusion, material_configs={("module", ""): {"extrusion": extrusion}},
        triangles=triangles, target_cells=cells, color_mode=color_mode, gradient_colors=gradient_colors)
    if not groups:
        raise ValueError("No cells could be projected onto the selected surface.")
    for group in groups:
        scene.groups.append(group)
    try:
        scene.selection.clear()
        for group in groups:
            scene.selection.add(group)
    except Exception:
        pass
    viewport = getattr(app, "viewport", None)
    if viewport is not None:
        notify = getattr(viewport, "notify_scene_changed", None)
        if callable(notify):
            notify()
        try:
            viewport.update()
        except Exception:
            pass
        flash = getattr(viewport, "flash_status", None)
        if callable(flash):
            flash(f"{PLUGIN_NAME}: {created} cell instances generated; "
                  f"{skipped} skipped.", 5000)
    return created, skipped


def _run(app, scale=1.0, distribution_mode="Grid", edge_step=0.25,
         cell_gap=0.0, extrusion=0.0, material_configs=None,
         source_groups=None, color_mode="original", color_overrides=None,
         gradient_colors=None):
    """Generate one independent tessellation Group per source material.

    Without ``source_groups`` the source cells are the selected loose faces.
    With ``source_groups`` (captured Group objects) their geometry is copied
    onto the selected target Group instead: flat/coplanar objects feed the
    normal extrusion/boolean cell pipeline, while 3D objects are copied as
    projected relief geometry preserving their full shape.
    """
    scene = app.scene
    source_groups = [group for group in (source_groups or [])
                     if isinstance(group, Group)]
    if source_groups:
        for group in source_groups:
            if not _group_in_scene(scene, group):
                raise ValueError(
                    "The captured source object is no longer in the scene. "
                    "Select it again and use 'Use selected object as source'.")
        cells = _selected_target_cells(scene, exclude=source_groups)
        triangles = _cells_to_triangles(cells)
        records = _object_face_records(source_groups, scene)
        if not records:
            raise ValueError(
                "The selected source object contains no usable polygon faces.")
        source_names = tuple(
            str(getattr(group, "name", None) or "Object")
            for group in source_groups)
        records = _apply_material_colors(
            records, color_mode, color_overrides)
        if _records_are_coplanar(records):
            groups, created, skipped = _generate_groups(
                scene, records, scale, distribution_mode, edge_step, cell_gap,
                extrusion, material_configs=material_configs,
                triangles=triangles, source_kind="object",
                source_names=source_names, target_cells=cells,
                color_mode=color_mode, gradient_colors=gradient_colors)
        else:
            groups, created, skipped = _generate_object_groups(
                scene, records, triangles, source_groups, scale,
                distribution_mode, edge_step, cell_gap,
                material_configs=material_configs, source_names=source_names,
                target_cells=cells, color_mode=color_mode, gradient_colors=gradient_colors)
    else:
        records = _selected_face_records(scene)
        if not records:
            raise ValueError(
                "Select one or more loose polygon faces as source cells, or "
                "capture one or more selected Group objects as the source object.")
        records = _apply_material_colors(
            records, color_mode, color_overrides)
        cells = _selected_target_cells(scene)
        triangles = _cells_to_triangles(cells)
        groups, created, skipped = _generate_groups(
            scene, records, scale, distribution_mode, edge_step, cell_gap,
            extrusion, material_configs=material_configs, triangles=triangles,
            target_cells=cells, color_mode=color_mode, gradient_colors=gradient_colors)
    if not groups:
        raise ValueError(
            "No tessellation geometry remained after projection and boolean union.")

    for group in groups:
        scene.groups.append(group)
    try:
        scene.selection.clear()
        for group in groups:
            scene.selection.add(group)
    except Exception:
        pass

    viewport = getattr(app, "viewport", None)
    if viewport is not None:
        notify = getattr(viewport, "notify_scene_changed", None)
        if callable(notify):
            notify()
        try:
            viewport.update()
        except Exception:
            pass
        flash = getattr(viewport, "flash_status", None)
        if callable(flash):
            flash(f"{PLUGIN_NAME}: {len(groups)} material group(s), "
                  f"{created} cells generated; {skipped} skipped.", 6000)
    return created, skipped, len(groups)


class SurfaceTessellationPanel:
    def __init__(self, app):
        self.app = app
        self.source_groups = []
        self._color_overrides = {}
        self.gradient_start, self.gradient_end = DEFAULT_GRADIENT_COLORS
        self.widget = QWidget()
        self._build()

    def _spin(self, value, minimum, maximum, step, decimals=3):
        field = QDoubleSpinBox()
        field.setRange(minimum, maximum)
        field.setDecimals(decimals)
        field.setSingleStep(step)
        field.setValue(value)
        return field

    def _build(self):
        layout = QVBoxLayout(self.widget)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(7)
        self.source_info = QLabel("Source: selected loose faces")
        self.source_info.setWordWrap(True)
        layout.addWidget(self.source_info)
        source_buttons = QHBoxLayout()
        self.use_selected_objects = QPushButton("Use selected object(s) as source")
        self.use_selected_objects.clicked.connect(self._capture_object_source)
        source_buttons.addWidget(self.use_selected_objects)
        self.clear_source = QPushButton("Clear object source")
        self.clear_source.clicked.connect(self._clear_object_source)
        source_buttons.addWidget(self.clear_source)
        layout.addLayout(source_buttons)

        form = QFormLayout()
        self.cell_gap = self._spin(0.0, 0.0, 1000.0, 0.1, 3)
        self.cell_gap.setToolTip("Inset each cell radially to create a visible gap between neighbouring cells; measured in model units.")
        form.addRow("Cell separation", self.cell_gap)
        layout.addLayout(form)

        material_header = QHBoxLayout()
        material_title = QLabel("Source materials")
        material_title.setStyleSheet("font-weight: bold;")
        material_header.addWidget(material_title)
        material_header.addStretch(1)
        self.read_materials = QPushButton("Read selected materials")
        self.read_materials.clicked.connect(self._refresh_material_table)
        material_header.addWidget(self.read_materials)
        layout.addLayout(material_header)
        self.material_table = QTableWidget(0, 1)
        self.material_table.setHorizontalHeaderLabels(["Material"])
        self.material_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.material_table.verticalHeader().setVisible(False)
        self.material_table.setMinimumHeight(110)
        self.material_table.setToolTip(
            "Double-click a material to change its colour.")
        self.material_table.itemDoubleClicked.connect(
            self._pick_material_color)
        layout.addWidget(self.material_table)
        self.color_mode = QComboBox()
        self.color_mode.addItems(
            ["Original colors", "Random colors",
             "Smooth gradient", "Contrast gradient"])
        self.color_mode.setToolTip(
            "Random and gradient vary the colour from cell to cell. "
            "Smooth gradient drifts continuously; contrast gradient "
            "scatters each cell at random, in high-contrast bands, "
            "between the gradient colours.")
        form2 = QFormLayout()
        form2.addRow("Material colors", self.color_mode)
        self.gradient_start_button = QPushButton()
        self.gradient_start_button.setToolTip(
            "First colour of the gradient, used by the gradient modes.")
        self.gradient_start_button.clicked.connect(
            lambda: self._pick_gradient_color(True))
        form2.addRow("Gradient start", self.gradient_start_button)
        self.gradient_end_button = QPushButton()
        self.gradient_end_button.setToolTip(
            "Last colour of the gradient, used by the gradient modes.")
        self.gradient_end_button.clicked.connect(
            lambda: self._pick_gradient_color(False))
        form2.addRow("Gradient end", self.gradient_end_button)
        layout.addLayout(form2)
        self._update_gradient_buttons()
        signal = getattr(self.color_mode, "currentTextChanged", None)
        if signal is not None:
            signal.connect(lambda _text: self._update_gradient_buttons())

        self.status = QLabel("Waiting for cell and target selections.")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)
        self.create = QPushButton("Generate Tessellation")
        self.create.setStyleSheet("font-weight: bold; padding: 8px;")
        self.create.clicked.connect(self._create)
        layout.addWidget(self.create)
        layout.addStretch(1)
        self._refresh_material_table()
        self.refresh()
        self._sel_timer = QTimer(self.widget)
        self._sel_timer.timeout.connect(self._poll_selection)
        self._sel_timer.start(500)

    def _pruned_source_groups(self):
        scene = self.app.scene
        self.source_groups = [
            group for group in list(getattr(self, "source_groups", None) or [])
            if _group_in_scene(scene, group)]
        return list(self.source_groups)

    def _source_records(self):
        groups = self._pruned_source_groups()
        scene = self.app.scene
        if groups:
            return _object_face_records(groups, scene)
        return _selected_face_records(scene)

    def _capture_object_source(self):
        try:
            scene = self.app.scene
            groups = [
                item for item in list(getattr(scene, "selection", None) or [])
                if isinstance(item, Group) and _group_in_scene(scene, item)]
            if not groups:
                raise ValueError(
                    "Select one or more Group objects in the scene, then click "
                    "'Use selected object(s) as source'.")
            records = _object_face_records(groups, scene)
            if not records:
                raise ValueError(
                    "The selected Group object(s) contain no usable polygon faces.")
            self.source_groups = _order_groups_in_scene(scene, groups)
            self.refresh()
        except Exception as exc:
            self.status.setText(str(exc))
            self.create.setEnabled(False)

    def _clear_object_source(self):
        self.source_groups = []
        self.refresh()

    def _current_material_configs(self):
        return {}

    def _gradient_colors(self):
        return (tuple(self.gradient_start), tuple(self.gradient_end))

    def _update_gradient_buttons(self):
        gradient = _normalize_color_mode(
            self.color_mode.currentText()) in ("smooth", "contrast")
        for button, color in (
                (self.gradient_start_button, self.gradient_start),
                (self.gradient_end_button, self.gradient_end)):
            red, green, blue = (int(round(max(0.0, min(1.0, c)) * 255))
                                for c in tuple(color)[:3])
            luminance = (0.2126 * color[0] + 0.7152 * color[1]
                         + 0.0722 * color[2])
            button.setText("#%02X%02X%02X" % (red, green, blue))
            button.setStyleSheet(
                "background-color: rgb(%d,%d,%d); color: %s"
                % (red, green, blue,
                   "white" if luminance < 0.5 else "black"))
            button.setEnabled(gradient)

    def _pick_gradient_color(self, is_start):
        current = self.gradient_start if is_start else self.gradient_end
        chosen = QColorDialog.getColor(
            QColor.fromRgbF(*current), self.widget,
            "Gradient start colour" if is_start
            else "Gradient end colour")
        if not chosen.isValid():
            return
        color = (chosen.redF(), chosen.greenF(), chosen.blueF())
        if is_start:
            self.gradient_start = color
        else:
            self.gradient_end = color
        self._update_gradient_buttons()

    def _pick_material_color(self, item):
        key = item.data(Qt.UserRole)
        if key is None:
            return
        current = self._color_overrides.get(key)
        initial = (QColor.fromRgbF(*current) if current
                   else item.background().color())
        chosen = QColorDialog.getColor(
            initial, self.widget, "Material colour")
        if not chosen.isValid():
            return
        self._color_overrides[key] = (
            chosen.redF(), chosen.greenF(), chosen.blueF())
        self._refresh_material_table()

    def _refresh_material_table(self):
        try:
            records = self._source_records()
        except Exception:
            records = []
        unique = {}
        for record in records:
            unique.setdefault(record["material_key"], record["material_label"])
        self.material_table.setRowCount(0)
        for key, label in unique.items():
            row = self.material_table.rowCount()
            self.material_table.insertRow(row)
            item = QTableWidgetItem(label)
            item.setData(Qt.UserRole, key)
            item.setToolTip(
                "Faces assigned to this material form a separate "
                "tessellation Group. Double-click to change its colour.")
            color = self._color_overrides.get(key)
            if color is None:
                for record in records:
                    if record["material_key"] == key and record.get("color"):
                        color = record["color"]
                        break
            if color is not None:
                c = [float(v) for v in tuple(color)[:3]]
                item.setBackground(QBrush(QColor.fromRgbF(*c)))
                luminance = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
                item.setForeground(QBrush(
                    QColor(255, 255, 255) if luminance < 0.5
                    else QColor(0, 0, 0)))
            self.material_table.setItem(row, 0, item)
        self.material_table.resizeRowsToContents()

    def _poll_selection(self):
        key = tuple(sorted(id(x) for x in
                           list(getattr(self.app.scene,
                                        "selection", None) or [])))
        if key != getattr(self, "_sel_key", None):
            self._sel_key = key
            self.refresh()

    def refresh(self, *_):
        try:
            scene = self.app.scene
            groups = self._pruned_source_groups()
            if groups:
                records = _object_face_records(groups, scene)
                face_count = len(records)
                names = ", ".join(
                    str(getattr(group, "name", None) or "Object")
                    for group in groups)
                source_text = f"Object source: {names} ({face_count} source faces)"
            else:
                face_count = len(_selected_faces(scene))
                source_text = f"Selected loose source faces: {face_count}"
            self.source_info.setText(f"Source: {source_text}")
            self._refresh_material_table()
            target_count = len(_selected_target_triangles(scene, exclude=groups))
            self.status.setText(
                f"{source_text} | Target Group triangles: {target_count}")
            self.create.setEnabled(face_count >= 1 and target_count > 0)
        except Exception as exc:
            self.status.setText(str(exc))
            self.create.setEnabled(False)

    def _create(self):
        try:
            source_groups = self._pruned_source_groups() or None
            created, skipped, group_count = _run(
                self.app, 1.0, "Scale",
                0.25, self.cell_gap.value(), 0.0,
                material_configs={},
                source_groups=source_groups,
                color_mode=self.color_mode.currentText(),
                color_overrides=dict(self._color_overrides),
                gradient_colors=self._gradient_colors())
            QMessageBox.information(
                self.widget, PLUGIN_NAME,
                f"Tessellation generated.\nMaterial groups: {group_count}\n"
                f"Filled cell instances: {created}\nSkipped: {skipped}")
        except Exception as exc:
            traceback.print_exc()
            QMessageBox.warning(self.widget, PLUGIN_NAME, str(exc))
        self.refresh()


def setup(app):
    if not CORE_OK:
        QMessageBox.critical(None, PLUGIN_NAME,
                             f"IngeTrazo core is unavailable: {CORE_ERROR}")
        return
    try:
        panel = SurfaceTessellationPanel(app)
        dock = app.add_panel(PLUGIN_NAME, panel.widget, name="scaled_tessellation")
        app.add_menu_action(
            "Scaled Tessellation...", lambda: app.show_panel(dock),
            tip="Project selected loose faces or captured Group objects onto a "
                "surface inside one selected Group.")
        try:
            app.on_document_changed(panel.refresh)
        except Exception:
            pass
        panel.refresh()
    except Exception:
        traceback.print_exc()
        QMessageBox.critical(None, PLUGIN_NAME,
                             "Scaled Tessellation could not be initialized. Check the console for details.")
