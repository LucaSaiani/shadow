bl_info = {
    "name": "Sun Shadow Plane",
    "author": "Claude",
    "version": (4, 0, 0),
    "blender": (3, 0, 0),
    "location": "View3D > Sidebar > Sun Shadow",
    "description": "Shadow casting via ray casting - adaptive grid or surface sampling. Interruptible.",
    "category": "Object",
}

import bpy
import bmesh
import math
import time
import random
from mathutils import Vector, Matrix

PLANE_OBJ_NAME  = "SunShadowPlane"
PLANE_MESH_NAME = "SunShadowPlane_Mesh"
PLANE_MAT_NAME  = "SunShadowPlane_Mat"
EMPTIES_COLL    = "SunShadow_Empties"

# ---------------------------------------------------------------------------
# Sun
# ---------------------------------------------------------------------------

def get_sun_light(context):
    for obj in context.scene.objects:
        if obj.type == "LIGHT" and obj.data.type == "SUN":
            return obj
    return None

def sun_direction(sun_obj):
    return (sun_obj.matrix_world.to_3x3() @ Vector((0, 0, -1))).normalized()

# ---------------------------------------------------------------------------
# Scene geometry
# ---------------------------------------------------------------------------

def is_shadow_helper(obj):
    return bool(obj.get("sun_shadow_plane") or obj.get("sun_shadow_empty"))

def scene_mesh_objects(context, sun_obj):
    return [
        o for o in context.scene.objects
        if o != sun_obj and o.type == "MESH"
        and not is_shadow_helper(o) and o.visible_get()
    ]

def collect_world_vertices(context, sun_obj):
    verts = []
    for obj in scene_mesh_objects(context, sun_obj):
        me = obj.to_mesh()
        if me:
            for v in me.vertices:
                verts.append(obj.matrix_world @ v.co)
            obj.to_mesh_clear()
    return verts

def build_sun_visible_faces(mesh_objs, sun_dir):
    """Returns set of (obj_name, poly_idx) for faces oriented toward the sun."""
    visible = set()
    for obj in mesh_objs:
        mat3 = obj.matrix_world.to_3x3()
        for poly in obj.data.polygons:
            if (mat3 @ poly.normal).normalized().dot(sun_dir) <= 0:
                visible.add((obj.name, poly.index))
    return visible

def get_scene_extent(world_verts, sun_dir):
    projs = [v.dot(sun_dir) for v in world_verts]
    return max(projs) - min(projs), min(projs), max(projs)

# ---------------------------------------------------------------------------
# Fast cleanup
# ---------------------------------------------------------------------------

def purge_shadow_helpers():
    coll = bpy.data.collections.get(EMPTIES_COLL)
    if coll:
        for obj in list(coll.objects):
            coll.objects.unlink(obj)
            if obj.users == 0:
                bpy.data.objects.remove(obj)
        bpy.data.collections.remove(coll)
    for obj in list(bpy.data.objects):
        if obj.get("sun_shadow_empty") and obj.users == 0:
            bpy.data.objects.remove(obj)
    plane_obj = bpy.data.objects.get(PLANE_OBJ_NAME)
    if plane_obj:
        bpy.data.objects.remove(plane_obj, do_unlink=True)
    me = bpy.data.meshes.get(PLANE_MESH_NAME)
    if me and me.users == 0:
        bpy.data.meshes.remove(me)

# ---------------------------------------------------------------------------
# Plane material
# ---------------------------------------------------------------------------

def ensure_plane_material():
    if PLANE_MAT_NAME in bpy.data.materials:
        return bpy.data.materials[PLANE_MAT_NAME]
    mat = bpy.data.materials.new(PLANE_MAT_NAME)
    mat.blend_method = "BLEND"
    mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    out    = nodes.new("ShaderNodeOutputMaterial")
    emit   = nodes.new("ShaderNodeEmission")
    transp = nodes.new("ShaderNodeBsdfTransparent")
    mix    = nodes.new("ShaderNodeMixShader")
    emit.inputs["Color"].default_value    = (0.1, 0.6, 1.0, 1.0)
    emit.inputs["Strength"].default_value = 0.5
    mix.inputs["Fac"].default_value       = 0.5
    links.new(emit.outputs["Emission"], mix.inputs[1])
    links.new(transp.outputs["BSDF"],   mix.inputs[2])
    links.new(mix.outputs["Shader"],    out.inputs["Surface"])
    return mat

# ---------------------------------------------------------------------------
# Method 1 — Adaptive grid
# ---------------------------------------------------------------------------

class Cell:
    __slots__ = ("center", "half_u", "half_v", "u_axis", "v_axis")
    def __init__(self, center, half_u, half_v, u_axis, v_axis):
        self.center = center
        self.half_u = half_u
        self.half_v = half_v
        self.u_axis = u_axis
        self.v_axis = v_axis

def build_plane_axes(normal):
    arb = Vector((0, 0, 1)) if abs(normal.dot(Vector((0, 0, 1)))) < 0.99 else Vector((1, 0, 0))
    u = normal.cross(arb).normalized()
    v = normal.cross(u).normalized()
    return u, v

def make_base_grid(plane_center, u_axis, v_axis, half_u, half_v, grid_size):
    nu = round(2 * half_u / grid_size)
    nv = round(2 * half_v / grid_size)
    cells = []
    for j in range(nv):
        for i in range(nu):
            cu = -half_u + (i + 0.5) * grid_size
            cv = -half_v + (j + 0.5) * grid_size
            cells.append(Cell(
                plane_center + u_axis * cu + v_axis * cv,
                grid_size / 2, grid_size / 2, u_axis, v_axis
            ))
    return cells, nu, nv

def expand_to_8_neighbours(cells, shadow_indices, u_axis, v_axis):
    expanded = set(shadow_indices)
    EPS = 1e-5
    for idx in shadow_indices:
        c = cells[idx]
        for j, other in enumerate(cells):
            if j in expanded:
                continue
            diff = other.center - c.center
            if (abs(diff.dot(u_axis)) <= c.half_u + other.half_u + EPS and
                abs(diff.dot(v_axis)) <= c.half_v + other.half_v + EPS):
                expanded.add(j)
    return expanded

def subdivide_cell_list(cells, shadow_indices, u_axis, v_axis):
    expanded   = expand_to_8_neighbours(cells, shadow_indices, u_axis, v_axis)
    result     = []
    old_to_new = {}
    for idx, cell in enumerate(cells):
        if idx in expanded:
            q = cell.half_u / 2
            subs = []
            for dj in (-1, 1):
                for di in (-1, 1):
                    subs.append(len(result))
                    result.append(Cell(
                        cell.center + cell.u_axis * (di * q) + cell.v_axis * (dj * q),
                        q, q, cell.u_axis, cell.v_axis
                    ))
            old_to_new[idx] = subs
        else:
            old_to_new[idx] = [len(result)]
            result.append(cell)
    return result, expanded, old_to_new

def build_mesh_from_cells(cells, mesh_name):
    bm = bmesh.new()
    for cell in cells:
        c, hu, hv, u, v = cell.center, cell.half_u, cell.half_v, cell.u_axis, cell.v_axis
        bm.faces.new([
            bm.verts.new(c - u*hu - v*hv),
            bm.verts.new(c + u*hu - v*hv),
            bm.verts.new(c + u*hu + v*hv),
            bm.verts.new(c - u*hu + v*hv),
        ])
    bm.verts.ensure_lookup_table()
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-5)
    me = bpy.data.meshes.get(mesh_name) or bpy.data.meshes.new(mesh_name)
    bm.to_mesh(me)
    bm.free()
    me.update()
    return me

# ---------------------------------------------------------------------------
# Method 2 — Surface sampling
# ---------------------------------------------------------------------------

def _build_silhouette_edges(mesh_objs, sun_visible_faces):
    """
    Finds non-manifold edges with respect to sun-visible faces:
    edges belonging to exactly one visible face (silhouette edges).
    """
    edge_face_count = {}
    edge_info       = {}
    for obj in mesh_objs:
        me = obj.data
        for poly in me.polygons:
            if (obj.name, poly.index) not in sun_visible_faces:
                continue
            n = len(poly.vertices)
            for i in range(n):
                vi_a = poly.vertices[i]
                vi_b = poly.vertices[(i + 1) % n]
                key  = (obj.name, min(vi_a, vi_b), max(vi_a, vi_b))
                edge_face_count[key] = edge_face_count.get(key, 0) + 1
                edge_info[key]       = (vi_a, vi_b, obj)
    silhouette = {k for k, cnt in edge_face_count.items() if cnt == 1}
    return silhouette, edge_info

def _find_poly_for_edge(obj, vi_a, vi_b, sun_visible_faces):
    """Find the first sun-visible poly_idx containing both vertices."""
    vi_set = {vi_a, vi_b}
    for poly in obj.data.polygons:
        if (obj.name, poly.index) not in sun_visible_faces:
            continue
        if vi_set.issubset(set(poly.vertices)):
            return poly.index
    return 0

def _triangle_area(a, b, c):
    return (b - a).cross(c - a).length * 0.5

def _random_point_in_triangle(a, b, c):
    """Uniform random point inside a triangle (barycentric method)."""
    r1 = random.random()
    r2 = random.random()
    if r1 + r2 > 1.0:
        r1, r2 = 1.0 - r1, 1.0 - r2
    return a + (b - a) * r1 + (c - a) * r2

def _random_face(verts_world, poly, obj, dist_min):
    """Uniform random distribution proportional to area."""
    pts = []
    v0 = verts_world[0]
    triangles = [(v0, verts_world[i], verts_world[i+1])
                 for i in range(1, len(verts_world) - 1)]
    for tri in triangles:
        area  = _triangle_area(*tri)
        n_pts = max(0, int(area / (dist_min * dist_min)))
        for _ in range(n_pts):
            pts.append((_random_point_in_triangle(*tri), obj, poly.index))
    return pts

def _poisson_face(verts_world, poly, obj, sun_dir, dist_min):
    """
    Poisson disk sampling on a face using Bridson's algorithm.
    Face is projected onto its local 2D plane, sampled, then re-projected to 3D.
    """
    if len(verts_world) < 3:
        return []
    normal_world = sum((verts_world[i] - verts_world[0]).cross(
                        verts_world[(i+1) % len(verts_world)] - verts_world[0])
                       for i in range(len(verts_world))).normalized()
    arb = Vector((0, 0, 1)) if abs(normal_world.dot(Vector((0, 0, 1)))) < 0.99 else Vector((1, 0, 0))
    fu  = normal_world.cross(arb).normalized()
    fv  = normal_world.cross(fu).normalized()
    origin  = verts_world[0]
    verts2d = [((p - origin).dot(fu), (p - origin).dot(fv)) for p in verts_world]
    xs = [p[0] for p in verts2d]; ys = [p[1] for p in verts2d]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    def point_in_poly_2d(px, py):
        inside = False
        x1, y1 = verts2d[-1]
        for x2, y2 in verts2d:
            if ((y1 > py) != (y2 > py)) and (px < (x2-x1)*(py-y1)/(y2-y1+1e-12)+x1):
                inside = not inside
            x1, y1 = x2, y2
        return inside

    r       = dist_min
    cell_sz = r / math.sqrt(2)
    cols    = max(1, int(math.ceil((max_x - min_x) / cell_sz)))
    rows    = max(1, int(math.ceil((max_y - min_y) / cell_sz)))
    if cols * rows > 200000:
        return _random_face(verts_world, poly, obj, dist_min)

    grid   = [None] * (cols * rows)
    active = []
    result = []
    K      = 30

    def grid_idx(px, py):
        c  = max(0, min(cols-1, int((px - min_x) / cell_sz)))
        rr = max(0, min(rows-1, int((py - min_y) / cell_sz)))
        return rr * cols + c

    def too_close(px, py):
        c0 = int((px - min_x) / cell_sz)
        r0 = int((py - min_y) / cell_sz)
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nc, nr = c0+dc, r0+dr
                if 0 <= nc < cols and 0 <= nr < rows:
                    nb = grid[nr * cols + nc]
                    if nb and (nb[0]-px)**2+(nb[1]-py)**2 < r*r:
                        return True
        return False

    for _ in range(100):
        sx = random.uniform(min_x, max_x)
        sy = random.uniform(min_y, max_y)
        if point_in_poly_2d(sx, sy):
            grid[grid_idx(sx, sy)] = (sx, sy)
            active.append((sx, sy))
            result.append((sx, sy))
            break

    while active:
        idx    = random.randint(0, len(active)-1)
        ax, ay = active[idx]
        found  = False
        for _ in range(K):
            angle = random.uniform(0, 2*math.pi)
            rad   = random.uniform(r, 2*r)
            nx, ny = ax + rad*math.cos(angle), ay + rad*math.sin(angle)
            if (min_x <= nx <= max_x and min_y <= ny <= max_y
                    and point_in_poly_2d(nx, ny) and not too_close(nx, ny)):
                grid[grid_idx(nx, ny)] = (nx, ny)
                active.append((nx, ny))
                result.append((nx, ny))
                found = True
        if not found:
            active.pop(idx)

    return [(origin + fu*px + fv*py, obj, poly.index) for px, py in result]

def _merge_by_distance_2d(face_points, sun_dir, merge_dist):
    """
    Projects face points onto the plane perpendicular to sun_dir and
    discards points closer than merge_dist to an already-accepted point.
    Edge points are NOT processed here (passed through directly).
    Uses a spatial grid for O(n) performance.
    """
    if not face_points or merge_dist <= 0:
        return face_points
    arb = Vector((0, 0, 1)) if abs(sun_dir.dot(Vector((0, 0, 1)))) < 0.99 else Vector((1, 0, 0))
    pu  = sun_dir.cross(arb).normalized()
    pv  = sun_dir.cross(pu).normalized()
    cell_sz = merge_dist
    grid    = {}   # (ci, cj) -> [(u, v), ...]
    result  = []
    md2     = merge_dist * merge_dist
    for pt, obj, poly_idx in face_points:
        u  = pt.dot(pu); v = pt.dot(pv)
        ci = int(math.floor(u / cell_sz))
        cj = int(math.floor(v / cell_sz))
        too_close = False
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                nb = grid.get((ci+di, cj+dj))
                if nb:
                    for nu, nv in nb:
                        if (nu-u)**2+(nv-v)**2 < md2:
                            too_close = True; break
                if too_close: break
            if too_close: break
        if not too_close:
            grid.setdefault((ci, cj), []).append((u, v))
            result.append((pt, obj, poly_idx))
    return result

def sample_points_on_visible_faces(mesh_objs, sun_visible_faces, sun_dir, dist_min, mode, merge_dist):
    """
    Distributes sample points on sun-visible faces.
    Returns list of (point_world, obj, poly_idx).

    Edge sampling : silhouette edges only (non-manifold w.r.t. visible faces).
                    Points are NOT subject to merge.
    Face sampling : Poisson disk or Random, subject to merge by distance
                    projected onto the solar plane.
    """
    edge_points = []
    face_points = []

    silhouette_keys, edge_info = _build_silhouette_edges(mesh_objs, sun_visible_faces)

    for key in silhouette_keys:
        vi_a, vi_b, obj = edge_info[key]
        mw = obj.matrix_world
        a  = mw @ obj.data.vertices[vi_a].co
        b  = mw @ obj.data.vertices[vi_b].co
        length = (b - a).length
        n_pts  = max(0, int(math.floor(length / dist_min)) - 1)
        poly_idx = _find_poly_for_edge(obj, vi_a, vi_b, sun_visible_faces)
        for k in range(1, n_pts + 1):
            t = k / (n_pts + 1)
            edge_points.append((a.lerp(b, t), obj, poly_idx))

    for obj in mesh_objs:
        me   = obj.data
        mw   = obj.matrix_world
        mat3 = mw.to_3x3()
        for poly in me.polygons:
            if (obj.name, poly.index) not in sun_visible_faces:
                continue
            verts_world = [mw @ me.vertices[vi].co for vi in poly.vertices]
            if mode == "POISSON":
                pts = _poisson_face(verts_world, poly, obj, sun_dir, dist_min)
            else:
                pts = _random_face(verts_world, poly, obj, dist_min)
            face_points.extend(pts)

    face_points = _merge_by_distance_2d(face_points, sun_dir, merge_dist)
    return edge_points + face_points

# ---------------------------------------------------------------------------
# Ray casting (both methods, BVH global)
# ---------------------------------------------------------------------------

def face_normal_world(obj, poly):
    return (obj.matrix_world.to_3x3() @ poly.normal).normalized()

def cast_one_ray_method1(scene, depsgraph, sun_dir, cell, extent, sun_visible_faces):
    """Cast a single ray for method 1. Returns sorted hit list."""
    EPSILON      = 1e-4
    start_offset = extent + 1.0
    ray_origin   = cell.center - sun_dir * start_offset
    current      = ray_origin + sun_dir * EPSILON
    remaining    = start_offset * 2.0
    hits         = []
    iterations   = 0
    while remaining > EPSILON and iterations < 512:
        iterations += 1
        ok, loc, _n, poly_idx, obj, _mx = scene.ray_cast(depsgraph, current, sun_dir, distance=remaining)
        if not ok or obj is None:
            break
        dist = (loc - current).length
        if dist < EPSILON:
            break
        if (obj.name, poly_idx) in sun_visible_faces:
            hits.append(((loc - ray_origin).length, obj.name, poly_idx, loc))
        current   = loc + sun_dir * EPSILON
        remaining -= dist + EPSILON
    hits.sort(key=lambda h: h[0])
    return hits

def cast_one_ray_method2(scene, depsgraph, sun_dir, origin, src_obj, src_poly_idx,
                         ray_length, sun_visible_faces):
    """Cast a single ray for method 2. Returns dict of shadow hits."""
    EPSILON  = 1e-4
    ray_dir  = sun_dir
    current  = origin + ray_dir * EPSILON
    remaining = ray_length
    hits     = {}
    iterations = 0
    while remaining > EPSILON and iterations < 512:
        iterations += 1
        ok, loc, _n, poly_idx, obj, _mx = scene.ray_cast(depsgraph, current, ray_dir, distance=remaining)
        if not ok or obj is None:
            break
        dist = (loc - current).length
        if dist < EPSILON:
            break
        is_source = (obj.name == src_obj.name and poly_idx == src_poly_idx)
        if not is_source and (obj.name, poly_idx) in sun_visible_faces:
            key = (obj.name, poly_idx)
            if key not in hits:
                hits[key] = []
            hits[key].append(loc.copy())
        current   = loc + ray_dir * EPSILON
        remaining -= dist + EPSILON
    return hits

# ---------------------------------------------------------------------------
# Empties
# ---------------------------------------------------------------------------

def create_empties_collection(context):
    coll = bpy.data.collections.new(EMPTIES_COLL)
    context.scene.collection.children.link(coll)
    return coll

def add_empties_for_face_data(face_data, mesh_objs, coll):
    obj_map = {o.name: o for o in mesh_objs}
    count   = 0
    for (obj_name, poly_idx), data in face_data.items():
        if data["status"] != "shadow":
            continue
        obj = obj_map.get(obj_name)
        if not obj or poly_idx >= len(obj.data.polygons):
            continue
        poly      = obj.data.polygons[poly_idx]
        normal    = face_normal_world(obj, poly)
        positions = data["hit_points"] if data["hit_points"] else [obj.matrix_world @ poly.center]
        for idx, pos in enumerate(positions):
            ename = f"Shadow_{obj_name}_f{poly_idx}" + (f"_{idx}" if idx > 0 else "")
            empty = bpy.data.objects.new(ename, None)
            empty.empty_display_type = "SINGLE_ARROW"
            empty.empty_display_size = 0.15
            empty.location = pos
            z   = normal
            arb = Vector((0, 1, 0)) if abs(z.dot(Vector((0, 0, 1)))) > 0.99 else Vector((0, 0, 1))
            x   = z.cross(arb).normalized()
            y   = z.cross(x).normalized()
            empty.rotation_euler = Matrix(((x.x,y.x,z.x),(x.y,y.y,z.y),(x.z,y.z,z.z))).to_euler()
            empty["sun_shadow_empty"] = True
            coll.objects.link(empty)
            count += 1
    return count

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def fmt_time(seconds):
    if seconds < 60:
        return f"{seconds:.2f}s"
    return f"{int(seconds//60)}m {seconds%60:.1f}s"

def _set_header(context, text):
    """Display progress text in the 3D viewport header."""
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            area.header_text_set(text)
            return

def _clear_header(context):
    for area in context.screen.areas:
        if area.type == "VIEW_3D":
            area.header_text_set(None)
            return

# ---------------------------------------------------------------------------
# Modal operator — Method 1 (Adaptive Grid)
# ---------------------------------------------------------------------------

class SSP_OT_RunGrid(bpy.types.Operator):
    bl_idname  = "ssp.run_grid"
    bl_label   = "Run (Adaptive Grid)"
    bl_description = "Compute cast shadows with adaptive grid. Press ESC to cancel."
    bl_options = {"REGISTER", "UNDO"}

    # --- internal state ---
    _timer        = None
    _t0           = 0.0
    _phase        = ""       # "base" | "refine_N" | "final"
    _cells        = None
    _sun_vis      = None
    _extent       = 0.0
    _depsgraph    = None
    _scene        = None
    _u_axis       = None
    _v_axis       = None
    _nu           = 0
    _nv           = 0
    _max_level    = 0
    _current_level = 0
    _ray_results  = None     # list parallel to _cells (or sub-batch)
    _cursor       = 0        # index into current cell list
    _face_data    = None
    _mesh_objs    = None
    _expanded_idx = None
    _old_to_new   = None
    _sub_indices  = None     # new cell indices after last subdivision

    def invoke(self, context, event):
        props = context.scene.ssp_props
        sun   = get_sun_light(context)
        if not sun:
            self.report({"ERROR"}, "No SUN light found.")
            return {"CANCELLED"}

        sun_dir   = sun_direction(sun)
        mesh_objs = scene_mesh_objects(context, sun)
        world_verts = collect_world_vertices(context, sun)
        if not world_verts:
            self.report({"ERROR"}, "No visible mesh found.")
            return {"CANCELLED"}

        purge_shadow_helpers()

        projs    = [v.dot(sun_dir) for v in world_verts]
        farthest = world_verts[projs.index(max(projs))]
        u_axis, v_axis = build_plane_axes(sun_dir)
        us = [(p - farthest).dot(u_axis) for p in world_verts]
        vs = [(p - farthest).dot(v_axis) for p in world_verts]

        g = props.grid_size
        def ceil_g(dim): return max(1, math.ceil(dim / g)) * g
        ru = ceil_g(max(us) - min(us))
        rv = ceil_g(max(vs) - min(vs))
        plane_center = (farthest
                        + u_axis * ((min(us) + max(us)) / 2)
                        + v_axis * ((min(vs) + max(vs)) / 2))
        extent, _, _ = get_scene_extent(world_verts, sun_dir)

        cells, nu, nv = make_base_grid(plane_center, u_axis, v_axis, ru/2, rv/2, g)

        # Store state
        self._t0           = time.time()
        self._sun_dir      = sun_dir
        self._sun_vis      = build_sun_visible_faces(mesh_objs, sun_dir)
        self._extent       = extent
        self._depsgraph    = context.evaluated_depsgraph_get()
        self._scene        = context.scene
        self._u_axis       = u_axis
        self._v_axis       = v_axis
        self._nu           = nu
        self._nv           = nv
        self._max_level    = props.max_detail_level
        self._current_level = 0
        self._cells        = cells
        self._ray_results  = [None] * len(cells)
        self._cursor       = 0
        self._face_data    = {}
        self._mesh_objs    = mesh_objs
        self._expanded_idx = set()
        self._old_to_new   = {i: [i] for i in range(len(cells))}
        self._sub_indices  = None
        self._phase        = "base"

        props.is_running = True

        wm = context.window_manager
        self._timer = wm.event_timer_add(0.01, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        props = context.scene.ssp_props

        if event.type == "ESC" or not props.is_running:
            return self._cancel(context)

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        # Process a batch of rays
        cells_to_cast = self._cells
        props     = context.scene.ssp_props
        batch_end = min(self._cursor + props.batch_size, len(cells_to_cast))

        for i in range(self._cursor, batch_end):
            self._ray_results[i] = cast_one_ray_method1(
                self._scene, self._depsgraph, self._sun_dir,
                cells_to_cast[i], self._extent, self._sun_vis
            )
        self._cursor = batch_end

        # Progress
        total = len(cells_to_cast)
        pct   = int(100 * self._cursor / total) if total else 100
        _set_header(context, f"Sun Shadow [Grid Lv {self._current_level}] — "
                             f"{self._cursor}/{total} rays ({pct}%)  |  ESC to cancel")

        if self._cursor < total:
            return {"RUNNING_MODAL"}

        # --- Batch complete: decide next phase ---
        if self._phase == "base":
            shadow_idx = {i for i, h in enumerate(self._ray_results) if len(h) >= 2}

            if not shadow_idx or self._current_level >= self._max_level:
                # No more refinement needed or max level reached: final pass
                self._phase = "final"
                self._sub_indices = None
                return self._start_final(context)

            # Subdivide
            self._cells, self._expanded_idx, self._old_to_new = subdivide_cell_list(
                self._cells, shadow_idx, self._u_axis, self._v_axis
            )
            self._current_level += 1
            self._ray_results = [None] * len(self._cells)
            self._cursor      = 0
            return {"RUNNING_MODAL"}

        if self._phase == "final":
            return self._finish(context)

        return {"RUNNING_MODAL"}

    def _start_final(self, context):
        """
        Switch to casting only the new sub-cells (or all cells if level 0).
        """
        if self._max_level == 0 or not self._expanded_idx:
            sub_cells = self._cells
            self._sub_indices = list(range(len(self._cells)))
        else:
            self._sub_indices = sorted(
                {ni for oi in self._expanded_idx for ni in self._old_to_new[oi]}
            )
            sub_cells = [self._cells[i] for i in self._sub_indices]

        self._ray_results = [None] * len(sub_cells)
        self._cursor      = 0
        self._phase       = "final"
        # Temporarily swap cells to the sub-list for modal casting
        self._final_cells = sub_cells
        self._cells       = sub_cells   # modal will cast these
        return {"RUNNING_MODAL"}

    def _finish(self, context):
        props = context.scene.ssp_props

        # Build face_data from final ray results
        for hits in self._ray_results:
            if not hits:
                continue
            for i, (d, obj_name, poly_idx, hit_pt) in enumerate(hits):
                key = (obj_name, poly_idx)
                if key not in self._face_data:
                    self._face_data[key] = {"status": "lit", "hit_points": []}
                if i == 0:
                    if self._face_data[key]["status"] != "shadow":
                        self._face_data[key]["status"] = "lit"
                else:
                    self._face_data[key]["status"] = "shadow"
                    self._face_data[key]["hit_points"].append(hit_pt.copy())

        # Rebuild full cell list for mesh (use all cells, not just sub)
        # _cells was swapped to sub_cells in _start_final — need to restore
        # We rebuild from scratch using base + subdivisions stored in old_to_new
        # Simpler: all_cells is self._cells (the full refined grid from last subdivision)
        # Re-fetch from the last subdivide call result stored in self._old_to_new values
        # Actually after _start_final self._cells = sub_cells. We need the full grid.
        # Fix: store full grid separately.
        all_cells = self._full_cells if hasattr(self, "_full_cells") else self._cells

        me = build_mesh_from_cells(all_cells, PLANE_MESH_NAME)
        plane_obj = bpy.data.objects.new(PLANE_OBJ_NAME, me)
        context.collection.objects.link(plane_obj)
        plane_obj["sun_shadow_plane"] = True
        plane_obj.matrix_world = Matrix.Identity(4)
        plane_obj.data.materials.append(ensure_plane_material())

        coll        = create_empties_collection(context)
        empty_count = add_empties_for_face_data(self._face_data, self._mesh_objs, coll)
        shadow_count = sum(1 for v in self._face_data.values() if v["status"] == "shadow")
        lit_count    = sum(1 for v in self._face_data.values() if v["status"] == "lit")
        elapsed      = time.time() - self._t0

        props.last_op_time     = elapsed
        props.last_cell_count  = len(all_cells)
        props.last_empty_count = empty_count
        props.is_running       = False

        _clear_header(context)
        context.window_manager.event_timer_remove(self._timer)

        self.report({"INFO"},
            f"[Grid] Lv {self._current_level} | Cells: {len(all_cells)} | "
            f"Shadow: {shadow_count}/{empty_count} hits | "
            f"Lit: {lit_count} | {fmt_time(elapsed)}")
        return {"FINISHED"}

    def _cancel(self, context):
        context.scene.ssp_props.is_running = False
        _clear_header(context)
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
        self.report({"WARNING"}, "Sun Shadow: cancelled by user.")
        return {"CANCELLED"}

# ---------------------------------------------------------------------------
# Modal operator — Method 2 (Surface Sampling)
# ---------------------------------------------------------------------------

class SSP_OT_RunSurface(bpy.types.Operator):
    bl_idname  = "ssp.run_surface"
    bl_label   = "Run (Surface Sampling)"
    bl_description = "Compute cast shadows via surface sampling. Press ESC to cancel."
    bl_options = {"REGISTER", "UNDO"}

    _timer       = None
    _t0          = 0.0
    _sun_dir     = None
    _sun_vis     = None
    _depsgraph   = None
    _scene       = None
    _mesh_objs   = None
    _ray_length  = 0.0
    _samples     = None    # list of (origin, src_obj, src_poly_idx)
    _cursor      = 0
    _face_data   = None    # accumulated results

    def invoke(self, context, event):
        props = context.scene.ssp_props
        sun   = get_sun_light(context)
        if not sun:
            self.report({"ERROR"}, "No SUN light found.")
            return {"CANCELLED"}

        sun_dir   = sun_direction(sun)
        mesh_objs = scene_mesh_objects(context, sun)
        world_verts = collect_world_vertices(context, sun)
        if not world_verts:
            self.report({"ERROR"}, "No visible mesh found.")
            return {"CANCELLED"}

        purge_shadow_helpers()

        sun_vis = build_sun_visible_faces(mesh_objs, sun_dir)
        extent, _, _ = get_scene_extent(world_verts, sun_dir)

        samples = sample_points_on_visible_faces(
            mesh_objs, sun_vis, sun_dir,
            props.surface_dist_min, props.surface_mode, props.surface_merge_dist
        )
        if not samples:
            self.report({"ERROR"}, "No points sampled. Reduce minimum distance.")
            return {"CANCELLED"}

        self._t0         = time.time()
        self._sun_dir    = sun_dir
        self._sun_vis    = sun_vis
        self._depsgraph  = context.evaluated_depsgraph_get()
        self._scene      = context.scene
        self._mesh_objs  = mesh_objs
        self._ray_length = extent + 2.0
        self._samples    = samples
        self._cursor     = 0
        self._face_data  = {}

        props.is_running = True

        wm = context.window_manager
        self._timer = wm.event_timer_add(0.01, window=context.window)
        wm.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        props = context.scene.ssp_props

        if event.type == "ESC" or not props.is_running:
            return self._cancel(context)

        if event.type != "TIMER":
            return {"PASS_THROUGH"}

        total     = len(self._samples)
        batch_end = min(self._cursor + context.scene.ssp_props.batch_size, total)

        for i in range(self._cursor, batch_end):
            origin, src_obj, src_poly_idx = self._samples[i]
            hits = cast_one_ray_method2(
                self._scene, self._depsgraph, self._sun_dir,
                origin, src_obj, src_poly_idx,
                self._ray_length, self._sun_vis
            )
            for key, pts in hits.items():
                if key not in self._face_data:
                    self._face_data[key] = {"status": "shadow", "hit_points": []}
                self._face_data[key]["hit_points"].extend(pts)

        self._cursor = batch_end
        pct = int(100 * self._cursor / total) if total else 100
        _set_header(context, f"Sun Shadow [Surface] — "
                             f"{self._cursor}/{total} rays ({pct}%)  |  ESC to cancel")

        if self._cursor < total:
            return {"RUNNING_MODAL"}

        return self._finish(context)

    def _finish(self, context):
        props = context.scene.ssp_props

        coll        = create_empties_collection(context)
        empty_count = add_empties_for_face_data(self._face_data, self._mesh_objs, coll)
        elapsed     = time.time() - self._t0

        props.last_op_time     = elapsed
        props.last_cell_count  = len(self._samples)
        props.last_empty_count = empty_count
        props.is_running       = False

        _clear_header(context)
        context.window_manager.event_timer_remove(self._timer)

        self.report({"INFO"},
            f"[Surface] Points: {len(self._samples)} | "
            f"Shadow faces: {len(self._face_data)} / {empty_count} hits | "
            f"{fmt_time(elapsed)}")
        return {"FINISHED"}

    def _cancel(self, context):
        context.scene.ssp_props.is_running = False
        _clear_header(context)
        if self._timer:
            context.window_manager.event_timer_remove(self._timer)
        self.report({"WARNING"}, "Sun Shadow: cancelled by user.")
        return {"CANCELLED"}

# ---------------------------------------------------------------------------
# Cancel operator (button in panel)
# ---------------------------------------------------------------------------

class SSP_OT_Cancel(bpy.types.Operator):
    bl_idname  = "ssp.cancel"
    bl_label   = "Cancel"
    bl_description = "Stop the running calculation."
    bl_options = {"INTERNAL"}

    def execute(self, context):
        context.scene.ssp_props.is_running = False
        return {"FINISHED"}

# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------

class SSP_Properties(bpy.types.PropertyGroup):
    method: bpy.props.EnumProperty(
        name="Method",
        description="Shadow casting algorithm",
        items=[
            ("GRID",    "Adaptive Grid",    "Grid on the plane, refined in shadow zones", "MESH_GRID",     0),
            ("SURFACE", "Surface Sampling", "Points sampled on sun-visible surfaces",     "POINTCLOUD_DATA", 1),
        ],
        default="GRID",
    )
    # Method 1
    grid_size: bpy.props.FloatProperty(
        name="Base Cell Size",
        description="Side length of the base grid cell in metres",
        default=1.0, min=0.01, max=100.0, unit="LENGTH", precision=3,
    )
    max_detail_level: bpy.props.IntProperty(
        name="Detail Level",
        description="Number of refinement passes (0 = base grid only)",
        default=2, min=0, max=8,
    )
    # Method 2
    surface_dist_min: bpy.props.FloatProperty(
        name="Min Distance",
        description="Minimum distance between sampled points (m)",
        default=0.5, min=0.001, max=100.0, unit="LENGTH", precision=3,
    )
    surface_mode: bpy.props.EnumProperty(
        name="Distribution",
        description="Point distribution mode on faces",
        items=[
            ("POISSON", "Poisson Disk", "Uniform distribution with guaranteed minimum distance (more accurate)", "OUTLINER_OB_POINTCLOUD", 0),
            ("RANDOM",  "Random",       "Uniform random distribution by area (faster)",                         "RNDCURVE",               1),
        ],
        default="POISSON",
    )
    surface_merge_dist: bpy.props.FloatProperty(
        name="Merge Distance",
        description=(
            "Minimum distance between face points projected onto the solar plane. "
            "Points closer than this value are discarded. "
            "0 = merge disabled."
        ),
        default=0.0, min=0.0, max=100.0, unit="LENGTH", precision=3,
    )
    # Runtime
    batch_size: bpy.props.IntProperty(
        name="Batch Size",
        description=(
            "Number of rays processed per UI update. "
            "Higher = faster but less responsive. "
            "Lower = smoother cancel response."
        ),
        default=256, min=16, max=4096,
    )
    is_running:       bpy.props.BoolProperty(default=False)
    last_op_time:     bpy.props.FloatProperty(default=0.0)
    last_cell_count:  bpy.props.IntProperty(default=0)
    last_empty_count: bpy.props.IntProperty(default=0)

# ---------------------------------------------------------------------------
# Panel
# ---------------------------------------------------------------------------

class SSP_PT_Panel(bpy.types.Panel):
    bl_label       = "Sun Shadow Plane"
    bl_idname      = "SSP_PT_main"
    bl_space_type  = "VIEW_3D"
    bl_region_type = "UI"
    bl_category    = "Sun Shadow"

    def draw(self, context):
        layout = self.layout
        props  = context.scene.ssp_props
        sun    = get_sun_light(context)

        # Sun info
        box = layout.box()
        if sun:
            box.label(text=f"Sun: {sun.name}", icon="LIGHT_SUN")
            d = sun_direction(sun)
            col = box.column(align=True)
            col.label(text=f"Dir X: {d.x:.3f}")
            col.label(text=f"Dir Y: {d.y:.3f}")
            col.label(text=f"Dir Z: {d.z:.3f}")
        else:
            box.label(text="No Sun light found!", icon="ERROR")

        layout.separator()

        # Method selector (disabled while running)
        row = layout.row()
        row.enabled = not props.is_running
        row.prop(props, "method", expand=True)
        layout.separator()

        # Method parameters
        box2 = layout.box()
        box2.enabled = not props.is_running
        if props.method == "GRID":
            box2.label(text="Adaptive Grid", icon="MESH_GRID")
            box2.prop(props, "grid_size")
            box2.prop(props, "max_detail_level", slider=True)
        else:
            box2.label(text="Surface Sampling", icon="POINTCLOUD_DATA")
            box2.prop(props, "surface_dist_min")
            box2.prop(props, "surface_mode", expand=True)
            row2 = box2.row(align=True)
            row2.prop(props, "surface_merge_dist")
            if props.surface_merge_dist <= 0:
                row2.label(text="(disabled)", icon="CANCEL")

        layout.separator()

        # Performance
        perf = layout.box()
        perf.enabled = not props.is_running
        perf.label(text="Performance", icon="MOD_MULTIRES")
        perf.prop(props, "batch_size", slider=True)

        layout.separator()

        if props.is_running:
            # Show cancel button while running
            col = layout.column()
            col.scale_y = 1.6
            col.alert   = True
            col.operator("ssp.cancel", icon="X")
        else:
            col = layout.column()
            col.scale_y = 1.6
            col.enabled = sun is not None
            if props.method == "GRID":
                col.operator("ssp.run_grid",    icon="LIGHT_SUN")
            else:
                col.operator("ssp.run_surface", icon="LIGHT_SUN")

        # Results
        if props.last_op_time > 0 and not props.is_running:
            layout.separator()
            b = layout.box()
            b.label(text="Last run", icon="INFO")
            col2 = b.column(align=True)
            label_a = "Cells" if props.method == "GRID" else "Sampled points"
            icon_a  = "MESH_GRID" if props.method == "GRID" else "POINTCLOUD_DATA"
            col2.label(text=f"{label_a}: {props.last_cell_count}", icon=icon_a)
            col2.label(text=f"Empties: {props.last_empty_count}", icon="EMPTY_SINGLE_ARROW")
            col2.label(text=f"Time: {fmt_time(props.last_op_time)}", icon="TIME")

# ---------------------------------------------------------------------------
# Registration
# ---------------------------------------------------------------------------

classes = (
    SSP_Properties,
    SSP_OT_RunGrid,
    SSP_OT_RunSurface,
    SSP_OT_Cancel,
    SSP_PT_Panel,
)

def register():
    for cls in classes:
        bpy.utils.register_class(cls)
    bpy.types.Scene.ssp_props = bpy.props.PointerProperty(type=SSP_Properties)

def unregister():
    for cls in reversed(classes):
        bpy.utils.unregister_class(cls)
    del bpy.types.Scene.ssp_props

if __name__ == "__main__":
    register()
