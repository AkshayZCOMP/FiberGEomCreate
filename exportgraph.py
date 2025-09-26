#!/usr/bin/env python3
"""
Graph export with per-node/per-cell orientation.
Reads:
  - embedded_tows.msh  with "Matrix" and "Fiber*" PhysicalGroups
  - optional fiber_orientations.json  (PhysicalGroup name -> angle_deg)
Writes:
  - mesh_graph_data_oriented.npz: node_coords, edge_index, edge_attr, node_feat, cell_tags, cell_centers, cell_theta_deg
  - quicklook_oriented.vtk: visualize 'theta_deg' on nodes and region tags
"""
import json
import numpy as np
import meshio
from pathlib import Path

mesh_path = Path("embedded_tows.msh")
orient_json_path = Path("fiber_orientations.json")
global_theta_deg = 0.0

m = meshio.read(mesh_path.as_posix())
pts = m.points[:, :2].copy()

# triangles & tags
tri_blocks = [i for i,c in enumerate(m.cells) if c.type in ("triangle","tri")]
assert tri_blocks, "No triangles in the mesh."
tri = np.vstack([m.cells[i].data for i in tri_blocks])
tri_tags = np.concatenate([m.cell_data_dict["gmsh:physical"][m.cells[i].type] for i in tri_blocks])

field_data = m.field_data
name_by_tag = {tag: name for name,(tag,dim) in field_data.items() if dim == 2}
tag_matrix = field_data["Matrix"][0]
fiber_tags = {tag for name,(tag,dim) in field_data.items() if dim == 2 and name.startswith("Fiber")}

# cell orientation
theta_map = {}
if orient_json_path.exists():
    try:
        theta_map = json.loads(orient_json_path.read_text())
    except Exception as e:
        print(f"Warning: {e} (using global θ).")

cell_theta_deg = np.zeros(tri.shape[0], float)
for k, tag in enumerate(tri_tags):
    if tag in fiber_tags:
        nm = name_by_tag.get(tag, "Fiber")
        cell_theta_deg[k] = float(theta_map.get(nm, global_theta_deg))

# node phases
N = pts.shape[0]
node_phase = np.zeros(N, int)   # 0 matrix, 1 fiber
for tri_nodes, tag in zip(tri, tri_tags):
    if tag in fiber_tags:
        node_phase[tri_nodes] = 1

is_fiber  = (node_phase == 1).astype(float)
is_matrix = 1.0 - is_fiber

# node θ = average of adjacent fiber cells
node_theta_sum = np.zeros(N, float)
node_theta_cnt = np.zeros(N, float)
for k, tri_nodes in enumerate(tri):
    if tri_tags[k] in fiber_tags:
        th = cell_theta_deg[k]
        for n in tri_nodes:
            node_theta_sum[n] += th
            node_theta_cnt[n] += 1.0

node_theta_deg = np.zeros(N, float)
mask = node_theta_cnt > 0
node_theta_deg[mask] = node_theta_sum[mask] / node_theta_cnt[mask]
theta_rad = np.deg2rad(node_theta_deg)
cos_t = is_fiber * np.cos(theta_rad)
sin_t = is_fiber * np.sin(theta_rad)

# edges (directed, both ways) + attributes
edges = np.vstack([tri[:,[0,1]], tri[:,[1,2]], tri[:,[2,0]]])
e_sorted = np.sort(edges, axis=1)
_, idx = np.unique(e_sorted, axis=0, return_index=True)
edges_unique = edges[idx]
edge_index = np.vstack([edges_unique, edges_unique[:, ::-1]]).T

p0 = pts[edge_index[0]]; p1 = pts[edge_index[1]]
vec = p1 - p0
length = np.linalg.norm(vec, axis=1)
angle  = np.arctan2(vec[:,1], vec[:,0])
edge_attr = np.vstack([length, angle]).T

# boundary flags
x,y = pts[:,0], pts[:,1]
xmin,xmax = x.min(), x.max()
ymin,ymax = y.min(), y.max()
tol = 1e-9 * (xmax - xmin + 1.0)
on_left   = (np.abs(x - xmin) <= tol).astype(float)
on_right  = (np.abs(x - xmax) <= tol).astype(float)
on_bottom = (np.abs(y - ymin) <= tol).astype(float)
on_top    = (np.abs(y - ymax) <= tol).astype(float)

node_feat = np.vstack([is_matrix, is_fiber, cos_t, sin_t, on_left, on_right, on_top, on_bottom]).T
cell_centers = pts[tri].mean(axis=1)

np.savez("mesh_graph_data_oriented.npz",
         node_coords=pts,
         edge_index=edge_index,
         edge_attr=edge_attr,
         node_feat=node_feat,
         cell_tags=tri_tags,
         cell_centers=cell_centers,
         cell_theta_deg=cell_theta_deg)

meshio.write_points_cells(
    "quicklook_oriented.vtk",
    m.points,
    [("triangle", tri)],
    point_data={"is_fiber": is_fiber, "theta_deg": node_theta_deg},
    cell_data={"region_tag": [tri_tags]},
)
print("Done → mesh_graph_data_oriented.npz ; quicklook_oriented.vtk")
