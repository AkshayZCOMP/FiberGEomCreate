#!/usr/bin/env python3
"""
Orthotropic-fiber FEA (plane stress) with BCs matching ground_truth.py:
  - Left boundary:   ux = 0    (uy free)
  - Right boundary:  ux = eps * (x - xmin)   (uy free)
  - Top/Bottom:      traction-free
  - Global:          area-weighted zero-mean uy enforced via a Lagrange multiplier

Materials:
  - Matrix: isotropic (E_m, nu_m)
  - Fibers: orthotropic Q̄(θ) per element (E1, E2, G12, nu12), θ from fiber_orientations.json or a global fallback.

Requires: pip install scikit-fem meshio scipy
Outputs:
  - fea_ortho_meanUY.vtk         (displacements at points, von Mises per element)
  - fea_ortho_meanUY_meta.npz    (angles, Qbar entries, etc.)
"""

import json
import numpy as np
import meshio
from pathlib import Path

from skfem.mesh import MeshTri
from skfem.element import ElementTriP1, ElementVectorH1
from skfem.assembly import asm, BilinearForm, CellBasis
from scipy.sparse import csc_matrix, bmat
from scipy.sparse.linalg import spsolve
from skfem.io.meshio import from_meshio

# ---------- user defaults ----------
mesh_path = Path("embedded_tows.msh")

# Matrix (isotropic, plane stress)
E_m, nu_m = 3.0e3, 0.35           # MPa, -

# Fibers (orthotropic, plane stress)
E1, E2  = 140.0e3, 10.0e3         # MPa
G12     = 5.0e3                   # MPa
nu12    = 0.25                    # -
# implied: nu21 = nu12 * E2/E1

# Applied macroscopic strain εxx
eps = 0.01                        # 1% default

# Optional per-group θ (deg)
orient_json_path = Path("fiber_orientations.json")
global_fiber_theta_deg = 0.0
# -----------------------------------

# --- read mesh & map triangle tags to skfem order ---
mio = meshio.read(mesh_path.as_posix())
tri_blocks = [i for i,c in enumerate(mio.cells) if c.type in ("triangle","tri")]
assert tri_blocks, "No triangles in mesh."
tri_mio = np.vstack([mio.cells[i].data for i in tri_blocks])
tag_mio = np.concatenate([mio.cell_data_dict["gmsh:physical"][mio.cells[i].type] for i in tri_blocks])

field_data = mio.field_data
name_by_tag = {tag: name for name,(tag,dim) in field_data.items() if dim == 2}
fiber_tags = {tag for name,(tag,dim) in field_data.items() if dim == 2 and name.startswith("Fiber")}

mesh = from_meshio(mio)

Ne = mesh.t.shape[1]
key_tag = {tuple(sorted(t.tolist())): ttag for t, ttag in zip(tri_mio, tag_mio)}
tri_tags = np.empty(Ne, dtype=int)
for k in range(Ne):
    tri_tags[k] = key_tag[tuple(sorted(mesh.t[:,k].tolist()))]
is_fiber_cell = np.isin(tri_tags, np.fromiter(fiber_tags, dtype=int)) if fiber_tags else np.zeros(Ne, bool)

# --- per-element θ (deg) ---
theta_by_name = {}
if orient_json_path.exists():
    try:
        theta_by_name = json.loads(orient_json_path.read_text())
    except Exception as e:
        print(f"Warning: couldn't parse {orient_json_path}: {e} (using global θ).")

theta_deg = np.zeros(Ne, float)
for k, tag in enumerate(tri_tags):
    if tag in fiber_tags:
        nm = name_by_tag.get(tag, "Fiber")
        theta_deg[k] = float(theta_by_name.get(nm, global_fiber_theta_deg))

# --- FE basis ---
elem  = ElementVectorH1(ElementTriP1())
basis = CellBasis(mesh, elem)

# ISO plane-stress Q (engineering shear γxy)
def iso_Q(E, nu):
    c = E / (1 - nu**2)
    return (c, c, nu*c, 0.0, 0.0, E/(2*(1+nu)))  # Q11,Q22,Q12,Q16,Q26,Q66

Q11_m, Q22_m, Q12_m, Q16_m, Q26_m, Q66_m = iso_Q(E_m, nu_m)

# Fiber reduced stiffness (material axes)
nu21 = nu12 * (E2/E1)
den  = 1.0 - nu12*nu21
Q11, Q22 = E1/den, E2/den
Q12, Q66 = nu12*E2/den, G12

# Global Q̄(θ) (classical lamina formulas)
th = np.deg2rad(theta_deg)
m = np.cos(th); n = np.sin(th)
m2, n2, m4, n4 = m*m, n*n, (m*m)*(m*m), (n*n)*(n*n)
m2n2 = m2*n2
A = Q12 + 2*Q66
B = Q11 - Q12 - 2*Q66
C = Q22 - Q12 - 2*Q66
D = Q11 + Q22 - 2*Q12 - 2*Q66
Q11_bar = Q11*m4 + 2*A*m2n2 + Q22*n4
Q22_bar = Q11*n4 + 2*A*m2n2 + Q22*m4
Q12_bar = (Q11 + Q22 - 4*Q66)*m2n2 + Q12*(m4 + n4)
Q16_bar = B*(m**3)*n - C*m*(n**3)
Q26_bar = B*m*(n**3) - C*(m**3)*n
Q66_bar = D*m2n2 + Q66*(m4 + n4)

# Per-element Q entries
Q11_e = np.full(Ne, Q11_m); Q22_e = np.full(Ne, Q22_m)
Q12_e = np.full(Ne, Q12_m); Q16_e = np.full(Ne, Q16_m)
Q26_e = np.full(Ne, Q26_m); Q66_e = np.full(Ne, Q66_m)
if is_fiber_cell.any():
    sel = is_fiber_cell
    Q11_e[sel], Q22_e[sel], Q12_e[sel] = Q11_bar[sel], Q22_bar[sel], Q12_bar[sel]
    Q16_e[sel], Q26_e[sel], Q66_e[sel] = Q16_bar[sel], Q26_bar[sel], Q66_bar[sel]

# Project to quadrature
Q11f = basis.project(lambda x,w: Q11_e[w.tind], dtype=float)
Q22f = basis.project(lambda x,w: Q22_e[w.tind], dtype=float)
Q12f = basis.project(lambda x,w: Q12_e[w.tind], dtype=float)
Q16f = basis.project(lambda x,w: Q16_e[w.tind], dtype=float)
Q26f = basis.project(lambda x,w: Q26_e[w.tind], dtype=float)
Q66f = basis.project(lambda x,w: Q66_e[w.tind], dtype=float)

@BilinearForm
def a(u, v, w):
    eps_u = (u.grad + u.grad.T)/2.0
    eps_v = (v.grad + v.grad.T)/2.0
    exu, eyu = eps_u[0,0], eps_u[1,1]
    gxu     = eps_u[0,1] + eps_u[1,0]
    exv, eyv = eps_v[0,0], eps_v[1,1]
    gxv      = eps_v[0,1] + eps_v[1,0]
    Q11,Q22,Q12 = Q11f[w.tind], Q22f[w.tind], Q12f[w.tind]
    Q16,Q26,Q66 = Q16f[w.tind], Q26f[w.tind], Q66f[w.tind]
    return (Q11*exv*exu +
            Q22*eyv*eyu +
            Q12*(exv*eyu + eyv*exu) +
            Q16*(exv*gxu + gxv*exu) +
            Q26*(eyv*gxu + gxv*eyu) +
            Q66*gxv*gxu)

# Assemble global stiffness
K = asm(a, basis).tocsr()
ndof = K.shape[0]

# --- BC sets by coordinates (robust) ---
x = mesh.p[0,:]; y = mesh.p[1,:]
xmin, xmax = float(x.min()), float(x.max())
Lx = xmax - xmin
tol = 1e-9 * (Lx + 1.0)

left  = basis.get_dofs(lambda X: np.isclose(X[0], xmin, atol=tol))
right = basis.get_dofs(lambda X: np.isclose(X[0], xmax, atol=tol))
D_left_ux  = left.all('u^0')
D_right_ux = right.all('u^0')

# Nodal DOF maps (vector field)
ndofs_vec  = basis.nodal_dofs.flatten(order='F')
ux_of_node = ndofs_vec[0::2]
uy_of_node = ndofs_vec[1::2]
node_of_ux = {int(d): i for i, d in enumerate(ux_of_node)}

# Inhomogeneous Dirichlet values: ux(right) = eps*(x - xmin)
uD = np.zeros(ndof, float)
for d in D_right_ux:
    n = node_of_ux[int(d)]
    uD[int(d)] = eps * (float(x[n]) - xmin)

fixed  = np.unique(np.concatenate([D_left_ux, D_right_ux])).astype(int)
allD   = np.arange(ndof, dtype=int)
active = np.setdiff1d(allD, fixed)

# Reduced system with inhomogeneous Dirichlet
F_active = -K[np.ix_(active, fixed)] @ uD[fixed]
Kaa = K[np.ix_(active, active)].tocsc()

# --- area-lumped weights for ⟨uy⟩ ---
Nn = mesh.p.shape[1]
node_w = np.zeros(Nn, float)
for tri_nodes in mesh.t.T:
    i,j,k = map(int, tri_nodes)
    x1,y1 = mesh.p[0,i], mesh.p[1,i]
    x2,y2 = mesh.p[0,j], mesh.p[1,j]
    x3,y3 = mesh.p[0,k], mesh.p[1,k]
    area = 0.5 * ((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1))
    a = abs(area)/3.0
    node_w[i] += a; node_w[j] += a; node_w[k] += a

# Lagrange multiplier vector c such that c @ Ua = 0 enforces ⟨uy⟩ = 0 over *active* DOFs
pos = {int(d): i for i, d in enumerate(active)}
c = np.zeros(active.size, float)
for n in range(Nn):
    d = int(uy_of_node[n])      # DOF index of node n's uy
    if d in pos:
        c[pos[d]] = node_w[n]

# Augmented system
c_col = csc_matrix(c.reshape(-1,1))
K_aug = bmat([[Kaa, c_col], [c_col.T, csc_matrix((1,1))]], format='csc')
F_aug = np.concatenate([F_active, [0.0]])

Ua_lambda = spsolve(K_aug, F_aug)
Ua = Ua_lambda[:-1]

# Reconstruct full U
U = np.zeros(ndof, float)
U[fixed]  = uD[fixed]
U[active] = Ua

# Post: nodal displacement & von Mises
Ux = U[ux_of_node]; Uy = U[uy_of_node]
U_nodes = np.vstack([Ux, Uy]).T

vm = np.zeros(Ne, float)
for k, tri_nodes in enumerate(mesh.t.T):
    i,j,l = map(int, tri_nodes)
    x1,y1 = mesh.p[0,i], mesh.p[1,i]
    x2,y2 = mesh.p[0,j], mesh.p[1,j]
    x3,y3 = mesh.p[0,l], mesh.p[1,l]
    A = 0.5 * ((x2-x1)*(y3-y1) - (x3-x1)*(y2-y1))
    b1,c1 = y2-y3, x3-x2
    b2,c2 = y3-y1, x1-x3
    b3,c3 = y1-y2, x2-x1
    B = (1.0/(2*A))*np.array([[b1,0,b2,0,b3,0],
                               [0,c1,0,c2,0,c3],
                               [c1,b1,c2,b2,c3,b3]], float)
    ue = np.array([Ux[i],Uy[i], Ux[j],Uy[j], Ux[l],Uy[l]])
    exx, eyy, gxy = B @ ue

    Q11,Q22,Q12 = Q11_e[k], Q22_e[k], Q12_e[k]
    Q16,Q26,Q66 = Q16_e[k], Q26_e[k], Q66_e[k]
    sxx = Q11*exx + Q12*eyy + Q16*gxy
    syy = Q12*exx + Q22*eyy + Q26*gxy
    txy = Q16*exx + Q26*eyy + Q66*gxy
    vm[k] = (sxx*sxx - sxx*syy + syy*syy + 3.0*txy*txy)**0.5

meshio.write_points_cells(
    "fea_ortho_meanUY.vtk",
    mesh.p.T,
    [("triangle", mesh.t.T)],
    point_data={"u": U_nodes},
    cell_data={"von_mises": [vm]}
)

np.savez("fea_ortho_meanUY_meta.npz",
         eps=eps,
         theta_deg_per_cell=theta_deg,
         is_fiber_cell=is_fiber_cell,
         Q11=Q11_e, Q22=Q22_e, Q12=Q12_e, Q16=Q16_e, Q26=Q26_e, Q66=Q66_e)

print("Done → fea_ortho_meanUY.vtk ; fea_ortho_meanUY_meta.npz")
