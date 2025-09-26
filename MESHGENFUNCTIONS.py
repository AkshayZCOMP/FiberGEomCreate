import pandas as pd
import numpy as np
import gmsh, math, sys, random


df = pd.read_csv('exampledata.csv')
""" 
df["Transverse_spacing"] = np.random.uniform(1, 4, size=len(df))
df["Longitudinal_spacing"] = np.random.uniform(1, 2, size=len(df))
df["angle_degrees"] = np.random.uniform(0, 5, size=len(df))
print(df)
df.to_csv("exampledata.csv", index=False)
 """

print(df)
def compute_cell_size(row):

    tow_len = float(row.Tow_length)
    longi   = float(row.Longitudinal_spacing)
    tow_wid = float(row.Tow_width)
    trans   = float(row.Transverse_spacing)
    return tow_len + longi, tow_wid + trans

    

def create_rectangle(x, y, z, dx, dy, angle):
    rect_tag = gmsh.model.occ.addRectangle(x, y, z, dx, dy)
    if angle !=0: 
        rect_x_center = x + dx /2
        rect_y_center = y + dy /2
        gmsh.model.occ.rotate([(2, rect_tag)],rect_x_center, rect_y_center, z, 0, 0, 1,  math.radians(angle))
    return rect_tag


def create_embedded_tow(x0, y0, z0, meso_dx, meso_dy, tow_corner_centerx, tow_corner_centery, tow_length, tow_width, angle):        
    cell_tag = create_rectangle(x0, y0, z0, meso_dx, meso_dy, 0)
    tow_tag = create_rectangle(tow_corner_centerx, tow_corner_centery, 0.0, tow_length, tow_width, angle)
    return cell_tag, tow_tag

def create_embedded_tow_at(row, ox, oy, oz=0.0):
    ''' createa a meso cell with centered tow at ox oy, return ((2,cell_tag)), (2,tow_tag_, meso_dx, meso_dy)'''
    tow_width  = float(row.Tow_width)            # mm
    tow_length = float(row.Tow_length)           # mm
    transverse_spacing  = float(row.Transverse_spacing)   # mm
    longitudinal_spacing = float(row.Longitudinal_spacing) # mm
    angle = float(row.angle_degrees)
    meso_dx, meso_dy = compute_cell_size(row)
    t_x = ox +.5*(meso_dx - tow_length)
    t_y = oy +.5*(meso_dy - tow_width)
    tow_tag = create_rectangle(t_x, t_y, oz, tow_length, tow_width, angle)
    cell_tag = create_rectangle(ox, oy, oz, meso_dx, meso_dy, 0)
    return (2, cell_tag), (2, tow_tag), meso_dx, meso_dy
def build_grid_from_df (df, ncols =2, gapx = 1, gapy =1, origin = (0,0,0), limit=None):
    ''' build grid of meso cells with embed tows from df, n cols = across, and limit = rows  '''
    x0, y0, z0, = origin
    if limit is not None:
        df = df.head(limit)
    cells, tows = [], []
    x_cursor, y_cursor = x0, y0
    row_max_h = 0.0
    col = 0 
    for row in df.itertuples(index=False):

        cell, tow, w, h = create_embedded_tow_at(row, x_cursor, y_cursor, z0)
        cells.append(cell)
        tows.append(tow)
        row_max_h = max(row_max_h, h)
        x_cursor += w + gapx
        col += 1

        if col == ncols:
            col = 0
            x_cursor = x0
            y_cursor += row_max_h + gapy
            row_max_h = 0.0

        gmsh.model.occ.fragment(cells, tows)
    return cells, tows



""" 
def create_embed_fordf(df):
    for row in df.itertuples(index=False):
        x0, y0, z0 = 0, 0, 0
        tow_width  = float(row.Tow_width)            # mm
        tow_length = float(row.Tow_length)           # mm
        transverse_spacing  = float(row.Transverse_spacing)   # mm
        longitudinal_spacing = float(row.Longitudinal_spacing) # mm
        angle = float(row.angle_degrees)             # degrees
        meso_dx = tow_length + longitudinal_spacing
        meso_dy = tow_width + transverse_spacing
        tow_corner_centerx = meso_dx /2 - tow_length /2
        tow_corner_centery = meso_dy /2 - tow_width /2

        cell_tag, tow_tag =create_embedded_tow(x0, y0, z0, meso_dx, meso_dy, tow_corner_centerx, tow_corner_centery, tow_length, tow_width, angle)  # or 90 if you want rotation
        gmsh.model.occ.fragment([(2, cell_tag)], [(2, tow_tag)])
 """
def gmsh_setup():
    gmsh.initialize()
    gmsh.model.add("multi_fiber_2d")
    gmsh.option.setNumber("Geometry.Tolerance",          1e-12)
    gmsh.option.setNumber("Geometry.OCCFixDegenerated",  1)
    gmsh.option.setNumber("Geometry.OCCFixSmallEdges",   1)
    gmsh.option.setNumber("Geometry.OCCFixSmallFaces",   1)

def create_sets(cells, tows, make_outer=True):
    # Imprint & split so matrix–fiber interfaces are shared
    ov, ovv = gmsh.model.occ.fragment(cells, tows)
    gmsh.model.occ.synchronize()

    n_cells = len(cells)
    matrix_surfs, fiber_surfs = set(), set()

    # ovv is a per-input mapping of outputs. Some Gmsh builds map both lists.
    if len(ovv) == n_cells + len(tows):
        # First n_cells entries correspond to 'cells', then 'tows'
        for i, outlist in enumerate(ovv):
            for dim, tag in outlist:
                if dim != 2:
                    continue
                (matrix_surfs if i < n_cells else fiber_surfs).add(tag)
    else:
        # Fallback: only cells got mapped; treat tows as-is
        for outlist in ovv:
            for dim, tag in outlist:
                if dim == 2:
                    matrix_surfs.add(tag)
        fiber_surfs = {tag for (dim, tag) in tows if dim == 2}

    # Safety: ensure no overlap
    matrix_surfs = set(matrix_surfs) - set(fiber_surfs)

    # Physical groups
    pg_matrix = gmsh.model.addPhysicalGroup(2, sorted(matrix_surfs))
    gmsh.model.setPhysicalName(2, pg_matrix, "Matrix")

    pg_fibers = gmsh.model.addPhysicalGroup(2, sorted(fiber_surfs))
    gmsh.model.setPhysicalName(2, pg_fibers, "Fiber")

    # Optional: outer boundary (for BCs)
    if make_outer and matrix_surfs:
        outer_curves = gmsh.model.getBoundary(
            [(2, s) for s in matrix_surfs], oriented=False, recursive=False
        )
        outer_ids = [tag for dim, tag in outer_curves if dim == 1]
        if outer_ids:
            pg_outer = gmsh.model.addPhysicalGroup(1, sorted(outer_ids))
            gmsh.model.setPhysicalName(1, pg_outer, "OuterBoundary")

    return pg_matrix, pg_fibers





def fuse_cells(cells):
    """Union all cell surfaces into one (or a few) faces."""
    if not cells:
        return []
    if len(cells) == 1:
        return cells
    fused, _ = gmsh.model.occ.fuse([cells[0]], cells[1:])
    gmsh.model.occ.removeAllDuplicates()
    gmsh.model.occ.synchronize()
    return fused
def color_sets(pg_matrix, pg_fibers):
    # Grab the surface tags that belong to each physical group
    mat_surfs = gmsh.model.getEntitiesForPhysicalGroup(2, pg_matrix)  # returns [tag, ...]
    fib_surfs = gmsh.model.getEntitiesForPhysicalGroup(2, pg_fibers)

    # Apply colors to those geometry entities (mesh inherits these colors)
    gmsh.model.setColor([(2, t) for t in mat_surfs], 140, 200, 255)  # light blue
    gmsh.model.setColor([(2, t) for t in fib_surfs], 255, 130, 120)  # salmon

    # Optional: emphasize edges in the GUI
    gmsh.option.setNumber("Mesh.SurfaceEdges", 1)
    # Optional: make fibers slightly translucent so you can see interfaces
    # gmsh.model.setTransparency([(2, t) for t in fib_surfs], 0.2)

def main():
    gmsh_setup()

    # Build layout with zero gaps
    cells, tows = build_grid_from_df(
        df, ncols=4, gapx=0.0, gapy=0.0, origin=(0.0, 0.0, 0.0), limit=16
    )

    # Merge all cell tiles into one big matrix face
    cells = fuse_cells(cells)

    # Split matrix by tows + create Physical Groups
    pg_matrix, pg_fibers = create_sets(cells, tows)

    # Mesh sizing
    h = 0.5
    gmsh.option.setNumber("Mesh.CharacteristicLengthMin", h)
    gmsh.option.setNumber("Mesh.CharacteristicLengthMax", h)
    pg_matrix, pg_fibers = create_sets(cells, tows)
    color_sets(pg_matrix, pg_fibers)

    gmsh.model.mesh.generate(2)
    gmsh.write("embedded_tows.msh")
    gmsh.fltk.run()



if __name__ == "__main__":
    try:
        main()
    finally:
        gmsh.finalize()



























