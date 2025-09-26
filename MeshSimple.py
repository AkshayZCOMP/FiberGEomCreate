import gmsh, math, sys, random
x0, y0, z0 = 0, 0, 0
tow_length = 50 #mm
tow_width = 4 #mm
transverse_spacing = 2 #mm
longitudinal_spacing = 1 #mm
angle = 0 #degrees
meso_dx = tow_length + longitudinal_spacing
meso_dy = tow_width + transverse_spacing
tow_corner_centerx = meso_dx /2 - tow_length /2
tow_corner_centery = meso_dy /2 - tow_width /2


def create_rectangle(x, y, z, dx, dy, angle):
    rect_tag = gmsh.model.occ.addRectangle(x, y, z, dx, dy)
    if angle !=0: 
        rect_x_center = x + dx /2
        rect_y_center = y + dy /2
        gmsh.model.occ.rotate([(2, rect_tag)],rect_x_center, rect_y_center, z, 0, 0, 1,  math.radians(angle))
    return rect_tag


def create_embedded_tow(x0, y0, z0, meso_dx, meso_dy, tow_corner_centerx, tow_corner_centery, tow_length, tow_width):        
    cell_tag = create_rectangle(x0, y0, z0, meso_dx, meso_dy, 0)
    tow_tag = create_rectangle(tow_corner_centerx, tow_corner_centery, 0.0, tow_length, tow_width, 3)
    return cell_tag, tow_tag

if __name__ == '__main__':
    gmsh.initialize()
    gmsh.model.add("multi_fiber_2d")
    gmsh.option.setNumber("Geometry.Tolerance",          1e-12)
    gmsh.option.setNumber("Geometry.OCCFixDegenerated",  1)
    gmsh.option.setNumber("Geometry.OCCFixSmallEdges",   1)
    gmsh.option.setNumber("Geometry.OCCFixSmallFaces",   1)

    cell_tag, tow_tag = create_embedded_tow(x0, y0, z0, meso_dx, meso_dy, tow_corner_centerx, tow_corner_centery, tow_length, tow_width)  # or 90 if you want rotation
    gmsh.model.occ.synchronize()
    gmsh.fltk.run()
    gmsh.finalize()


