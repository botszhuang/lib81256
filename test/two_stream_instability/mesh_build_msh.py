import gmsh


def build_full_periodic_mesh(output_file, L=50.0, H=50.0, nx=50, ny=50, show_gui=False):
    gmsh.initialize()
    gmsh.clear()

    g = gmsh
    g.model.add("Full_Periodic_Domain")

    # 1. 建立幾何點
    g.model.geo.addPoint(0, 0, 0, 1.0, 1)
    g.model.geo.addPoint(L, 0, 0, 1.0, 2)
    g.model.geo.addPoint(L, H, 0, 1.0, 3)
    g.model.geo.addPoint(0, H, 0, 1.0, 4)

    # 2. 建立線段 (1:底, 2:右, 3:頂, 4:左)
    g.model.geo.addLine(1, 2, 1)
    g.model.geo.addLine(2, 3, 2)
    g.model.geo.addLine(3, 4, 3)
    g.model.geo.addLine(4, 1, 4)

    # 3. 建立封閉線圈與面
    g.model.geo.addCurveLoop([1, 2, 3, 4], 1)
    g.model.geo.addPlaneSurface([1], 1)
    g.model.geo.synchronize()

    # 4. 建立平移變換矩陣 (左邊界 x=0 平移至右邊界 x=L)
    translation_x = [
        1, 0, 0, L,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1,
    ]

    # 5. 設定週期性對應：右邊界(2) 從屬於 左邊界(4)
    g.model.mesh.setPeriodic(1, [2], [4], translation_x)

    # 6. 設定 Physical Groups
    g.model.addPhysicalGroup(2, [1], 1, name="Domain")
    g.model.addPhysicalGroup(1, [2, 4], 2, name="Periodic_Boundary")
    g.model.addPhysicalGroup(1, [1, 3], 3, name="Wall")

    # 7. 設定邊界網格整數節點數
    nx_int = int(round(nx))
    ny_int = int(round(ny))
    g.model.mesh.setTransfiniteCurve(1, nx_int)
    g.model.mesh.setTransfiniteCurve(3, nx_int)
    g.model.mesh.setTransfiniteCurve(2, ny_int)
    g.model.mesh.setTransfiniteCurve(4, ny_int)

    g.option.setNumber("Mesh.Algorithm", 1)

    g.model.mesh.generate(2)
    g.write(output_file)

    if show_gui:
        gmsh.fltk.run()
    gmsh.finalize()


if __name__ == "__main__":
    build_full_periodic_mesh("periodic.msh", show_gui=False)
