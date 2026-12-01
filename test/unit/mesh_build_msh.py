import gmsh


def build_full_periodic_mesh( output_file ):
    gmsh.initialize()
    gmsh.clear()
    
    g = gmsh
    g.model.add("Full_Periodic_Domain")

    # 定義幾何尺寸
    L = 10.0  # X 方向長度
    H = 10.0  # Y 方向高度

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

    # 4. 建立平移變換矩陣 (Affine Transform Matrices)
    # X 方向：將座標從左邊界(x=0) 平移到右邊界(x=L)
    translation_x = [
        1, 0, 0, L,
        0, 1, 0, 0,
        0, 0, 1, 0,
        0, 0, 0, 1
    ]

    # Y 方向：將座標從底邊界(y=0) 平移到頂邊界(y=H)
    translation_y = [
        1, 0, 0, 0,
        0, 1, 0, H,
        0, 0, 1, 0,
        0, 0, 0, 1
    ]

    # 5. 設定週期性對應 (維度, [從屬實體], [主實體], 轉換矩陣)
    # 右邊界(2) 從屬於 左邊界(4)
    g.model.mesh.setPeriodic(1, [2], [4], translation_x)

    # 6. 設定 Physical Groups (供外部求解器識別)
    g.model.addPhysicalGroup(2, [1], 1, name="Domain")
    g.model.addPhysicalGroup(1, [2, 4], 2, name="Periodic_Boundary")  # X 方向週期邊界
    g.model.addPhysicalGroup(1, [1, 3], 3, name="Wall")               # Y 方向上下壁面

    # 7. 設定三角形網格參數
    nx, ny = 15, 15# X 與 Y 方向的網格節點數

    # [強烈建議保留] 讓對應的邊界節點數嚴格相等，確保週期性映射完美無缺
    g.model.mesh.setTransfiniteCurve(1, nx) # 底
    g.model.mesh.setTransfiniteCurve(3, nx) # 頂
    g.model.mesh.setTransfiniteCurve(2, ny) # 右
    g.model.mesh.setTransfiniteCurve(4, ny) # 左

    # ==========================================
    # 選擇 A：結構化三角形網格 (Structured Triangles)
    # 網格排列會非常整齊，看起來像是被對角線切開的格子。
    # 適合需要高度規則矩陣的 FEM 計算。
    # ==========================================
    # g.model.mesh.setTransfiniteSurface(1) 

    # ==========================================
    # 選擇 B：非結構化三角形網格 (Unstructured Triangles)
    # 網格會以 Delaunay 等演算法自由填充，大小更靈活。
    # 如果要使用這種，請把上面那行也註解掉：
    # ==========================================
    # g.model.mesh.setTransfiniteSurface(1)

    # (可選) 改變 Gmsh 預設的 2D 網格生成演算法
    # 1: MeshAdapt, 2: Automatic, 5: Delaunay, 6: Frontal-Delaunay
    g.option.setNumber("Mesh.Algorithm", 1)

    # 生成 2D 網格並寫入檔案
    g.model.mesh.generate(2)
    g.write(output_file)

    # 啟動 GUI 檢查結果
    gmsh.fltk.run()
    gmsh.finalize()

if __name__ == "__main__":
    build_full_periodic_mesh("periodic.msh")
    