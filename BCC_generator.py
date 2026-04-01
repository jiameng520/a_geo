import numpy as np
import trimesh
import os
import warnings
import threading
import time
import tkinter as tk
from tkinter import ttk, messagebox

warnings.filterwarnings("ignore")

# ==================== 真正的隐式周期 SDF ====================
def bcc_z_periodic_sdf(x, y, z, L, r):
    """
    真正周期 BCC-Z 单胞 SDF
    x,y,z: 空间坐标
    L: 单胞边长
    r: 杆半径
    返回：整个空间的周期 SDF
    """
    # 周期核心：模运算，把坐标折叠回 [0, L] 单胞内
    xp = x % L
    yp = y % L
    zp = z % L

    cx = cy = cz = L/2.0
    sdf = np.full_like(xp, 1e9)

    # 8 个角 → 体心
    corners = [
        (0,0,0), (L,0,0), (0,L,0), (L,L,0),
        (0,0,L), (L,0,L), (0,L,L), (L,L,L)
    ]
    for (x0,y0,z0) in corners:
        dx = xp - x0
        dy = yp - y0
        dz = zp - z0
        ax = cx - x0
        ay = cy - y0
        az = cz - z0
        denom = ax**2 + ay**2 + az**2 + 1e-12
        t = (dx*ax + dy*ay + dz*az) / denom
        t = np.clip(t, 0, 1)
        cx_p = x0 + t*ax
        cy_p = y0 + t*ay
        cz_p = z0 + t*az
        dist = np.sqrt((xp-cx_p)**2 + (yp-cy_p)**2 + (zp-cz_p)**2) - r
        sdf = np.minimum(sdf, dist)

    # 4 根竖柱
    verts = [(0,0), (L,0), (0,L), (L,L)]
    for (px,py) in verts:
        dist = np.sqrt((xp-px)**2 + (yp-py)**2) - r
        sdf = np.minimum(sdf, dist)

    return sdf

# ==================== GUI 界面 ====================
class LatticeGUI:
    def __init__(self, root):
        self.root = root
        self.root.title("周期隐式晶格生成器 — SDF 无阵列无布尔")
        self.root.geometry("520x360")
        self.root.resizable(0,0)

        # 参数
        self.nx = tk.IntVar(value=4)
        self.ny = tk.IntVar(value=4)
        self.nz = tk.IntVar(value=4)
        self.L  = tk.DoubleVar(value=4.0)
        self.r  = tk.DoubleVar(value=0.25)
        self.grid_per_cell = tk.IntVar(value=20)

        self.is_running = False
        self.stop_flag = False

        self.create_widgets()

    def create_widgets(self):
        frame = ttk.LabelFrame(self.root, text="周期晶格参数")
        frame.place(x=20,y=10,width=480,height=180)

        ttk.Label(frame,text="X周期数").grid(row=0,column=0,padx=8,pady=6,sticky="w")
        ttk.Entry(frame,textvariable=self.nx,width=8).grid(row=0,column=1)

        ttk.Label(frame,text="Y周期数").grid(row=1,column=0,padx=8,pady=6,sticky="w")
        ttk.Entry(frame,textvariable=self.ny,width=8).grid(row=1,column=1)

        ttk.Label(frame,text="Z周期数").grid(row=2,column=0,padx=8,pady=6,sticky="w")
        ttk.Entry(frame,textvariable=self.nz,width=8).grid(row=2,column=1)

        ttk.Label(frame,text="单胞边长 L").grid(row=0,column=2,padx=8,pady=6)
        ttk.Entry(frame,textvariable=self.L,width=8).grid(row=0,column=3)

        ttk.Label(frame,text="杆半径 r").grid(row=1,column=2,padx=8,pady=6)
        ttk.Entry(frame,textvariable=self.r,width=8).grid(row=1,column=3)

        ttk.Label(frame,text="单胞网格").grid(row=2,column=2,padx=8,pady=6)
        ttk.Entry(frame,textvariable=self.grid_per_cell,width=8).grid(row=2,column=3)

        self.msg = ttk.Label(self.root, text="就绪")
        self.msg.place(x=20,y=205,width=480)

        self.pb = ttk.Progressbar(self.root, mode='determinate')
        self.pb.place(x=20,y=230,width=480,height=22)

        self.btn_start = ttk.Button(self.root, text="生成 STL", command=self.start)
        self.btn_start.place(x=100,y=270,width=140)

        self.btn_stop  = ttk.Button(self.root, text="停止", command=self.stop, state="disabled")
        self.btn_stop.place(x=280,y=270,width=140)

    def build_lattice(self):
        try:
            nx, ny, nz = self.nx.get(), self.ny.get(), self.nz.get()
            L  = self.L.get()
            r  = self.r.get()
            g  = self.grid_per_cell.get()

            W = nx*L
            H = ny*L
            D = nz*L

            x = np.linspace(0, W, nx*g)
            y = np.linspace(0, H, ny*g)
            z = np.linspace(0, D, nz*g)
            X,Y,Z = np.meshgrid(x,y,z,indexing='ij')

            self.msg.config(text="计算周期 SDF...")
            self.pb["maximum"] = 100
            self.pb["value"] = 30

            # ✅ 真正全局周期 SDF（只调用1次，无循环阵列）
            sdf = bcc_z_periodic_sdf(X,Y,Z,L,r)

            self.pb["value"] = 80
            self.msg.config(text="Marching Cubes...")

            volume = sdf < 0
            mesh = trimesh.voxel.ops.matrix_to_marching_cubes(volume, pitch=W/(nx*g))

            out = os.path.join(os.getcwd(), "periodic_bcc_z.stl")
            mesh.export(out)
            self.pb["value"] = 100
            mesh.show()
            self.finish(f"完成！\n{out}")

        except Exception as e:
            self.finish(f"错误：{str(e)}", err=True)

    def start(self):
        self.is_running = True
        self.stop_flag = False
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.t = threading.Thread(target=self.build_lattice, daemon=True)
        self.t.start()

    def stop(self):
        self.stop_flag = True
        self.finish("已手动停止")

    def finish(self, msg, err=False):
        self.is_running = False
        self.btn_start.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.msg.config(text=msg)
        if err:
            messagebox.showerror("错误", msg)
        else:
            messagebox.showinfo("完成", msg)

if __name__ == "__main__":
    root = tk.Tk()
    LatticeGUI(root)
    root.mainloop()