"""
Dobot NOVA5 — Red Tracker GUI
Control completo del robot + video en vivo + tracking de pieza roja en X/Y.
"""

import os
import sys
import re
import math
import threading
import time
import queue
import socket

import cv2
import numpy as np
from PIL import Image, ImageTk
import customtkinter as ctk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dobot_api import DobotApiDashboard, DobotApiFeedBack

ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# ─── CALIBRACION CAMARA → ROBOT ──────────────────────────────────────────────
ROBOT_ORIGIN_X   = 300.0
ROBOT_ORIGIN_Y   =   0.0
MM_PER_PIXEL_X   =   0.5
MM_PER_PIXEL_Y   =  -0.5

# ─── TRACKING (MoveJog) ──────────────────────────────────────────────────────
DEAD_ZONE_PX     = 15      # error mínimo en px para mover el robot
MIN_CMD_INTERVAL = 0.70    # fallback sin feedback
TRACKING_GAIN    = 1.0     # no usado en MoveJog, reservado
MAX_DELTA_MM     = 40.0    # no usado en MoveJog, reservado
JOG_MS_PER_PX   = 2.0     # ms de jog por pixel de error (default; slider lo sobreescribe)
JOG_MS_MIN      = 30      # duración mínima de jog (ms)
JOG_MS_MAX      = 200     # duración máxima de jog (ms) — corto para evitar overshoot
JOG_SETTLE_MS   = 100     # pausa entre ejes (ms)
JOG_CYCLE_MS    = 220     # pausa post-ciclo completo (ms) — permite que el robot frene

# ─── DETECCION ROJO (HSV) ────────────────────────────────────────────────────
RED_L1 = np.array([  0, 100,  80])
RED_U1 = np.array([ 10, 255, 255])
RED_L2 = np.array([160, 100,  80])
RED_U2 = np.array([180, 255, 255])
MIN_AREA = 800

ROBOT_MODES = {
    1: ("INIT",       "#888888"), 2: ("BRAKE",    "#FFA500"),
    3: ("POWER OFF",  "#888888"), 4: ("DISABLED", "#FF6B6B"),
    5: ("ENABLED",    "#4CAF50"), 6: ("BACKDRIVE","#9C27B0"),
    7: ("RUNNING",    "#2196F3"), 8: ("RECORDING","#FF9800"),
    9: ("ERROR",      "#F44336"),10: ("PAUSED",   "#FF9800"),
   11: ("JOG",        "#00BCD4"),
}


def parse_nums(resp):
    if not resp or "Not Tcp" in resp:
        return None
    nums = re.findall(r'-?\d+\.?\d*(?:[eE][+-]?\d+)?', resp)
    return [float(n) for n in nums] if nums else None


def detect_red(frame):
    hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(cv2.inRange(hsv, RED_L1, RED_U1),
                          cv2.inRange(hsv, RED_L2, RED_U2))
    k    = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  k, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None
    best = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(best) < MIN_AREA:
        return None
    M = cv2.moments(best)
    if M["m00"] == 0:
        return None
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])


# ─────────────────────────────────────────────────────────────────────────────

class TrackerApp(ctk.CTk):

    def __init__(self):
        super().__init__()
        self.title("Dobot NOVA5 — Red Tracker")
        self.geometry("1460x920")
        self.minsize(1200, 800)

        # Robot
        self.dashboard  = None
        self.fb_api     = None
        self.connected  = False
        self.servos_on  = False
        self._stop_fb   = threading.Event()
        self._cmd_lock  = threading.Lock()
        self._log_q     = queue.Queue()
        self._fb_lock   = threading.Lock()
        self._fb        = dict(valid=False, joints=[0.0]*6, pose=[0.0]*6, mode=0)
        self._cur_pose  = [0.0] * 6

        # Jog widget lists
        self._jm, self._jp, self._jv = [], [], []
        self._cm, self._cp_btn, self._cv = [], [], []

        # Camera / tracking
        self._cap            = None
        self._cam_on         = False
        self._tracking       = False
        self._last_cmd_t     = 0.0
        self._last_px        = None
        self._photo          = None
        self._track_pending  = None          # latest (err_px_x, err_px_y)
        self._track_tgt_lock = threading.Lock()
        self._track_worker   = None
        self._last_centroid  = None          # (cx, cy) más reciente, para auto-calibración

        self._build_ui()
        self._poll_fb_ui()
        self._poll_log()
        self._cam_loop()

        # Auto-escanear cámaras al iniciar
        self.after(400, self._scan_cameras)

    # =========================================================================
    # UI CONSTRUCTION
    # =========================================================================

    def _build_ui(self):
        self.grid_columnconfigure(0, weight=0, minsize=258)
        self.grid_columnconfigure(1, weight=0, minsize=290)
        self.grid_columnconfigure(2, weight=1)
        self.grid_rowconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=0)
        self._build_left()
        self._build_center()
        self._build_right()
        self._build_log()

    # ── Panel izquierdo ──────────────────────────────────────────────────────

    def _build_left(self):
        outer = ctk.CTkFrame(self, corner_radius=12)
        outer.grid(row=0, column=0, padx=(10, 5), pady=(10, 5), sticky="nsew")
        outer.grid_columnconfigure(0, weight=1)
        outer.grid_rowconfigure(0, weight=1)

        f = ctk.CTkScrollableFrame(
            outer, corner_radius=0, fg_color="transparent",
            scrollbar_button_color="gray30",
            scrollbar_button_hover_color="gray50")
        f.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        f.grid_columnconfigure(0, weight=1)

        ctk.CTkLabel(f, text="DOBOT NOVA5",
                     font=ctk.CTkFont(size=17, weight="bold")).grid(
            row=0, column=0, pady=(14, 1))
        ctk.CTkLabel(f, text="Red Object Tracker",
                     font=ctk.CTkFont(size=10), text_color="gray").grid(
            row=1, column=0, pady=(0, 8))

        self._status_lbl = ctk.CTkLabel(
            f, text="● DESCONECTADO",
            font=ctk.CTkFont(size=11, weight="bold"), text_color="#FF6B6B",
            fg_color=("gray85", "gray20"), corner_radius=8, padx=10, pady=4)
        self._status_lbl.grid(row=2, column=0, pady=(0, 6))

        # ── Cámara — primero para que siempre sea visible
        self._sep(f, 3)
        self._hdr(f, "CÁMARA USB", 4)

        self._scan_btn = ctk.CTkButton(
            f, text="Buscar Cámaras", height=30,
            fg_color="#37474F", hover_color="#263238",
            command=self._scan_cameras)
        self._scan_btn.grid(row=5, column=0, padx=14, pady=(0, 5), sticky="ew")

        self._cam_menu = ctk.CTkOptionMenu(
            f, values=["Buscando..."],
            command=self._on_camera_select,
            height=34, font=ctk.CTkFont(size=12))
        self._cam_menu.grid(row=6, column=0, padx=14, pady=(0, 8), sticky="ew")

        # ── Conexión
        self._sep(f, 7)
        self._hdr(f, "CONEXIÓN ROBOT", 8)
        ctk.CTkLabel(f, text="IP del Robot").grid(
            row=9, column=0, padx=14, sticky="w")
        self._ip_ent = ctk.CTkEntry(f, placeholder_text="192.168.10.103")
        self._ip_ent.insert(0, "192.168.10.103")
        self._ip_ent.grid(row=10, column=0, padx=14, pady=(0, 4), sticky="ew")
        ctk.CTkLabel(f, text="Puerto").grid(
            row=11, column=0, padx=14, sticky="w")
        self._port_ent = ctk.CTkEntry(f, placeholder_text="29999")
        self._port_ent.insert(0, "29999")
        self._port_ent.grid(row=12, column=0, padx=14, pady=(0, 6), sticky="ew")
        self._conn_btn = ctk.CTkButton(
            f, text="Conectar", height=36,
            font=ctk.CTkFont(size=13, weight="bold"),
            command=self._toggle_connect)
        self._conn_btn.grid(row=13, column=0, padx=14, pady=(0, 6), sticky="ew")

        # ── Control robot
        self._sep(f, 14)
        self._hdr(f, "CONTROL DEL ROBOT", 15)

        self._servo_btn = ctk.CTkButton(
            f, text="⚡  Encender Servos", height=38,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#2E7D32", hover_color="#1B5E20",
            command=self._toggle_servos, state="disabled")
        self._servo_btn.grid(row=16, column=0, padx=14, pady=(0, 6), sticky="ew")

        self._estop_btn = ctk.CTkButton(
            f, text="⛔  PARO DE EMERGENCIA", height=46,
            font=ctk.CTkFont(size=13, weight="bold"),
            fg_color="#7F0000", hover_color="#4A0000",
            border_color="#FF1111", border_width=2,
            command=self._emergency_stop, state="disabled")
        self._estop_btn.grid(row=17, column=0, padx=14, pady=(0, 6), sticky="ew")

        self._clear_btn = ctk.CTkButton(
            f, text="Limpiar Error", height=28,
            fg_color="#5D4037", hover_color="#3E2723",
            command=self._clear_error, state="disabled")
        self._clear_btn.grid(row=18, column=0, padx=14, pady=(0, 6), sticky="ew")

        # ── Velocidad
        self._sep(f, 19)
        self._hdr(f, "VELOCIDAD GLOBAL", 20)
        spd_row = ctk.CTkFrame(f, fg_color="transparent")
        spd_row.grid(row=21, column=0, padx=14, sticky="ew")
        self._spd_lbl = ctk.CTkLabel(
            spd_row, text="30 %", font=ctk.CTkFont(size=13, weight="bold"))
        self._spd_lbl.pack(side="left")
        self._spd_slider = ctk.CTkSlider(
            f, from_=1, to=100, number_of_steps=99,
            command=lambda v: self._spd_lbl.configure(text=f"{int(v)} %"),
            state="disabled")
        self._spd_slider.set(30)
        self._spd_slider.grid(row=22, column=0, padx=14, pady=(4, 2), sticky="ew")
        self._spd_apply = ctk.CTkButton(
            f, text="Aplicar Velocidad", height=28,
            command=self._apply_speed, state="disabled")
        self._spd_apply.grid(row=23, column=0, padx=14, pady=(0, 8), sticky="ew")

        self._sep(f, 24)
        self._mode_lbl = ctk.CTkLabel(
            f, text="Modo: ---",
            font=ctk.CTkFont(size=11, weight="bold"), text_color="gray")
        self._mode_lbl.grid(row=25, column=0, padx=14, pady=(8, 12))

    # ── Panel central (scrollable) ────────────────────────────────────────────

    def _build_center(self):
        outer = ctk.CTkFrame(self, corner_radius=12)
        outer.grid(row=0, column=1, padx=5, pady=(10, 5), sticky="nsew")
        outer.grid_columnconfigure(0, weight=1)
        outer.grid_rowconfigure(0, weight=1)

        # CTkScrollableFrame permite scroll si el contenido no cabe
        f = ctk.CTkScrollableFrame(
            outer, corner_radius=0, fg_color="transparent",
            scrollbar_button_color="gray30",
            scrollbar_button_hover_color="gray50")
        f.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)
        f.grid_columnconfigure(0, weight=1)

        # ── Articulaciones
        ctk.CTkLabel(f, text="ARTICULACIONES",
                     font=ctk.CTkFont(size=13, weight="bold")).grid(
            row=0, column=0, pady=(14, 4), padx=12)

        jstep_row = ctk.CTkFrame(f, fg_color="transparent")
        jstep_row.grid(row=1, column=0, padx=12, pady=(0, 4), sticky="ew")
        ctk.CTkLabel(jstep_row, text="Duración (ms):").pack(side="left", padx=(0, 5))
        self._jstep = ctk.CTkEntry(jstep_row, width=55)
        self._jstep.insert(0, "400")
        self._jstep.pack(side="left")

        for i in range(6):
            self._joint_row(f, i, row=2 + i)

        self._sep(f, 8)

        # ── Cartesiano
        ctk.CTkLabel(f, text="CARTESIANO  X · Y · Z",
                     font=ctk.CTkFont(size=13, weight="bold")).grid(
            row=9, column=0, pady=(8, 4), padx=12)

        cstep_row = ctk.CTkFrame(f, fg_color="transparent")
        cstep_row.grid(row=10, column=0, padx=12, pady=(0, 4), sticky="ew")
        ctk.CTkLabel(cstep_row, text="Duración (ms):").pack(side="left", padx=(0, 5))
        self._cstep = ctk.CTkEntry(cstep_row, width=55)
        self._cstep.insert(0, "400")
        self._cstep.pack(side="left")

        for i, (n, c) in enumerate([("X", "#EF5350"), ("Y", "#66BB6A"), ("Z", "#42A5F5")]):
            self._cart_row(f, i, n, c, row=11 + i)

        # ── Posición actual
        self._sep(f, 14)
        ctk.CTkLabel(f, text="POSICIÓN ACTUAL",
                     font=ctk.CTkFont(size=10, weight="bold"),
                     text_color="gray").grid(
            row=15, column=0, padx=12, pady=(6, 4), sticky="w")

        pf = ctk.CTkFrame(f, fg_color=("gray85", "gray20"), corner_radius=8)
        pf.grid(row=16, column=0, padx=12, pady=(0, 14), sticky="ew")
        pf.grid_columnconfigure((0, 1, 2), weight=1)

        axes = [("#EF5350","X mm"),("#66BB6A","Y mm"),("#42A5F5","Z mm"),
                ("#FFA726","Rx °"),("#AB47BC","Ry °"),("#26C6DA","Rz °")]
        self._pose_lbl = []
        for i, (c, n) in enumerate(axes):
            cell = ctk.CTkFrame(pf, fg_color="transparent")
            cell.grid(row=i // 3, column=i % 3, padx=8, pady=8)
            ctk.CTkLabel(cell, text=n,
                         font=ctk.CTkFont(size=9, weight="bold"),
                         text_color=c).pack()
            lbl = ctk.CTkLabel(cell, text="---",
                               font=ctk.CTkFont(size=12, weight="bold"))
            lbl.pack()
            self._pose_lbl.append(lbl)

        self._sep(f, 17)
        self._test_btn = ctk.CTkButton(
            f, text="🔬  Probar MovJ (+20 mm X)", height=34,
            fg_color="#1A237E", hover_color="#0D1B6E",
            command=self._test_movement, state="disabled")
        self._test_btn.grid(row=18, column=0, padx=14, pady=(0, 14), sticky="ew")

    def _joint_row(self, parent, idx, row):
        fr = ctk.CTkFrame(parent, fg_color=("gray85", "gray20"), corner_radius=8)
        fr.grid(row=row, column=0, padx=12, pady=2, sticky="ew")
        fr.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(fr, text=f"J{idx+1}",
                     font=ctk.CTkFont(size=11, weight="bold"),
                     width=26).grid(row=0, column=0, padx=(7, 3), pady=5)
        v = ctk.CTkLabel(fr, text="  0.00°",
                         font=ctk.CTkFont(size=11), text_color="#4FC3F7", width=72)
        v.grid(row=0, column=1)
        self._jv.append(v)
        bm = ctk.CTkButton(fr, text="−", width=34, height=26,
                           font=ctk.CTkFont(size=14, weight="bold"),
                           fg_color="#37474F", hover_color="#263238",
                           command=lambda i=idx: self._jog_joint(i, -1), state="disabled")
        bm.grid(row=0, column=2, padx=(3, 2), pady=3)
        bp = ctk.CTkButton(fr, text="+", width=34, height=26,
                           font=ctk.CTkFont(size=14, weight="bold"),
                           fg_color="#1565C0", hover_color="#0D47A1",
                           command=lambda i=idx: self._jog_joint(i, +1), state="disabled")
        bp.grid(row=0, column=3, padx=(2, 7), pady=3)
        self._jm.append(bm)
        self._jp.append(bp)

    def _cart_row(self, parent, idx, name, color, row):
        fr = ctk.CTkFrame(parent, fg_color=("gray85", "gray20"), corner_radius=8)
        fr.grid(row=row, column=0, padx=12, pady=2, sticky="ew")
        fr.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(fr, text=name,
                     font=ctk.CTkFont(size=11, weight="bold"),
                     text_color=color, width=26).grid(row=0, column=0, padx=(7, 3), pady=5)
        v = ctk.CTkLabel(fr, text="  0.0 mm",
                         font=ctk.CTkFont(size=11), text_color="#4FC3F7", width=82)
        v.grid(row=0, column=1)
        self._cv.append(v)
        bm = ctk.CTkButton(fr, text="−", width=34, height=26,
                           font=ctk.CTkFont(size=14, weight="bold"),
                           fg_color="#37474F", hover_color="#263238",
                           command=lambda i=idx: self._jog_cart(i, -1), state="disabled")
        bm.grid(row=0, column=2, padx=(3, 2), pady=3)
        bp = ctk.CTkButton(fr, text="+", width=34, height=26,
                           font=ctk.CTkFont(size=14, weight="bold"),
                           fg_color="#1565C0", hover_color="#0D47A1",
                           command=lambda i=idx: self._jog_cart(i, +1), state="disabled")
        bp.grid(row=0, column=3, padx=(2, 7), pady=3)
        self._cm.append(bm)
        self._cp_btn.append(bp)

    # ── Panel derecho (video) ─────────────────────────────────────────────────

    def _build_right(self):
        f = ctk.CTkFrame(self, corner_radius=12)
        f.grid(row=0, column=2, padx=(5, 10), pady=(10, 5), sticky="nsew")
        f.grid_columnconfigure(0, weight=1)
        f.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(f, text="VIDEO EN VIVO",
                     font=ctk.CTkFont(size=13, weight="bold")).grid(
            row=0, column=0, pady=(16, 6), padx=14)

        # Contenedor negro para el video
        vid_wrap = ctk.CTkFrame(f, fg_color="#0a0a0a", corner_radius=8)
        vid_wrap.grid(row=1, column=0, padx=14, pady=(0, 8), sticky="nsew")
        vid_wrap.grid_columnconfigure(0, weight=1)
        vid_wrap.grid_rowconfigure(0, weight=1)

        self._vid_lbl = ctk.CTkLabel(
            vid_wrap, text="Selecciona una cámara en el panel izquierdo",
            text_color="#444444", font=ctk.CTkFont(size=12))
        self._vid_lbl.grid(row=0, column=0, sticky="nsew", padx=2, pady=2)

        # Botón tracking — habilitado en cuanto hay cámara
        self._track_btn = ctk.CTkButton(
            f, text="▶  INICIAR TRACKING", height=46,
            font=ctk.CTkFont(size=14, weight="bold"),
            fg_color="#1B5E20", hover_color="#0A3D10",
            command=self._toggle_tracking, state="disabled")
        self._track_btn.grid(row=2, column=0, padx=14, pady=(0, 6), sticky="ew")

        # ── Configuración de ejes de tracking ────────────────────────────────
        ax_frame = ctk.CTkFrame(f, fg_color=("gray85", "gray20"), corner_radius=8)
        ax_frame.grid(row=3, column=0, padx=14, pady=(0, 8), sticky="ew")
        ax_frame.grid_columnconfigure((0, 1), weight=1)

        self._hdr(ax_frame, "EJES DE TRACKING  (ajustar si el robot se aleja)", 0, span=2)

        ctk.CTkLabel(ax_frame, text="Cam X →",
                     font=ctk.CTkFont(size=11)).grid(
            row=1, column=0, padx=(10, 2), pady=(2, 6), sticky="w")
        self._cam_x_map = ctk.StringVar(value="X-")
        ctk.CTkOptionMenu(ax_frame, values=["X+", "X-", "Y+", "Y-"],
                          variable=self._cam_x_map,
                          width=80, height=28,
                          font=ctk.CTkFont(size=12)).grid(
            row=1, column=1, padx=(2, 10), pady=(2, 6), sticky="ew")

        ctk.CTkLabel(ax_frame, text="Cam Y →",
                     font=ctk.CTkFont(size=11)).grid(
            row=2, column=0, padx=(10, 2), pady=(2, 6), sticky="w")
        self._cam_y_map = ctk.StringVar(value="Y-")
        ctk.CTkOptionMenu(ax_frame, values=["X+", "X-", "Y+", "Y-"],
                          variable=self._cam_y_map,
                          width=80, height=28,
                          font=ctk.CTkFont(size=12)).grid(
            row=2, column=1, padx=(2, 10), pady=(2, 6), sticky="ew")

        self._calib_btn = ctk.CTkButton(
            ax_frame, text="🎯  Auto-calibrar Ejes", height=30,
            fg_color="#4A148C", hover_color="#311B92",
            font=ctk.CTkFont(size=12, weight="bold"),
            command=self._auto_calibrate, state="disabled")
        self._calib_btn.grid(row=3, column=0, columnspan=2,
                             padx=10, pady=(0, 4), sticky="ew")

        gain_row = ctk.CTkFrame(ax_frame, fg_color="transparent")
        gain_row.grid(row=4, column=0, columnspan=2, padx=10, pady=(0, 6), sticky="ew")
        gain_row.grid_columnconfigure(1, weight=1)
        ctk.CTkLabel(gain_row, text="Sensibilidad:",
                     font=ctk.CTkFont(size=11)).grid(row=0, column=0, padx=(0, 6))
        self._gain_lbl = ctk.CTkLabel(gain_row, text="2 ms/px",
                                       font=ctk.CTkFont(size=11, weight="bold"), width=60)
        self._gain_lbl.grid(row=0, column=2, padx=(6, 0))
        self._gain_slider = ctk.CTkSlider(
            gain_row, from_=1, to=10, number_of_steps=9,
            command=lambda v: self._gain_lbl.configure(text=f"{int(v)} ms/px"))
        self._gain_slider.set(2)
        self._gain_slider.grid(row=0, column=1, sticky="ew")

        # Estado detección
        det = ctk.CTkFrame(f, fg_color=("gray85", "gray20"), corner_radius=8)
        det.grid(row=4, column=0, padx=14, pady=(0, 14), sticky="ew")
        det.grid_columnconfigure(0, weight=1)

        self._hdr(det, "DETECCIÓN", 0)

        self._det_status = ctk.CTkLabel(
            det, text="● Sin detección",
            font=ctk.CTkFont(size=12, weight="bold"), text_color="#555555")
        self._det_status.grid(row=1, column=0, padx=12, pady=(2, 1), sticky="w")

        self._det_px = ctk.CTkLabel(
            det, text="Imagen:   —  px,   —  px",
            font=ctk.CTkFont(size=11), text_color="#777777")
        self._det_px.grid(row=2, column=0, padx=12, pady=1, sticky="w")

        self._det_xy = ctk.CTkLabel(
            det, text="Robot target:   X=—   Y=— mm",
            font=ctk.CTkFont(size=11), text_color="#777777")
        self._det_xy.grid(row=3, column=0, padx=12, pady=(1, 10), sticky="w")

    # ── Log ──────────────────────────────────────────────────────────────────

    def _build_log(self):
        f = ctk.CTkFrame(self, corner_radius=12)
        f.grid(row=1, column=0, columnspan=3,
               padx=10, pady=(5, 10), sticky="nsew")
        f.grid_columnconfigure(0, weight=1)
        f.grid_rowconfigure(1, weight=1)
        ctk.CTkLabel(f, text="LOG",
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color="gray").grid(
            row=0, column=0, padx=12, pady=(5, 0), sticky="w")
        self._log_box = ctk.CTkTextbox(
            f, height=75, font=ctk.CTkFont(family="Courier", size=10))
        self._log_box.grid(row=1, column=0, padx=10, pady=(2, 10), sticky="nsew")
        self._log_box.configure(state="disabled")

    # ── Helpers ──────────────────────────────────────────────────────────────

    def _sep(self, parent, row, span=1):
        ctk.CTkFrame(parent, height=1, fg_color="gray30").grid(
            row=row, column=0, columnspan=span,
            sticky="ew", padx=12, pady=3)

    def _hdr(self, parent, text, row, span=1):
        ctk.CTkLabel(parent, text=text,
                     font=ctk.CTkFont(size=9, weight="bold"),
                     text_color="gray").grid(
            row=row, column=0, columnspan=span,
            padx=12, pady=(5, 2), sticky="w")

    # =========================================================================
    # LOG
    # =========================================================================

    def _log(self, msg, level="INFO"):
        suffix = {"OK": " ✓", "ERR": " ✗", "WARN": " ⚠"}.get(level, "")
        self._log_q.put(f"[{time.strftime('%H:%M:%S')}]  {msg}{suffix}")

    def _poll_log(self):
        while not self._log_q.empty():
            msg = self._log_q.get_nowait()
            self._log_box.configure(state="normal")
            self._log_box.insert("end", msg + "\n")
            self._log_box.see("end")
            self._log_box.configure(state="disabled")
        self.after(100, self._poll_log)

    # =========================================================================
    # ENABLE / DISABLE GROUPS
    # =========================================================================

    def _set_ctrl(self, on: bool):
        s = "normal" if on else "disabled"
        for w in (self._servo_btn, self._estop_btn, self._clear_btn,
                  self._spd_slider, self._spd_apply):
            w.configure(state=s)

    def _set_motion(self, on: bool):
        s = "normal" if on else "disabled"
        for b in self._jm + self._jp + self._cm + self._cp_btn:
            b.configure(state=s)
        self._test_btn.configure(state=s)
        self._calib_btn.configure(state=s)
        if not on:
            self._tracking = False

    # =========================================================================
    # CAMERA
    # =========================================================================

    def _scan_cameras(self):
        """Detecta cámaras disponibles en hilo de fondo para no bloquear la GUI."""
        self._scan_btn.configure(state="disabled", text="Buscando...")
        self._cam_menu.configure(values=["Buscando..."])

        def scan():
            found = []
            for i in range(6):
                cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)
                if cap.isOpened():
                    found.append(f"Cámara {i}")
                    cap.release()

            def ui():
                if found:
                    self._cam_menu.configure(values=found)
                    self._cam_menu.set(found[0])
                    # Abrir la primera cámara encontrada automáticamente
                    self._on_camera_select(found[0])
                else:
                    self._cam_menu.configure(values=["Sin cámaras detectadas"])
                    self._cam_menu.set("Sin cámaras detectadas")
                    self._log("No se encontraron cámaras", "WARN")
                self._scan_btn.configure(state="normal", text="Buscar Cámaras")

            self.after(0, ui)

        threading.Thread(target=scan, daemon=True).start()

    def _on_camera_select(self, choice: str):
        """Abre la cámara seleccionada en el dropdown inmediatamente."""
        if "Sin" in choice or "Buscando" in choice:
            return

        idx = int(choice.split()[-1])   # "Cámara 1" → 1

        # Cerrar cámara anterior si estaba abierta
        self._tracking = False
        old_cap = self._cap
        self._cap    = None
        self._cam_on = False
        if old_cap:
            old_cap.release()

        # Abrir nueva cámara
        cap = cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        if not cap.isOpened():
            self._log(f"No se pudo abrir cámara {idx}", "ERR")
            self._vid_lbl.configure(image="",
                                     text="Error al abrir cámara")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
        cap.set(cv2.CAP_PROP_FPS, 30)
        self._cap    = cap
        self._cam_on = True

        # Habilitar tracking independientemente del robot
        self._track_btn.configure(state="normal")
        self._log(f"Cámara {idx} abierta", "OK")

    def _cam_loop(self):
        if self._cam_on and self._cap:
            ret, frame = self._cap.read()
            if ret:
                self._process_frame(frame)
        self.after(33, self._cam_loop)

    def _process_frame(self, frame):
        h, w   = frame.shape[:2]
        centroid = detect_red(frame)
        out      = frame.copy()

        # Cruz de referencia en el centro de la imagen
        cx0, cy0 = w // 2, h // 2
        cv2.line(out, (cx0 - 28, cy0), (cx0 + 28, cy0), (140, 140, 140), 2)
        cv2.line(out, (cx0, cy0 - 28), (cx0, cy0 + 28), (140, 140, 140), 2)

        if centroid:
            cx, cy = centroid
            self._last_centroid = (cx, cy)    # para auto-calibración

            # Error en píxeles desde el centro de la imagen
            err_x = cx - cx0   # positivo = pieza a la derecha del centro
            err_y = cy - cy0   # positivo = pieza abajo del centro

            # Cruz sobre el objeto rojo
            arm = 24
            cv2.line(out, (cx - arm, cy), (cx + arm, cy), (0, 30, 230), 3)
            cv2.line(out, (cx, cy - arm), (cx, cy + arm), (0, 30, 230), 3)
            cv2.circle(out, (cx, cy), 36, (0, 80, 230), 2)
            # Línea desde el centro de imagen hasta el centroide
            cv2.line(out, (cx0, cy0), (cx, cy), (0, 200, 255), 1, cv2.LINE_AA)

            # Etiqueta con el error en píxeles
            tag = f"err X={err_x:+d}px  Y={err_y:+d}px"
            cv2.putText(out, tag, (cx + 20, cy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 240, 240), 2, cv2.LINE_AA)

            # Badge de estado en la esquina
            if self._tracking and self.dashboard and self.servos_on:
                label_color = (0, 220, 80)
                label_text  = "CENTRANDO"
            elif self._tracking:
                label_color = (0, 180, 255)
                label_text  = "TRACKING VISUAL"
            else:
                label_color = (160, 160, 160)
                label_text  = "DETECTADO"
            cv2.putText(out, label_text, (12, 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, label_color, 2, cv2.LINE_AA)

            self._det_status.configure(text="● Pieza roja detectada",
                                        text_color="#4CAF50")
            self._det_px.configure(text=f"Error centro:   X={err_x:+d} px,   Y={err_y:+d} px")
            self._det_xy.configure(
                text=f"Robot pos:   X={self._cur_pose[0]:.1f}   Y={self._cur_pose[1]:.1f} mm")

            # Publicar target al worker thread si tracking activo y pieza fuera de dead zone
            if self._tracking and self.dashboard and self.servos_on:
                error_dist = max(abs(err_x), abs(err_y))
                if error_dist >= DEAD_ZONE_PX:
                    with self._track_tgt_lock:
                        self._track_pending = (float(err_x), float(err_y))
        else:
            # Sin objeto rojo: cancelar target pendiente para que el robot no se mueva
            with self._track_tgt_lock:
                self._track_pending = None
            self._last_centroid = None
            self._det_status.configure(text="● Sin detección",
                                        text_color="#FF6B6B")
            self._det_px.configure(text="Error centro:   —  px,   —  px")
            self._det_xy.configure(
                text=f"Robot pos:   X={self._cur_pose[0]:.1f}   Y={self._cur_pose[1]:.1f} mm")

        # Escalar al tamaño actual del label manteniendo aspecto
        lw = max(self._vid_lbl.winfo_width(),  400)
        lh = max(self._vid_lbl.winfo_height(), 240)
        scale = min(lw / w, lh / h)
        nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
        out = cv2.resize(out, (nw, nh), interpolation=cv2.INTER_LINEAR)

        img = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
        self._photo = ImageTk.PhotoImage(img)
        self._vid_lbl.configure(image=self._photo, text="")

    # =========================================================================
    # TRACKING
    # =========================================================================

    def _toggle_tracking(self):
        if not self._tracking:
            self._tracking = True
            self._last_px  = None
            with self._track_tgt_lock:
                self._track_pending = None
            self._track_btn.configure(
                text="⬛  PARAR TRACKING",
                fg_color="#7F0000", hover_color="#4A0000")
            if not (self.dashboard and self.servos_on):
                self._log("Tracking visual activo (sin robot conectado)", "WARN")
            else:
                self._track_worker = threading.Thread(
                    target=self._tracking_worker, daemon=True, name="track-worker")
                self._track_worker.start()
                self._log("Tracking iniciado — worker thread activo", "OK")
        else:
            self._tracking = False
            self._last_px  = None
            with self._track_tgt_lock:
                self._track_pending = None
            self._track_btn.configure(
                text="▶  INICIAR TRACKING",
                fg_color="#1B5E20", hover_color="#0A3D10")
            # Detener el robot al parar tracking
            if self.dashboard and self.servos_on:
                threading.Thread(
                    target=lambda: self.dashboard.Stop(), daemon=True).start()
            self._log("Tracking detenido", "WARN")

    def _tracking_worker(self):
        """
        Tracking via MoveJog (comando directo, sin cola de movimiento).
        MoveJog nunca produce -30001/-10000 porque no usa el command queue.
        Eje X primero, luego Y, proporcional al error en píxeles.
        """
        self._log("Worker tracking MoveJog iniciado", "OK")

        def jog(axis: str, ms: float):
            with self._cmd_lock:
                self.dashboard.MoveJog(axis)
            time.sleep(ms / 1000.0)
            with self._cmd_lock:
                self.dashboard.MoveJog("")

        while self._tracking:
            with self._track_tgt_lock:
                pending = self._track_pending
                self._track_pending = None

            if pending is None or not (self.dashboard and self.servos_on):
                time.sleep(0.04)
                continue

            err_px_x, err_px_y = pending
            abs_x, abs_y = abs(err_px_x), abs(err_px_y)

            # Leer configuración de ejes desde la UI
            _MAP = {"X+":("X",+1),"X-":("X",-1),"Y+":("Y",+1),"Y-":("Y",-1)}
            x_ax, x_sg = _MAP.get(self._cam_x_map.get(), ("X", -1))
            y_ax, y_sg = _MAP.get(self._cam_y_map.get(), ("Y", -1))
            gain = int(self._gain_slider.get())

            try:
                parts = []
                dir_x = "+" if (err_px_x * x_sg) > 0 else "-"
                dir_y = "+" if (err_px_y * y_sg) > 0 else "-"

                if abs_x >= DEAD_ZONE_PX:
                    t_ms = max(JOG_MS_MIN, min(JOG_MS_MAX, abs_x * gain))
                    jog(f"{x_ax}{dir_x}", t_ms)
                    parts.append(f"{x_ax}{dir_x} {err_px_x:+.0f}px/{t_ms:.0f}ms")
                    if self._tracking and abs_y >= DEAD_ZONE_PX:
                        time.sleep(JOG_SETTLE_MS / 1000.0)

                if self._tracking and abs_y >= DEAD_ZONE_PX:
                    t_ms = max(JOG_MS_MIN, min(JOG_MS_MAX, abs_y * gain))
                    jog(f"{y_ax}{dir_y}", t_ms)
                    parts.append(f"{y_ax}{dir_y} {err_px_y:+.0f}px/{t_ms:.0f}ms")

                if parts:
                    self._log("  ".join(parts), "OK")
                    # Esperar que el robot frene antes del próximo ciclo
                    time.sleep(JOG_CYCLE_MS / 1000.0)

            except Exception as e:
                self._log(f"tracking worker: {e}", "ERR")
                with self._cmd_lock:
                    try:
                        self.dashboard.MoveJog("")
                    except Exception:
                        pass
                time.sleep(0.15)

        # Asegurar que el jog quede parado al finalizar
        if self.dashboard and self.servos_on:
            try:
                with self._cmd_lock:
                    self.dashboard.MoveJog("")
            except Exception:
                pass
        self._log("Worker tracking finalizado", "WARN")

    def _test_movement(self):
        """
        Diagnóstico completo:
          1. GetErrorID  — muestra alarmas activas
          2. GetPose     — verifica lectura de posición
          3. Stop + ClearError — limpia estado
          4. MovJ +10mm X — prueba command queue
          5. MoveJog X+ 600ms — prueba comando directo (siempre debería funcionar)
        """
        if not (self.connected and self.servos_on):
            self._log("Robot no habilitado — enciende servos primero", "WARN")
            return
        if self._tracking:
            self._log("Detén el tracking antes de probar", "WARN")
            return

        def run():
            self._log("══════ DIAGNÓSTICO DE MOVIMIENTO ══════")

            # 1. Estado de errores
            with self._cmd_lock:
                err_r = self.dashboard.GetErrorID()
            self._log(f"GetErrorID → {err_r.strip() if err_r else '(vacío)'}")

            # 2. Posición actual
            with self._cmd_lock:
                rp = self.dashboard.GetPose()
            nums = parse_nums(rp)
            if not (nums and len(nums) >= 7):
                self._log(f"GetPose falló: {rp}", "ERR")
                return
            x, y, z, rx, ry, rz = nums[1:7]
            self._log(f"Pose: X={x:.1f}  Y={y:.1f}  Z={z:.1f}", "OK")

            # 3. Limpiar cola y errores
            self._log("Stop() + ClearError()...")
            with self._cmd_lock:
                r_stop = self.dashboard.Stop()
            self._log(f"  Stop  → {r_stop.strip() if r_stop else '?'}")
            time.sleep(0.4)
            with self._cmd_lock:
                r_clr = self.dashboard.ClearError()
            self._log(f"  Clear → {r_clr.strip() if r_clr else '?'}")
            time.sleep(0.2)

            # 4. Prueba MovJ (command queue)
            self._log("── Prueba MovJ +10mm X ──")
            with self._cmd_lock:
                resp = self.dashboard.MovJ(x + 10, y, z, rx, ry, rz, 0)
            nums_r = parse_nums(resp)
            movj_ok = bool(nums_r and nums_r[0] == 0)
            self._log(f"MovJ → {resp.strip() if resp else '(sin resp)'}",
                      "OK" if movj_ok else "ERR")
            if movj_ok:
                time.sleep(2.0)
                with self._cmd_lock:
                    self.dashboard.MovJ(x, y, z, rx, ry, rz, 0)
                self._log("MovJ retorno enviado", "OK")
                time.sleep(2.0)

            # 5. Prueba MoveJog (comando directo, sin cola)
            self._log("── Prueba MoveJog X+ 600ms ──")
            with self._cmd_lock:
                r_jog = self.dashboard.MoveJog("X+")
            self._log(f"MoveJog X+ → {r_jog.strip() if r_jog else '?'}")
            time.sleep(0.6)
            with self._cmd_lock:
                r_stop2 = self.dashboard.MoveJog("")
            self._log(f"MoveJog stop → {r_stop2.strip() if r_stop2 else '?'}", "OK")

            self._log("══════ FIN DIAGNÓSTICO ══════",
                      "OK" if movj_ok else "WARN")

        threading.Thread(target=run, daemon=True).start()

    def _auto_calibrate(self):
        """
        Auto-calibración de ejes de tracking.
        Joga X+ 300ms y Y+ 300ms, mide cómo se mueve el centroide en la imagen,
        y determina automáticamente el mapeo correcto Cam X → y Cam Y →.
        Requiere: objeto rojo visible, servos encendidos, tracking parado.
        """
        if not (self.connected and self.servos_on):
            self._log("Robot no habilitado — enciende servos primero", "WARN")
            return
        if self._tracking:
            self._log("Detén el tracking antes de calibrar", "WARN")
            return
        if self._last_centroid is None:
            self._log("Necesita un objeto rojo visible para calibrar", "WARN")
            return

        def snap():
            """Lee centroide estable tras 0.3 s."""
            time.sleep(0.35)
            return self._last_centroid   # None si se perdió

        def do_jog(axis: str, ms: int):
            with self._cmd_lock:
                self.dashboard.MoveJog(axis)
            time.sleep(ms / 1000.0)
            with self._cmd_lock:
                self.dashboard.MoveJog("")

        def run():
            JOG_MS = 350   # duración de cada jog de prueba

            self._log("══ AUTO-CALIBRACIÓN DE EJES ══")
            c0 = snap()
            if c0 is None:
                self._log("Sin objeto rojo — abortando", "ERR")
                return
            self._log(f"Centroide base: ({c0[0]}, {c0[1]})", "OK")

            # ── Prueba X+ ──────────────────────────────────────────────────
            self._log("Jog X+ ...")
            do_jog("X+", JOG_MS)
            c_xp = snap()
            do_jog("X-", JOG_MS)   # deshacer
            time.sleep(0.35)
            c_ret = snap()          # centroide de regreso (referencia Y)

            if c_xp is None or c_ret is None:
                self._log("Perdí el objeto durante calibración — aborto", "ERR")
                return

            dx_X = c_xp[0] - c0[0]    # cómo X+ mueve el centroide en X imagen
            dy_X = c_xp[1] - c0[1]    # cómo X+ mueve el centroide en Y imagen
            self._log(f"  X+ → centroide Δ=({dx_X:+d}, {dy_X:+d}) px")

            # ── Prueba Y+ ──────────────────────────────────────────────────
            self._log("Jog Y+ ...")
            do_jog("Y+", JOG_MS)
            c_yp = snap()
            do_jog("Y-", JOG_MS)   # deshacer
            time.sleep(0.35)

            if c_yp is None:
                self._log("Perdí el objeto durante calibración Y — aborto", "ERR")
                return

            dx_Y = c_yp[0] - c_ret[0]  # cómo Y+ mueve el centroide en X imagen
            dy_Y = c_yp[1] - c_ret[1]  # cómo Y+ mueve el centroide en Y imagen
            self._log(f"  Y+ → centroide Δ=({dx_Y:+d}, {dy_Y:+d}) px")

            # ── Determinar mapeo ───────────────────────────────────────────
            # Para centrar: cuando err_x > 0 (objeto a la derecha),
            # necesitamos el jog que hace dx NEGATIVO (mueve centroide a la izquierda).
            # Ganamos si |efecto en imagen X| > umbral mínimo (5 px).
            MIN_EFFECT = 5

            # Eje que domina en imagen X
            if abs(dx_X) >= abs(dx_Y) and abs(dx_X) >= MIN_EFFECT:
                # Robot X controla imagen X
                cam_x = "X+" if dx_X < 0 else "X-"
            elif abs(dx_Y) > abs(dx_X) and abs(dx_Y) >= MIN_EFFECT:
                # Robot Y controla imagen X
                cam_x = "Y+" if dx_Y < 0 else "Y-"
            else:
                cam_x = self._cam_x_map.get()
                self._log("Efecto en X insuficiente — sin cambio en Cam X", "WARN")

            # Eje que domina en imagen Y
            if abs(dy_Y) >= abs(dy_X) and abs(dy_Y) >= MIN_EFFECT:
                cam_y = "Y+" if dy_Y < 0 else "Y-"
            elif abs(dy_X) > abs(dy_Y) and abs(dy_X) >= MIN_EFFECT:
                cam_y = "X+" if dy_X < 0 else "X-"
            else:
                cam_y = self._cam_y_map.get()
                self._log("Efecto en Y insuficiente — sin cambio en Cam Y", "WARN")

            self.after(0, lambda: self._cam_x_map.set(cam_x))
            self.after(0, lambda: self._cam_y_map.set(cam_y))
            self._log(f"Resultado: Cam X → {cam_x}   Cam Y → {cam_y}", "OK")
            self._log("══ FIN AUTO-CALIBRACIÓN ══", "OK")

        threading.Thread(target=run, daemon=True).start()

    # =========================================================================
    # ROBOT ACTIONS
    # =========================================================================

    def _toggle_connect(self):
        if not self.connected:
            ip   = self._ip_ent.get().strip()
            port = self._port_ent.get().strip()

            self._conn_btn.configure(state="disabled", text="Verificando...")
            self._log(f"Verificando {ip}:{port}...")

            def run():
                # ── 1. Test rápido de alcanzabilidad (3 s) ──────────────────
                try:
                    probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    probe.settimeout(3.0)
                    probe.connect((ip, int(port)))
                    probe.close()
                except Exception as e:
                    def ui_err():
                        self._conn_btn.configure(state="normal", text="Conectar")
                        self._log(f"Robot no alcanzable en {ip}:{port} — {e}", "ERR")
                    self.after(0, ui_err)
                    return

                # ── 2. Conexión real ────────────────────────────────────────
                try:
                    self.after(0, lambda: self._conn_btn.configure(text="Conectando..."))
                    dashboard = DobotApiDashboard(ip, int(port))
                except Exception as e:
                    def ui_err2():
                        self._conn_btn.configure(state="normal", text="Conectar")
                        self._log(f"Error al conectar dashboard: {e}", "ERR")
                    self.after(0, ui_err2)
                    return

                def ui_ok():
                    self.dashboard = dashboard
                    self.connected = True
                    self._status_lbl.configure(text="● CONECTADO", text_color="#4CAF50")
                    self._conn_btn.configure(
                        text="Desconectar", state="normal",
                        fg_color="#7F0000", hover_color="#4A0000")
                    self._ip_ent.configure(state="disabled")
                    self._port_ent.configure(state="disabled")
                    self._set_ctrl(True)
                    self._log(f"Conectado a {ip}", "OK")
                    self._start_fb(ip)
                self.after(0, ui_ok)

            threading.Thread(target=run, daemon=True, name="dobot-connect").start()
        else:
            self._do_disconnect()

    def _do_disconnect(self):
        self._tracking = False
        self._stop_fb.set()
        for obj in (self.dashboard, self.fb_api):
            if obj:
                try:
                    obj.close()
                except Exception:
                    pass
        self.dashboard = self.fb_api = None
        self.connected = self.servos_on = False
        with self._fb_lock:
            self._fb['valid'] = False
        self._status_lbl.configure(text="● DESCONECTADO", text_color="#FF6B6B")
        self._conn_btn.configure(text="Conectar",
                                  fg_color=("#1F6AA5", "#1F6AA5"),
                                  hover_color=("#144870", "#144870"))
        self._ip_ent.configure(state="normal")
        self._port_ent.configure(state="normal")
        self._servo_btn.configure(text="⚡  Encender Servos",
                                   fg_color="#2E7D32", hover_color="#1B5E20")
        self._mode_lbl.configure(text="Modo: ---", text_color="gray")
        self._set_ctrl(False)
        self._set_motion(False)
        self._log("Desconectado", "OK")

    def _toggle_servos(self):
        if not self.connected:
            return

        def run():
            if not self.servos_on:
                # Limpiar errores y vaciar cola ANTES de habilitar
                self._log("Limpiando errores previos...")
                self.dashboard.ClearError()
                time.sleep(0.3)

                self._log("Encendiendo servos...")
                resp = self.dashboard.EnableRobot()
                raw  = resp.strip() if resp else "(sin respuesta)"
                nums = parse_nums(resp)
                ok   = bool(nums and nums[0] == 0)
                self._log(f"EnableRobot → {raw}", "OK" if ok else "ERR")

                if ok:
                    # Vaciar cualquier cola residual del firmware
                    self.dashboard.Stop()
                    time.sleep(0.4)
                    self.dashboard.ClearError()
                    time.sleep(0.1)

                    self.dashboard.SpeedFactor(int(self._spd_slider.get()))
                    # Leer pose real para inicializar _cur_pose
                    rp   = self.dashboard.GetPose()
                    np_  = parse_nums(rp)
                    if np_ and len(np_) >= 7:
                        self._cur_pose = list(np_[1:7])
                        self._log(
                            f"Pose inicial: X={self._cur_pose[0]:.1f}  "
                            f"Y={self._cur_pose[1]:.1f}  "
                            f"Z={self._cur_pose[2]:.1f}", "OK")
                    else:
                        self._log(f"GetPose → {rp.strip() if rp else '?'}", "WARN")

                def ui():
                    if ok:
                        self.servos_on = True
                        self._servo_btn.configure(
                            text="🔴  Apagar Servos",
                            fg_color="#7F0000", hover_color="#4A0000")
                        self._set_motion(True)
                        self._log("Servos listos", "OK")
                self.after(0, ui)
            else:
                self.dashboard.DisableRobot()
                self.servos_on = False

                def ui():
                    self._servo_btn.configure(
                        text="⚡  Encender Servos",
                        fg_color="#2E7D32", hover_color="#1B5E20")
                    self._set_motion(False)
                    self._log("Servos apagados", "OK")
                self.after(0, ui)

        threading.Thread(target=run, daemon=True).start()

    def _emergency_stop(self):
        self._tracking = False
        self._last_px  = None
        if not self.dashboard:
            return

        def run():
            resp = self.dashboard.Stop()
            self._log(
                f"⛔ PARO EMERGENCIA → {resp.strip() if resp else '?'}", "WARN")
        threading.Thread(target=run, daemon=True).start()

    def _clear_error(self):
        if not self.dashboard:
            return

        def run():
            resp = self.dashboard.ClearError()
            self._log(f"ClearError → {resp.strip()}", "OK")
        threading.Thread(target=run, daemon=True).start()

    def _apply_speed(self):
        if not self.dashboard:
            return
        spd = int(self._spd_slider.get())

        def run():
            resp = self.dashboard.SpeedFactor(spd)
            self._log(f"SpeedFactor({spd}%) → {resp.strip()}", "OK")
        threading.Thread(target=run, daemon=True).start()

    def _jog_joint(self, idx: int, direction: int):
        if not self.connected or not self.servos_on:
            return
        try:
            dur = max(50, float(self._jstep.get()))
        except ValueError:
            dur = 400
        axis = f"J{idx + 1}{'+' if direction > 0 else '-'}"

        def run():
            with self._cmd_lock:
                self.dashboard.MoveJog(axis)
                time.sleep(dur / 1000)
                self.dashboard.MoveJog("")
            self._log(f"Jog {axis}  {int(dur)} ms")
        threading.Thread(target=run, daemon=True).start()

    def _jog_cart(self, idx: int, direction: int):
        if not self.connected or not self.servos_on:
            return
        try:
            dur = max(50, float(self._cstep.get()))
        except ValueError:
            dur = 400
        axis = f"{'XYZ'[idx]}{'+' if direction > 0 else '-'}"

        def run():
            with self._cmd_lock:
                self.dashboard.MoveJog(axis)
                time.sleep(dur / 1000)
                self.dashboard.MoveJog("")
            self._log(f"Jog {axis}  {int(dur)} ms")
        threading.Thread(target=run, daemon=True).start()

    # =========================================================================
    # FEEDBACK
    # =========================================================================

    def _start_fb(self, ip: str):
        self._stop_fb.clear()

        def loop():
            # Verificar alcanzabilidad del puerto 30004 antes de intentar conectar
            try:
                probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                probe.settimeout(3.0)
                probe.connect((ip, 30004))
                probe.close()
            except Exception:
                self._log("Feedback (30004) no disponible — usando GetPose()", "WARN")
                return   # Feedback es opcional; el app funciona sin él

            try:
                self.fb_api = DobotApiFeedBack(ip, 30004)
                self._log(f"Feedback {ip}:30004", "OK")
            except Exception as e:
                self._log(f"Feedback error: {e}", "WARN")
                return

            while not self._stop_fb.is_set():
                try:
                    data = self.fb_api.feedBackData()
                    if data is None:
                        continue
                    if hex(int(data['TestValue'][0])) != '0x123456789abcdef':
                        continue
                    with self._fb_lock:
                        self._fb['joints'] = [math.degrees(j)
                                              for j in data['QActual'][0]]
                        self._fb['pose']   = list(data['ToolVectorActual'][0])
                        self._fb['mode']   = int(data['RobotMode'][0])
                        self._fb['valid']  = True
                        # Mantener _cur_pose sincronizado con feedback en tiempo real
                        self._cur_pose = list(self._fb['pose'])
                except Exception:
                    pass

        threading.Thread(target=loop, daemon=True, name="dobot-fb").start()

    def _poll_fb_ui(self):
        with self._fb_lock:
            if self._fb['valid']:
                j = self._fb['joints']
                p = self._fb['pose']
                m = self._fb['mode']
                for i, lbl in enumerate(self._jv):
                    lbl.configure(text=f"{j[i]:+7.2f}°")
                for i, lbl in enumerate(self._cv):
                    lbl.configure(
                        text=f"{p[i]:+8.1f}mm" if i < 3 else f"{p[i]:+7.1f}°")
                for i, lbl in enumerate(self._pose_lbl):
                    lbl.configure(text=f"{p[i]:.1f}")
                self._cur_pose = list(p)
                if m in ROBOT_MODES:
                    name, color = ROBOT_MODES[m]
                    self._mode_lbl.configure(
                        text=f"Modo: {name}", text_color=color)
        self.after(200, self._poll_fb_ui)

    # =========================================================================
    # CIERRE
    # =========================================================================

    def on_close(self):
        self._tracking = False
        self._cam_on   = False
        if self._cap:
            self._cap.release()
        if self.connected:
            self._do_disconnect()
        self.destroy()


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = TrackerApp()
    app.protocol("WM_DELETE_WINDOW", app.on_close)
    app.mainloop()
