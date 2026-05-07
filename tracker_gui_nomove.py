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

# ─── TRACKING ────────────────────────────────────────────────────────────────
DEAD_ZONE_PX     = 15
MIN_CMD_INTERVAL = 0.25
ROBOT_SPEED_V    = 80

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
        self._cap         = None
        self._cam_on      = False
        self._tracking    = False
        self._last_cmd_t  = 0.0
        self._last_px     = None
        self._photo       = None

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
        self._ip_ent = ctk.CTkEntry(f, placeholder_text="192.168.5.1")
        self._ip_ent.insert(0, "192.168.5.1")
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
        self._track_btn.grid(row=2, column=0, padx=14, pady=(0, 8), sticky="ew")

        # Estado detección
        det = ctk.CTkFrame(f, fg_color=("gray85", "gray20"), corner_radius=8)
        det.grid(row=3, column=0, padx=14, pady=(0, 14), sticky="ew")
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
            cx, cy  = centroid
            robot_x = ROBOT_ORIGIN_X + (cx - w / 2) * MM_PER_PIXEL_X
            robot_y = ROBOT_ORIGIN_Y + (cy - h / 2) * MM_PER_PIXEL_Y

            # Cruz sobre el objeto rojo
            arm = 24
            cv2.line(out, (cx - arm, cy), (cx + arm, cy), (0, 30, 230), 3)
            cv2.line(out, (cx, cy - arm), (cx, cy + arm), (0, 30, 230), 3)
            cv2.circle(out, (cx, cy), 36, (0, 80, 230), 2)
            cv2.line(out, (cx0, cy0), (cx, cy), (0, 200, 255), 1, cv2.LINE_AA)

            tag = f"X={robot_x:.0f}  Y={robot_y:.0f} mm"
            cv2.putText(out, tag, (cx + 20, cy - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 240, 240), 2, cv2.LINE_AA)

            # Badge "TRACKING" si activo
            if self._tracking:
                cv2.putText(out, "TRACKING", (12, 36),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 220, 80), 2, cv2.LINE_AA)

            self._det_status.configure(text="● Pieza roja detectada",
                                        text_color="#4CAF50")
            self._det_px.configure(text=f"Imagen:   {cx} px,   {cy} px")
            self._det_xy.configure(
                text=f"Robot target:   X={robot_x:.1f}   Y={robot_y:.1f} mm")

            # Mover robot solo si tracking activo Y robot listo
            if self._tracking and self.dashboard and self.servos_on:
                moved = (self._last_px is None or
                         max(abs(cx - self._last_px[0]),
                             abs(cy - self._last_px[1])) >= DEAD_ZONE_PX)
                if moved:
                    self._last_px = (cx, cy)
                    threading.Thread(
                        target=self._move_xy,
                        args=(robot_x, robot_y),
                        daemon=True).start()
        else:
            self._last_px = None
            self._det_status.configure(text="● Sin detección",
                                        text_color="#FF6B6B")
            self._det_px.configure(text="Imagen:   —  px,   —  px")
            self._det_xy.configure(text="Robot target:   X=—   Y=— mm")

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
            self._track_btn.configure(
                text="⬛  PARAR TRACKING",
                fg_color="#7F0000", hover_color="#4A0000")
            # Avisar si no hay robot para mover
            if not (self.dashboard and self.servos_on):
                self._log("Tracking visual activo (sin robot conectado)", "WARN")
            else:
                self._log("Tracking iniciado — robot siguiendo pieza", "OK")
        else:
            self._tracking = False
            self._last_px  = None
            self._track_btn.configure(
                text="▶  INICIAR TRACKING",
                fg_color="#1B5E20", hover_color="#0A3D10")
            self._log("Tracking detenido", "WARN")

    def _move_xy(self, tx: float, ty: float):
        now = time.time()
        if now - self._last_cmd_t < MIN_CMD_INTERVAL:
            return
        _, _, z, rx, ry, rz = list(self._cur_pose)
        with self._cmd_lock:
            resp = self.dashboard.MovL(
                tx, ty, z, rx, ry, rz, 0, speed=ROBOT_SPEED_V)
        self._last_cmd_t = time.time()
        nums = parse_nums(resp)
        self._log(f"MovL  X={tx:.0f}  Y={ty:.0f}",
                  "OK" if (nums and nums[0] == 0) else "ERR")

    # =========================================================================
    # ROBOT ACTIONS
    # =========================================================================

    def _toggle_connect(self):
        if not self.connected:
            ip   = self._ip_ent.get().strip()
            port = self._port_ent.get().strip()
            self._log(f"Conectando a {ip}:{port}...")
            try:
                self.dashboard = DobotApiDashboard(ip, int(port))
                self.connected = True
                self._status_lbl.configure(text="● CONECTADO", text_color="#4CAF50")
                self._conn_btn.configure(text="Desconectar",
                                          fg_color="#7F0000", hover_color="#4A0000")
                self._ip_ent.configure(state="disabled")
                self._port_ent.configure(state="disabled")
                self._set_ctrl(True)
                self._log(f"Conectado a {ip}", "OK")
                self._start_fb(ip)
            except Exception as e:
                self._log(f"Error conexión: {e}", "ERR")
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
                self._log("Encendiendo servos...")
                resp = self.dashboard.EnableRobot()
                nums = parse_nums(resp)
                ok   = bool(nums and nums[0] == 0)
                if ok:
                    self.dashboard.SpeedFactor(int(self._spd_slider.get()))

                def ui():
                    if ok:
                        self.servos_on = True
                        self._servo_btn.configure(
                            text="🔴  Apagar Servos",
                            fg_color="#7F0000", hover_color="#4A0000")
                        self._set_motion(True)
                        self._log("Servos encendidos", "OK")
                    else:
                        self._log(f"EnableRobot: {resp.strip()}", "ERR")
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
            try:
                self.fb_api = DobotApiFeedBack(ip, 30004)
                self._log(f"Feedback {ip}:30004", "OK")
            except Exception as e:
                self._log(f"Feedback error: {e}", "ERR")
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
