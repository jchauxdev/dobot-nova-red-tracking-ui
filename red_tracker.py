"""
Dobot NOVA5 — Red Object Tracker
Detecta el centroide de una pieza roja con la camara y mueve el robot en X/Y.

CALIBRACION:
  1. Coloca el robot sobre el centro de la mesa visible por la camara.
  2. Anota la posicion real X, Y del robot (usa GetPose o el panel de control).
  3. Ajusta ROBOT_ORIGIN_X / ROBOT_ORIGIN_Y con esos valores.
  4. Ajusta MM_PER_PIXEL corriendo el robot a una distancia conocida y midiendo
     cuantos pixeles se desplaza el objeto en la imagen.
"""

import sys
import threading
import time
import re
import cv2
import numpy as np

sys.path.insert(0, ".")
from dobot_api import DobotApiDashboard, DobotApiFeedBack

# ─── CONEXION ────────────────────────────────────────────────────────────────
ROBOT_IP   = "192.168.10.103"
ROBOT_PORT = 29999
CAMERA_IDX = 1          # Cambia a 0 si la USB es la primera camara

# ─── CALIBRACION CAMARA → ROBOT ──────────────────────────────────────────────
# Posicion robot (mm) que corresponde al centro de la imagen
ROBOT_ORIGIN_X = 300.0   # ajustar con calibracion real
ROBOT_ORIGIN_Y =   0.0   # ajustar con calibracion real

# Escala: cuantos mm equivalen a 1 pixel en la imagen
MM_PER_PIXEL_X =  0.5    # positivo = objeto a la derecha → robot aumenta X
MM_PER_PIXEL_Y = -0.5    # negativo porque eje Y imagen es invertido respecto al robot

# ─── PARAMETROS DE MOVIMIENTO ─────────────────────────────────────────────────
SPEED_FACTOR  = 30        # velocidad global del robot (1–100 %)
DEAD_ZONE_PX  = 15        # pixeles minimos de movimiento antes de enviar comando
MIN_CMD_INTERVAL = 0.25   # segundos minimos entre comandos consecutivos
ROBOT_SPEED_V = 100       # mm/s para MovL (-1 = default)

# ─── DETECCION DEL COLOR ROJO ─────────────────────────────────────────────────
# Rojo está dividido en dos rangos HSV (0-10 y 160-180)
RED_HSV_LOWER1 = np.array([  0, 100,  80])
RED_HSV_UPPER1 = np.array([ 10, 255, 255])
RED_HSV_LOWER2 = np.array([160, 100,  80])
RED_HSV_UPPER2 = np.array([180, 255, 255])
MIN_CONTOUR_AREA = 800    # area minima en px² para filtrar ruido


def parse_nums(response):
    if not response or "Not Tcp" in response:
        return None
    nums = re.findall(r'-?\d+\.?\d*(?:[eE][+-]?\d+)?', response)
    return [float(n) for n in nums] if nums else None


class RedTracker:
    def __init__(self):
        self.dashboard: DobotApiDashboard | None = None
        self._lock   = threading.Lock()
        self._stop   = threading.Event()
        self._last_cmd_time = 0.0

        # Pose actual del robot (leída al inicio y actualizada tras cada MovL)
        self.current_pose = [0.0] * 6   # [X, Y, Z, Rx, Ry, Rz]

    # ──────────────────────────────────────────────────────────────────────────
    # CONEXION
    # ──────────────────────────────────────────────────────────────────────────

    def connect(self) -> bool:
        print(f"[INFO] Conectando a {ROBOT_IP}:{ROBOT_PORT} ...")
        try:
            self.dashboard = DobotApiDashboard(ROBOT_IP, ROBOT_PORT)
        except Exception as e:
            print(f"[ERROR] No se pudo conectar: {e}")
            return False

        print("[INFO] Habilitando robot...")
        resp = self.dashboard.EnableRobot()
        nums = parse_nums(resp)
        if not (nums and nums[0] == 0):
            print(f"[WARN] EnableRobot respondio: {resp.strip()} — continua de todas formas")

        self.dashboard.SpeedFactor(SPEED_FACTOR)
        print(f"[INFO] SpeedFactor={SPEED_FACTOR}%")

        # Leer pose inicial
        self._update_pose()
        print(f"[INFO] Pose inicial: X={self.current_pose[0]:.1f}  "
              f"Y={self.current_pose[1]:.1f}  Z={self.current_pose[2]:.1f}")
        return True

    def _update_pose(self):
        resp = self.dashboard.GetPose()
        nums = parse_nums(resp)
        if nums and len(nums) >= 7:
            self.current_pose = list(nums[1:7])

    # ──────────────────────────────────────────────────────────────────────────
    # MOVIMIENTO
    # ──────────────────────────────────────────────────────────────────────────

    def move_xy(self, target_x: float, target_y: float):
        """Envía un MovL al robot manteniendo Z, Rx, Ry, Rz actuales."""
        now = time.time()
        if now - self._last_cmd_time < MIN_CMD_INTERVAL:
            return

        _, _, z, rx, ry, rz = self.current_pose
        with self._lock:
            resp = self.dashboard.MovL(
                target_x, target_y, z, rx, ry, rz,
                0,                  # coordinateMode = Cartesiano
                speed=ROBOT_SPEED_V
            )
        self._last_cmd_time = time.time()
        nums = parse_nums(resp)
        status = "OK" if (nums and nums[0] == 0) else f"ERR({resp.strip()})"
        print(f"[MOVE] → X={target_x:.1f}  Y={target_y:.1f}   {status}")

        # Actualizar pose interna
        self.current_pose[0] = target_x
        self.current_pose[1] = target_y

    def stop(self):
        if self.dashboard:
            self.dashboard.Stop()
        self._stop.set()

    # ──────────────────────────────────────────────────────────────────────────
    # DETECCION DE ROJO
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def detect_red_centroid(frame):
        """
        Retorna (cx, cy) del centroide de la region roja mas grande,
        o None si no se detecta nada.
        """
        hsv  = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        m1   = cv2.inRange(hsv, RED_HSV_LOWER1, RED_HSV_UPPER1)
        m2   = cv2.inRange(hsv, RED_HSV_LOWER2, RED_HSV_UPPER2)
        mask = cv2.bitwise_or(m1, m2)

        # Morfologia para eliminar ruido pequeño
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        mask   = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel, iterations=2)
        mask   = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None, mask

        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) < MIN_CONTOUR_AREA:
            return None, mask

        M  = cv2.moments(largest)
        if M["m00"] == 0:
            return None, mask

        cx = int(M["m10"] / M["m00"])
        cy = int(M["m01"] / M["m00"])
        return (cx, cy), mask

    # ──────────────────────────────────────────────────────────────────────────
    # MAPEO PIXEL → COORDENADAS ROBOT
    # ──────────────────────────────────────────────────────────────────────────

    @staticmethod
    def pixel_to_robot(cx: int, cy: int, img_w: int, img_h: int):
        """Convierte centroide de imagen a coordenadas XY del robot (mm)."""
        dx = cx - img_w / 2
        dy = cy - img_h / 2
        robot_x = ROBOT_ORIGIN_X + dx * MM_PER_PIXEL_X
        robot_y = ROBOT_ORIGIN_Y + dy * MM_PER_PIXEL_Y
        return robot_x, robot_y

    # ──────────────────────────────────────────────────────────────────────────
    # LOOP PRINCIPAL
    # ──────────────────────────────────────────────────────────────────────────

    def run(self, camera_index: int = CAMERA_IDX):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            print(f"[ERROR] No se pudo abrir la camara {camera_index}")
            return

        cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT,  720)
        cap.set(cv2.CAP_PROP_FPS, 30)

        img_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        img_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"[INFO] Camara {camera_index}  {img_w}x{img_h}")
        print("[INFO] Teclas:  'q'/ESC = salir  |  's' = stop robot  |  'm' = mostrar mascara")

        show_mask   = False
        last_px_pos = None   # ultima posicion en pixels del centroide

        cv2.namedWindow("Red Tracker — Camara", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Red Tracker — Camara", img_w, img_h)

        while not self._stop.is_set():
            ret, frame = cap.read()
            if not ret:
                continue

            centroid, mask = self.detect_red_centroid(frame)
            display = frame.copy()

            # Cruz en el centro de la imagen (referencia)
            cx_img, cy_img = img_w // 2, img_h // 2
            cv2.drawMarker(display, (cx_img, cy_img),
                           (200, 200, 200), cv2.MARKER_CROSS, 30, 2)

            if centroid:
                cx, cy = centroid

                # Dibujar deteccion
                cv2.circle(display, (cx, cy), 10, (0, 0, 255), -1)
                cv2.circle(display, (cx, cy), 40, (0, 0, 255),  2)
                cv2.line(display, (cx_img, cy_img), (cx, cy), (0, 255, 255), 1)

                robot_x, robot_y = self.pixel_to_robot(cx, cy, img_w, img_h)
                label = f"X={robot_x:.0f}mm  Y={robot_y:.0f}mm"
                cv2.putText(display, label, (cx + 15, cy - 15),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

                # Mover solo si hay desplazamiento mayor al dead zone
                move = False
                if last_px_pos is None:
                    move = True
                else:
                    dx = abs(cx - last_px_pos[0])
                    dy = abs(cy - last_px_pos[1])
                    if max(dx, dy) >= DEAD_ZONE_PX:
                        move = True

                if move and self.dashboard:
                    last_px_pos = (cx, cy)
                    threading.Thread(
                        target=self.move_xy,
                        args=(robot_x, robot_y),
                        daemon=True
                    ).start()

                status_txt = "SIGUIENDO PIEZA ROJA"
                status_col = (0, 255, 0)
            else:
                last_px_pos = None
                status_txt  = "SIN DETECCION"
                status_col  = (0, 100, 255)

            cv2.putText(display, status_txt, (10, 35),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, status_col, 2, cv2.LINE_AA)

            if show_mask:
                mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
                display  = cv2.addWeighted(display, 0.6, mask_bgr, 0.4, 0)

            cv2.imshow("Red Tracker — Camara", display)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            elif key == ord("s"):
                self.stop()
                print("[INFO] Robot detenido manualmente")
                self._stop.clear()   # permite seguir viendo camara
            elif key == ord("m"):
                show_mask = not show_mask

        cap.release()
        cv2.destroyAllWindows()
        if self.dashboard:
            try:
                self.dashboard.Stop()
                self.dashboard.close()
            except Exception:
                pass
        print("[INFO] Tracker cerrado.")


# ─── ENTRY POINT ─────────────────────────────────────────────────────────────

def main():
    tracker = RedTracker()

    # Preguntar si conectar al robot
    resp = input("¿Conectar al robot? (s/n): ").strip().lower()
    if resp == "s":
        ok = tracker.connect()
        if not ok:
            print("[WARN] Corriendo sin robot (solo deteccion visual)")
    else:
        print("[INFO] Modo solo-camara (sin robot)")

    cam = int(sys.argv[1]) if len(sys.argv) > 1 else CAMERA_IDX
    tracker.run(camera_index=cam)


if __name__ == "__main__":
    main()
