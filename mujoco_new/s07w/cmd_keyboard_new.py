import threading
import time
from pynput import keyboard


class CmdGenerator:
    def __init__(self,
                 linear_accel=0.5,
                 angular_accel=0.5,
                 update_rate=50.0,
                 # independent limits for each axis
                 vx_min=-1.0, vx_max=1.0,
                 vy_min=-0.6, vy_max=0.6,
                 wz_min=-1.0, wz_max=1.0):
        self.vx = 0.0
        self.vy = 0.0
        self.wz = 0.0

        # acceleration parameters
        self._linear_accel = linear_accel
        self._angular_accel = angular_accel
        self._dt = 1.0 / update_rate

        # independent limits for each axis
        self.vx_min = vx_min
        self.vx_max = vx_max
        self.vy_min = vy_min
        self.vy_max = vy_max
        self.wz_min = wz_min
        self.wz_max = wz_max

        self._lock = threading.Lock()
        self._held = set()            # currently pressed driving keys
        self._mode_callbacks = []
        self._reset_callbacks = [] 

        # listener for key events
        self.listener = keyboard.Listener(on_press=self._on_press,
                                         on_release=self._on_release,
                                         suppress=True)
        self.listener.start()

        # background updater
        self._running = True
        self._updater = threading.Thread(target=self._update_loop, daemon=True)
        self._updater.start()

    # -----------------------------------------------------------------
    def show_limits(self):
        """Print the current command limits for each axis."""
        print("=" * 45)
        print("Command limits (keyboard velocity range)")
        print(f"  vx : [{self.vx_min:+.2f}, {self.vx_max:+.2f}] m/s")
        print(f"  vy : [{self.vy_min:+.2f}, {self.vy_max:+.2f}] m/s")
        print(f"  wz : [{self.wz_min:+.2f}, {self.wz_max:+.2f}] rad/s")
        print("=" * 45)

    # -----------------------------------------------------------------
    def add_mode_callback(self, cb):
        with self._lock:
            self._mode_callbacks.append(cb)
            

    # -----------------------------------------------------------------
    def _on_press(self, key):
        try:
            k = key.char.lower()
        except AttributeError:
            k = None

        if k in ('w', 'a', 's', 'd', 'q', 'e'):
            with self._lock:
                self._held.add(k)
            return

        if k == '1':
            with self._lock:
                for cb in list(self._mode_callbacks):
                    try:
                        cb(1)
                    except Exception:
                        pass
            return
        if k == '2':
            with self._lock:
                for cb in list(self._mode_callbacks):
                    try:
                        cb(2)
                    except Exception:
                        pass
            return

        if key == keyboard.Key.space:
            with self._lock:
                self.vx = self.vy = self.wz = 0.0

    # -----------------------------------------------------------------
    def _on_release(self, key):
        try:
            k = key.char.lower()
        except AttributeError:
            k = None

        if k in ('w', 'a', 's', 'd', 'q', 'e'):
            with self._lock:
                self._held.discard(k)

    # -----------------------------------------------------------------
    @staticmethod
    def _clamp(val, lo, hi):
        """Clamp val to [lo, hi]."""
        return max(lo, min(hi, val))

    # -----------------------------------------------------------------
    def _update_loop(self):
        """Run at ~50 Hz to continuously ramp velocities."""
        last_time = time.monotonic()
        while self._running:
            now = time.monotonic()
            elapsed = now - last_time
            last_time = now

            # clamp elapsed to avoid huge jumps (e.g., when debugging)
            if elapsed > 0.1:
                elapsed = 0.1

            with self._lock:
                held = self._held.copy()

            # linear velocities – vx
            if 'w' in held or 's' in held:
                dir_x = int('w' in held) - int('s' in held)
                self.vx += dir_x * self._linear_accel * elapsed
                self.vx = self._clamp(self.vx, self.vx_min, self.vx_max) 
            else:
                self.vx = 0.0 

            # vy
            if 'a' in held or 'd' in held:
                dir_y = int('a' in held) - int('d' in held)
                self.vy += dir_y * self._linear_accel * elapsed
                self.vy = self._clamp(self.vy, self.vy_min, self.vy_max)
            else:
                self.vy = 0.0

            # angular – wz
            if 'q' in held or 'e' in held:
                dir_w = int('q' in held) - int('e' in held)
                self.wz += dir_w * self._angular_accel * elapsed
                self.wz = self._clamp(self.wz, self.wz_min, self.wz_max)
            else:
                self.wz = 0.0

            # sleep for the remaining interval
            remaining = self._dt - (time.monotonic() - now)
            if remaining > 0:
                time.sleep(remaining)

    # -----------------------------------------------------------------
    def get_cmd(self):
        with self._lock:
            return [self.vx, self.vy, self.wz]


# module‑level singleton (keeps backward compatibility)
_cmd = CmdGenerator()
get_cmd = _cmd.get_cmd
add_mode_callback = _cmd.add_mode_callback
