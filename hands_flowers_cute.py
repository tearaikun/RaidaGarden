
# flower garden - pinch to plant, rock(hold) to clear, palm = cutecloud+rain, ok = rainbow
# m mute, s skeleton, q/esc quit

import math, os, random, subprocess, sys, tempfile, time, wave
import cv2, mediapipe as mp, numpy as np

mp_hands = mp.solutions.hands
mp_draw  = mp.solutions.drawing_utils

WIN = "Flower Garden"

PINCH_ON  = 0.30
PINCH_OFF = 0.45
SPACING   = 46
MAX_FLOWERS = 150
ROCK_HOLD = 0.7
TINT = (245, 225, 255)
TINT_AMOUNT = 0.28
MIN_SOUND_GAP = 0.07
RAIN_RATE = 140
RAIN_HOLD = 0.25
OK_HOLD   = 0.3

RAINBOW = [(186, 179, 255), (186, 223, 255), (186, 255, 255),
           (201, 255, 186), (255, 225, 186), (255, 186, 212)]
DROP = (255, 215, 170)

PETALS = [
    (203, 192, 255),   # pink
    (185, 218, 255),   # peach
    (255, 200, 221),   # lavender
    (220, 255, 190),   # mint
    (255, 225, 190),   # baby blue
    (185, 245, 255),   # butter yellow
    (245, 235, 255),   # blush white
]
CENTERS = [(150, 225, 255), (170, 235, 255), (160, 215, 255)]
STEM  = (160, 215, 150)
LEAF  = (185, 235, 180)
FACE  = (90, 70, 110)
BLUSH = (190, 185, 255)
SPARK = [(255, 255, 255), (203, 192, 255), (185, 245, 255),
         (255, 200, 221), (220, 255, 190)]


def clip(v, lo=0.0, hi=1.0):
    return lo if v < lo else hi if v > hi else v


def smooth(t):
    t = clip(t)
    return t * t * (3 - 2 * t)


def dim(c, k):
    return (int(c[0] * k), int(c[1] * k), int(c[2] * k))


SR = 22050
NOTES = [523.25, 587.33, 659.25, 783.99, 880.00, 1046.50]  #C D E G A C


def make_note(freq, dur=0.9):
    t = np.arange(int(SR * dur)) / SR
    env = np.exp(-t * 5.5)
    na = int(0.004 * SR)
    env[:na] *= np.linspace(0, 1, na)
    sig = (np.sin(2 * np.pi * freq * t)
           + 0.35 * np.sin(2 * np.pi * freq * 2 * t) * np.exp(-t * 4)
           + 0.15 * np.sin(2 * np.pi * freq * 3.01 * t) * np.exp(-t * 7))
    return sig * env * 0.45


def save_wav(sig, path):
    data = (np.clip(sig, -1, 1) * 32767).astype(np.int16)
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(SR)
        f.writeframes(data.tobytes())


class Sound:
    def __init__(self):
        self.dir = tempfile.mkdtemp(prefix="flowers_")
        self.muted = False
        self.last = 0.0
        self.procs = []
        self.note_files = []

        for i, f in enumerate(NOTES):
            p = os.path.join(self.dir, "note%d.wav" % i)
            save_wav(make_note(f), p)
            self.note_files.append(p)

        down = NOTES[::-1]
        step = 0.09
        total = np.zeros(int((step * len(down) + 0.7) * SR))
        for i, f in enumerate(down):
            n = make_note(f, 0.7)
            s = int(i * step * SR)
            total[s:s + len(n)] += n
        self.clear_file = os.path.join(self.dir, "clear.wav")
        save_wav(total * 0.8, self.clear_file)

        # rainbow = rising arpeggio
        up = np.zeros(int((0.07 * len(NOTES) + 0.9) * SR))
        for i, f in enumerate(NOTES):
            n = make_note(f, 0.8)
            s0 = int(i * 0.07 * SR)
            up[s0:s0 + len(n)] += n
        self.rainbow_file = os.path.join(self.dir, "rainbow.wav")
        save_wav(up * 0.7, self.rainbow_file)

        def fade(x, secs):
            n_ = int(secs * SR)
            x[:n_] *= np.linspace(0, 1, n_)
            x[-n_:] *= np.linspace(1, 0, n_)
            return x

        def box(x, k):
            return np.convolve(x, np.ones(k) / k, mode="same")


        self.rain_files = []
        for seed in (1, 2):
            g = np.random.default_rng(seed)
            n = int(1.0 * SR)
            noise = g.standard_normal(n)
            hiss = box(noise, 3) - box(noise, 60)
            drips = np.zeros(n)
            for pos in g.integers(0, n - 300, 45):
                m_ = np.arange(240)
                drips[pos:pos + 240] += g.standard_normal(240) * np.exp(-m_ / (0.003 * SR))
            sig = hiss * 0.5 + drips * 0.5
            sig = fade(sig / (np.abs(sig).max() + 1e-9) * 0.35, 0.25)
            path = os.path.join(self.dir, "rain%d.wav" % seed)
            save_wav(sig, path)
            self.rain_files.append(path)

        self.plink_files = []
        for i, f in enumerate((1318.5, 1568.0, 1760.0, 2093.0)):
            t = np.arange(int(0.18 * SR)) / SR
            sig = np.sin(2 * np.pi * f * t * (1 + 0.12 * np.exp(-t * 30))) * np.exp(-t * 26) * 0.4
            path = os.path.join(self.dir, "plink%d.wav" % i)
            save_wav(sig, path)
            self.plink_files.append(path)

        self.twinkle_files = []
        for i, f in enumerate((1046.5, 1318.5, 1568.0, 2093.0)):
            path = os.path.join(self.dir, "twinkle%d.wav" % i)
            save_wav(make_note(f, 0.6) * 0.8, path)
            self.twinkle_files.append(path)

        t = np.arange(int(2.5 * SR)) / SR
        pad = sum(np.sin(2 * np.pi * f * t) for f in (523.25, 659.25, 783.99, 1046.5)) / 4
        pad = pad * (0.75 + 0.25 * np.sin(2 * np.pi * 5 * t)) * 0.4
        self.pad_file = os.path.join(self.dir, "pad.wav")
        save_wav(fade(pad, 0.5), self.pad_file)

        self._rain_next  = 0.0
        self._rain_i     = 0
        self._plink_next = 0.0
        self._pad_next   = 0.0
        self._twinkle_last = 0.0

    def _play(self, path, vol=0.6):
        if self.muted:
            return
        self.procs = [p for p in self.procs if p.poll() is None]
        try:
            if sys.platform == "darwin":
                self.procs.append(subprocess.Popen(
                    ["afplay", "-v", str(vol), path],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
            elif sys.platform == "win32":
                import winsound
                winsound.PlaySound(path, winsound.SND_FILENAME | winsound.SND_ASYNC)
            else:
                self.procs.append(subprocess.Popen(
                    ["aplay", "-q", path],
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL))
        except OSError:
            pass

    def plant(self, y_frac):
        now = time.time()
        if now - self.last < MIN_SOUND_GAP:
            return
        self.last = now
        idx = int(clip(1 - y_frac) * len(NOTES)) + random.choice([-1, 0, 0, 1])
        idx = max(0, min(len(NOTES) - 1, idx))
        self._play(self.note_files[idx])

    def clear(self):
        self._play(self.clear_file, 0.7)

    def rainbow(self):
        self._play(self.rainbow_file, 0.6)

    def rain_tick(self, active):
        if not active:
            return
        now = time.time()
        if now >= self._rain_next:
            self._play(self.rain_files[self._rain_i % 2], 0.5)
            self._rain_i += 1
            self._rain_next = now + 0.75
        if now >= self._plink_next:
            self._play(random.choice(self.plink_files), 0.35)
            self._plink_next = now + random.uniform(0.2, 0.6)

    def rainbow_tick(self, active):
        if active and time.time() >= self._pad_next:
            self._play(self.pad_file, 0.4)
            self._pad_next = time.time() + 2.0

    def twinkle(self):
        now = time.time()
        if now - self._twinkle_last < 0.25:
            return
        self._twinkle_last = now
        self._play(random.choice(self.twinkle_files), 0.4)


# sparkle = [x, y, vx, vy, age, life, size, color]
sparkles = []


def spawn_sparkles(x, y, n, speed=60):
    for _ in range(n):
        a = random.uniform(0, 6.28)
        v = random.uniform(15, speed)
        sparkles.append([x, y, math.cos(a) * v, math.sin(a) * v - 15, 0.0,
                         random.uniform(0.6, 1.2), random.uniform(4, 8),
                         random.choice(SPARK)])


def update_draw_sparkles(frame, dt):
    alive = []
    for s in sparkles:
        s[4] += dt
        if s[4] >= s[5]:
            continue
        s[0] += s[2] * dt
        s[1] += s[3] * dt
        k = s[4] / s[5]
        size = s[6] * (1 - k)
        x, y = int(s[0]), int(s[1])
        L = max(1, int(size))
        cv2.line(frame, (x - L, y), (x + L, y), s[7], 1, cv2.LINE_AA)
        cv2.line(frame, (x, y - L), (x, y + L), s[7], 1, cv2.LINE_AA)
        d = max(1, L // 2)
        cv2.line(frame, (x - d, y - d), (x + d, y + d), s[7], 1, cv2.LINE_AA)
        cv2.line(frame, (x - d, y + d), (x + d, y - d), s[7], 1, cv2.LINE_AA)
        cv2.circle(frame, (x, y), 1, (255, 255, 255), -1, cv2.LINE_AA)
        alive.append(s)
    sparkles[:] = alive


class Flower:
    def __init__(self, x, y, t):
        self.x, self.y, self.birth = x, y, t
        self.h = random.uniform(55, 115)
        self.r = random.uniform(20, 30)
        self.n = random.choice([5, 6, 7, 8])
        self.color = random.choice(PETALS)
        self.center = random.choice(CENTERS)
        self.bend = random.uniform(-26, 26)
        self.phase = random.uniform(0, 6.28)
        self.rot = random.uniform(0, 360)
        self.death = None
        self.sparkled = False
        self.top = (x, y)
        self.water = 0.0

    def scale(self, t):
        if self.death is None:
            return 1.0
        return 1 - smooth((t - self.death) / 0.6)

    def draw(self, frame, t):
        k = self.scale(t)
        wet = smooth(self.water / 3.0)
        age = t - self.birth
        stem_g = smooth(age / 1.2) * k
        bloom = smooth((age - 0.8) / 1.4) * k
        sway = 4 * math.sin(t * 1.6 + self.phase) * stem_g

        x0, y0 = self.x, self.y
        top = (x0 + self.bend * stem_g + sway,
               y0 - self.h * (1 + 0.2 * wet) * stem_g)
        ctrl = (x0 + self.bend * 1.6 * stem_g,
                y0 - self.h * (1 + 0.2 * wet) * 0.5 * stem_g)
        self.top = top

        def bez(u):
            a, b, c = (1 - u) ** 2, 2 * u * (1 - u), u * u
            return (a * x0 + b * ctrl[0] + c * top[0],
                    a * y0 + b * ctrl[1] + c * top[1])

        pts = [bez(i / 12) for i in range(13)]
        for a, b in zip(pts, pts[1:]):
            cv2.line(frame, (int(a[0]), int(a[1])),
                     (int(b[0]), int(b[1])), STEM, 3, cv2.LINE_AA)

        if stem_g > 0.5:
            lg = smooth((stem_g - 0.5) / 0.5)
            for u, side in ((0.35, -1), (0.62, 1)):
                px, py = bez(u)
                ln = max(1, int(14 * lg))
                cv2.ellipse(frame, (int(px + side * ln * 0.8), int(py)),
                            (ln, max(1, ln // 2)), side * -25, 0, 360,
                            LEAF, -1, cv2.LINE_AA)

        tx, ty = int(top[0]), int(top[1])
        if bloom <= 0:
            if stem_g > 0.3:
                cv2.circle(frame, (tx, ty), max(1, int(3 + 3 * stem_g)),
                           self.color, -1, cv2.LINE_AA)
            return

        R = self.r * bloom * (1 + 0.35 * wet)
        if R < 2:
            return
        spin = self.rot + 25 * (1 - bloom) + sway
        outline = dim(self.color, 0.88)
        for i in range(self.n):
            ang = spin + i * 360.0 / self.n
            rad = math.radians(ang)
            cx = tx + math.cos(rad) * R * 0.62
            cy = ty + math.sin(rad) * R * 0.62
            axes = (max(1, int(R * 0.58)), max(1, int(R * 0.40)))
            cv2.ellipse(frame, (int(cx), int(cy)), axes, ang, 0, 360,
                        self.color, -1, cv2.LINE_AA)
            cv2.ellipse(frame, (int(cx), int(cy)), axes, ang, 0, 360,
                        outline, 1, cv2.LINE_AA)

        c = max(1, int(R * 0.42))
        cv2.circle(frame, (tx, ty), c, self.center, -1, cv2.LINE_AA)
        if c >= 6 and bloom > 0.6:
            e = max(1, int(c * 0.14))
            cv2.circle(frame, (int(tx - c * 0.38), int(ty - c * 0.08)),
                       e, FACE, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(tx + c * 0.38), int(ty - c * 0.08)),
                       e, FACE, -1, cv2.LINE_AA)
            cv2.ellipse(frame, (tx, int(ty + c * 0.12)),
                        (max(1, int(c * 0.26)), max(1, int(c * 0.20))),
                        0, 20, 160, FACE, 1, cv2.LINE_AA)
            b = max(1, int(c * 0.17))
            cv2.circle(frame, (int(tx - c * 0.66), int(ty + c * 0.22)),
                       b, BLUSH, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(tx + c * 0.66), int(ty + c * 0.22)),
                       b, BLUSH, -1, cv2.LINE_AA)


# this is because I had a problem that the camera opens
# behind the window of the vscode if its not full size
def bring_to_front():
    if sys.platform != "darwin":
        return
    script = ('tell application "System Events" to set frontmost of '
              '(first process whose unix id is %d) to true' % os.getpid())
    subprocess.Popen(["osascript", "-e", script],
                     stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def pix(hand, i, w, h):
    p = hand.landmark[i]
    return p.x * w, p.y * h


def extended(hand, tip, pip, w, h, k=1.15):
    wx, wy = pix(hand, 0, w, h)
    tx, ty = pix(hand, tip, w, h)
    px, py = pix(hand, pip, w, h)
    return math.hypot(tx - wx, ty - wy) > math.hypot(px - wx, py - wy) * k


def is_rock(hand, w, h):
    return (extended(hand, 8, 6, w, h) and extended(hand, 20, 18, w, h)
            and not extended(hand, 12, 10, w, h)
            and not extended(hand, 16, 14, w, h))


def hand_size(hand, w, h):
    a, b = pix(hand, 0, w, h), pix(hand, 9, w, h)
    return math.hypot(a[0] - b[0], a[1] - b[1]) + 1e-6


def is_ok(hand, w, h):
    s_ = hand_size(hand, w, h)
    (tx, ty), (ix, iy) = pix(hand, 4, w, h), pix(hand, 8, w, h)
    if math.hypot(tx - ix, ty - iy) / s_ > PINCH_ON + 0.05:
        return False
    return all(extended(hand, tip, pip, w, h, 1.3)
               for tip, pip in ((12, 10), (16, 14), (20, 18)))


def is_open_palm(hand, w, h):
    s_ = hand_size(hand, w, h)
    if not all(extended(hand, tip, pip, w, h, 1.3)
               for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))):
        return False
    (tx, ty), (px, py) = pix(hand, 4, w, h), pix(hand, 17, w, h)
    return math.hypot(tx - px, ty - py) > 0.9 * s_


# raindrop = [x, y, speed, length]
raindrops = []


def spawn_rain(cx, cy, spread, dt):
    n = int(RAIN_RATE * dt + random.random())
    for _ in range(n):
        if len(raindrops) > 900:
            break
        raindrops.append([cx + random.uniform(-0.9, 0.9) * spread,
                          cy + random.uniform(0, 12),
                          random.uniform(420, 680),
                          random.uniform(8, 16)])


def update_draw_rain(frame, dt, h):
    alive = []
    for d in raindrops:
        d[1] += d[2] * dt
        if d[1] > h - 4:
            continue
        x, y = int(d[0]), int(d[1])
        cv2.line(frame, (x, y), (x - 1, y - int(d[3])), DROP, 2, cv2.LINE_AA)
        alive.append(d)
    raindrops[:] = alive


def draw_cloud(frame, cx, cy, s, t):
    cy = cy + 3 * math.sin(t * 2.0)
    puffs = [(-0.9, 0.15, 0.55), (-0.4, -0.15, 0.75), (0.25, -0.2, 0.8),
             (0.85, 0.1, 0.55), (0.0, 0.2, 0.7)]
    for dx, dy, r in puffs:
        cv2.circle(frame, (int(cx + dx * s), int(cy + dy * s)),
                   int(r * s) + 2, (240, 215, 205), -1, cv2.LINE_AA)
    for dx, dy, r in puffs:
        cv2.circle(frame, (int(cx + dx * s), int(cy + dy * s)),
                   int(r * s), (255, 250, 250), -1, cv2.LINE_AA)
    e = max(1, int(s * 0.07))
    cv2.circle(frame, (int(cx - 0.28 * s), int(cy + 0.10 * s)),
               e, FACE, -1, cv2.LINE_AA)
    cv2.circle(frame, (int(cx + 0.28 * s), int(cy + 0.10 * s)),
               e, FACE, -1, cv2.LINE_AA)
    cv2.ellipse(frame, (int(cx), int(cy + 0.22 * s)),
                (max(1, int(s * 0.14)), max(1, int(s * 0.10))),
                0, 20, 160, FACE, 1, cv2.LINE_AA)
    b = max(1, int(s * 0.08))
    cv2.circle(frame, (int(cx - 0.52 * s), int(cy + 0.22 * s)),
               b, BLUSH, -1, cv2.LINE_AA)
    cv2.circle(frame, (int(cx + 0.52 * s), int(cy + 0.22 * s)),
               b, BLUSH, -1, cv2.LINE_AA)


def draw_rainbow(frame, a):
    if a < 0.02:
        return
    h, w = frame.shape[:2]
    ov = frame.copy()
    bw = max(8, int(h * 0.035))
    cx, cy = w // 2, int(h * 0.98)
    rx0, ry0 = int(w * 0.62), int(h * 0.80)
    for i, c in enumerate(RAINBOW):
        cv2.ellipse(ov, (cx, cy),
                    (max(1, rx0 - i * bw), max(1, ry0 - i * bw)),
                    0, 180, 360, c, bw + 1, cv2.LINE_AA)
    al = 0.55 * a
    cv2.addWeighted(ov, al, frame, 1 - al, 0, frame)


def hand_keys(result):
    keys, seen = [], set()
    labels = result.multi_handedness or []
    for i in range(len(result.multi_hand_landmarks)):
        lab = labels[i].classification[0].label if i < len(labels) else "H%d" % i
        if lab in seen:
            lab += "_b"
        seen.add(lab)
        keys.append(lab)
    return keys


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Could not open the camera. Check macOS camera permission for VS Code/Terminal.")
        return

    sound = Sound()
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    fronted = False
    show_skeleton = True
    flowers = []
    states = {}
    t0 = time.time()
    prev_t = 0.0
    tint_layer = None
    rainbow, rainbow_on = 0.0, False


    lm_style = mp_draw.DrawingSpec(color=(255, 200, 221), thickness=2, circle_radius=2)
    cn_style = mp_draw.DrawingSpec(color=(255, 255, 255), thickness=1)

    with mp_hands.Hands(max_num_hands=2,
                        min_detection_confidence=0.6,
                        min_tracking_confidence=0.5) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)  # mirror, like a selfie camera
            h, w = frame.shape[:2]
            t = time.time() - t0
            dt = clip(t - prev_t, 0.0, 0.1)
            prev_t = t

            result = hands.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            # pastel tint over the camera
            if tint_layer is None or tint_layer.shape != frame.shape:
                tint_layer = np.full_like(frame, TINT)
            frame = cv2.addWeighted(frame, 1 - TINT_AMOUNT,
                                    tint_layer, TINT_AMOUNT, 0)

            cursors, rings = [], []
            rain_src, ok_now = [], False
            present = set()

            if result.multi_hand_landmarks:
                keys = hand_keys(result)
                for key, hand in zip(keys, result.multi_hand_landmarks):
                    present.add(key)
                    st = states.setdefault(key, {"pinch": False, "last": None,
                                                 "rock": None, "fired": False,
                                                 "ok": None, "palm": None})

                    thx, thy = pix(hand, 4, w, h)
                    ixx, ixy = pix(hand, 8, w, h)
                    wrx, wry = pix(hand, 0, w, h)
                    mdx, mdy = pix(hand, 9, w, h)
                    size = math.hypot(wrx - mdx, wry - mdy) + 1e-6
                    px, py = (thx + ixx) / 2, (thy + ixy) / 2
                    ratio = math.hypot(thx - ixx, thy - ixy) / size

                    ok_sign  = is_ok(hand, w, h)
                    palmish  = (not ok_sign) and is_open_palm(hand, w, h)

                    if not ok_sign:
                        st["ok"] = None
                    if not palmish:
                        st["palm"] = None

                    if ok_sign:
                        if st["ok"] is None:
                            st["ok"] = t
                        if t - st["ok"] >= OK_HOLD:
                            ok_now = True
                        st["pinch"], st["last"] = False, None
                        st["rock"], st["fired"] = None, False
                    elif palmish:
                        if st["palm"] is None:
                            st["palm"] = t
                        if t - st["palm"] >= RAIN_HOLD:
                            cs = size * 0.45
                            tipx, tipy = pix(hand, 12, w, h)
                            rain_src.append((tipx, tipy - cs - 14, cs))
                        st["pinch"], st["last"] = False, None
                        st["rock"], st["fired"] = None, False
                    elif is_rock(hand, w, h):
                        if st["rock"] is None:
                            st["rock"] = t
                        prog = (t - st["rock"]) / ROCK_HOLD
                        if prog >= 1.0 and not st["fired"]:
                            st["fired"] = True
                            sound.clear()
                            for f in flowers:
                                if f.death is None:
                                    f.death = t
                                    spawn_sparkles(f.top[0], f.top[1], 3)
                        elif not st["fired"]:
                            rings.append((mdx, mdy, prog))
                        st["pinch"], st["last"] = False, None
                    else:
                        st["rock"], st["fired"] = None, False

                        if not st["pinch"] and ratio < PINCH_ON:
                            st["pinch"], st["last"] = True, None
                        elif st["pinch"] and ratio > PINCH_OFF:
                            st["pinch"], st["last"] = False, None

                        if st["pinch"]:
                            last = st["last"]
                            if last is None or math.hypot(px - last[0],
                                                          py - last[1]) > SPACING:
                                flowers.append(Flower(px, py, t))
                                st["last"] = (px, py)
                                sound.plant(py / h)
                                spawn_sparkles(px, py, 3, 40)
                                live = [f for f in flowers if f.death is None]
                                if len(live) > MAX_FLOWERS:
                                    live[0].death = t
                        cursors.append((px, py, st["pinch"]))

                    if show_skeleton:
                        mp_draw.draw_landmarks(frame, hand,
                                               mp_hands.HAND_CONNECTIONS,
                                               lm_style, cn_style)

            for key in list(states):
                if key not in present:
                    del states[key]


            if ok_now and not rainbow_on:
                sound.rainbow()
            rainbow_on = ok_now
            rainbow += ((1.0 if ok_now else 0.0) - rainbow) * min(1.0, dt * 4)
            draw_rainbow(frame, rainbow)
            sound.rainbow_tick(ok_now)
            if rainbow > 0.5 and random.random() < dt * 8 * rainbow:
                live = [f for f in flowers if f.death is None]
                if live:
                    pick = random.choice(live)
                    spawn_sparkles(pick.top[0], pick.top[1], 3, 45)
                    sound.twinkle()


            for cx, cy, cs in rain_src:
                spawn_rain(cx, cy + 0.5 * cs, cs, dt)
                for f in flowers:
                    if f.death is None and abs(f.x - cx) < cs * 1.6:
                        f.water = min(3.0, f.water + dt)

            sound.rain_tick(bool(rain_src))

            for f in flowers:
                f.draw(frame, t)
                if f.death is None and not f.sparkled and t - f.birth > 2.0:
                    f.sparkled = True
                    spawn_sparkles(f.top[0], f.top[1], 4, 45)
            flowers[:] = [f for f in flowers if f.scale(t) > 0.0]

            update_draw_rain(frame, dt, h)
            for cx, cy, cs in rain_src:
                draw_cloud(frame, cx, cy, cs, t)
            update_draw_sparkles(frame, dt)

            for px, py, pinching in cursors:
                cv2.circle(frame, (int(px), int(py)), 14,
                           (255, 240, 250), -1 if pinching else 2, cv2.LINE_AA)
            for mx, my, prog in rings:
                cv2.ellipse(frame, (int(mx), int(my)), (36, 36), -90, 0,
                            int(360 * clip(prog)), (203, 160, 255), 4, cv2.LINE_AA)

            hint = "pinch plant | rock clear | palm rain | OK rainbow | M %s | Q quit" % (
                "unmute" if sound.muted else "mute")
            cv2.putText(frame, hint, (13, h - 13), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (130, 100, 150), 1, cv2.LINE_AA)
            cv2.putText(frame, hint, (12, h - 14), cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(WIN, frame)

            if not fronted:
                bring_to_front()
                fronted = True

            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q")):
                break
            if key == ord("s"):
                show_skeleton = not show_skeleton
            if key == ord("m"):
                sound.muted = not sound.muted

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()