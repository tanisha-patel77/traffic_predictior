# ==============================================================
#   LANEVISION  ·  Smart City Traffic Predictor (KNN + Tkinter)
#   Designed & built by Tanisha Patel
# ==============================================================
#
#   Put this file in the same folder as
#   "smart_city_traffic_mobility.csv" and run it. If the CSV is
#   not found, a window will ask you to pick it.
#
#   Needs: pandas, numpy, scikit-learn, matplotlib
# ==============================================================

import math
import os
import random
import sys
import datetime as dt
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, font as tkfont

import numpy as np
import pandas as pd

from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


APP_NAME = "LaneVision"
AUTHOR = "Tanisha Patel"
GITHUB_URL = "https://github.com/tanisha-patel77"
INITIALS = "".join(w[0] for w in AUTHOR.split())[:2].upper()
CSV_NAME = "smart_city_traffic_mobility.csv"

# ---------------- design tokens ----------------
W, H = 1280, 824
BG = "#07080c"
CARD = "#11141b"
CARD_2 = "#191d27"
HOVER = "#252a38"
BORDER = "#232836"
TEXT = "#eef1f7"
MUTED = "#8d93a4"
FAINT = "#596074"
INK = "#07080c"
ACCENT = "#7c9cff"
VIOLET = "#b18cff"
PINK = "#ff7ac6"
CYAN = "#5eead4"
AMBER = "#ffcf7a"
TIP_BG = "#232838"
GRAD = [ACCENT, VIOLET, PINK]

GREEN, YELLOW, ORANGE, RED = "#4ade80", "#facc15", "#fb923c", "#f87171"
LEVELS = [
    ("Light", GREEN, "Free-flowing lanes"),
    ("Moderate", YELLOW, "Steady flow, some slowdowns"),
    ("Busy", ORANGE, "Busy lanes, allow extra time"),
    ("Heavy", RED, "Lanes jammed, expect delays"),
]
TYPE_COL = {"Highway": PINK, "Arterial": VIOLET, "Collector": ACCENT,
            "Local Street": CYAN}
CAR_COLOURS = ["#cbd5e1", "#94a3b8", "#64748b", "#3b82f6", "#ef4444",
               "#e5e7eb", "#0ea5e9", "#a78bfa", "#334155", "#f59e0b"]

DAY_ORDER = ["Monday", "Tuesday", "Wednesday", "Thursday",
             "Friday", "Saturday", "Sunday"]
SLOTS = 96

# camera view geometry (design coordinates)
VX0, VX1, VY0, VY1 = 432, 1244, 108, 400
HY = 214                         # horizon
CX = (VX0 + VX1) / 2
K = 5.0                          # perspective strength
SX0, SX1, SY = 52, 384, 372      # time slider
RX0, RX1, RY0, RY1 = 440, 800, 540, 784      # radar
PX0, PX1, PY0, PY1 = 882, 1232, 572, 758     # hourly chart


# camera-view looks for each part of the day
THEMES = {
    "day": {
        "sky": ["#2f6fd1", "#5b9be6", "#9cc8f2", "#d9ecfa"],
        "sun": (0.5, 0.45, 14, "#fff7d6"), "stars": False,
        "clouds": "#eef5fc", "build": ["#56677f", "#61728a", "#4c5c73",
                                       "#6b7b92"],
        "lit": 0.0, "glass": "#bfe0ff", "ground": "#26352b",
        "road": ["#3a3e46", "#4b5059"], "pool": 0, "lamps_on": False,
        "edge_l": "#e7c35a", "edge_r": "#f1f3f6", "dash": "#f4f5f7",
        "pole": "#5d6676", "brake": 0.35, "label": "#9ca3af",
        "icon": "☀", "name": "DAY",
    },
    "evening": {
        "sky": ["#1d1a45", "#5b2f6e", "#c4566b", "#f6a55e"],
        "sun": (0.5, 0.97, 24, "#ffd08a"), "stars": False,
        "clouds": "#7c3e66", "build": ["#1b1526", "#211a2e", "#171221"],
        "lit": 0.55, "glass": "#3b2a4a", "ground": "#100d14",
        "road": ["#191a21", "#2a2a33"], "pool": .12, "lamps_on": True,
        "edge_l": "#d9a441", "edge_r": "#d8dbe2", "dash": "#cfd2da",
        "pole": "#2c2a36", "brake": 0.75, "label": "#7b8090",
        "icon": "◐", "name": "EVENING",
    },
    "night": {
        "sky": ["#05060a", "#0b0d1c", "#1d1838", "#3a2450"],
        "sun": None, "stars": True, "clouds": None,
        "build": ["#0a0b13"], "lit": 0.85, "glass": "#0a0b13",
        "ground": "#06070a", "road": ["#0e1016", "#1c1f28"], "pool": .10,
        "lamps_on": True, "edge_l": "#c9a04f", "edge_r": "#d8dbe2",
        "dash": "#c9ccd4", "pole": "#2a2e3a", "brake": 1.0,
        "label": "#5f6474", "icon": "★", "name": "NIGHT",
    },
}


def phase_for(slot):
    h = slot / 4
    if 6 <= h < 18:
        return "day"
    if 18 <= h < 21:
        return "evening"
    return "night"


# ==============================================================
#   MODEL  (same steps as the original project)
# ==============================================================

NUMERIC = ["time_sin", "time_cos", "day_sin", "day_cos"]
FEATURES = NUMERIC + ["road_id"]


def make_features(time_decimal, day_number, road):
    time_decimal = np.asarray(time_decimal, dtype=float)
    day_number = np.asarray(day_number, dtype=float)
    n = max(time_decimal.size, day_number.size, np.size(road))
    return pd.DataFrame({
        "time_sin": np.broadcast_to(np.sin(2 * np.pi * time_decimal / 24), n),
        "time_cos": np.broadcast_to(np.cos(2 * np.pi * time_decimal / 24), n),
        "day_sin": np.broadcast_to(np.sin(2 * np.pi * day_number / 7), n),
        "day_cos": np.broadcast_to(np.cos(2 * np.pi * day_number / 7), n),
        "road_id": np.broadcast_to(np.asarray(road, dtype=object), n),
    })


def train_model(df):
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["road_id"] = df["road_id"].astype(str)
    df = df.sort_values("timestamp").reset_index(drop=True)

    df["hour"] = df["timestamp"].dt.hour
    df["day_of_week"] = df["timestamp"].dt.dayofweek
    df["time_sin"] = np.sin(2 * np.pi * df["hour"] / 24)
    df["time_cos"] = np.cos(2 * np.pi * df["hour"] / 24)
    df["day_sin"] = np.sin(2 * np.pi * df["day_of_week"] / 7)
    df["day_cos"] = np.cos(2 * np.pi * df["day_of_week"] / 7)

    X, y = df[FEATURES], df["vehicle_count"]

    preprocessor = ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC),
        ("road", OneHotEncoder(handle_unknown="ignore"), ["road_id"]),
    ])

    cutoff = df["timestamp"].quantile(0.80)
    train_mask = df["timestamp"] < cutoff
    test_mask = df["timestamp"] >= cutoff

    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]
    X_train = X_train.sample(n=min(5000, len(X_train)), random_state=42)
    y_train = y_train.loc[X_train.index]
    X_test = X_test.sample(n=min(1000, len(X_test)), random_state=42)
    y_test = y_test.loc[X_test.index]

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("knn", KNeighborsRegressor(n_neighbors=7, weights="distance",
                                    metric="euclidean", n_jobs=-1)),
    ])
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    return {
        "model": model, "df": df,
        "y_test": y_test.values, "y_pred": y_pred,
        "mae": mean_absolute_error(y_test, y_pred),
        "rmse": np.sqrt(mean_squared_error(y_test, y_pred)),
        "r2": r2_score(y_test, y_pred),
        "n_train": len(X_train), "n_test": len(X_test), "n_rows": len(df),
    }


# ==============================================================
#   HELPERS
# ==============================================================

def slot_text(slot):
    h, m = divmod(int(slot) * 15, 60)
    return f"{h % 12 or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"


def hour_text(h):
    return f"{h % 12 or 12}{'am' if h < 12 else 'pm'}"


def mix(c1, c2, t):
    t = min(max(t, 0.0), 1.0)
    a = [int(c1[i:i + 2], 16) for i in (1, 3, 5)]
    b = [int(c2[i:i + 2], 16) for i in (1, 3, 5)]
    return "#" + "".join(f"{round(x + (y - x) * t):02x}" for x, y in zip(a, b))


def ramp(t, stops):
    t = min(max(t, 0.0), 1.0) * (len(stops) - 1)
    i = min(int(t), len(stops) - 2)
    return mix(stops[i], stops[i + 1], t - i)


def ease(t):
    return 1 - (1 - t) ** 3


def nice_ceil(v, ticks=4):
    raw = max(v, 1) / ticks
    mag = 10 ** math.floor(math.log10(raw))
    step = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    return math.ceil(v / step) * step, step


def rr_points(x, y, w, h, r):
    r = max(0.5, min(r, w / 2, h / 2))
    x2, y2 = x + w, y + h
    return [x + r, y, x + r, y, x2 - r, y, x2 - r, y, x2, y, x2, y + r,
            x2, y + r, x2, y2 - r, x2, y2 - r, x2, y2, x2 - r, y2,
            x2 - r, y2, x + r, y2, x + r, y2, x, y2, x, y2 - r, x, y2 - r,
            x, y + r, x, y + r, x, y]


# ==============================================================
#   APP
# ==============================================================

class LaneVision(tk.Tk):

    # ============ window & primitives ============
    def __init__(self, csv_path):
        super().__init__()
        self.csv_path = csv_path
        self.withdraw()
        dpi = self.winfo_fpixels("1i") / 96
        sw, sh = self.winfo_screenwidth(), self.winfo_screenheight()
        self.S = max(0.55, min(dpi, sw * 0.96 / W, (sh - 90) / H))
        w, h = int(W * self.S), int(H * self.S)
        self.title(f"{APP_NAME}  ·  Smart City Traffic Predictor  ·  "
                   f"by {AUTHOR}")
        self.configure(bg=BG)
        self.geometry(f"{w}x{h}+{(sw - w) // 2}+{max(0, (sh - h) // 2 - 30)}")
        self.resizable(False, False)
        self.cv = tk.Canvas(self, width=w, height=h, bg=BG,
                            highlightthickness=0)
        self.cv.pack(fill="both", expand=True)

        families = set(tkfont.families())
        self.family = next((f for f in (
            "Segoe UI Variable Display", "Segoe UI", "SF Pro Display",
            "Helvetica Neue", "Inter", "Helvetica", "Arial")
                            if f in families), "TkDefaultFont")
        self._fonts = {}

        self.ready = False
        self.drag = None
        self.picker = None
        self.frame = 0
        self._anims = {}
        self.cars = []
        self.scene = None
        self.ftype = None
        self.shown = 0.0
        self.sweep = 0.0

        self.deiconify()
        self.draw_background()
        self.splash()
        self.tick()

    def P(self, *v):
        return [x * self.S for x in v]

    def F(self, size, bold=False):
        key = (size, bold)
        if key not in self._fonts:
            self._fonts[key] = tkfont.Font(
                family=self.family, size=-max(1, round(size * self.S)),
                weight="bold" if bold else "normal")
        return self._fonts[key]

    def measure(self, text, size, bold=False):
        return self.F(size, bold).measure(text) / self.S

    def fit(self, text, size, bold, width):
        if self.measure(text, size, bold) <= width:
            return text
        while text and self.measure(text + "…", size, bold) > width:
            text = text[:-1]
        return text + "…"

    def rr(self, x, y, w, h, r, fill="", outline="", width=1, tags=()):
        return self.cv.create_polygon(
            self.P(*rr_points(x, y, w, h, r)), smooth=True, splinesteps=10,
            fill=fill, outline=outline,
            width=width * self.S if outline else 0, tags=tags)

    def poly(self, pts, fill, tags=(), outline="", width=1):
        return self.cv.create_polygon(self.P(*pts), fill=fill, tags=tags,
                                      outline=outline,
                                      width=width * self.S if outline else 0)

    def tx(self, x, y, text, size=12, bold=False, fill=TEXT, anchor="nw",
           tags=(), width=None):
        kw = {"width": width * self.S} if width else {}
        return self.cv.create_text(x * self.S, y * self.S, text=text,
                                   font=self.F(size, bold), fill=fill,
                                   anchor=anchor, tags=tags, **kw)

    def gtext(self, x, y, text, size, bold, colours, tags=(), anchor="w"):
        total = self.measure(text, size, bold)
        x0 = (x - total / 2 if anchor == "center" else
              x - total if anchor == "e" else x)
        n = max(1, len(text) - 1)
        for i, ch in enumerate(text):
            if ch != " ":
                self.tx(x0 + self.measure(text[:i], size, bold), y, ch, size,
                        bold, ramp(i / n, colours), "w", tags)
        return total

    def ln(self, pts, fill, width=1, tags=(), dash=None, **kw):
        if dash:
            kw["dash"] = dash
        kw.setdefault("capstyle", "round")
        return self.cv.create_line(self.P(*pts), fill=fill,
                                   width=width * self.S, tags=tags,
                                   joinstyle="round", **kw)

    def gline(self, x0, x1, y, colours, width, tags=(), steps=30):
        ids = []
        for i in range(steps):
            a = x0 + (x1 - x0) * i / steps
            b = x0 + (x1 - x0) * (i + 1) / steps
            ids.append(self.ln([a, y, b + 0.6, y],
                               ramp(i / (steps - 1), colours), width, tags,
                               capstyle="butt"))
        return ids

    def ov(self, cx, cy, rx, fill="", outline="", width=1, tags=(), ry=None):
        ry = rx if ry is None else ry
        return self.cv.create_oval(
            self.P(cx - rx, cy - ry, cx + rx, cy + ry), fill=fill,
            outline=outline, width=width * self.S if outline else 0,
            tags=tags)

    def arc(self, cx, cy, r, start, extent, color, width, tags=()):
        return self.cv.create_arc(
            self.P(cx - r, cy - r, cx + r, cy + r), start=start,
            extent=extent, style="arc", outline=color, width=width * self.S,
            tags=tags)

    def glow_dot(self, x, y, r, colour, tags, layers=3, spread=1.4,
                 base=CARD):
        for k in range(layers, 0, -1):
            self.ov(x, y, r * (1 + spread * k / layers),
                    fill=mix(base, colour, 0.12 + 0.1 * (layers - k)),
                    tags=tags)
        self.ov(x, y, r, fill=colour, tags=tags)

    def caps(self, x, y, text, tags, anchor="w", fill=MUTED):
        return self.tx(x, y, text.upper(), 9, True, fill, anchor, tags)

    def animate(self, name, frames, fn, done=None, delay=16):
        if name in self._anims:
            self.after_cancel(self._anims.pop(name))

        def step(i=1):
            fn(ease(i / frames))
            if i < frames:
                self._anims[name] = self.after(delay, step, i + 1)
            else:
                self._anims.pop(name, None)
                if done:
                    done()
        step()

    def bubble(self, x, y, text, tags, x_min=0, x_max=W, colour=None):
        w = self.measure(text, 10.5, True) + (32 if colour else 20)
        x0 = min(max(x - w / 2, x_min), x_max - w)
        self.rr(x0, y - 28, w, 22, 8, fill=TIP_BG, outline=BORDER, tags=tags)
        if colour:
            self.ov(x0 + 12, y - 17, 3.5, fill=colour, tags=tags)
            self.tx(x0 + 21, y - 17, text, 10.5, True, TEXT, "w", tags)
        else:
            self.tx(x0 + w / 2, y - 17, text, 10.5, True, TEXT, "center", tags)

    def card(self, x, y, w, h, tag, title=None):
        self.rr(x + 2, y + 6, w, h, 18, fill="#030405", tags=tag)
        self.rr(x, y, w, h, 18, fill=CARD, outline=BORDER, tags=tag)
        ids = self.gline(x + 22, x + w - 22, y + 0.8, GRAD, 1.6, tag, 24)
        for i, item in enumerate(ids):
            fade = 1 - abs(i / (len(ids) - 1) - 0.5) * 2
            self.cv.itemconfig(item, fill=mix(BORDER, self.cv.itemcget(
                item, "fill"), 0.25 + 0.75 * fade))
        if title:
            self.caps(x + 24, y + 24, title, tag)

    def draw_background(self):
        self.cv.create_rectangle(0, 0, W * self.S, H * self.S, fill=BG,
                                 width=0, tags="bg")
        for cx, cy, R, col, st in ((100, 0, 640, "#1b2860", .85),
                                   (1280, 840, 620, "#311a55", .7)):
            for i in range(44):
                t = i / 43
                r = R * (1 - t)
                if r > 2:
                    self.ov(cx, cy, r, fill=mix(BG, col, st * t ** 1.7),
                            tags="bg")

    def github_logo(self, cx, cy, r, tags):
        """Simple GitHub-style cat mark."""
        self.ov(cx, cy, r, fill=TEXT, tags=tags)
        self.poly([cx - r * .55, cy - r * .2, cx - r * .5, cy - r * .78,
                   cx - r * .15, cy - r * .45, cx + r * .15, cy - r * .45,
                   cx + r * .5, cy - r * .78, cx + r * .55, cy - r * .2,
                   cx + r * .5, cy + r * .3, cx + r * .2, cy + r * .5,
                   cx + r * .2, cy + r * .95, cx - r * .2, cy + r * .95,
                   cx - r * .2, cy + r * .5, cx - r * .5, cy + r * .3],
                  CARD_2, tags)

    def open_github(self):
        import webbrowser
        webbrowser.open(GITHUB_URL)

    def logo(self, x, y, s, tags):
        self.rr(x, y, s, s, s * 0.3, fill=ACCENT, tags=tags)
        self.rr(x + s * 0.42, y, s * 0.58, s, s * 0.3, fill=VIOLET, tags=tags)
        for i in range(8):
            self.rr(x + s * (0.3 + i * 0.03), y, s * 0.05, s, 0,
                    fill=ramp(i / 7, [ACCENT, VIOLET]), tags=tags)
        # a road in perspective with three lanes
        self.poly([x + s * .44, y + s * .18, x + s * .56, y + s * .18,
                   x + s * .86, y + s * .84, x + s * .14, y + s * .84],
                  INK, tags)
        for u in (-1 / 3, 1 / 3):
            self.ln([x + s * (.5 + u * .06), y + s * .24,
                     x + s * (.5 + u * .36), y + s * .78], AMBER, s * .035,
                    tags, dash=(2, 2))

    # ============ perspective road engine ============
    def make_scene(self, x0, x1, y0, y1, hy, lanes, tag, limit=None,
                   phase="night"):
        lw = min(150, (x1 - x0) * 0.82 / lanes)
        return {"x0": x0, "x1": x1, "y0": y0, "y1": y1, "hy": hy,
                "cx": (x0 + x1) / 2, "n": lanes, "bh": lanes * lw / 2,
                "tag": tag, "limit": limit, "phase": phase}

    def depth(self, sc, z):
        s = (1 / (1 + K * z) - 1 / (1 + K)) / (1 - 1 / (1 + K))
        return s

    def proj(self, sc, z, u):
        s = self.depth(sc, z)
        y = sc["hy"] + (sc["y1"] - sc["hy"]) * s
        half = sc["bh"] * (0.035 + 0.965 * s)
        return sc["cx"] + u * half, y, (0.035 + 0.965 * s)

    def quad(self, sc, z0, z1, u0, u1):
        a = self.proj(sc, z0, u0)
        b = self.proj(sc, z0, u1)
        c = self.proj(sc, z1, u1)
        d = self.proj(sc, z1, u0)
        return [a[0], a[1], b[0], b[1], c[0], c[1], d[0], d[1]]

    def draw_scene(self, sc):
        T = sc["tag"]
        th = THEMES[sc.get("phase", "night")]
        x0, x1, y0, y1, hy = sc["x0"], sc["x1"], sc["y0"], sc["y1"], sc["hy"]
        rnd = random.Random(sc["n"] * 7 + 3)
        # sky
        bands = 28
        for i in range(bands):
            ya = y0 + (hy - y0) * i / bands
            yb = y0 + (hy - y0) * (i + 1) / bands + 1
            col = ramp((i / (bands - 1)) ** 1.4, th["sky"])
            self.cv.create_rectangle(*self.P(x0, ya, x1, yb), fill=col,
                                     width=0, tags=T)
        sky_mid = th["sky"][1]
        # sun / moon / stars
        if th["sun"]:
            sx, sy, sr, scol = (x0 + (x1 - x0) * th["sun"][0],
                                y0 + (hy - y0) * th["sun"][1],
                                th["sun"][2], th["sun"][3])
            for g in range(6, 0, -1):
                self.ov(sx, sy, sr * (1 + g * 0.35),
                        fill=mix(ramp(th["sun"][1], th["sky"]), scol,
                                 0.07 * (7 - g)), tags=T)
            self.ov(sx, sy, sr, fill=scol, tags=T)
        if th["stars"]:
            for _ in range(46):
                self.ov(rnd.uniform(x0, x1), rnd.uniform(y0 + 4, hy - 40),
                        rnd.choice((.6, .8, 1.1)),
                        fill=mix(th["sky"][0], TEXT, rnd.uniform(.3, .8)),
                        tags=T)
            mx, my = x0 + (x1 - x0) * 0.66, y0 + (hy - y0) * 0.22
            here = ramp(0.22 ** 1.4, th["sky"])
            for g in range(4, 0, -1):
                self.ov(mx, my, 10 + g * 4, fill=mix(here, "#c7d2fe",
                                                     0.06 * (5 - g)), tags=T)
            self.ov(mx, my, 10, fill="#e8ecff", tags=T)
            self.ov(mx + 4.5, my - 3, 8.5, fill=here, tags=T)
        if th["clouds"]:
            for _ in range(5):
                cx = rnd.uniform(x0 + 70, x1 - 70)
                cy = rnd.uniform(y0 + 28, hy - 55)
                cw = rnd.uniform(40, 90)
                ccol = th["clouds"]
                for k in range(5):
                    self.ov(cx + (k - 2) * cw * 0.22, cy - (6 if k % 2 else 0),
                            cw * rnd.uniform(.16, .26), fill=ccol, tags=T,
                            ry=cw * .12)
        # skyline
        x = x0
        rw = random.Random(99)
        while x < x1:
            bw = rnd.uniform(14, 46)
            bh = rnd.uniform(10, 70) * (1.25 - abs((x - sc["cx"]) /
                                                   (x1 - x0)))
            bcol = rnd.choice(th["build"])
            self.cv.create_rectangle(*self.P(x, hy - bh, min(x + bw, x1), hy),
                                     fill=bcol, width=0, tags=T)
            for _ in range(int(bw * bh / 160)):
                wx = rnd.uniform(x + 3, min(x + bw, x1) - 4)
                wy = rnd.uniform(hy - bh + 3, hy - 4)
                lit = rw.random() < th["lit"]
                wcol = (mix(bcol, rnd.choice((AMBER, "#9ec5ff")),
                            rnd.uniform(.3, .8)) if lit
                        else mix(bcol, th["glass"], .35))
                self.cv.create_rectangle(*self.P(wx, wy, wx + 2, wy + 2.4),
                                         width=0, tags=T, fill=wcol)
            x += bw + rnd.uniform(0, 4)
        # ground
        self.cv.create_rectangle(*self.P(x0, hy, x1, y1), fill=th["ground"],
                                 width=0, tags=T)
        for i in range(10):   # haze near the horizon
            ya = hy + (y1 - hy) * i / 40
            self.cv.create_rectangle(*self.P(x0, ya, x1, ya + (y1 - hy) / 40
                                             + 1), width=0, tags=T,
                                     fill=mix(th["ground"], th["sky"][-1],
                                              .5 * (1 - i / 10)))
        # road surface with depth shading
        for i in range(16):
            za, zb = i / 16, (i + 1) / 16
            self.poly(self.quad(sc, za, zb + 0.002, -1, 1),
                      mix(th["road"][0], th["road"][1], 1 - za), T)
        # street-light pools on the road
        if th["lamps_on"]:
            for z in (0.06, 0.22, 0.42, 0.68):
                for side in (-1, 1):
                    x, y, s = self.proj(sc, z, side * 0.78)
                    self.ov(x, y, 70 * s, tags=T, ry=16 * s,
                            fill=mix(th["road"][1], AMBER, th["pool"]))
        # edges and lane markings
        self.poly(self.quad(sc, 0, 1, -1, -0.985), th["edge_l"], T)
        self.poly(self.quad(sc, 0, 1, 0.985, 1), th["edge_r"], T)
        n = sc["n"]
        for k in range(1, n):
            u = -1 + 2 * k / n
            z = 0.0
            while z < 1:
                self.poly(self.quad(sc, z, min(z + 0.05, 1), u - 0.012,
                                    u + 0.012), th["dash"], T)
                z += 0.11
        # lamp posts
        for z in (0.06, 0.22, 0.42, 0.68):
            for side in (-1, 1):
                bx, by, s = self.proj(sc, z, side * 1.18)
                hgt = 170 * s
                self.ln([bx, by, bx, by - hgt], th["pole"], max(1, 4 * s), T)
                ax = bx - side * 26 * s
                self.ln([bx, by - hgt, ax, by - hgt], th["pole"],
                        max(1, 3 * s), T)
                if th["lamps_on"]:
                    for g in range(3, 0, -1):
                        self.ov(ax, by - hgt + 2 * s, (3 + g * 5) * s,
                                fill=mix(sky_mid, AMBER, .12 * (4 - g)),
                                tags=T)
                    self.ov(ax, by - hgt + 2 * s, 3 * s, fill="#fff3d0",
                            tags=T)
                else:
                    self.ov(ax, by - hgt + 2 * s, 3 * s, fill="#9aa3b2",
                            tags=T)
        # speed-limit sign
        if sc["limit"]:
            bx, by, s = self.proj(sc, 0.16, 1.42)
            r = 26 * s
            self.ln([bx, by, bx, by - 110 * s], th["pole"], max(1, 4 * s), T)
            self.ov(bx, by - 110 * s, r + 2 * s, fill="#ef4444", tags=T)
            self.ov(bx, by - 110 * s, r * 0.78, fill="#f8fafc", tags=T)
            self.cv.create_text(*self.P(bx, by - 110 * s),
                                text=str(sc["limit"]), fill="#0b0d12",
                                font=self.F(max(6, round(20 * s)), True),
                                tags=T)

    # ---------- cars ----------
    def car_items(self, colour, tag):
        T = (tag, "car")
        items = {
            "shadow": self.cv.create_oval(0, 0, 1, 1, fill="#040507",
                                          width=0, tags=T),
            "glowL": self.cv.create_oval(0, 0, 1, 1, fill="#2a0d10", width=0,
                                         tags=T),
            "glowR": self.cv.create_oval(0, 0, 1, 1, fill="#2a0d10", width=0,
                                         tags=T),
            "body": self.cv.create_polygon(0, 0, 1, 1, 1, 0, smooth=True,
                                           fill=colour, width=0, tags=T),
            "roof": self.cv.create_polygon(0, 0, 1, 1, 1, 0, smooth=True,
                                           fill=mix(colour, "#000000", .38),
                                           width=0, tags=T),
            "win": self.cv.create_polygon(0, 0, 1, 1, 1, 0, smooth=True,
                                          fill="#0b0e15", width=0, tags=T),
            "tl": self.cv.create_polygon(0, 0, 1, 1, 1, 0, smooth=True,
                                         fill=RED, width=0, tags=T),
            "tr": self.cv.create_polygon(0, 0, 1, 1, 1, 0, smooth=True,
                                         fill=RED, width=0, tags=T),
        }
        return items

    def place_car(self, sc, car):
        n = sc["n"]
        u = -1 + (2 * car["lane"] + 1) / n
        x, yb, s = self.proj(sc, car["z"], u + car["wob"])
        w = sc["bh"] * 2 / n * 0.56 * s
        h = w * 0.56
        S = self.S
        it = car["items"]
        c = self.cv.coords
        c(it["shadow"], *self.P(x - w * .55, yb - h * .12, x + w * .55,
                                yb + h * .14))
        c(it["body"], *[v * S for v in rr_points(x - w / 2, yb - h, w, h,
                                                 w * .16)])
        c(it["roof"], *[v * S for v in rr_points(x - w * .34, yb - h - w * .2,
                                                 w * .68, w * .28, w * .1)])
        c(it["win"], *[v * S for v in rr_points(x - w * .28, yb - h - w * .15,
                                                w * .56, w * .17, w * .06)])
        c(it["tl"], *[v * S for v in rr_points(x - w * .46, yb - h * .74,
                                               w * .2, h * .2, h * .06)])
        c(it["tr"], *[v * S for v in rr_points(x + w * .26, yb - h * .74,
                                               w * .2, h * .2, h * .06)])
        gr = w * .2
        c(it["glowL"], *self.P(x - w * .36 - gr, yb - h * .64 - gr * .7,
                               x - w * .36 + gr, yb - h * .64 + gr * .7))
        c(it["glowR"], *self.P(x + w * .36 - gr, yb - h * .64 - gr * .7,
                               x + w * .36 + gr, yb - h * .64 + gr * .7))

    def set_cars(self, sc, target, speed, brake):
        """Keep `target` cars on the road, moving at `speed`."""
        n = sc["n"]
        while len(self.cars) > target:
            car = self.cars.pop()
            for item in car["items"].values():
                self.cv.delete(item)
        while len(self.cars) < target:
            lane = len(self.cars) % n
            same = [c["z"] for c in self.cars if c["lane"] == lane]
            z = random.uniform(0, 0.95)
            for _ in range(20):
                if all(abs(z - q) > 0.07 for q in same):
                    break
                z = random.uniform(0, 0.95)
            car = {"lane": lane, "z": z, "wob": random.uniform(-.04, .04),
                   "factor": random.uniform(.85, 1.15),
                   "items": self.car_items(random.choice(CAR_COLOURS),
                                           sc["tag"] + "car")}
            self.cars.append(car)
        for car in self.cars:
            car["speed"] = speed * car["factor"]
        glow = mix("#0e1016", RED, 0.25 + 0.35 * brake)
        light = mix("#7f1d1d", "#ff4d4d", 0.4 + 0.6 * brake)
        self.cv.itemconfig("car", state="normal")
        for car in self.cars:
            self.cv.itemconfig(car["items"]["glowL"], fill=glow)
            self.cv.itemconfig(car["items"]["glowR"], fill=glow)
            self.cv.itemconfig(car["items"]["tl"], fill=light)
            self.cv.itemconfig(car["items"]["tr"], fill=light)

    def move_cars(self, sc):
        for car in self.cars:
            car["z"] += car["speed"]
            if car["z"] > 1.0:
                car["z"] = -0.04
            self.place_car(sc, car)

    # ============ splash ============
    def splash(self):
        T = "splash"
        self.scene = self.make_scene(0, W, 0, H, 470, 3, T)
        self.scene["bh"] = 720
        self.draw_scene(self.scene)
        self.set_cars(self.scene, 9, 0.006, 0.4)
        M = ("splash", "hud")
        self.rr(W / 2 - 280, 96, 560, 300, 26, fill=mix(BG, "#000000", .2),
                outline=BORDER, tags=M)
        self.logo(W / 2 - 30, 124, 60, M)
        self.gtext(W / 2, 222, APP_NAME, 46, True, [TEXT, ACCENT, VIOLET], M,
                   "center")
        self.tx(W / 2, 262, "Smart City Traffic Predictor", 15, False, MUTED,
                "center", M)
        self.caps(W / 2, 296, "A machine learning project by", M, "center",
                  FAINT)
        self.type_name(0)
        self.bar_segs = self.gline(W / 2 - 200, W / 2 + 200, 358, GRAD, 4, M,
                                   60)
        bgl = self.ln([W / 2 - 200, 358, W / 2 + 200, 358], CARD_2, 4, M)
        self.cv.tag_lower(bgl, self.bar_segs[0])
        for s in self.bar_segs:
            self.cv.itemconfig(s, state="hidden")
        self.status = self.tx(W / 2, 376, "", 10.5, False, MUTED, "center", M)
        self.bar_frac = 0.0
        self.run_steps([("Loading 200,000+ city traffic records",
                         self.step_load),
                        ("Engineering cyclic time & day features", None),
                        ("Training KNN  ·  k = 7, distance-weighted",
                         self.step_train),
                        ("Reading road types, lanes and speed limits",
                         self.step_roads),
                        ("Opening the camera feeds", None)], 0)

    def type_name(self, i):
        self.cv.delete("splashname")
        if i:
            self.gtext(W / 2, 322, AUTHOR[:i] + ("|" if i < len(AUTHOR)
                                                 else ""), 22, True, GRAD,
                       ("splash", "hud", "splashname"), "center")
        if i < len(AUTHOR):
            self.after(70, self.type_name, i + 1)

    def run_steps(self, steps, i):
        msg, fn = steps[i]
        self.cv.itemconfig(self.status, text=msg + "…")

        def work():
            try:
                if fn:
                    fn()
            except Exception as exc:
                messagebox.showerror("Something went wrong", str(exc))
                self.destroy()
                return
            start, end = self.bar_frac, (i + 1) / len(steps)

            def bar(t):
                self.bar_frac = start + (end - start) * t
                k = int(len(self.bar_segs) * self.bar_frac)
                for j, s in enumerate(self.bar_segs):
                    self.cv.itemconfig(s, state="normal" if j < k else "hidden")

            nxt = ((lambda: self.run_steps(steps, i + 1)) if i + 1 < len(steps)
                   else (lambda: self.after(500, self.start_dashboard)))
            self.animate("bar", 26, bar, nxt)

        self.after(260, work)

    # ============ data ============
    def step_load(self):
        self.raw = pd.read_csv(self.csv_path)
        missing = {"timestamp", "road_id", "vehicle_count"} - set(self.raw)
        if missing:
            raise ValueError("The CSV is missing these columns: "
                             + ", ".join(sorted(missing)))

    def step_train(self):
        self.r = train_model(self.raw)
        print(f"Model trained  |  R² {self.r['r2']:.4f}  "
              f"MAE {self.r['mae']:.2f}  RMSE {self.r['rmse']:.2f}")

    def step_roads(self):
        df = self.r["df"]
        agg = {"vehicle_count": "mean"}
        for col, how in (("road_type", "first"), ("lanes", "max"),
                         ("speed_limit", "max"), ("city_zone", "first"),
                         ("latitude", "mean"), ("longitude", "mean")):
            if col in df:
                agg[col] = how
        info = df.groupby("road_id").agg(agg)
        info["road_type"] = info.get("road_type", "Road")
        info["lanes"] = info.get("lanes", 2)
        info["speed_limit"] = info.get("speed_limit", 0)
        info["city_zone"] = info.get("city_zone", "")
        if "latitude" not in info:
            rnd = np.random.default_rng(3)
            info["latitude"] = rnd.uniform(0, 1, len(info))
            info["longitude"] = rnd.uniform(0, 1, len(info))
        self.info = info
        self.roads = list(info.index)
        self.types = [t for t in ("Highway", "Arterial", "Collector",
                                  "Local Street")
                      if t in set(info["road_type"])]

        counts = df.groupby("road_id")["vehicle_count"]
        self.thr = {r: [counts.get_group(r).quantile(q)
                        for q in (.35, .65, .88)] for r in self.roads}
        self.hourly = df.groupby(["road_id", "day_of_week", "hour"])[
            "vehicle_count"].mean()
        self.hourly_speed = (df.groupby(["road_id", "day_of_week", "hour"])[
                                 "average_speed"].mean() if "average_speed" in df else None)
        self.cache, self.now_cache, self.rec_cache = {}, {}, {}

        self.road = info["vehicle_count"].idxmax()
        self.day = dt.datetime.now().weekday()
        self.slot = 34

    def curves(self, road):
        if road not in self.cache:
            t = np.tile(np.arange(SLOTS) / 4, 7)
            d = np.repeat(np.arange(7), SLOTS)
            self.cache[road] = self.r["model"].predict(
                make_features(t, d, road)).reshape(7, SLOTS)
        return self.cache[road]

    def city_now(self):
        key = (self.day, self.slot)
        if key not in self.now_cache:
            self.now_cache[key] = self.r["model"].predict(make_features(
                self.slot / 4, self.day, self.roads))
        return self.now_cache[key]

    def recorded(self, road, d, which="count"):
        key = (road, d, which)
        if key not in self.rec_cache:
            src = self.hourly if which == "count" else self.hourly_speed
            try:
                hr = src.loc[(road, d)]
                hx = np.append(hr.index.values, hr.index.values[0] + 24)
                hy = np.append(hr.values, hr.values[0])
                self.rec_cache[key] = np.interp(np.arange(SLOTS) / 4, hx, hy)
            except (KeyError, AttributeError):
                self.rec_cache[key] = None
        return self.rec_cache[key]

    def level(self, road, v):
        for k, t in enumerate(self.thr[road]):
            if v < t:
                return LEVELS[k]
        return LEVELS[-1]

    def visible_roads(self):
        if self.ftype is None:
            return self.roads
        return [r for r in self.roads
                if self.info.at[r, "road_type"] == self.ftype]

    # ============ dashboard build ============
    def start_dashboard(self):
        for car in self.cars:
            for item in car["items"].values():
                self.cv.delete(item)
        self.cars = []
        self.scene = None
        self.cv.delete("splash")
        self.build_header()
        self.build_controls()
        self.build_camera()
        self.build_accuracy()
        self.build_radar()
        self.build_chart()
        self.build_footer()
        self.bind_events()
        self.slide_in(["hdr", "c0", "c1", "c2", "c3", "c4", "ftr"],
                      self.on_ready)

    def slide_in(self, tags, done, dist=30, frames=20, stagger=3):
        off = {t: dist for t in tags}
        for t in tags:
            self.cv.move(t, 0, dist * self.S)
        total = frames + stagger * (len(tags) - 1)

        def step(i=1):
            for k, t in enumerate(tags):
                local = min(max((i - k * stagger) / frames, 0), 1)
                new = dist * (1 - ease(local))
                self.cv.move(t, 0, (new - off[t]) * self.S)
                off[t] = new
            if i < total:
                self.after(16, step, i + 1)
            else:
                done()
        step()

    def build_header(self):
        T = "hdr"
        self.logo(24, 22, 50, T)
        self.gtext(88, 38, APP_NAME, 26, True, [TEXT, ACCENT, VIOLET], T)
        tw = self.measure(APP_NAME, 26, True)
        self.tx(96 + tw, 41, "Smart City Traffic Predictor", 13, True, MUTED,
                "w", T)
        self.tx(89, 64, f"Live lane-level forecasts for {len(self.roads)} "
                        f"roads across {self.info['city_zone'].nunique()} city zones"
                        "  ·  powered by KNN regression", 11.5, False, FAINT, "w", T)

        name_w = max(self.measure(AUTHOR, 14, True),
                     self.measure("CRAFTED BY", 9, True))
        gh_w = self.measure("GitHub", 11, True) + 58
        pw = 12 + 36 + 12 + name_w + 18 + gh_w
        px = W - 24 - pw
        G = (T, "github", "click")
        badge = self.rr(px, 22, pw, 52, 26, fill=CARD, outline=BORDER, tags=G)
        for i in range(36):
            self.arc(px + 32, 48, 18, i * 10, 10.6,
                     ramp(i / 35, GRAD + [ACCENT]), 3, G)
        self.ov(px + 32, 48, 14, fill=CARD_2, tags=G)
        self.gtext(px + 32, 48, INITIALS, 12, True, [ACCENT, PINK], G,
                   "center")
        self.tx(px + 62, 31, "CRAFTED BY", 9, True, FAINT, "nw", G)
        self.gtext(px + 62, 55, AUTHOR, 14, True, [TEXT, ACCENT, VIOLET], G)
        gx = px + pw - gh_w
        self.ln([gx, 32, gx, 64], BORDER, 1, G)
        gh_bg = self.rr(gx + 8, 33, gh_w - 16, 30, 15, fill=CARD_2, tags=G)
        self.github_logo(gx + 26, 48, 8, G)
        gh_txt = self.tx(gx + 39, 48, "GitHub", 11, True, TEXT, "w", G)
        self.tx(gx + gh_w - 16, 44, "↗", 9, True, MUTED, "e", G)

        def hover(on):
            self.cv.itemconfig(badge, outline=ACCENT if on else BORDER)
            self.cv.itemconfig(gh_bg, fill=HOVER if on else CARD_2)
            self.cv.itemconfig(gh_txt, fill=ACCENT if on else TEXT)
            self.cv.delete("ghtip")
            if on:
                tip = GITHUB_URL.replace("https://", "")
                tw = self.measure(tip, 10, True) + 22
                self.rr(W - 24 - tw, 80, tw, 22, 8, fill=TIP_BG,
                        outline=BORDER, tags="ghtip")
                self.tx(W - 24 - tw / 2, 91, tip, 10, True, TEXT, "center",
                        "ghtip")
        self.cv.tag_bind("github", "<Button-1>", lambda e: self.open_github())
        self.cv.tag_bind("github", "<Enter>", lambda e: hover(True))
        self.cv.tag_bind("github", "<Leave>", lambda e: hover(False))

        label = f"{self.r['n_rows']:,} records  ·  " \
                f"{max(0.0, self.r['r2']) * 100:.0f}% accuracy"
        cw = self.measure(label, 10.5, True) + 46
        sx = px - cw - 12
        self.rr(sx, 32, cw, 32, 16, fill=CARD, outline=BORDER, tags=T)
        self.ov(sx + 18, 48, 4, fill=GREEN, tags=(T, "onlinedot"))
        self.tx(sx + 30, 48, label, 10.5, True, TEXT, "w", T)

    def build_controls(self):
        T = "c0"
        self.card(24, 96, 380, 380, T, "Choose a road")

        # road-type filter
        x = 48
        self.type_chips = {}
        for t in [None] + self.types:
            label = "All" if t is None else ("Local" if t == "Local Street"
                                             else t)
            w = self.measure(label, 10, True) + 22
            tag = f"ft_{label}"
            bg = self.rr(x, 134, w, 24, 12, fill=CARD_2, tags=(T, tag,
                                                               "click"))
            dot = None
            txt = self.tx(x + w / 2, 146, label, 10, True, MUTED, "center",
                          (T, tag, "click"))
            self.type_chips[t] = (bg, txt)
            self.cv.tag_bind(tag, "<Button-1>",
                             lambda e, t=t: self.set_filter(t))
            x += w + 6

        # road stepper
        self.rr(48, 168, 332, 50, 25, fill=CARD_2, outline=BORDER,
                tags=(T, "rname", "click"))
        for side, x in ((-1, 72), (1, 356)):
            tag = f"rstep{side}"
            bg = self.ov(x, 193, 16, fill=CARD, outline=BORDER,
                         tags=(T, tag, "click"))
            self.tx(x, 191, "‹" if side < 0 else "›", 20, True, TEXT,
                    "center", (T, tag, "click"))
            self.cv.tag_bind(tag, "<Button-1>",
                             lambda e, s=side: self.step_road(s))
            self.cv.tag_bind(tag, "<Enter>", lambda e, b=bg:
            self.cv.itemconfig(b, fill=HOVER))
            self.cv.tag_bind(tag, "<Leave>", lambda e, b=bg:
            self.cv.itemconfig(b, fill=CARD))
        self.road_txt = self.tx(214, 186, "", 15, True, TEXT, "center",
                                (T, "rname", "click"))
        self.road_sub = self.tx(214, 204, "", 9.5, False, MUTED, "center",
                                (T, "rname", "click"))
        self.cv.tag_bind("rname", "<Button-1>", lambda e: self.open_picker())

        # day chips
        self.caps(48, 240, "Day", T)
        cw = (332 - 6 * 5) / 7
        self.day_chips = []
        for d in range(7):
            x = 48 + d * (cw + 5)
            tag = f"day{d}"
            bg = self.rr(x, 252, cw, 34, 9, fill=CARD_2,
                         tags=(T, tag, "click"))
            t = self.tx(x + cw / 2, 269, DAY_ORDER[d][:3], 11, True, MUTED,
                        "center", (T, tag, "click"))
            self.day_chips.append((bg, t))
            self.cv.tag_bind(tag, "<Button-1>", lambda e, d=d: self.set_day(d))

        # time
        self.caps(48, 306, "Time", T)
        bw = 74
        bg = self.rr(380 - bw, 316, bw, 30, 15, fill=CARD_2, outline=BORDER,
                     tags=(T, "nowbtn", "click"))
        self.ov(380 - bw + 18, 331, 3.5, fill=GREEN, tags=(T, "nowbtn",
                                                           "click"))
        self.tx(380 - bw / 2 + 6, 331, "Now", 11.5, True, TEXT, "center",
                (T, "nowbtn", "click"))
        self.cv.tag_bind("nowbtn", "<Button-1>", lambda e: self.go_now())
        self.slider_segs = self.gline(SX0, SX1, SY, [CYAN, ACCENT, VIOLET,
                                                     PINK], 6, T, 64)
        self.slider_cols = [self.cv.itemcget(s, "fill")
                            for s in self.slider_segs]
        for slot, lab in ((0, "12 AM"), (24, "6 AM"), (48, "12 PM"),
                          (72, "6 PM"), (95, "12 AM")):
            anchor = "nw" if slot == 0 else "ne" if slot == 95 else "n"
            self.tx(self.slider_x(slot), SY + 16, lab, 9, False, FAINT,
                    anchor, T)
        self.tx(214, 450, "drag · ← → time · ↑ ↓ day · PgUp/PgDn road", 9,
                False, FAINT, "center", T)
        for side, x, sym in ((-1, 48, "−15 min"), (1, 140, "+15 min")):
            tag = f"nudge{side}"
            w = 84
            bgi = self.rr(x, 404, w, 30, 15, fill=CARD_2, outline=BORDER,
                          tags=(T, tag, "click"))
            self.tx(x + w / 2, 419, sym, 11, True, TEXT, "center",
                    (T, tag, "click"))
            self.cv.tag_bind(tag, "<Button-1>", lambda e, s=side: self.nudge(s))
            self.cv.tag_bind(tag, "<Enter>", lambda e, b=bgi:
            self.cv.itemconfig(b, fill=HOVER))
            self.cv.tag_bind(tag, "<Leave>", lambda e, b=bgi:
            self.cv.itemconfig(b, fill=CARD_2))

    def build_camera(self):
        T = "c1"
        self.card(420, 96, 836, 380, T)
        # the live road scene is drawn in on_ready / set_road (tag "cam")
        self.rr(420, 401, 836, 75, 18, fill=CARD, outline=BORDER,
                tags=(T, "mask"))
        self.cv.create_rectangle(*self.P(421, 401, 1255, 420), fill=CARD,
                                 width=0, tags=(T, "mask"))
        self.ln([VX0, 401, VX1, 401], BORDER, 1, (T, "mask"))
        labels = ["Per lane", "Typical speed", "Day peak", "City rank now"]
        self.stat_v, self.stat_s = [], []
        cw = (VX1 - VX0) / 4
        for i, lab in enumerate(labels):
            x = VX0 + i * cw + 14
            self.caps(x, 416, lab, (T, "mask"), fill=FAINT)
            self.stat_v.append(self.tx(x, 438, "", 15, True, TEXT, "w",
                                       (T, "mask")))
            self.stat_s.append(self.tx(x, 458, "", 9.5, False, MUTED, "w",
                                       (T, "mask")))
            if i:
                self.ln([VX0 + i * cw, 412, VX0 + i * cw, 466], BORDER, 1,
                        (T, "mask"))

    def build_accuracy(self):
        T = "c2"
        self.card(24, 492, 380, 304, T, "Model accuracy")
        self.pct = max(0.0, self.r["r2"]) * 100
        cx, cy, r = 102, 600, 50
        n = 80
        self.acc_segs = []
        for i in range(n):
            self.arc(cx, cy, r, 90 - i * 4.5, -4.9, CARD_2, 11, T)
        for i in range(n):
            self.acc_segs.append(self.arc(cx, cy, r, 90 - i * 4.5, -4.9,
                                          ramp(i / (n - 1), [CYAN] + GRAD),
                                          11, T))
            self.cv.itemconfig(self.acc_segs[-1], state="hidden")
        self.acc_txt = self.tx(cx, cy - 5, "0%", 20, True, TEXT, "center", T)
        self.tx(cx, cy + 16, "R² score", 9.5, False, MUTED, "center", T)

        grade, col = (("Excellent fit", GREEN) if self.pct >= 85 else
                      ("Good fit", ACCENT) if self.pct >= 70 else
                      ("Fair fit", YELLOW) if self.pct >= 50 else
                      ("Weak fit", RED))
        self.rr(172, 548, self.measure(grade, 11.5, True) + 30, 24, 12,
                fill=mix(CARD, col, .15), tags=T)
        self.ov(185, 560, 3.5, fill=col, tags=T)
        self.tx(194, 560, grade, 11.5, True, col, "w", T)
        self.tx(172, 582, f"Tested on {self.r['n_test']:,} records from the "
                          "latest 20% of the data, which the model never saw.", 10,
                False, MUTED, "nw", T, width=210)

        self.ln([48, 668, 380, 668], BORDER, 1, T)
        self.gtext(48, 696, f"±{self.r['mae']:.0f}", 26, True, [TEXT, ACCENT],
                   T)
        mw = self.measure(f"±{self.r['mae']:.0f}", 26, True)
        self.tx(58 + mw, 687, "vehicles", 11.5, True, MUTED, "w", T)
        self.tx(58 + mw, 705, "typical error", 10, False, FAINT, "w", T)
        bw = self.measure("Full report  →", 11, True) + 28
        bg = self.rr(380 - bw, 680, bw, 32, 16, fill=mix(CARD, ACCENT, .14),
                     outline=mix(CARD, ACCENT, .4), tags=(T, "report",
                                                          "click"))
        self.tx(380 - bw / 2, 696, "Full report  →", 11, True, ACCENT,
                "center", (T, "report", "click"))
        self.cv.tag_bind("report", "<Button-1>", lambda e: self.open_report())
        self.cv.tag_bind("report", "<Enter>", lambda e: self.cv.itemconfig(
            bg, fill=mix(CARD, ACCENT, .26)))
        self.cv.tag_bind("report", "<Leave>", lambda e: self.cv.itemconfig(
            bg, fill=mix(CARD, ACCENT, .14)))
        x = 48
        for label, col in (("k = 7 neighbours", ACCENT),
                           ("distance-weighted", VIOLET),
                           (f"{self.r['n_train']:,} samples", PINK)):
            w = self.measure(label, 9.5, True) + 22
            self.rr(x, 740, w, 26, 13, fill=mix(CARD, col, .12),
                    outline=mix(CARD, col, .35), tags=T)
            self.tx(x + w / 2, 753, label, 9.5, True, mix(TEXT, col, .35),
                    "center", T)
            x += w + 6

    def build_radar(self):
        T = "c3"
        self.card(420, 492, 400, 304, T, "City radar")
        self.tx(796, 516, "click a dot", 9, False, FAINT, "e", T)
        cx, cy = (RX0 + RX1) / 2, (RY0 + RY1) / 2
        rx, ry = (RX1 - RX0) / 2, (RY1 - RY0) / 2
        self.radar_c = (cx, cy, rx, ry)
        for k in range(1, 5):
            self.ov(cx, cy, rx * k / 4, outline=mix(CARD, CYAN, .14), width=1,
                    tags=T, ry=ry * k / 4)
        self.ln([RX0, cy, RX1, cy], mix(CARD, CYAN, .1), 1, T)
        self.ln([cx, RY0, cx, RY1], mix(CARD, CYAN, .1), 1, T)
        lat, lon = self.info["latitude"], self.info["longitude"]
        la0, la1, lo0, lo1 = lat.min(), lat.max(), lon.min(), lon.max()
        self.pos = {}
        for r in self.roads:
            x = RX0 + 18 + (RX1 - RX0 - 36) * (lon[r] - lo0) / max(lo1 - lo0,
                                                                   1e-9)
            y = RY1 - 14 - (RY1 - RY0 - 28) * (lat[r] - la0) / max(la1 - la0,
                                                                   1e-9)
            self.pos[r] = (x, y)
        self.sweep_items = [self.ln([cx, cy, cx, cy], CARD, 2, T)
                            for _ in range(10)]
        self.radar_dots = {}
        for r in self.roads:
            x, y = self.pos[r]
            rad = {2: 3.2, 3: 4.2, 4: 5.4}.get(int(self.info.at[r, "lanes"]),
                                               3.8)
            halo = self.ov(x, y, rad + 3, fill=CARD, tags=(T, "dot",
                                                           f"dot={r}",
                                                           "click"))
            core = self.ov(x, y, rad, fill=FAINT, tags=(T, "dot", f"dot={r}",
                                                        "click"))
            self.radar_dots[r] = (halo, core)
        self.tx(RX0 + 4, RY1 + 4, "dot size = lanes  ·  colour = predicted traffic", 8.5, False, FAINT,
                "nw", T)

    def build_chart(self):
        T = "c4"
        self.card(836, 492, 420, 304, T, "Hourly forecast")
        self.chart_sub = self.tx(860, 538, "", 13, True, TEXT, "w", T)

    def build_footer(self):
        T = "ftr"
        x = 26
        yr = f"© {dt.date.today().year} "
        self.tx(x, 810, yr, 9.5, False, FAINT, "w", T)
        x += self.measure(yr, 9.5) + 2
        self.gtext(x, 810, AUTHOR, 9.5, True, GRAD, T)
        x += self.measure(AUTHOR, 9.5, True) + 6
        self.tx(x, 810, f"·  {APP_NAME}  ·  KNN regression (k = 7)  ·", 9.5,
                False, FAINT, "w", T)
        x += self.measure(f"·  {APP_NAME}  ·  KNN regression (k = 7)  · ",
                          9.5) + 4
        link = GITHUB_URL.replace("https://", "")
        self.tx(x, 810, link + " ↗", 9.5, True, ACCENT, "w",
                (T, "ghlink", "click"))
        self.cv.tag_bind("ghlink", "<Button-1>", lambda e: self.open_github())
        self.tx(1254, 810, "Per lane = predicted total ÷ lanes  ·  "
                           "speed = recorded average",
                9.5, False, FAINT, "e", T)

    # ============ live layer ============
    def on_ready(self):
        self.ready = True
        self.build_road_scene()
        self.animate("acc", 50, self.draw_acc)
        self.refresh(big=True)

    def draw_acc(self, t):
        k = int(len(self.acc_segs) * self.pct / 100 * t)
        for j, s in enumerate(self.acc_segs):
            self.cv.itemconfig(s, state="normal" if j < k else "hidden")
        self.cv.itemconfig(self.acc_txt, text=f"{self.pct * t:.0f}%")

    def build_road_scene(self):
        for car in self.cars:
            for item in car["items"].values():
                self.cv.delete(item)
        self.cars = []
        self.cv.delete("cam")
        lanes = int(self.info.at[self.road, "lanes"])
        limit = int(self.info.at[self.road, "speed_limit"] or 0) or None
        self.phase = phase_for(self.slot)
        self.scene = self.make_scene(VX0, VX1, VY0, VY1, HY, lanes, "cam",
                                     limit, self.phase)
        self.draw_scene(self.scene)
        # camera frame corners
        for (x, y, dx, dy) in ((VX0 + 8, VY0 + 8, 1, 1),
                               (VX1 - 8, VY0 + 8, -1, 1),
                               (VX0 + 8, VY1 - 8, 1, -1),
                               (VX1 - 8, VY1 - 8, -1, -1)):
            self.ln([x, y + dy * 18, x, y, x + dx * 18, y],
                    mix(BG, TEXT, .55), 2, "cam", capstyle="butt")
        # lane labels
        n = lanes
        for k in range(n):
            u = -1 + (2 * k + 1) / n
            x, y, s = self.proj(self.scene, 0.035, u)
            self.tx(x, y - 2, f"LANE {k + 1}", 8.5, True,
                    THEMES[self.phase]["label"], "s", ("cam", "lanelab"))
        self.cv.tag_lower("cam", "mask")
        self.cv.tag_raise("cam", self.cv.find_withtag("c1")[1])

    def refresh(self, big=False):
        if phase_for(self.slot) != getattr(self, "phase", None):
            self.build_road_scene()
        r, d, s = self.road, self.day, self.slot
        info = self.info.loc[r]
        curve = self.curves(r)[d]
        v = float(curve[s])
        name, col, headline = self.level(r, v)
        lanes = int(info["lanes"])

        # controls
        for t, (bg, txt) in self.type_chips.items():
            on = t == self.ftype
            self.cv.itemconfig(bg, fill=ACCENT if on else CARD_2)
            self.cv.itemconfig(txt, fill=INK if on else MUTED)
        vis = self.visible_roads()
        idx = vis.index(r) + 1 if r in vis else 0
        self.cv.itemconfig(self.road_txt, text=r)
        self.cv.itemconfig(self.road_sub, text=self.fit(
            f"{info['road_type']}  ·  {lanes} lanes  ·  {idx} of {len(vis)}"
            "  ·  click to search", 9.5, False, 240))
        for k, (bg, t) in enumerate(self.day_chips):
            on = k == d
            self.cv.itemconfig(bg, fill=ACCENT if on else CARD_2)
            self.cv.itemconfig(t, fill=INK if on else MUTED)
        self.cv.delete("timetxt")
        self.gtext(48, 334, slot_text(s), 30, True, [TEXT, ACCENT, VIOLET],
                   ("c0", "timetxt"))
        self.draw_slider()

        # camera HUD
        self.cv.delete("hud")
        H_ = ("hud",)
        box = mix("#05060a", "#000000", .2)
        tcol = TYPE_COL.get(info["road_type"], ACCENT)
        lw = max(self.measure(r, 22, True) + 40, 290)
        self.rr(VX0 + 14, VY0 + 14, lw, 82, 12, fill=box, outline=BORDER,
                tags=H_)
        blink = RED
        self.ov(VX0 + 30, VY0 + 30, 4, fill=blink, tags=H_ + ("recdot",))
        th = THEMES[self.phase]
        self.tx(VX0 + 40, VY0 + 30, f"REC  ·  CAM {self.roads.index(r) + 1:02d}"
                                    f"  ·  {DAY_ORDER[d][:3].upper()} {slot_text(s)}  ·  "
                                    f"{th['icon']} {th['name']}", 8.5, True, MUTED, "w", H_)
        self.gtext(VX0 + 26, VY0 + 56, r, 22, True, [TEXT, mix(TEXT, tcol,
                                                               .6)], H_)
        sub = f"{info['road_type']}  ·  {lanes} lanes  ·  " \
              f"{int(info['speed_limit'])} km/h  ·  {info['city_zone']}"
        self.tx(VX0 + 26, VY0 + 80, self.fit(sub, 10, False, lw - 24), 10,
                False, MUTED, "w", H_)

        num = f"{v:,.0f}"
        rw = max(self.measure(num, 34, True), 170) + 40
        self.rr(VX1 - 14 - rw, VY0 + 14, rw, 100, 12, fill=box,
                outline=BORDER, tags=H_)
        self.caps(VX1 - 28, VY0 + 30, "Predicted this hour", H_, "e", FAINT)
        self.hud_num = (VX1 - 28, VY0 + 60)
        pill = f"{name} traffic"
        pw = self.measure(pill, 10.5, True) + 30
        self.rr(VX1 - 28 - pw, VY0 + 82, pw, 22, 11, fill=col, tags=H_)
        self.ov(VX1 - 28 - pw + 12, VY0 + 93, 3.5, fill=INK, tags=H_)
        self.tx(VX1 - 28 - pw + 20, VY0 + 93, pill, 10.5, True, INK, "w", H_)

        start = self.shown

        def count(t):
            self.shown = start + (v - start) * t
            self.cv.delete("hudnum")
            self.gtext(*self.hud_num, f"{self.shown:,.0f}", 34, True,
                       [TEXT, mix(TEXT, col, .7)], ("hud", "hudnum"), "e")
        self.animate("count", 26 if big else 14, count)

        # cars: density from the prediction, speed from recorded speed
        f = min(v / max(self.thr[r][2] * 1.15, 1), 1)
        spd = self.recorded(r, d, "speed")
        speed_kmh = float(spd[s]) if spd is not None else 40 * (1.2 - f)
        target = int(round(lanes * (1.2 + 4.3 * f)))
        anim = 0.0016 + 0.0105 * min(speed_kmh / 90, 1)
        self.set_cars(self.scene, target, anim,
                      f * THEMES[self.phase]["brake"])

        # stats strip
        peak = int(np.argmax(curve))
        now = self.city_now()
        order = list(np.argsort(-now))
        rank = order.index(self.roads.index(r)) + 1
        vals = [(f"≈ {v / lanes:,.0f}", f"vehicles in each of {lanes} lanes"),
                (f"{speed_kmh:.0f} km/h", f"recorded avg  ·  limit "
                                          f"{int(info['speed_limit'])}"),
                (slot_text(peak), f"{curve[peak]:,.0f} vehicles"),
                (f"#{rank} of {len(self.roads)}", "busiest roads right now")]
        for i, (a, b) in enumerate(vals):
            self.cv.itemconfig(self.stat_v[i], text=a)
            self.cv.itemconfig(self.stat_s[i], text=b)

        self.refresh_radar(now)
        self.draw_chart()
        self.cv.tag_raise("mask")
        self.cv.tag_raise("hud")

    def refresh_radar(self, now):
        self.cv.delete("radarsel")
        for k, r in enumerate(self.roads):
            halo, core = self.radar_dots[r]
            col = self.level(r, now[k])[1]
            dim = self.ftype is not None and \
                  self.info.at[r, "road_type"] != self.ftype
            self.cv.itemconfig(core, fill=mix(CARD, col, .25 if dim else 1))
            self.cv.itemconfig(halo, fill=mix(CARD, col, .05 if dim else .22))
        x, y = self.pos[self.road]
        T = ("c3", "radarsel")
        self.ln([RX0, y, RX1, y], mix(CARD, ACCENT, .35), 1, T, dash=(2, 3))
        self.ln([x, RY0, x, RY1], mix(CARD, ACCENT, .35), 1, T, dash=(2, 3))
        self.ov(x, y, 11, outline=ACCENT, width=2, tags=T)
        self.bubble(x, y - 12, self.road, T, RX0, RX1)
        self.cv.tag_raise("dot")
        self.cv.tag_raise("radarsel")

    def draw_slider(self):
        frac = self.slot / (SLOTS - 1)
        k = int(round(len(self.slider_segs) * frac))
        for i, s in enumerate(self.slider_segs):
            self.cv.itemconfig(s, fill=self.slider_cols[i] if i < k else CARD_2)
        self.cv.delete("slider")
        x = self.slider_x(self.slot)
        col = self.slider_cols[max(0, k - 1)]
        self.glow_dot(x, SY, 10, col, ("slider", "c0"), layers=4, spread=1.2)
        self.ov(x, SY, 6.5, fill=TEXT, tags=("slider", "c0"))

    def slider_x(self, slot):
        return SX0 + (SX1 - SX0) * slot / (SLOTS - 1)

    # ---------- hourly chart ----------
    def px(self, slot):
        return PX0 + (PX1 - PX0) * slot / (SLOTS - 1)

    def py(self, v):
        return PY1 - (PY1 - PY0) * min(max(v, 0), self.ymax) / self.ymax

    def draw_chart(self):
        r, d, s = self.road, self.day, self.slot
        curve = self.curves(r)[d]
        rec = self.recorded(r, d)
        self.ymax, ystep = nice_ceil(max(curve.max(), rec.max()
        if rec is not None else 0))
        self.chart_curve = curve
        self.cv.itemconfig(self.chart_sub, text=self.fit(
            f"{r}  ·  {DAY_ORDER[d]}", 13, True, 360))
        self.cv.delete("chart")
        T = ("c4", "chart")
        self.ln([1050, 538, 1066, 538], ACCENT, 2.5, T)
        self.tx(1071, 538, "Predicted", 9.5, False, MUTED, "w", T)
        self.ln([1134, 538, 1150, 538], MUTED, 1.4, T, dash=(3, 3))
        self.tx(1155, 538, "Recorded", 9.5, False, MUTED, "w", T)
        v = 0
        while v <= self.ymax + 1e-9:
            y = self.py(v)
            self.ln([PX0, y, PX1, y], BORDER if v else FAINT, 1, T)
            self.tx(PX0 - 8, y, f"{v:,.0f}", 9, False, FAINT, "e", T)
            v += ystep
        for h in range(0, 24, 4):
            self.tx(self.px(h * 4), PY1 + 8, hour_text(h), 9, False, FAINT,
                    "n", T)
        xs = [self.px(i) for i in range(SLOTS)]
        ys = [self.py(q) for q in curve]
        for b in range(8):
            off = b * (PY1 - PY0) / 8 * 0.55
            pts = [PX0, PY1] + [c for x, y in zip(xs, ys)
                                for c in (x, min(y + off, PY1))] + [PX1, PY1]
            self.poly(pts, mix(CARD, ACCENT, 0.22 - 0.022 * b), T)
        if rec is not None:
            self.ln([c for x, q in zip(xs, rec) for c in (x, self.py(q))],
                    MUTED, 1.3, T, dash=(3, 3))
        line = [c for p in zip(xs, ys) for c in p]
        self.ln(line, mix(CARD, ACCENT, .2), 8, T)
        self.ln(line, mix(ACCENT, "#ffffff", .15), 2.2, T)
        x, y = self.px(s), self.py(curve[s])
        col = self.level(r, curve[s])[1]
        self.ln([x, PY0, x, PY1], mix(CARD, col, .4), 1, T, dash=(2, 3))
        self.glow_dot(x, y, 6, col, T)
        self.ov(x, y, 2.4, fill=TEXT, tags=T)
        self.bubble(x, y - 10, f"{slot_text(s)}  ·  {curve[s]:,.0f}", T,
                    PX0, PX1, col)

    # ============ animation loop ============
    def tick(self):
        self.frame += 1
        if self.scene is not None:
            self.move_cars(self.scene)
        if self.ready:
            # radar sweep
            cx, cy, rx, ry = self.radar_c
            self.sweep = (self.sweep + 2.4) % 360
            for k, item in enumerate(self.sweep_items):
                a = math.radians(self.sweep - k * 3.2)
                self.cv.coords(item, *self.P(cx, cy, cx + rx * math.cos(a),
                                             cy - ry * math.sin(a)))
                self.cv.itemconfig(item, fill=mix(CARD, CYAN,
                                                  0.55 * (1 - k / 10) ** 1.5))
            on = (self.frame // 15) % 2 == 0
            self.cv.itemconfig("recdot", fill=RED if on else mix(BG, RED, .3))
            self.cv.itemconfig("onlinedot",
                               fill=GREEN if (self.frame // 24) % 2 else
                               mix(CARD, GREEN, .4))
        self.after(33, self.tick)

    # ============ interaction ============
    def bind_events(self):
        self.cv.bind("<Button-1>", self.on_press)
        self.cv.bind("<B1-Motion>", self.on_drag)
        self.cv.bind("<ButtonRelease-1>",
                     lambda e: setattr(self, "drag", None))
        self.cv.bind("<Motion>", self.on_motion)
        self.cv.bind("<Leave>", lambda e: self.cv.delete("hover"))
        self.cv.tag_bind("dot", "<Button-1>", self.on_dot)
        self.bind("<Left>", lambda e: self.nudge(-1))
        self.bind("<Right>", lambda e: self.nudge(1))
        self.bind("<Up>", lambda e: self.set_day((self.day - 1) % 7))
        self.bind("<Down>", lambda e: self.set_day((self.day + 1) % 7))
        self.bind("<Prior>", lambda e: self.step_road(-1))
        self.bind("<Next>", lambda e: self.step_road(1))

    def xy(self, e):
        return e.x / self.S, e.y / self.S

    def tags_here(self):
        cur = self.cv.find_withtag("current")
        return self.cv.gettags(cur[0]) if cur else ()

    def on_dot(self, e):
        for t in self.tags_here():
            if t.startswith("dot="):
                self.set_road(t[4:])
                return

    def in_slider(self, x, y):
        return SX0 - 12 <= x <= SX1 + 12 and SY - 16 <= y <= SY + 16

    def in_plot(self, x, y):
        return PX0 - 4 <= x <= PX1 + 4 and PY0 - 8 <= y <= PY1 + 4

    def on_press(self, e):
        if self.picker is not None and "rname" not in self.tags_here():
            self.close_picker()
        if not self.ready:
            return
        x, y = self.xy(e)
        if self.in_slider(x, y):
            self.drag = "slider"
            self.on_drag(e)
        elif self.in_plot(x, y):
            self.drag = "plot"
            self.on_drag(e)

    def on_drag(self, e):
        x, _ = self.xy(e)
        if self.drag == "slider":
            ratio = (x - SX0) / (SX1 - SX0)
            self.set_slot(round(min(max(ratio, 0), 1) * (SLOTS - 1)))
        elif self.drag == "plot":
            self.set_slot(round((min(max(x, PX0), PX1) - PX0) /
                                (PX1 - PX0) * (SLOTS - 1)))

    def on_motion(self, e):
        if not self.ready:
            return
        x, y = self.xy(e)
        self.cv.delete("hover")
        tags = self.tags_here()
        hand = "click" in tags or self.in_slider(x, y) or self.in_plot(x, y)
        road = next((t[4:] for t in tags if t.startswith("dot=")), None)
        if road:
            now = self.city_now()
            v = now[self.roads.index(road)]
            name, col, _ = self.level(road, v)
            i = self.info.loc[road]
            dx, dy = self.pos[road]
            self.bubble(dx, dy - 10, f"{road}  ·  {int(i['lanes'])} lanes  ·  "
                                     f"{v:,.0f}", "hover", RX0 - 10, RX1 + 10, col)
        elif self.in_plot(x, y):
            s = int(round((min(max(x, PX0), PX1) - PX0) / (PX1 - PX0)
                          * (SLOTS - 1)))
            if s != self.slot:
                c = self.chart_curve
                hx, hy = self.px(s), self.py(c[s])
                self.ln([hx, PY0, hx, PY1], FAINT, 1, "hover", dash=(2, 3))
                self.ov(hx, hy, 4.5, fill=TEXT, outline=CARD, width=2,
                        tags="hover")
                self.bubble(hx, hy - 8, f"{slot_text(s)}  ·  {c[s]:,.0f}",
                            "hover", PX0, PX1,
                            self.level(self.road, c[s])[1])
        self.cv.tag_raise("hover")
        self.cv.config(cursor="hand2" if hand else "")

    def set_day(self, d):
        if self.ready and d != self.day:
            self.day = d
            self.refresh()

    def set_slot(self, s):
        s = int(min(max(s, 0), SLOTS - 1))
        if self.ready and s != self.slot:
            self.slot = s
            self.refresh()

    def nudge(self, step):
        self.set_slot((self.slot + step) % SLOTS)

    def set_road(self, road):
        if not self.ready or road == self.road:
            return
        self.close_picker()
        old_lanes = int(self.info.at[self.road, "lanes"])
        old_limit = int(self.info.at[self.road, "speed_limit"])
        self.road = road
        if int(self.info.at[road, "lanes"]) != old_lanes or \
                int(self.info.at[road, "speed_limit"]) != old_limit:
            self.build_road_scene()
        self.refresh(big=True)

    def step_road(self, step):
        vis = self.visible_roads()
        i = vis.index(self.road) if self.road in vis else -1
        self.set_road(vis[(i + step) % len(vis)])

    def set_filter(self, t):
        self.ftype = t
        vis = self.visible_roads()
        if self.road not in vis:
            self.set_road(vis[0])
        else:
            self.refresh()

    def go_now(self):
        now = dt.datetime.now()
        self.day = now.weekday()
        self.slot = (now.hour * 60 + now.minute) // 15
        self.refresh()

    # ---------- road search ----------
    def close_picker(self):
        if self.picker is not None:
            self.picker.destroy()
            self.picker = None

    def open_picker(self):
        if self.picker is not None:
            self.close_picker()
            return
        S = self.S
        top = tk.Toplevel(self)
        top.overrideredirect(True)
        top.configure(bg=BORDER)
        top.geometry(f"{int(332 * S)}x{int(320 * S)}+"
                     f"{self.winfo_rootx() + int(48 * S)}+"
                     f"{self.winfo_rooty() + int(224 * S)}")
        self.picker = top
        inner = tk.Frame(top, bg=CARD)
        inner.pack(fill="both", expand=True, padx=1, pady=1)
        tk.Label(inner, text="SEARCH ROADS  ·  id, type or zone",
                 font=self.F(9, True), fg=FAINT, bg=CARD).pack(
            anchor="w", padx=12, pady=(10, 4))
        var = tk.StringVar()
        entry = tk.Entry(inner, textvariable=var, bg=CARD_2, fg=TEXT,
                         insertbackground=TEXT, relief="flat",
                         font=self.F(12), highlightthickness=1,
                         highlightbackground=BORDER, highlightcolor=ACCENT)
        entry.pack(fill="x", padx=10, ipady=int(5 * S))
        lb = tk.Listbox(inner, bg=CARD, fg=TEXT, selectbackground=ACCENT,
                        selectforeground=INK, relief="flat",
                        highlightthickness=0, borderwidth=0,
                        activestyle="none", font=self.F(11))
        lb.pack(fill="both", expand=True, padx=6, pady=8)
        items = []

        def fill(*_):
            q = var.get().strip().lower()
            items[:] = []
            lb.delete(0, "end")
            for r in self.visible_roads():
                i = self.info.loc[r]
                line = f"{r}   ·   {i['road_type']}  ·  {int(i['lanes'])} " \
                       f"lanes  ·  {i['city_zone']}"
                if q in line.lower():
                    items.append(r)
                    lb.insert("end", "  " + line + ("   ✓" if r == self.road
                                                    else ""))
            if self.road in items:
                lb.see(items.index(self.road))

        def choose(_=None):
            sel = lb.curselection()
            if sel:
                self.set_road(items[sel[0]])
            elif items:
                self.set_road(items[0])
            self.close_picker()

        var.trace_add("write", fill)
        lb.bind("<ButtonRelease-1>", choose)
        lb.bind("<Return>", choose)
        entry.bind("<Return>", choose)
        entry.bind("<Down>", lambda e: (lb.focus_set(), lb.selection_set(0)))
        top.bind("<Escape>", lambda e: self.close_picker())
        fill()
        entry.focus_force()

    # ============ report ============
    def open_report(self):
        import matplotlib
        matplotlib.use("TkAgg")
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

        S = self.S
        win = tk.Toplevel(self)
        win.title(f"{APP_NAME} model report  ·  by {AUTHOR}")
        win.configure(bg=BG)
        win.geometry(f"{int(1100 * S)}x{int(640 * S)}")
        head = tk.Frame(win, bg=BG)
        head.pack(fill="x", padx=int(28 * S), pady=(int(22 * S), 4))
        tk.Label(head, text="Model report", font=self.F(22, True), fg=TEXT,
                 bg=BG).pack(anchor="w")
        tk.Label(head, text="Tested on the latest 20% of the data, which the "
                            f"model never saw in training  ·  by {AUTHOR}",
                 font=self.F(12), fg=MUTED, bg=BG).pack(anchor="w")
        tiles = tk.Frame(win, bg=BG)
        tiles.pack(fill="x", padx=int(28 * S), pady=int(12 * S))
        for title, value, note, col in (
                ("Accuracy (R²)", f"{self.pct:.1f}%",
                 f"R² = {self.r['r2']:.4f}", ACCENT),
                ("Mean absolute error", f"{self.r['mae']:.2f}", "vehicles",
                 VIOLET),
                ("Root mean squared error", f"{self.r['rmse']:.2f}",
                 "vehicles", PINK),
                ("Records", f"{self.r['n_rows']:,}",
                 f"{self.r['n_train']:,} train  ·  {self.r['n_test']:,} test",
                 CYAN)):
            t = tk.Frame(tiles, bg=CARD, highlightbackground=BORDER,
                         highlightthickness=1)
            t.pack(side="left", fill="x", expand=True, padx=(0, int(10 * S)))
            tk.Frame(t, bg=col, height=3).pack(fill="x")
            tk.Label(t, text=title.upper(), font=self.F(9, True), fg=FAINT,
                     bg=CARD).pack(anchor="w", padx=14, pady=(10, 0))
            tk.Label(t, text=value, font=self.F(24, True), fg=TEXT,
                     bg=CARD).pack(anchor="w", padx=14)
            tk.Label(t, text=note, font=self.F(10), fg=MUTED,
                     bg=CARD).pack(anchor="w", padx=14, pady=(0, 12))

        y_test, y_pred = self.r["y_test"], self.r["y_pred"]
        fig = Figure(figsize=(11, 3.9), dpi=100, facecolor=BG)
        a1, a2 = fig.add_subplot(1, 2, 1), fig.add_subplot(1, 2, 2)
        fig.subplots_adjust(left=0.07, right=0.98, top=0.9, bottom=0.14,
                            wspace=0.18)
        a1.scatter(y_test, y_pred, s=9, alpha=0.45, color=ACCENT,
                   linewidths=0)
        lo = min(y_test.min(), y_pred.min())
        hi = max(y_test.max(), y_pred.max())
        a1.plot([lo, hi], [lo, hi], ls="--", color=RED, lw=1,
                label="Perfect prediction")
        a1.set_title(f"Actual vs predicted vehicle count  (R² = "
                     f"{self.r['r2']:.3f})", color=TEXT, fontsize=10,
                     loc="left")
        a1.set_xlabel("Actual vehicle count", color=MUTED, fontsize=9)
        a1.set_ylabel("Predicted vehicle count", color=MUTED, fontsize=9)
        a1.legend(frameon=False, fontsize=8, labelcolor=MUTED,
                  loc="upper left")
        df = self.r["df"]
        city = df.groupby("hour")["vehicle_count"].mean()
        one = df[df["road_id"] == self.road].groupby("hour")[
            "vehicle_count"].mean()
        a2.plot(city.index, city.values, color=MUTED, lw=1.5, marker="o",
                ms=3, label="All roads")
        a2.plot(one.index, one.values, color=ACCENT, lw=2, marker="o",
                ms=3.5, label=self.road)
        a2.set_title("Average traffic by hour", color=TEXT, fontsize=10,
                     loc="left")
        a2.set_xlabel("Hour of day", color=MUTED, fontsize=9)
        a2.set_ylabel("Average vehicle count", color=MUTED, fontsize=9)
        a2.set_xticks(range(0, 24, 2))
        a2.legend(frameon=False, fontsize=8, labelcolor=MUTED, ncol=2,
                  loc="upper left")
        for a in (a1, a2):
            a.set_facecolor(CARD)
            a.tick_params(colors=MUTED, labelsize=8, length=0)
            a.grid(color=BORDER, lw=0.6)
            for sp in a.spines.values():
                sp.set_visible(False)
        c = FigureCanvasTkAgg(fig, master=win)
        c.get_tk_widget().configure(bg=BG, highlightthickness=0)
        c.get_tk_widget().pack(fill="both", expand=True, padx=int(20 * S),
                               pady=(0, int(20 * S)))
        c.draw()


# ==============================================================
#   START-UP
# ==============================================================

def find_csv():
    for folder in (Path(__file__).parent, Path(os.getcwd())):
        path = folder / CSV_NAME
        if path.exists():
            return str(path)
    tmp = tk.Tk()
    tmp.withdraw()
    path = filedialog.askopenfilename(
        title=f"Select {CSV_NAME}",
        filetypes=[("CSV files", "*.csv"), ("All files", "*.*")])
    tmp.destroy()
    return path or None


def main():
    try:  # crisp text on high-resolution Windows screens
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass
    path = find_csv()
    if not path:
        sys.exit("No dataset selected.")
    LaneVision(path).mainloop()


if __name__ == "__main__":
    main()
