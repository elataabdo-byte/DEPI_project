"""Visual theme for the AI-Powered Predictive Maintenance Streamlit app."""

import base64
import functools
import html
import os
import streamlit as st

# Every profile uses ONE colour family (a monochrome scale built from a single base colour).
# "generic" keeps the original lavender; each dataset type gets its own colour.
import colorsys

LAV = {
    "white": "#F9F6FF", "mist": "#F5F0FF", "pale": "#E6D9FF", "light": "#D8BFFF", "pastel": "#C4A1FF",
    "soft": "#B57EDC", "muted": "#9673C9", "classic": "#8B72BE", "deep": "#7851A9", "dark": "#563477", "night": "#39244F",
}

PROFILE_BASE = {            # dashboard colour per dataset type
    "iot": "#A5D6A7",       # hydroponics / IoT  -> soft green
    "metro": "#8C583A",     # metro              -> red
    "pump": "#BBDEFB",      # water pump         -> calm blue
}


def _h2rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def _rgb2h(r, g, b):
    return "#%02X%02X%02X" % (max(0, min(255, round(r))), max(0, min(255, round(g))), max(0, min(255, round(b))))


def _hls(hex_color):
    r, g, b = (v / 255 for v in _h2rgb(hex_color))
    h, l, s = colorsys.rgb_to_hls(r, g, b)
    return h, l, s


def _from_hls(h, l, s):
    r, g, b = colorsys.hls_to_rgb(h % 1, max(0, min(1, l)), max(0, min(1, s)))
    return _rgb2h(r * 255, g * 255, b * 255)


def mix(c1, c2, t):
    """t=0 -> c1, t=1 -> c2."""
    a, b = _h2rgb(c1), _h2rgb(c2)
    return _rgb2h(*(x + (y - x) * t for x, y in zip(a, b)))


_LAV_L = {k: _hls(v)[1] for k, v in LAV.items()}


def make_scale(base):
    """Same 11 named steps as the lavender scale (same lightness), but in the hue of `base`."""
    h, _l, s = _hls(base)
    s = max(.35, min(.80, s))
    out = {}
    for name, light in _LAV_L.items():
        sat = s * (.6 if light < .4 else .85 if light < .6 else 1)
        out[name] = _from_hls(h, light, sat)
    out["base"] = base.upper()
    return out


SCALES = {"generic": dict(LAV, base=LAV["pastel"])}
SCALES.update({k: make_scale(v) for k, v in PROFILE_BASE.items()})
SCALES["metro"].update({
    "white": "#FBF7F2",
    "mist": "#F4ECE2",
    "pale": "#E3D3C1",
    "light": "#D2BA9E",
    "pastel": "#B8936E",
    "soft": "#9E744F",
    "muted": "#6E5849",
    "classic": "#7C5236",
    "deep": "#5A3A26",
    "dark": "#3E271A",
    "night": "#2B1B12",
})


# ---------------------------------------------------------------------------
# Chart palettes: one per dashboard, tuned for the card colour of each mode.
# Healthy = calm tone of the dashboard, Warning = amber, Critical = coral/red,
# so every status stays readable on top of the glass cards (no washed-out whites).
# ---------------------------------------------------------------------------
CHART_COLORS = {
    "iot": {"light": {"Healthy": "#4E8F63", "Warning": "#C9A24A", "Critical": "#C25B5B"},
            "dark": {"Healthy": "#8FD3A1", "Warning": "#F0C36B", "Critical": "#F28B82"}},
    "pump": {"light": {"Healthy": "#4F86B5", "Warning": "#D9A441", "Critical": "#C4506B"},
             "dark": {"Healthy": "#8DC1EA", "Warning": "#F2C879", "Critical": "#FF8FA3"}},
    "metro": {"light": {"Healthy": "#8A6A4F", "Warning": "#D49A3A", "Critical": "#B23A2E"},
              "dark": {"Healthy": "#D9B891", "Warning": "#F0B24A", "Critical": "#F2735F"}},
}
CHART_SEQ = {   # ONE hue per dashboard: light -> strong. Stronger colour = further from normal
    "iot": {"light": [[0, "#E6F2E8"], [0.25, "#BFE0C4"], [0.5, "#86C193"], [0.75, "#3E8E5A"], [1, "#14532D"]],
           "dark": [[0, "#4F7A57"], [0.25, "#6FA27D"], [0.5, "#9AD0A8"], [0.75, "#C8EBD0"], [1, "#F1FBF3"]]},
    "pump": {"light": [[0, "#E4EEF8"], [0.25, "#BBD7EE"], [0.5, "#7FB0DC"], [0.75, "#3F78B5"], [1, "#12385F"]],
            "dark": [[0, "#3C6A99"], [0.25, "#5C8FC0"], [0.5, "#8DC1EA"], [0.75, "#BFE0F8"], [1, "#F0F8FF"]]},
    "metro": {"light": [[0, "#F3EBE0"], [0.25, "#E0CDB3"], [0.5, "#C49A6C"], [0.75, "#8C5A34"], [1, "#4A2A16"]],
             "dark": [[0, "#6B4A34"], [0.25, "#98704B"], [0.5, "#C79A6B"], [0.75, "#E6C79F"], [1, "#FBF1E3"]]},
}


def _scale_of(profile):
    return SCALES.get(profile, SCALES["generic"])


def _make_pal(S):
    return {
        "light": {"bg": S["white"], "card": S["mist"], "text": S["night"], "muted": S["night"], "muted_old": S["deep"], "border": S["pale"],
                  "panel": rgba(S["white"], .94), "side": S["mist"], "on": S["white"], "shade": _rgb_str(S["night"])},
        "dark": {"bg": S["night"], "card": S["dark"], "text": S["white"], "muted": S["white"], "muted_old": S["light"], "border": S["deep"],
                 "panel": rgba(S["night"], .94), "side": S["dark"], "on": S["white"], "shade": _rgb_str(S["night"])},
    }


def _rgb_str(hex_color):
    return ",".join(str(v) for v in _h2rgb(hex_color))


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


PALS = {p: _make_pal(S) for p, S in SCALES.items()}
PAL = PALS["generic"]     # kept for backwards compatibility


def pal(profile="generic"):
    return PALS.get(profile, PALS["generic"])


def _status_of(S):
    # healthy / warning / critical, all shades of the profile colour (darker = more severe on light, brighter = more severe on dark)
    return {"light": {"ok": S["pastel"], "warn": S["classic"], "bad": S["dark"]},
            "dark": {"ok": S["classic"], "warn": S["pastel"], "bad": S["white"]}}


STATUS_BY_PROFILE = {p: _status_of(S) for p, S in SCALES.items()}
STATUS_BY_MODE = STATUS_BY_PROFILE["generic"]
STATUS = STATUS_BY_MODE["light"]
IOT_STATUS_COLORS = {
    "light": {"ok": "#F7F7F2", "warn": "#E8DDC7", "bad": "#E8C4C4"},
    "dark": {"ok": "#F7F7F2", "warn": "#E8DDC7", "bad": "#E8C4C4"},
}

def _accents_of(p, S):
    if p == "generic":
        return {"dark": (LAV["pastel"], LAV["light"]), "light": (LAV["deep"], LAV["soft"])}
    return {"dark": (S["base"], mix(S["base"], "#FFFFFF", .40)), "light": (S["deep"], S["soft"])}


THEMES = {p: _accents_of(p, S) for p, S in SCALES.items()}
ACCENT = {key: value["dark"][0] for key, value in THEMES.items()}
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "static")

def status(mode, profile="generic"):
    if profile == "iot":
        return {
            "ok": "#344A3A",    # Sage (Healthy)
            "warn": "#414B32",  # Olive Dark (Warning)
            "bad": "#214E4A",   # Deep Teal (Critical)
        }
    return STATUS_BY_PROFILE.get(profile, STATUS_BY_PROFILE["generic"]).get(mode, STATUS_BY_PROFILE["generic"]["light"])


def colorway(mode, profile="generic"):
    if profile in CHART_COLORS:
        c = CHART_COLORS[profile][mode if mode in ("light", "dark") else "light"]
        return [c["Healthy"], c["Warning"], c["Critical"], "#7FB3D5", "#B39DDB", "#90A4AE"]
    S = _scale_of(profile)
    first = S["base"] if profile in PROFILE_BASE else S["pastel"]
    return ([S["deep"], S["soft"], S["dark"], S["muted"], S["pastel"], S["night"]] if mode == "light"
            else [first, S["light"], S["muted"], S["soft"], S["pale"], S["classic"]])

def scale(mode, kind="seq", profile="generic"):
    if profile in CHART_SEQ:
        return CHART_SEQ[profile][mode if mode in ("light", "dark") else "light"]
    S = _scale_of(profile)
    if kind == "div":
        return ([[0, S["night"]], [.5, S["mist"]], [1, S["soft"]]] if mode == "light"
                else [[0, S["light"]], [.5, S["dark"]], [1, S["soft"]]])
    return ([[0, S["pale"]], [.5, S["soft"]], [1, S["night"]]] if mode == "light"
            else [[0, S["muted"]], [.5, S["pastel"]], [1, S["white"]]])


def accents(profile, mode):
    profile = profile if profile in THEMES else "generic"
    mode = mode if mode in ("light", "dark") else "light"
    return THEMES[profile][mode]


def find_asset(profile):
    """Return a local asset path if present; it still needs proper Streamlit serving."""
    profile = profile if profile in THEMES else "generic"
    for ext in ("mp4", "webm", "jpg", "jpeg", "png", "webp"):
        filename = f"{profile}.{ext}"
        filepath = os.path.join(STATIC_DIR, filename)
        if os.path.isfile(filepath):
            return f"app/static/{filename}", ext in ("mp4", "webm")
    return None


def resolve_mode(choice: str) -> str:
    if choice == "Light":
        return "light"
    if choice == "Dark":
        return "dark"
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except Exception:
        return "light"


ICONS = {
    "windows": '<rect x="3" y="4" width="18" height="6" rx="1.5"/><rect x="3" y="14" width="18" height="6" rx="1.5"/>',
    "ok": '<circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.5"/>',
    "alert": '<path d="M12 3l9.5 17h-19z"/><path d="M12 10v4.5"/><circle cx="12" cy="17.3" r=".6"/>',
    "health": '<path d="M3 12h4l2.5-6 4 12 2.5-6H21"/>',
    "gear": '<circle cx="12" cy="12" r="3"/><path d="M12 2.5v3M12 18.5v3M2.5 12h3M18.5 12h3M5.3 5.3l2.1 2.1M16.6 16.6l2.1 2.1M18.7 5.3l-2.1 2.1M7.4 16.6l-2.1 2.1"/>',
    "train": '<rect x="5" y="3" width="14" height="14" rx="3"/><path d="M5 11h14M9 21l2-4M15 21l-2-4"/><circle cx="9" cy="14" r=".7"/><circle cx="15" cy="14" r=".7"/>',
    "drop": '<path d="M12 3s6 6.5 6 11a6 6 0 0 1-12 0c0-4.5 6-11 6-11z"/>',
    "leaf": '<path d="M5 19c0-8 5-13 15-14 0 10-5 15-13 15"/><path d="M5 19l8-8"/>',
    "ai": '<rect x="6" y="6" width="12" height="12" rx="2.5"/><path d="M9 2.5v3M15 2.5v3M9 18.5v3M15 18.5v3M2.5 9h3M2.5 15h3M18.5 9h3M18.5 15h3"/><path d="M9.5 14.5l2.5-5 2.5 5M10.4 13h3.2"/>',
}
HERO_ICON = {"metro": ("train", "bob"), "pump": ("drop", "bob"), "iot": ("leaf", "bob"), "generic": ("gear", "spin")}


def _svg(path, cls="", size=28):
    return (f'<svg class="ic {html.escape(str(cls), quote=True)}" width="{int(size)}" height="{int(size)}" '
            'viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" '
            'stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">' + path + '</svg>')


def icon(name, cls="", size=28):
    return _svg(ICONS.get(name, ICONS["gear"]), cls, size)


def background(profile: str) -> str:
    """CSS-only background. Local media is intentionally not embedded until it is served safely."""
    profile = profile if profile in THEMES else "generic"
    return f'<div class="bgwrap" aria-hidden="true"><div class="bg {profile}"><div class="bg-scene"></div><div class="bg-accent"></div></div></div>'


SURFACE = {p: {m: {k: PALS[p][m][k] for k in ("bg", "card", "side", "border")} for m in ("light", "dark")} for p in THEMES}


@functools.lru_cache(maxsize=8)
def _photo_uri(profile: str):
    """Dashboard background picture (static/bg/<profile>_scene.jpg, or a drawn <profile>_scene.svg as fallback)."""
    for ext, mime in (("jpg", "image/jpeg"), ("svg", "image/svg+xml")):
        path = os.path.join(STATIC_DIR, "bg", f"{profile}_scene.{ext}")
        if os.path.isfile(path):
            with open(path, "rb") as fh:
                return f"data:{mime};base64," + base64.b64encode(fh.read()).decode("ascii")
    return None


def _data_uri(svg: str) -> str:
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _scene_svg(profile: str, c1: str, c2: str) -> str:
    """Light, static SVG illustration for each dataset (drawn once, no JS, ~2-3 KB)."""
    w, h = 1600, 900
    parts = []
    if profile == "metro":      # rails, speed lines and signal dots
        for i in range(9):
            y = 520 + i * 42
            parts.append(f'<path d="M0 {y} L{w} {y - 120 - i * 6}" stroke="{c1}" stroke-opacity="{0.10 + i * .012:.3f}" stroke-width="2"/>')
        for i in range(26):
            x = i * 66
            parts.append(f'<path d="M{x} 900 L{x + 140} 520" stroke="{c2}" stroke-opacity=".10" stroke-width="5"/>')
        for i in range(7):
            y = 120 + i * 58
            parts.append(f'<path d="M{80 + i * 40} {y} h{240 + i * 30}" stroke="{c1}" stroke-opacity=".13" stroke-width="3" stroke-linecap="round"/>')
        for x, y in ((1280, 150), (1380, 230), (1180, 260)):
            parts.append(f'<circle cx="{x}" cy="{y}" r="9" fill="{c1}" fill-opacity=".30"/><circle cx="{x}" cy="{y}" r="26" fill="none" stroke="{c1}" stroke-opacity=".18" stroke-width="2"/>')
    elif profile == "pump":     # flowing waves, ripples and pipe
        for i in range(7):
            y = 560 + i * 48
            parts.append(f'<path d="M0 {y} C 250 {y - 70}, 450 {y + 70}, 700 {y} S 1150 {y - 70}, 1400 {y} S 1600 {y + 40}, 1600 {y}" fill="none" stroke="{c1}" stroke-opacity="{0.09 + i * .012:.3f}" stroke-width="3"/>')
        for r in (40, 80, 120, 170):
            parts.append(f'<circle cx="1330" cy="190" r="{r}" fill="none" stroke="{c2}" stroke-opacity="{0.20 - r * .0009:.3f}" stroke-width="2"/>')
        parts.append(f'<path d="M80 150 H520 V260 H860" fill="none" stroke="{c1}" stroke-opacity=".14" stroke-width="16" stroke-linecap="round" stroke-linejoin="round"/>')
        for x, y in ((250, 330), (300, 380), (210, 410), (900, 120)):
            parts.append(f'<path d="M{x} {y} q 12 -22 24 0 a 14 14 0 1 1 -24 0z" fill="{c2}" fill-opacity=".16"/>')
    elif profile == "iot":      # connected nodes, leaves and a sensor trace
        nodes = [(140, 140), (360, 260), (610, 130), (860, 270), (1110, 150), (1380, 250), (1500, 120), (260, 520), (980, 560), (1290, 640)]
        links = [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5), (5, 6), (1, 7), (3, 8), (5, 9), (8, 9)]
        for a, b in links:
            parts.append(f'<line x1="{nodes[a][0]}" y1="{nodes[a][1]}" x2="{nodes[b][0]}" y2="{nodes[b][1]}" stroke="{c1}" stroke-opacity=".16" stroke-width="2"/>')
        for x, y in nodes:
            parts.append(f'<circle cx="{x}" cy="{y}" r="8" fill="{c1}" fill-opacity=".30"/><circle cx="{x}" cy="{y}" r="20" fill="none" stroke="{c2}" stroke-opacity=".20" stroke-width="2"/>')
        parts.append(f'<path d="M0 760 C 120 700 200 820 320 760 S 520 700 640 770 S 860 820 980 750 S 1200 700 1320 770 S 1500 810 1600 740" fill="none" stroke="{c1}" stroke-opacity=".20" stroke-width="3"/>')
        for x, y, rot in ((1180, 700, -30), (1260, 790, 20), (130, 650, 25), (210, 760, -15)):
            parts.append(f'<g transform="translate({x} {y}) rotate({rot})"><path d="M0 0 C 30 -40 80 -40 100 -10 C 70 20 30 30 0 0z" fill="{c2}" fill-opacity=".17"/></g>')
    else:                       # generic: purple waveform grid
        for i in range(10):
            parts.append(f'<line x1="0" y1="{90 * i + 60}" x2="{w}" y2="{90 * i + 60}" stroke="{c1}" stroke-opacity=".06"/>')
        for i in range(18):
            parts.append(f'<line x1="{90 * i + 40}" y1="0" x2="{90 * i + 40}" y2="{h}" stroke="{c1}" stroke-opacity=".05"/>')
        for k, y in enumerate((220, 520, 760)):
            parts.append(f'<path d="M0 {y} q 60 -80 120 0 t 120 0 t 120 0 t 120 0 t 120 0 t 120 0 t 120 0 t 120 0 t 120 0 t 120 0 t 120 0 t 120 0 t 120 0 t 120 0" fill="none" stroke="{c2 if k % 2 else c1}" stroke-opacity=".16" stroke-width="3"/>')
        for x, y in ((1260, 140), (1420, 300), (300, 640)):
            parts.append(f'<circle cx="{x}" cy="{y}" r="70" fill="{c1}" fill-opacity=".06"/>')
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid slice">'
            + "".join(parts) + '</svg>')


_RICH_CSS = r"""
<style>
.stApp{background:var(--bg)!important}
.bgwrap{position:fixed;inset:0;z-index:0;overflow:hidden;pointer-events:none}
.bgwrap .bg-scene{background:
  radial-gradient(ellipse 60% 50% at 92% 6%,color-mix(in srgb,var(--accent) 24%,transparent),transparent 70%),
  radial-gradient(ellipse 55% 55% at 4% 96%,color-mix(in srgb,var(--accent2) 22%,transparent),transparent 70%),
  radial-gradient(ellipse 40% 35% at 50% 50%,color-mix(in srgb,var(--accent) 8%,transparent),transparent 80%)}
.bgwrap .bg-art{position:absolute;inset:-6%;background-image:url("%ART%");background-size:cover;background-position:center;opacity:%ARTOP%;animation:artDrift 34s ease-in-out infinite alternate;will-change:transform}
.bgwrap .blob{position:absolute;border-radius:50%;filter:blur(60px);opacity:.30;will-change:transform}
.bgwrap .blob.b1{width:420px;height:420px;left:-120px;top:12%;background:var(--accent);animation:blobA 22s ease-in-out infinite alternate}
.bgwrap .blob.b2{width:360px;height:360px;right:-100px;bottom:6%;background:var(--accent2);animation:blobB 28s ease-in-out infinite alternate}
.bgwrap .blob.b3{width:260px;height:260px;left:46%;top:-90px;background:var(--accent2);opacity:.20;animation:blobA 30s ease-in-out infinite alternate-reverse}
.bgwrap .pt{position:absolute;display:block;opacity:0;will-change:transform,opacity}
.bg.pump .pt,.bg.iot .pt,.bg.generic .pt{bottom:-30px;width:var(--s);height:var(--s);border-radius:50%;border:2px solid var(--accent);background:color-mix(in srgb,var(--accent2) 22%,transparent);animation:rise var(--d) ease-in infinite;animation-delay:var(--w)}
.bg.generic .pt{border-radius:3px;transform:rotate(45deg)}
.bg.metro .pt{left:-200px;height:3px;width:var(--s);border-radius:3px;background:linear-gradient(90deg,transparent,var(--accent),transparent);animation:streak var(--d) linear infinite;animation-delay:var(--w)}
.gal-gap{height:20px}
.gal-note{margin:-4px 0 6px 4px;font-size:.82rem;line-height:1.5;color:var(--muted)!important}
@keyframes artDrift{to{transform:translate(-1.5%,1%) scale(1.03)}}
@keyframes blobA{to{transform:translate(120px,80px) scale(1.15)}}
@keyframes blobB{to{transform:translate(-140px,-60px) scale(1.12)}}
@keyframes rise{0%{transform:translateY(0) scale(.7);opacity:0}15%{opacity:.5}100%{transform:translateY(-112vh) scale(1.1);opacity:0}}
@keyframes streak{0%{transform:translateX(0);opacity:0}10%{opacity:.6}100%{transform:translateX(130vw);opacity:0}}
[data-testid="stPlotlyChart"]{background:color-mix(in srgb,var(--card) 88%,transparent)!important;box-shadow:0 6px 24px -14px rgba(var(--shade),.4);transition:transform .2s,box-shadow .2s}
[data-testid="stPlotlyChart"]:hover{transform:translateY(-2px);box-shadow:0 12px 30px -14px color-mix(in srgb,var(--accent) 45%,transparent)}
.kpi{box-shadow:0 6px 22px -16px color-mix(in srgb,var(--accent) 60%,transparent);backdrop-filter:blur(6px)}
.banner,[data-testid="stExpander"],[data-testid="stMetric"]{backdrop-filter:blur(6px)}
.section-label{display:flex;align-items:center;gap:12px;margin:34px 0 14px;font-size:1.12rem;font-weight:800;letter-spacing:.1em;color:var(--accent)!important}
.section-label:after{content:"";flex:1;height:1px;background:linear-gradient(90deg,var(--border),transparent)}

/* headings: always readable */
.hero-band .hero .sub,.hero-band .sub,.hero-band .hero-row *{color:#F7F1E9!important}
.hero .sub{font-size:1.02rem!important}
.stPlotlyChart .gtitle,.stPlotlyChart .legendtitletext{fill:var(--text)!important}
.stPlotlyChart .gtitle{font-size:21px!important;font-weight:700!important}
.legend-key{display:flex;flex-wrap:wrap;gap:10px;margin:2px 0 14px}
.legend-key .lk{display:flex;align-items:center;gap:10px;padding:9px 14px;border:1px solid var(--border);border-radius:12px;background:var(--glass);font-size:.82rem;color:var(--text)!important}
.legend-key .sw{flex:none;width:16px;height:16px;border-radius:5px;background:var(--c);border:1px solid color-mix(in srgb,var(--text) 25%,transparent)}
.legend-key b{color:var(--text)!important}.legend-key span.d{color:var(--muted)!important}
.email-card{padding:18px 22px;margin:6px 0 12px;border:1px solid var(--border);border-left:5px solid var(--accent);border-radius:var(--radius-md);background:var(--glass)}
.email-card h3{margin:0 0 4px;font-size:1.15rem;color:var(--text)!important}.email-card p{margin:0;color:var(--muted)!important;font-size:.88rem}
.email-tags{display:flex;flex-wrap:wrap;gap:8px;margin-top:12px}.email-tags span{padding:4px 12px;border-radius:99px;border:1px solid color-mix(in srgb,var(--accent) 40%,var(--border));font-size:.76rem;font-weight:650;color:var(--accent)!important;background:color-mix(in srgb,var(--accent) 8%,transparent)}
.stButton>button[kind="primary"]{background:linear-gradient(120deg,var(--accent),var(--accent2))!important;color:var(--bg)!important;border:0!important}
@media(prefers-reduced-motion:reduce){.bgwrap .blob,.bgwrap .bg-art,.bgwrap .pt{animation:none!important}}
@media(max-width:700px){.bgwrap .blob,.bgwrap .pt{display:none}}
</style>
"""

_DATA_BG_CSS = r"""
<style>
.bgwrap .bg{background:%BGGRAD%!important}
.bgwrap .bg-scene{background:radial-gradient(ellipse 55% 45% at 90% 8%,rgba(255,255,255,%GLOW%),transparent 70%),radial-gradient(ellipse 50% 50% at 5% 95%,rgba(%SHADE%,.30),transparent 70%)!important}
.bg-photo{position:absolute;inset:-3%;background-size:cover;background-position:center;opacity:%PHOTOOP%;mix-blend-mode:%BLEND%;animation:dbDrift 40s ease-in-out infinite alternate}
@keyframes dbDrift{to{transform:translate(-1.5%,1%) scale(1.04)}}
.databg{display:none!important}
.databg{position:absolute;inset:0;width:100%;height:100%}
.databg .grid line{stroke:#fff;stroke-opacity:.07;stroke-width:1}
.databg .trace{fill:none;stroke:#fff;stroke-linecap:round;stroke-linejoin:round;stroke-dasharray:2400;stroke-dashoffset:2400;animation:dbDraw 9s ease-out forwards,dbSway var(--sw) ease-in-out infinite alternate}
.databg .trace.t1{stroke-width:2.6;stroke-opacity:.60;--sw:14s}
.databg .trace.t2{stroke-width:2;stroke-opacity:.38;--sw:19s;animation-delay:.8s,0s}
.databg .trace.t3{stroke-width:1.6;stroke-opacity:.26;--sw:24s;animation-delay:1.6s,0s}
.databg .bar{fill:#fff;fill-opacity:%BAROP%;transform-box:fill-box;transform-origin:center bottom;animation:dbBreath var(--bd) ease-in-out infinite alternate;animation-delay:var(--bw)}
.databg .alert-dot{fill:#fff;fill-opacity:.85}
.databg .alert-ring{fill:none;stroke:#fff;stroke-width:2;transform-box:fill-box;transform-origin:center;animation:dbPulse 3.2s ease-out infinite;animation-delay:var(--pw)}
@keyframes dbDraw{to{stroke-dashoffset:0}}
@keyframes dbSway{from{transform:translateY(-10px)}to{transform:translateY(14px)}}
@keyframes dbBreath{from{transform:scaleY(.82)}to{transform:scaleY(1.06)}}
@keyframes dbPulse{0%{transform:scale(.5);stroke-opacity:.9}100%{transform:scale(3.2);stroke-opacity:0}}
@media(prefers-reduced-motion:reduce){.databg *{animation:none!important;stroke-dashoffset:0!important}}
</style>
"""


def data_background(df, sensors, mode: str, profile: str = "generic") -> str:
    """Animated lavender background drawn from the loaded data: sensor traces, health bars per period, pulses at critical windows."""
    import numpy as np
    w, h, n = 1600, 900, len(df)
    if n < 2:
        return ""
    step = max(1, n // 70)
    d = df.iloc[::step]
    xs = np.linspace(0, w, len(d))

    def norm(v):
        v = np.asarray(v, dtype="float64")
        v = np.nan_to_num(v, nan=float(np.nanmean(v)) if np.isfinite(v).any() else 0.0)
        lo, hi = float(v.min()), float(v.max())
        return (v - lo) / (hi - lo) if hi - lo > 1e-12 else np.full_like(v, .5)

    series = []
    if sensors:
        cor = df[sensors].corrwith(df["anomaly_score"]).abs().fillna(0).sort_values(ascending=False)
        for c in list(cor.index[:2]):
            series.append(norm(d[c].values))
    series.append(norm(d["anomaly_score"].values))
    bands = [(.22, .16), (.42, .15), (.60, .14)]
    paths, base_line = [], None
    for i, s in enumerate(series[:3]):
        c, a = bands[i]
        ys = (c - (s - .5) * a * 2) * h
        if i == 0:
            base_line = ys
        paths.append(f'<path class="trace t{i + 1}" d="M' + " L".join(f"{x:.0f} {y:.0f}" for x, y in zip(xs, ys)) + '"/>')

    # health bars: one per period, height follows the average health of that period
    k = 28
    g = np.array_split(np.arange(n), min(k, n))
    bars = []
    bw = w / len(g)
    for i, idx in enumerate(g):
        health = 1 - float(df["anomaly_score"].iloc[idx].mean())
        bh = 40 + health * 190
        bars.append(f'<rect class="bar" x="{i * bw + bw * .18:.0f}" y="{h - bh:.0f}" width="{bw * .64:.0f}" height="{bh:.0f}" rx="6" style="--bd:{4 + (i * 7) % 5}s;--bw:-{(i * 3) % 7}s"/>')

    # pulses where critical windows happen (position in time = position on the trace)
    crit_pos = np.where(df["status"].values == "Critical")[0]
    dots = []
    if len(crit_pos) and base_line is not None:
        pick = crit_pos[np.linspace(0, len(crit_pos) - 1, min(6, len(crit_pos))).astype(int)]
        for j, p in enumerate(pick):
            x = p / max(n - 1, 1) * w
            y = float(np.interp(x, xs, base_line))
            dots.append(f'<g><circle class="alert-dot" cx="{x:.0f}" cy="{y:.0f}" r="6"/><circle class="alert-ring" cx="{x:.0f}" cy="{y:.0f}" r="10" style="--pw:-{j * .55:.2f}s"/></g>')

    grid = "".join(f'<line x1="0" y1="{y}" x2="{w}" y2="{y}"/>' for y in range(100, h, 100)) + "".join(f'<line x1="{x}" y1="0" x2="{x}" y2="{h}"/>' for x in range(100, w, 100))
    svg = (f'<svg class="databg" viewBox="0 0 {w} {h}" preserveAspectRatio="none" aria-hidden="true"><g class="grid">{grid}</g>'
           + "".join(bars) + "".join(paths) + "".join(dots) + '</svg>')
    S = _scale_of(profile)
    if profile in PROFILE_BASE:
        bh, bl, bs = _hls(S["base"])
        sat = min(bs, .80)
        if mode == "light":
            if profile == "metro":
                c1, c2, c3 = "#F7F1E9", "#EFE5D8", "#E3D5C3"
            elif bl >= .70:      # already a soft colour (green / blue): use it exactly as the middle of the gradient
                c1, c2, c3 = _from_hls(bh, min(bl + .06, .95), sat), S["base"], _from_hls(bh, bl - .08, sat)
            else:              # strong colour (red): softer tints of it so the dashboard stays readable
                c1, c2, c3 = _from_hls(bh, .87, .75), _from_hls(bh, .81, .75), _from_hls(bh, .75, .70)
            grad, glow, shade, barop = f"linear-gradient(160deg,{c1} 0%,{c2} 55%,{c3} 100%)", ".38", _rgb_str(S["dark"]), ".16"
        else:
            d1, d2, d3 = (_from_hls(bh, lv, sat * .6) for lv in (.17, .25, .32))
            grad, glow, shade, barop = f"linear-gradient(160deg,{d1} 0%,{d2} 55%,{d3} 100%)", ".10", _rgb_str(mix(S["night"], "#000000", .45)), ".10"
    elif mode == "light":
        grad, glow, shade, barop = "linear-gradient(160deg,#C9B5EC 0%,#B49AE0 55%,#A486D6 100%)", ".38", "86,52,119", ".16"
    else:
        grad, glow, shade, barop = "linear-gradient(160deg,#2A1840 0%,#38235A 55%,#46296E 100%)", ".10", "20,10,35", ".10"
    css_ = (
    _DATA_BG_CSS.replace("%BGGRAD%", grad)
    .replace("%GLOW%", glow)
    .replace("%SHADE%", shade)
    .replace("%BAROP%", barop)
    .replace("%PHOTOOP%", "0.8" if mode == "light" else "0.45")
    .replace("%BLEND%", "normal")
)
    if mode == "light":
        css_ += f'<style>:root{{--muted:{S["night"]}}}</style>'
    photo = None   # the dashboard picture now sits inside the hero band (see application.py)
    photo_html = f'<div class="bg-photo" style="background-image:url({photo})"></div>' if photo else ""
    return css_ + '<div class="bgwrap" style="z-index:0" aria-hidden="true"><div class="bg dashboard">' + photo_html + '<div class="bg-scene"></div>' + svg + '</div></div>'


_INTRO_CSS = r"""
<style>
[data-testid="stHeader"],[data-testid="stToolbar"],[data-testid="stStatusWidget"],[data-testid="stDecoration"],[data-testid="stSidebar"],[data-testid="collapsedControl"],footer{display:none!important}
[data-testid="stMain"] .block-container{padding:0!important;max-width:100%!important;margin:0!important}
.stApp{background:%NIGHT%!important;overflow:hidden}
.st-key-intro_video{position:fixed;inset:0;z-index:9998;background:%NIGHT%}
.st-key-intro_video [data-testid="stVideo"],.st-key-intro_video .stVideo{border:0!important;border-radius:0!important;background:transparent!important}
.st-key-intro_video video{position:fixed!important;inset:0;width:100vw!important;height:100vh!important;object-fit:cover;pointer-events:none;z-index:9998}
.st-key-intro_video video::-webkit-media-controls{display:none!important}
.intro-overlay{position:fixed;inset:0;z-index:9999;pointer-events:none;color:%WHITE%;
  background:linear-gradient(90deg,rgba(12,9,18,.82) 0%,rgba(12,9,18,.50) 32%,rgba(12,9,18,0) 62%),linear-gradient(0deg,rgba(12,9,18,.70),transparent 28%)}
.intro-side{position:absolute;left:5vw;top:50%;transform:translateY(-50%);max-width:min(440px,80vw)}
.intro-overlay,.intro-overlay *{color:%WHITE%!important}
.intro-side{text-shadow:0 2px 14px rgba(0,0,0,.55)}
.intro-side .ic{color:%WHITE%;filter:drop-shadow(0 0 12px rgba(255,255,255,.45))}
.intro-brand{margin-top:20px;font-size:.78rem;font-weight:760;letter-spacing:.2em;color:%WHITE%!important}
.intro-name{margin:8px 0 0;font-size:clamp(2rem,4.4vw,3.4rem);font-weight:820;letter-spacing:-.04em;line-height:1.08;color:%WHITE%!important}
.intro-sub{margin-top:12px;font-size:1rem;line-height:1.6;color:%WHITE%!important}
.intro-loader{position:absolute;left:5vw;right:5vw;bottom:5vh}
.intro-loader .lbl{display:flex;justify-content:space-between;font-size:.74rem;letter-spacing:.16em;font-weight:700;color:%WHITE%!important;margin-bottom:10px}
.intro-loader .track{height:6px;border-radius:99px;background:rgba(216,191,255,.28);overflow:hidden}
.intro-loader .track i{display:block;height:100%;width:0;border-radius:99px;background:linear-gradient(90deg,%DEEP%,%PASTEL%,%WHITE%);animation:introLoad %SECS%s linear forwards}
@keyframes introLoad{to{width:100%}}
</style>
"""


_LANDING_CSS = r"""
<style>
.stApp{background:
  radial-gradient(ellipse 70% 60% at 85% 0%,color-mix(in srgb,var(--accent) 34%,transparent),transparent 70%),
  radial-gradient(ellipse 65% 60% at 0% 100%,color-mix(in srgb,var(--accent2) 30%,transparent),transparent 70%),
  linear-gradient(135deg,var(--bg),color-mix(in srgb,var(--accent2) 14%,var(--bg)),var(--bg))!important;background-size:100% 100%,100% 100%,300% 300%!important;animation:landShift 18s ease-in-out infinite alternate}
@keyframes landShift{to{background-position:0 0,0 0,100% 100%}}
.landing-title{background:linear-gradient(120deg,var(--text) 10%,var(--accent) 55%,var(--accent2) 95%);-webkit-background-clip:text;background-clip:text;color:transparent!important;-webkit-text-fill-color:transparent}
.landing-eyebrow{display:inline-block;padding:12px 30px;font-size:1rem!important;letter-spacing:.2em!important;border-radius:99px;background:color-mix(in srgb,var(--accent) 16%,transparent);border:1px solid color-mix(in srgb,var(--accent) 45%,transparent);box-shadow:0 10px 30px -16px var(--accent)}
.landing-icons .li{width:76px;height:76px;border-radius:22px;background:color-mix(in srgb,var(--accent) 12%,var(--card));border-color:color-mix(in srgb,var(--accent) 35%,var(--border));box-shadow:0 10px 26px -14px var(--accent)}
.get-started{padding:0 18px;background:none!important;border:0!important;box-shadow:none!important}
.gs-inner{display:inline-flex;align-items:center;gap:12px;background:linear-gradient(120deg,var(--text) 10%,var(--accent) 55%,var(--accent2) 95%);-webkit-background-clip:text;background-clip:text;color:transparent!important;-webkit-text-fill-color:transparent}
.gs-inner .arrow{color:transparent!important;-webkit-text-fill-color:transparent}
.get-started .arrow{animation:nudge 1.4s ease-in-out infinite}
@keyframes nudge{50%{transform:translateX(7px)}}
.st-key-landing_theme_toggle{position:fixed;top:50%;right:16px;transform:translateY(-50%);z-index:1000;width:auto!important}
.st-key-landing_theme_toggle button{width:46px;min-height:46px;border-radius:50%!important;background:color-mix(in srgb,var(--accent) 18%,var(--card))!important;border:1px solid color-mix(in srgb,var(--accent) 45%,var(--border))!important;box-shadow:0 8px 24px -10px var(--accent)}
.st-key-landing_theme_toggle button *{color:var(--accent)!important}
@media(prefers-reduced-motion:reduce){.stApp{animation:none!important}.get-started .arrow{animation:none}}
</style>
"""


_CSS = r"""
<style>
:root{--bg:%bg%;--card:%card%;--text:%text%;--muted:%muted%;--border:%border%;--accent:%accent%;--accent2:%accent2%;--on:%on%;--shade:%shade%;--ok:%ok%;--warn:%warn%;--bad:%bad%;--panel:%panel%;--side:%side%;--glass:color-mix(in srgb,var(--card) 91%,transparent);--radius-sm:10px;--radius-md:15px;--radius-lg:22px}
html,body,[data-testid="stAppViewContainer"],.stApp{background:var(--bg)!important;color:var(--text)!important}
[data-testid="stHeader"]{background:transparent!important}[data-testid="stToolbar"]{right:1rem}
.stApp :where(p,label,li,h1,h2,h3,h4,h5,span,small,[data-testid="stMarkdownContainer"],[data-testid="stWidgetLabel"]){color:var(--text)}
.stApp :where(.stCaption,[data-testid="stCaptionContainer"])*{color:var(--muted)!important}
[data-testid="stMain"] .block-container{position:relative;z-index:1;max-width:1460px;padding:1.7rem 2rem 2.5rem;margin:.5rem auto 1rem;background:transparent;border:0;box-shadow:none}
[data-testid="stSidebar"]{background:var(--side)!important;border-right:1px solid var(--border);backdrop-filter:blur(16px)}[data-testid="stSidebar"]>div:first-child{background:transparent!important}
[data-baseweb="select"]>div,[data-baseweb="input"]>div,[data-baseweb="base-input"],textarea,input{background:var(--card)!important;color:var(--text)!important;border-color:var(--border)!important;border-radius:var(--radius-sm)!important}
[data-baseweb="popover"]*,ul[role="listbox"],li[role="option"]{background:var(--card)!important;color:var(--text)!important}li[role="option"]:hover{background:var(--border)!important}
[data-testid="stFileUploaderDropzone"]{background:var(--glass)!important;border:1px dashed color-mix(in srgb,var(--accent) 48%,var(--border))!important;border-radius:16px!important;min-height:94px!important}
[data-testid="stFileUploaderDropzone"] svg{width:21px!important;height:21px!important}[data-testid="stFileUploaderDropzone"]:hover{border-color:var(--accent)!important}
.stButton>button,.stDownloadButton>button{background:var(--glass)!important;color:var(--text)!important;border:1px solid var(--border)!important;border-radius:11px!important;min-height:40px;transition:background .2s,border-color .2s}
.stButton>button:hover,.stDownloadButton>button:hover{background:color-mix(in srgb,var(--accent) 10%,var(--card))!important;border-color:var(--accent)!important;transform:none;box-shadow:none}

/* Fix: <style>/<script> only markdown blocks must not take space (they made an empty strip above the hero band) */
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style),[data-testid="stElementContainer"]:has(style):not(:has(.hero-band)):not(:has(.kpis)){position:absolute!important;height:0!important;width:0!important;margin:0!important;padding:0!important;overflow:visible!important}
/* Fix: Upload button was black until clicked */
[data-testid="stFileUploaderDropzone"] button,[data-testid="stFileUploader"] button,[data-testid="stBaseButton-secondary"]{background:var(--card)!important;color:var(--text)!important;border:1px solid var(--border)!important;border-radius:11px!important;opacity:1!important}
[data-testid="stFileUploaderDropzone"] button *,[data-testid="stFileUploader"] button *{color:var(--text)!important;fill:var(--text)!important}
[data-testid="stFileUploaderDropzone"] button:hover{border-color:var(--accent)!important;background:color-mix(in srgb,var(--accent) 10%,var(--card))!important}
input::placeholder,textarea::placeholder{color:var(--muted)!important;opacity:.7!important}
.appbar{display:flex;align-items:center;justify-content:space-between;padding:12px 0 17px;margin-bottom:28px;border-bottom:1px solid var(--border)}
.appbrand{font-size:1rem;font-weight:780;letter-spacing:-.025em;color:var(--text)!important}.appbrand span{color:var(--accent)!important}.appbar-caption{font-size:.68rem;letter-spacing:.13em;color:var(--muted)!important}
/* Landing */
.landing-shell{max-width:900px;margin:7vh auto 0;text-align:center;padding:12px 18px 34px}
.landing-eyebrow{font-size:.72rem;font-weight:750;letter-spacing:.18em;color:var(--accent)!important;margin-bottom:20px}
.landing-title{font-size:clamp(2.55rem,6vw,4.55rem);font-weight:820;letter-spacing:-.065em;line-height:1.05;margin:0 auto 20px;color:var(--text)!important}
.landing-copy{max-width:680px;margin:0 auto 12px;font-size:1.12rem;line-height:1.8;color:var(--muted)!important}
.landing-support{font-size:.9rem;line-height:1.7;color:var(--muted)!important;margin:0 auto 35px}
.landing-actions{max-width:700px;margin:26px auto 0;text-align:left}
.upload-heading{font-size:.84rem;font-weight:750;letter-spacing:.02em;margin:0 0 9px;color:var(--text)!important}
.get-started{height:100%;min-height:115px;display:flex;align-items:center;justify-content:center;gap:10px;font-size:1.12rem;font-weight:700;color:var(--text)!important}
.get-started .arrow{font-size:1.45rem;color:var(--accent)!important;line-height:1}
.upload-note{font-size:.75rem;color:var(--muted)!important;margin-top:8px}
.appbar-lg{padding:22px 0 24px;margin-bottom:10px}
.appbar-lg .appbrand{display:flex;align-items:center;gap:16px;font-size:clamp(1.6rem,3.2vw,2.5rem);font-weight:820;letter-spacing:-.03em}
.appbar-lg .appbar-caption{font-size:.8rem}
.appbrand .appbrand-text{background:linear-gradient(120deg,var(--text) 10%,var(--accent) 55%,var(--accent2) 95%);-webkit-background-clip:text;background-clip:text;color:transparent!important;-webkit-text-fill-color:transparent}
.landing-support{margin:0 auto 40px!important}
.landing-copy{max-width:760px;margin:6px auto 14px!important;font-size:1.3rem!important;font-weight:600;color:var(--text)!important}
[data-testid="stHorizontalBlock"]:has(.get-started){align-items:stretch!important}
[data-testid="stColumn"]:has(.get-started),[data-testid="column"]:has(.get-started){display:flex!important;flex-direction:column}
[data-testid="stColumn"]:has(.get-started) [data-testid="stVerticalBlock"],
[data-testid="stColumn"]:has(.get-started) [data-testid="stElementContainer"],
[data-testid="stColumn"]:has(.get-started) [data-testid="stMarkdown"],
[data-testid="stColumn"]:has(.get-started) [data-testid="stMarkdownContainer"],
[data-testid="column"]:has(.get-started) [data-testid="stVerticalBlock"],
[data-testid="column"]:has(.get-started) [data-testid="stElementContainer"],
[data-testid="column"]:has(.get-started) [data-testid="stMarkdown"],
[data-testid="column"]:has(.get-started) [data-testid="stMarkdownContainer"]{flex:1 1 auto;display:flex;flex-direction:column}
.get-started{flex:1 1 auto}
.get-started{min-height:210px;font-size:1.55rem!important}
.get-started .arrow{font-size:2rem!important}
/* Dashboard */
.sidebar-heading{padding:8px 0 15px}.sidebar-eyebrow,.workspace-eyebrow{font-size:.95rem;letter-spacing:.12em;font-weight:800;color:var(--accent)!important}.sidebar-title{font-size:1.35rem;font-weight:800;margin-top:6px}.sidebar-description{font-size:.82rem;color:var(--muted)!important;margin-top:5px}
.hero{display:block;margin-bottom:24px}.profile-video-heading{margin:20px 0 10px}.profile-video-heading span{font-size:.68rem;font-weight:750;letter-spacing:.15em;color:var(--accent)!important}.profile-video-heading h2{font-size:1.3rem;margin:5px 0;color:var(--text)!important}.profile-video-heading p{margin:0 0 10px;color:var(--muted)!important;font-size:.88rem}.stVideo{border:1px solid var(--border);border-radius:16px;overflow:hidden;background:var(--card)}.hero h1{margin:0!important;padding:0!important;font-size:clamp(1.8rem,3vw,2.35rem)!important;line-height:1.2;font-weight:780;letter-spacing:-.04em;color:var(--text)!important}.hero .sub{display:block;margin-top:9px;font-size:.95rem;line-height:1.6;color:var(--muted)!important}
.metro-hero,.metro-hero :where(h1,h2,h3,p,span,small,div,[data-testid="stMarkdownContainer"]){color:#FBF7F2!important;-webkit-text-fill-color:#FBF7F2!important}
.metro-hero .badge{background:rgba(251,247,242,.18)!important;border-color:rgba(251,247,242,.42)!important;color:#FBF7F2!important}
.metro-hero .ic{color:#FBF7F2!important}
.badge{display:inline-block;padding:4px 12px;margin:8px 8px 2px 0;border:1px solid color-mix(in srgb,var(--accent) 38%,var(--border));border-radius:99px;background:color-mix(in srgb,var(--accent) 8%,transparent);color:var(--accent)!important;font-size:.78rem;font-weight:650}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px;margin:16px 0 10px}.kpi{position:relative;overflow:hidden;display:flex;align-items:center;gap:14px;padding:18px;background:var(--glass);border:1px solid var(--border);border-radius:var(--radius-md)}.kpi:before{content:"";position:absolute;top:0;left:0;right:0;height:2px;background:linear-gradient(90deg,var(--accent),var(--accent2))}.kpi .ic{flex:none;color:var(--accent)}.kpi.bad .ic{color:var(--bad)}.kpi.bad:before{background:var(--bad)}.kpi.ok .ic{color:var(--ok)}.kpi .n{font-size:1.85rem;font-weight:800;line-height:1.15;color:var(--text)!important}.kpi .l{margin-top:4px;font-size:.82rem;color:var(--muted)!important}
.banner{padding:20px 24px;margin:14px 0;background:var(--glass);border:1px solid var(--border);border-left:5px solid var(--c);border-radius:var(--radius-md)}.banner .t{font-size:1.35rem;font-weight:780;color:var(--c)!important}
.bar{height:9px;overflow:hidden;background:var(--border);border-radius:99px}.bar>i{display:block;height:100%;background:linear-gradient(90deg,var(--accent),var(--accent2));border-radius:99px}.dot{display:inline-block;width:9px;height:9px;margin-right:9px;border-radius:50%;background:var(--c)}
[data-testid="stExpander"],[data-testid="stMetric"]{background:var(--glass)!important;border:1px solid var(--border)!important;border-radius:var(--radius-md)}[data-testid="stMetric"]{padding:13px 16px}
button[role="tab"]{color:var(--muted)!important}button[role="tab"][aria-selected="true"]{color:var(--accent)!important}[data-baseweb="tab-highlight"]{background:var(--accent)!important}
[data-baseweb="slider"] div[role="slider"]{background:var(--accent)!important;box-shadow:none}hr{border-color:var(--border)!important}
[data-testid="stPlotlyChart"]{overflow:hidden;background:var(--card);border:1px solid var(--border);border-radius:var(--radius-md)}
.bgwrap{position:fixed;inset:0;z-index:0;overflow:hidden;pointer-events:none}.bg{position:absolute;inset:0;overflow:hidden;background:var(--bg)}.bg-scene{position:absolute;inset:0;background:radial-gradient(ellipse at 88% 12%,color-mix(in srgb,var(--accent) 9%,transparent),transparent 48%),radial-gradient(ellipse at 5% 90%,color-mix(in srgb,var(--accent2) 7%,transparent),transparent 45%)}.bg-accent{position:absolute;width:460px;height:460px;right:-230px;top:34%;border:1px solid color-mix(in srgb,var(--accent) 14%,transparent);border-radius:50%;opacity:.5}.bg.metro .bg-accent{border-radius:18px;transform:rotate(35deg)}.bg.pump .bg-accent{border-width:20px;opacity:.12}.bg.iot .bg-accent{border-radius:45% 55% 60% 40%;transform:rotate(-25deg)}
.workspace-heading{margin:22px 0 16px}.workspace-heading h2{font-size:1.55rem;letter-spacing:-.025em;margin:6px 0}.workspace-heading p{color:var(--muted)!important;margin:0;line-height:1.6}
/* Animated icons */
.ic{transform-box:fill-box;transform-origin:center}
.anim-spin{animation:ic-spin 6s linear infinite}
.anim-bob{animation:ic-bob 2.6s ease-in-out infinite}
.anim-float{animation:ic-bob 3.2s ease-in-out infinite}
.anim-pulse{animation:ic-pulse 1.6s ease-in-out infinite}
.anim-pop{animation:ic-pop 2.4s ease-in-out infinite}
.anim-shake{animation:ic-shake 2.8s ease-in-out infinite}
.anim-glow{animation:ic-glow 2.2s ease-in-out infinite}
@keyframes ic-spin{to{transform:rotate(360deg)}}
@keyframes ic-bob{0%,100%{transform:translateY(0)}50%{transform:translateY(-5px)}}
@keyframes ic-pulse{0%,100%{transform:scale(1);opacity:1}50%{transform:scale(1.18);opacity:.8}}
@keyframes ic-pop{0%,60%,100%{transform:scale(1)}70%{transform:scale(1.2)}80%{transform:scale(.95)}90%{transform:scale(1.08)}}
@keyframes ic-shake{0%,70%,100%{transform:rotate(0)}74%{transform:rotate(-9deg)}78%{transform:rotate(9deg)}82%{transform:rotate(-7deg)}86%{transform:rotate(7deg)}90%{transform:rotate(0)}}
@keyframes ic-glow{0%,100%{filter:drop-shadow(0 0 0 transparent)}50%{filter:drop-shadow(0 0 7px var(--accent))}}
.appbrand{display:inline-flex;align-items:center;gap:10px}.appbrand .ic{color:var(--accent)}
.landing-icons{display:flex;justify-content:center;gap:26px;margin:4px auto 26px}
.landing-icons .li{display:flex;align-items:center;justify-content:center;width:62px;height:62px;border-radius:18px;background:var(--glass);border:1px solid var(--border);color:var(--accent)}
.landing-icons .li:nth-child(2) .ic{animation-delay:.4s}.landing-icons .li:nth-child(3) .ic{animation-delay:.8s}
.hero-row{display:flex;align-items:center;gap:16px}.hero-row .ic{color:var(--accent);flex:none}
/* Dataset intro (video) page */
.intro-shell{max-width:980px;margin:2vh auto 14px;text-align:center}
.intro-eyebrow{font-size:.72rem;font-weight:750;letter-spacing:.18em;color:var(--accent)!important;margin-bottom:12px}
.intro-title{display:flex;align-items:center;justify-content:center;gap:14px;font-size:clamp(1.9rem,4vw,3rem);font-weight:800;letter-spacing:-.045em;margin:0 0 10px;color:var(--text)!important}
.intro-title .ic{color:var(--accent)}
.intro-copy{max-width:640px;margin:0 auto 6px;color:var(--muted)!important;line-height:1.7}
.intro-file{display:inline-block;margin-top:8px;font-size:.8rem;color:var(--muted)!important}
@media(max-width:900px){[data-testid="stMain"] .block-container{padding:1.25rem}.landing-shell{margin-top:4vh}.kpis{grid-template-columns:repeat(auto-fit,minmax(160px,1fr))}}
@media(max-width:700px){[data-testid="stMain"] .block-container{padding:.9rem}.appbar-caption{display:none}.landing-shell{margin-top:3vh;padding:8px}.landing-title{font-size:2.55rem}.landing-copy{font-size:1rem}.get-started{min-height:50px;justify-content:flex-start;padding-left:8px}.hero h1{font-size:1.7rem!important}}
@media(prefers-reduced-motion:reduce){*,*:before,*:after{animation-duration:.01ms!important;transition-duration:.01ms!important;scroll-behavior:auto!important}}
</style>
"""


_BOLD_MUTED_CSS = """<style>
.hero .sub,.workspace-heading p,.gal-note,.legend-key span.d,.kpi .l,.appbar-caption,.sidebar-description,.email-card p,.profile-video-heading p,.intro-copy,.intro-file,
.stApp :where(.stCaption,[data-testid="stCaptionContainer"])*,[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] *{color:var(--muted)!important;font-weight:650!important}
</style>"""


def css(mode: str, profile: str, rich: bool = False, landing: bool = False, data_bg: str = "") -> str:
    """rich=True: dataset-tinted surfaces + illustrated background (dashboard / landing only)."""
    mode = mode if mode in ("light", "dark") else "light"
    profile = profile if profile in THEMES else "generic"
    accent1, accent2 = accents(profile, mode)
    values = {**pal(profile)[mode], **status(mode, profile), "accent": accent1, "accent2": accent2}
    if landing:      # the landing page keeps its original soft secondary text
        values["muted"] = values["muted_old"]
    output = _CSS
    for key, value in values.items():
        output = output.replace(f"%{key}%", value)
    if not landing:  # dashboard / intro: secondary text is white (dark mode) or darkest shade (light mode) and semi-bold
        output += _BOLD_MUTED_CSS
    if not rich:
        return output + background(profile)
    photo = _photo_uri(profile)
    art = photo or _data_uri(_scene_svg(profile, accent1, accent2))
    art_opacity = ("0.42" if mode == "light" else "0.50") if photo else ("1" if mode == "light" else ".85")
    rich_css = _RICH_CSS.replace("%ART%", art).replace("%ARTOP%", art_opacity)
    pts = "".join(f'<i class="pt" style="left:{(i * 53 + 7) % 96}%;top:{(i * 37 + 9) % 90}%;--s:{(16 + (i * 11) % 34) if profile != "metro" else (90 + (i * 23) % 160)}px;'
                  f'--d:{(10 + (i * 5) % 12)}s;--w:-{(i * 3) % 14}s"></i>' for i in range(14))
    bg_html = ('<div class="bgwrap" aria-hidden="true"><div class="bg ' + profile + '"><div class="bg-scene"></div>'
               '<div class="bg-art"></div><div class="blob b1"></div><div class="blob b2"></div><div class="blob b3"></div>' + pts + '</div></div>')
    if data_bg:      # dashboard: background drawn from the data instead of a picture
        return output + rich_css + data_bg
    return output + rich_css + (_LANDING_CSS if landing else "") + bg_html


def intro_css(seconds: int = 5, profile: str = "generic") -> str:
    S = _scale_of(profile)
    out = _INTRO_CSS.replace("%SECS%", str(int(seconds)))
    night_rgb = _rgb_str(mix(S["night"], "#000000", .55)) if profile in PROFILE_BASE else "12,9,18"
    light_rgb = _rgb_str(S["light"]) if profile in PROFILE_BASE else "216,191,255"
    out = out.replace("rgba(12,9,18,", f"rgba({night_rgb},").replace("rgba(216,191,255,", f"rgba({light_rgb},")
    for k, v in (("NIGHT", S["night"]), ("WHITE", S["white"]), ("PASTEL", S["pastel"]), ("LIGHT", S["light"]),
                 ("PALE", S["pale"]), ("DEEP", S["deep"])):
        out = out.replace(f"%{k}%", v)
    return out


def legend(thr: float, mode: str, profile: str = "generic", colors=None) -> str:
    sc = colors or status(mode, profile)
    items = (("ok", "Healthy", f"score below {thr * .7:.2f}"), ("warn", "Warning", f"{thr * .7:.2f} to {thr:.2f}"),
             ("bad", "Critical", f"above {thr:.2f}"))
    return ('<div class="legend-key">' + "".join(
        f'<div class="lk"><i class="sw" style="--c:{sc[k]}"></i><div><b>{n}</b> <span class="d">· {d}</span></div></div>' for k, n, d in items) + '</div>')


def section(label: str) -> str:
    return f'<div class="section-label">{html.escape(label)}</div>'


def plot_config(name: str):
    return {"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"],
            "toImageButtonOptions": {"format": "png", "filename": name, "scale": 3}}


def style_fig(fig, mode: str, title=None, height=360, colors=None, legend="top", profile=None):
    """Consistent chart look. legend: "top" | "right" | "bottom" | None (hidden)."""
    mode = mode if mode in ("light", "dark") else "light"
    palette = dict(pal(profile)[mode])
    if profile in SURFACE:
        palette.update(SURFACE[profile][mode])
    colorway = list(colors or [])
    colorway += [c for c in globals()["colorway"](mode, profile or "generic") if c not in colorway]
    legend_cfg = {
        "top": dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        "right": dict(orientation="v", yanchor="top", y=1, xanchor="left", x=1.01),
        "bottom": dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
    }.get(legend)
    margin = dict(l=64, r=150 if legend == "right" else 28, t=84 if title else 40, b=70 if legend == "bottom" else 52)
    fig.update_layout(template="plotly_dark" if mode == "dark" else "plotly_white",
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", height=height,
        hovermode="closest", colorway=colorway,
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color=palette["text"], size=14),
        title=dict(text=title, x=.02, xanchor="left", y=.95, yanchor="top", font=dict(size=21, color=palette["text"], family="Inter, Segoe UI, Arial, sans-serif")) if title else None,
        margin=margin, showlegend=legend is not None,
        hoverlabel=dict(bgcolor=palette["card"], font_color=palette["text"], bordercolor=palette["border"]),
        transition=dict(duration=250, easing="cubic-in-out"))
    if legend_cfg:
        fig.update_layout(legend=dict(**legend_cfg, bgcolor="rgba(0,0,0,0)", font=dict(size=14, color=palette["text"]), title=dict(font=dict(size=14, color=palette["text"]))))
    grid_color = rgba(_scale_of(profile)["muted"], .20)
    tick = dict(color=palette["text"], size=13)
    fig.update_xaxes(gridcolor=grid_color, zeroline=False, linecolor=palette["border"], tickfont=tick,
                     title_font=dict(size=15, color=palette["text"]), title_standoff=10, automargin=True,
                     showspikes=True, spikecolor=palette["muted"], spikethickness=1)
    fig.update_yaxes(gridcolor=grid_color, zeroline=False, linecolor=palette["border"], tickfont=tick,
                     title_font=dict(size=15, color=palette["text"]), title_standoff=10, automargin=True)
    return fig


def hero(profile: str, title: str, subtitle: str, badges):
    badge_html = "".join(f'<span class="badge">{html.escape(str(item))}</span>' for item in (badges or []))
    ic_name, ic_anim = HERO_ICON.get(profile, HERO_ICON["generic"])
    if profile == "metro":
        box_style = (
            "position:relative;overflow:hidden;padding:24px 28px;border-radius:20px;"
            "background:linear-gradient(110deg,rgba(43,27,18,.92) 0%,rgba(90,58,38,.86) 55%,rgba(140,88,58,.72) 100%);"
            "border:1px solid rgba(227,211,193,.28);box-shadow:0 14px 32px -18px rgba(43,27,18,.55);color:#FBF7F2;"
        )
        txt_style = "color:#FBF7F2!important;"
        badge_style = "background:rgba(251,247,242,.14)!important;border-color:rgba(251,247,242,.35)!important;color:#FBF7F2!important;"
        styled_badges = "".join(
            f'<span class="badge" style="{badge_style}">{html.escape(str(item))}</span>'
            for item in (badges or [])
        )
        return (
            f'<div class="hero metro-hero" style="{box_style}"><div class="hero-row">'
            f'<span style="{txt_style}">{icon(ic_name, "anim-" + ic_anim, 44)}</span><div>'
            f'<h1 style="{txt_style}">{html.escape(str(title))}</h1><div>{styled_badges}'
            f'<span class="sub" style="{txt_style}">{html.escape(str(subtitle))}</span></div></div></div></div>'
        )
    return ('<div class="hero"><div class="hero-row">' + icon(ic_name, "anim-" + ic_anim, 44) + '<div>'
            f'<h1>{html.escape(str(title))}</h1><div>{badge_html}'
            f'<span class="sub">{html.escape(str(subtitle))}</span></div></div></div></div>')


def kpi(ic, number, label, tone=""):
    safe_tone = tone if tone in ("", "ok", "bad") else ""
    anim = {"windows": "float", "ok": "pop", "alert": "shake", "health": "pulse"}.get(ic, "")
    return (f'<div class="kpi {safe_tone}">{icon(ic, "anim-" + anim if anim else "", 32)}<div>'
            f'<div class="n">{html.escape(str(number))}</div>'
            f'<div class="l">{html.escape(str(label))}</div></div></div>')
