"""Labels (STIX) on the 'paper' renders of the set-ups, placed from the pixel coordinates exported by Blender.
Usage:  python etiquetas.py <setup> <render.png> <out.png>   (also writes <out>.pdf)"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg
import matplotlib.patheffects as pe

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral", "font.size": 29})
INK, HEAT, HEAT2, SPIN, SPIN2, HOT, COLD = "#2b2a28", "#d8551a", "#b8460a", "#2a78d6", "#173f7a", "#c8331a", "#2a5fa8"
NEG, LIGHT, NEU, NEU2 = "#a3386a", "#138a5f", "#5b3f99", "#7d63b8"
# Each label: (anchor key, text, (x, y), colour, leader).  (x, y) is an offset from the anchor in pixels, or, with
# leader = (tx, ty), the text sits at anchor + (x, y) and a thin leader line runs to anchor + (tx, ty).
# Object labels go out into free space with a leader (as in Nature/PRL set-up sketches); field and flow labels sit
# next to their arrow.  All labels get a soft white halo so that they read over streamlines.
AXES = [("ax_x", r"$x$", (26, 4), INK, None), ("ax_y", r"$y$", (-30, 6), INK, None), ("ax_z", r"$z$", (0, -32), INK, None)]
SPECS = {
    "lockin": [("heater", "heater", (40, -170), INK, (75, 95)), ("source", r"$I(\omega)$", (150, -40), INK, None),
               ("pad_top", r"$\Delta T_\perp(2\omega)$ to lock-in", (-140, -190), HEAT2, (0, 0)),
               ("pad_bot", "to lock-in", (260, 170), INK, (30, 10)),
               ("flow", r"$\mathbf{j}^{E}$", (0, 54), HEAT, None), ("hot", "hot", (95, 30), HOT, None),
               ("cold", "cold", (-150, -170), COLD, None), ("neel", r"Néel $\mathbf{L}\parallel\hat z$", (-80, -150), SPIN2, (-20, 0))]
              + AXES,
    "nonlocal": [("injector", r"injector, $I$", (170, 225), INK, (0, -15)), ("detector", r"detector, $V_{\rm NL}$", (260, 120), INK, (0, 0)),
                 ("flow", r"$\mathbf{j}^{s}$", (0, 58), SPIN, None), ("d", r"$d$", (0, -38), INK, None), ("mu", r"$\mu_m$", (0, 0), "white", None)] + AXES,
    "edge": [("hot", "hot", (0, -110), HOT, None), ("cold", "cold", (-10, -110), COLD, None),
             ("flow", r"$\mathbf{j}^{E}\parallel-\nabla T$", (300, 30), HEAT, None),
             ("jspin", r"$j^{s}_{y}$", (-61, 0), SPIN, None), ("up", r"$\mu_s>0$", (0, 0), SPIN2, None), ("down", r"$\mu_s<0$", (0, 0), NEG, None),
             ("pad_top", r"Pt, $V_{\rm ISHE}$", (0, -170), INK, (0, 0)), ("pad_bot", r"Pt, $V_{\rm ISHE}$", (230, 180), INK, (0, 0))] + AXES,
    "lsse": [("gradT", r"$-\nabla T$", (-125, -20), HEAT2, None), ("jspin", r"$\mathbf{j}^{s}$", (54, 0), SPIN, None), ("M", r"$\mathbf{M}$", (-110, 20), SPIN2, None),
             ("pt", "Pt", (-190, -150), INK, (-40, 10)), ("jc", r"$\mathbf{j}_c$", (0, -47), INK, None), ("V", r"$V_{\rm ISHE}$", (94, 0), INK, None),
             ("heater", "heater", (60, 300), INK, (-290, 15)), ("magnet", "magnet", (130, 300), INK, (120, -40))] + AXES,
    "nv": [("nv", "NV", (-150, -90), "#c0392b", (-8, -4)), ("h", r"$h$", (24, 0), INK, None), ("tip", "diamond", (108, 0), INK, None),
           ("laser", "532 nm", (145, 0), LIGHT, None), ("mw", "MW", (-170, 0), "#8a6a1f", (-60, 10)), ("lsw", r"$2\pi/k$", (0, 47), INK, None),
           ("B", r"$\mathbf{B}_{\rm stray}\propto e^{-kz}$", (-170, -190), SPIN2, (100, 50))] + AXES,
    "neutron": [("ki_beam", r"$\mathbf{k}_i$", (0, 0), NEU, None), ("kf_beam", r"$\mathbf{k}_f$", (40, 70), NEU, None),
                ("ki", r"$\mathbf{k}_i$", (0, 0), NEU, None), ("kf", r"$\mathbf{k}_f$", (0, 0), NEU2, None), ("Q", r"$\mathbf{Q}$", (-55, -35), INK, None),
                ("tth", r"$2\theta$", (0, 0), INK, None), ("sample", "sample", (0, 0), INK, None), ("detector", "detectors", (330, 90), INK, (110, 130)),
                ("hw", r"$\hbar\omega=E_i-E_f$,   $\mathbf{Q}=\mathbf{k}_i-\mathbf{k}_f$", (0, 0), INK, None)],
    "photo": [("thz", r"THz, $\mathbf{E}(\omega)$", (128, 0), LIGHT, None), ("flow", r"$\mathbf{j}^{s}$", (0, 54), SPIN, None),
              ("pt", "Pt", (0, 40), INK, None), ("V", r"$V_{\rm ISHE}$", (140, -40), INK, None), ("mu_plus", r"$\mu_m>0$", (0, 0), SPIN2, None),
              ("mu_minus", r"$\mu_m<0$", (0, 0), NEG, None), ("back", "backflow", (-160, -150), INK, (180, -40))] + AXES,
}
setup, png, out = sys.argv[1:4]
img = mpimg.imread(png); c = json.load(open(png.replace(".png", "_coords.json")))
H, W = img.shape[:2]
fig = plt.figure(figsize=(W / 150, H / 150), dpi=150); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.axis("off")
halo = [pe.withStroke(linewidth=5, foreground="white", alpha=0.85)]
for key, text, (dx, dy), col, lead in SPECS[setup]:
    if key not in c:
        continue
    x, y = c[key]; fx = [] if col == "white" else halo
    if lead is None:
        ax.text(x + dx, y + dy, text, color=col, ha="center", va="center", path_effects=fx)
    else:
        ax.annotate(text, xy=(x + lead[0], y + lead[1]), xytext=(x + dx, y + dy), color=col, ha="center", va="center",
                    path_effects=fx, arrowprops=dict(arrowstyle="-", color="#55524d", lw=1.3, shrinkA=6, shrinkB=2,
                                                     path_effects=[pe.withStroke(linewidth=3.5, foreground="white", alpha=0.7)]))
fig.savefig(out, dpi=150, transparent=True); fig.savefig(out.replace(".png", ".pdf"), transparent=True)
print("labels ->", out)
