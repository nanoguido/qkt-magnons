"""Labels (STIX) on the 'paper' renders of the set-ups, placed from the pixel coordinates exported by Blender.
Usage:  python etiquetas.py <setup> <render.png> <out.png>   (also writes <out>.pdf)"""
import json, sys
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

plt.rcParams.update({"mathtext.fontset": "stix", "font.family": "STIXGeneral", "font.size": 30})
INK, HEAT, HEAT2, SPIN, SPIN2, HOT, COLD = "#2b2a28", "#d8551a", "#b8460a", "#2a78d6", "#173f7a", "#c8331a", "#2a5fa8"
AXES = [("ax_x", r"$x$", 30, 14, INK), ("ax_y", r"$y$", 22, -14, INK), ("ax_z", r"$z$", 0, -30, INK)]
SPECS = {
    "lockin": [("heater", "heater", 0, -68, INK), ("source", r"$I(\omega)$", 108, -61, INK),
               ("pad_top", r"to lock-in ($2\omega$)", 0, -61, INK), ("pad_bot", r"to lock-in ($2\omega$)", 0, 68, INK),
               ("transverse", r"$\Delta T_\perp(2\omega)$", 0, -81, HEAT2), ("flow", r"$\mathbf{j}^{E}$", 0, 54, HEAT),
               ("hot", "hot", 61, 34, HOT), ("cold", "cold", 0, 54, COLD), ("neel", r"Néel $\mathbf{L}\parallel\hat z$", 0, -101, SPIN2)]
              + AXES,
    "nonlocal": [("injector", r"injector, $I$", 0, 61, INK), ("detector", r"detector, $V_{\rm NL}$", 0, 61, INK),
                 ("flow", r"$\mathbf{j}^{s}$", 0, 54, SPIN), ("d", r"$d$", 0, -38, INK), ("mu", r"$\mu_m$", 0, 0, "white")] + AXES,
    "edge": [("hot", "hot", 0, -54, HOT), ("cold", "cold", 0, -54, COLD), ("flow", r"$\mathbf{j}^{E}\parallel-\nabla T$", 0, 57, HEAT),
             ("jspin", r"$j^{s}_{y}$", -61, 0, SPIN), ("up", r"$\mu_s>0$", 0, 0, SPIN2), ("down", r"$\mu_s<0$", 0, 0, "#a3386a"),
             ("pad_top", r"Pt, $V_{\rm ISHE}$", 0, -54, INK), ("pad_bot", r"Pt, $V_{\rm ISHE}$", 0, 61, INK)] + AXES,
    "lsse": [("gradT", r"$-\nabla T$", -81, 0, HEAT2), ("jspin", r"$\mathbf{j}^{s}$", 54, 0, SPIN), ("M", r"$\mathbf{M}$", 0, -34, SPIN2),
             ("pt", "Pt", 0, 0, INK), ("jc", r"$\mathbf{j}_c$", 0, -47, INK), ("V", r"$V_{\rm ISHE}$", 94, 0, INK), ("heater", "heater", 0, 54, INK),
             ("hot", r"$T_h$", -61, 0, HOT), ("cold", r"$T_c$", -68, 20, COLD), ("magnet", "magnet", 0, 0, INK)] + AXES,
    "nv": [("nv", "NV", 74, 0, "#c0392b"), ("h", r"$h$", 24, 0, INK), ("tip", "diamond", 108, 0, INK),
           ("laser", "532 nm", 101, 0, "#138a5f"), ("mw", "MW", 0, -40, "#8a6a1f"), ("lsw", r"$2\pi/k$", 0, 47, INK),
           ("B", r"$\mathbf{B}_{\rm stray}\propto e^{-kz}$", -81, -27, SPIN2)] + AXES,
    "neutron": [("ki_beam", r"$\mathbf{k}_i$", 0, 0, "#5b3f99"), ("kf_beam", r"$\mathbf{k}_f$", 0, 0, "#5b3f99"),
                ("ki", r"$\mathbf{k}_i$", 0, 0, "#5b3f99"), ("kf", r"$\mathbf{k}_f$", 0, 0, "#7d63b8"), ("Q", r"$\mathbf{Q}$", 0, 0, INK),
                ("tth", r"$2\theta$", 0, 0, INK), ("sample", "sample", 0, 0, INK), ("detector", "detectors", 0, 0, INK),
                ("hw", r"$\hbar\omega=E_i-E_f$,   $\mathbf{Q}=\mathbf{k}_i-\mathbf{k}_f$", 0, 0, INK)],
    "photo": [("thz", r"THz, $\mathbf{E}(\omega)$", 128, 0, "#138a5f"), ("flow", r"$\mathbf{j}^{s}$", 0, 54, SPIN),
              ("pt", "Pt", 0, 40, INK), ("V", r"$V_{\rm ISHE}$", 0, -54, INK), ("mu_plus", r"$\mu_m>0$", 0, 0, SPIN2),
              ("mu_minus", r"$\mu_m<0$", 0, 0, "#a3386a"), ("back", "backflow", 0, 0, INK)] + AXES,
}
setup, png, out = sys.argv[1:4]
img = mpimg.imread(png); c = json.load(open(png.replace(".png", "_coords.json")))
H, W = img.shape[:2]
fig = plt.figure(figsize=(W / 150, H / 150), dpi=150); ax = fig.add_axes([0, 0, 1, 1]); ax.imshow(img); ax.axis("off")
for key, text, dx, dy, col in SPECS[setup]:
    if key in c:
        x, y = c[key]; ax.text(x + dx, y + dy, text, color=col, ha="center", va="center")
fig.savefig(out, dpi=150, transparent=True); fig.savefig(out.replace(".png", ".pdf"), transparent=True)
print("labels ->", out)
