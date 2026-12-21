"""Render the S.T2.3 comparison from spectral_transitions.py output. Requires Matplotlib."""
import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

from astropy.io import fits
import matplotlib as mpl
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from ncu_salsa_rt4 import load_transition_registry

BOUNDED, NATIVE, EXACT = MODES = ("legacy_bounded", "native", "legacy_exact")
POLS = ("LHC", "RHC", "I", "V")
INK, BLUE, ORANGE, TEAL, MUTED = "#12273c", "#144d94", "#c74811", "#008477", "#486076"
STYLES = {
    BOUNDED: dict(color=BLUE, lw=2.3),
    NATIVE: dict(color=ORANGE, lw=1.15),
    EXACT: dict(color=TEAL, lw=1.4, ls=(0, (3, 2))),
}
mpl.rcParams.update({
    "font.size": 9, "text.color": INK, "axes.labelcolor": INK, "axes.titleweight": "bold",
    "axes.edgecolor": "#a0b2c2", "axes.spines.right": False, "axes.spines.top": False,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": "#dde5eb",
    "grid.linewidth": .55, "axes.axisbelow": True, "axes.formatter.useoffset": False,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 225, "path.simplify": False,
})


def heading(fig, title, caption):
    fig.text(.067, .961, "NCU SALSA     /     RT4     •     S.T2.3", color=TEAL, weight="bold", size=10)
    fig.text(.067, .911, title, size=21, weight="bold")
    fig.text(.067, .875, caption, size=10, color=MUTED)


def legend(fig, labels, x=.067):
    fig.legend([Line2D([], [], **STYLES[m]) for m in MODES], labels, ncol=3, handlelength=3,
               loc="upper left", bbox_to_anchor=(x, .854), borderaxespad=0, columnspacing=2)


def save(fig, pdf, directory, name):
    fig.savefig(directory / f"{name}.png")
    pdf.savefig(fig)
    plt.close(fig)


def transfer(registry):
    line = registry["ch3oh_6668"]
    ref = line.reduction_frequency_hz
    lab = (line.laboratory_frequency_hz - ref) / 1000
    low, high = [(v - ref) / 1000 for v in line.correction_range_hz]
    left = -(ref % 1_000_000) / 1000
    right = left + 1000
    fig, axes = plt.subplots(1, 2, figsize=(13, 8.3))
    fig.subplots_adjust(left=.085, right=.965, bottom=.195, top=.74, wspace=.28)
    heading(fig, "Three ways to handle a RAW declaration",
            "Methanol  •  Each axis shows the frequency offset from the RT4 reference of 6668.518 MHz.")
    legend(fig, ["Bounded default", "Native", "Historical integer matching"])
    for ax, span, title in zip(axes, (665, 4), ("A    Integer-MHz bucket", "B    Correction interval")):
        ax.set_title(title, loc="left", pad=14, size=12)
        ax.axvspan(low, high, color="#e1effc", zorder=-1)
        ax.plot([-span, span], [-span, span], **STYLES[NATIVE], zorder=4)
        for mode, a, b in ((BOUNDED, low, high), (EXACT, left, right)):
            # Piecewise segments prevent fictitious sloping connections across jumps.
            for x1, x2 in ((-span, a), (b, span)):
                if -span <= x1 < x2 <= span:
                    ax.plot([x1, x2], [x1, x2], **STYLES[mode])
            ax.plot([max(-span, a), min(span, b)], [0, 0], **STYLES[mode])
        for x, inclusive in ((left, True), (right, False)) if span > 10 else ((low, True), (high, True)):
            color = TEAL if span > 10 else BLUE
            ax.axvline(x, lw=1, color=color, ls=":")
            ax.scatter([x, x], [0, x], facecolors=[color, "white"] if inclusive else ["white", color],
                       edgecolors=color, linewidths=1.6, s=48, zorder=5)
        ax.set(xlim=(-span, span), ylim=(-span, span), xlabel="Declared REST offset (kHz)",
               ylabel="Effective REST offset (kHz)")
    axes[0].set_xticks([-518, -250, 0, 250, 482])
    axes[0].text(.08, .9, "6668 ≤ REST < 6669 MHz", transform=axes[0].transAxes, color=TEAL, weight="bold")
    axes[1].axvline(lab, ls="-.", lw=1.3, color="#7c388e")
    axes[1].text(lab-.09, 3.38, "Laboratory center  +1.2 kHz", ha="right", color="#7c388e", weight="bold")
    axes[1].text(0, -3.2, "−2 to +2 kHz\ninclusive", ha="center", color=BLUE, weight="bold")
    fig.text(.067, .092, "Filled points include the endpoint. Open points exclude it. Coincident curves share the same effective frequency.", size=10)
    fig.text(.067, .055, "Breckenridge & Kukolich (1995), Table 1, report 6668.5192 ± 0.0008 MHz (2σ). The PI selected the ±2 kHz operating interval.", color=MUTED)
    return fig


def title(name):
    target, day = name.rsplit("_", 1)
    target = {"cepa": "Cep A"}.get(target, target.upper().replace("P", "."))
    return f"{target}   /   {datetime.strptime(day, '%Y%m%d'):%d %b %Y}"


def spectra(observation, arrays, variant, unit):
    name = observation["name"]
    base, native, exact = (arrays[m] for m in MODES)
    velocities = base["LHC_velocity"]
    intensity = f"{variant}_I"
    idx = np.argmax(base[intensity][25:-25]) + 25
    cut = slice(max(0, idx-29), idx+30)
    moved = np.argmax(native[intensity][25:-25]) + 25
    delta_v = native["LHC_velocity"][moved] - velocities[idx]
    fig, axes = plt.subplots(4, 3, figsize=(14, 10.1))
    fig.subplots_adjust(left=.081, bottom=.126, top=.755, right=.973, hspace=.45, wspace=.27)
    raw = observation[NATIVE]
    info = "FS   /   calibrated" if variant == "calibrated" else "ON–OFF   /   unscaled"
    heading(fig, title(name),
            f"{info}   •   {raw['pairs']} pairs   •   RAW {raw['rest']:.6f} MHz   •   "
            f"Interior Stokes I maximum, native minus bounded   {moved-idx:+d} ch   /   {delta_v:+.6f} km/s")
    legend(fig, ["Bounded", "Native", "Exact"])
    legend(fig, ["Bounded − exact", "Native − bounded", "Native − exact"], x=.591)
    for ax, label in zip(axes[0], ("Full spectrum", "Stokes I peak region", "Pairwise differences, full band")):
        ax.set_title(label, loc="left", size=11, pad=13)
    for pol, row in zip(POLS, axes, strict=True):
        key = f"{variant}_{pol}"
        row[0].set_ylabel(f"{pol}   ({unit})", weight="bold")
        row[0].axvspan(velocities[cut][0], velocities[cut][-1], color="#ccdeee", alpha=.55)
        for mode in MODES:
            x, y = arrays[mode]["LHC_velocity"], arrays[mode][key]
            row[0].plot(x, y, **STYLES[mode])
            row[1].plot(x[cut], y[cut], **STYLES[mode])
        row[2].plot(velocities, base[key]-exact[key], **STYLES[BOUNDED])
        row[2].plot(velocities, native[key]-base[key], **STYLES[NATIVE])
        row[2].plot(velocities, native[key]-exact[key], **STYLES[EXACT])
        if np.array_equal(native[key], base[key]):
            row[2].set_yticks([0])
            row[2].text(.5, .65, "All three rows coincide", ha="center", transform=row[2].transAxes, color=MUTED)
        for ax in row:
            ax.margins(x=.012, y=.12)
            ax.xaxis.set_major_locator(MaxNLocator(6))
            ax.tick_params(labelsize=8, length=3)
    for ax in axes[-1]:
        ax.set_xlabel("Radio velocity  (km/s)")
    fig.text(.08, .052, "The shaded window spans 59 channels around the bounded I maximum after excluding 25 channels per edge. Each overlay uses its own working axis.", color=MUTED)
    fig.text(.08, .031, f"Residuals ({unit}) compare equal channel indices on the bounded velocity axis. Bounded and exact agree throughout. The two native residual curves overlap.", color=MUTED)
    return fig


def comparisons(rows):
    fig, axes = plt.subplots(4, 4, figsize=(14, 9.5), sharex="col")
    fig.subplots_adjust(left=.171, bottom=.133, top=.763, right=.974, hspace=.36, wspace=.25)
    heading(fig, "Four declarations at 6668.519 MHz",
            "Native minus bounded on calibrated working rows. Exact minus bounded is zero for every measurement.")
    fig.text(.068, .832, "●   LHC         ▲   RHC         ■   Stokes I         ◆   Stokes V", color=BLUE, weight="bold")
    for ax, label in zip(axes[0], ("Interior maximum", "Peak amplitude", "Signed full-band integral", "Pooled noise")):
        ax.set_title(label, loc="left", size=10, pad=13)
    fields = ("interior_velocity_kms", "interior_peak", "integral", "noise")
    units = ("Δ velocity (km/s)", "Δ amplitude (Jy)", "Δ integral (Jy km/s)", "Δ noise (Jy)")
    targets = sorted({r["archive"] for r in rows if r["correction_hz"] != 0})
    for axes_row, target in zip(axes, targets, strict=True):
        values = {(r["pol"], r["policy"]): r for r in rows if r["archive"] == target and r["unit"] == "Jy"}
        axes_row[0].set_ylabel(title(target).replace("   /   ", "\n"), rotation=0, labelpad=60,
                               va="center", weight="bold", ha="center")
        for ax, field in zip(axes_row, fields, strict=True):
            ax.axvline(0, color=TEAL, lw=1.4, ls="--")
            for j, (pol, marker) in enumerate(zip(POLS, ("o", "^", "s", "D"))):
                delta = values[pol, NATIVE][field] - values[pol, BOUNDED][field]
                ax.plot([0, delta], [j, j], color=BLUE, lw=1)
                ax.scatter(delta, j, s=34, color=BLUE, marker=marker, zorder=3)
            ax.set(yticks=range(4), yticklabels=POLS, ylim=(3.6, -.6))
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.tick_params(labelsize=8, length=0)
            ax.margins(x=.1)
    for ax, label in zip(axes[-1], units):
        ax.set_xlabel(label, labelpad=6)
    fig.text(.068, .051, "Each maximum is the highest signed sample after omitting 25 channels per edge. Competing peaks can change rank. Velocity differences do not measure absolute errors.", color=MUTED)
    fig.text(.068, .029, "Integrals use trapezoids over all working channels. Noise uses the established pooled final-spectrum windows. The remaining 14 archives show zero differences.", color=MUTED)
    return fig


def collect(directory, observations):
    rows, headers = [], {}
    for observation in observations:
        name = observation["name"]
        headers[name] = {}
        for mode in MODES:
            metrics = observation[mode]
            folder = directory / name / mode
            headers[name][mode] = {}
            with np.load(folder / "diagnostics.npz") as data:
                for variant, measurements in metrics["metrics"].items():
                    header = fits.getheader(folder / f"{variant}.fits", 1)
                    headers[name][mode][variant] = dict(header)
                    for pol in POLS:
                        samples = data[f"{variant}_{pol}"]
                        index = np.argmax(samples[25:-25]) + 25
                        rows.append(dict(archive=name, policy=mode, pol=pol,
                                         unit="K" if variant == "unscaled" else "Jy",
                                         declared_mhz=observation[NATIVE]["rest"], effective_mhz=metrics["rest"],
                                         correction_hz=header.get("RCORR1", metrics["rest"]*1e6-observation[NATIVE]["rest"]*1e6),
                                         rotation=metrics["rotation"], interior_channel=int(index+1),
                                         interior_velocity_kms=data["LHC_velocity"][index], interior_peak=samples[index],
                                         **measurements[pol]))
    (directory / "headers.json").write_text(json.dumps(headers, indent=2, allow_nan=False))
    with (directory / "measurements.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    output = parser.parse_args().output
    directory = output / "data"
    observations = json.loads((directory / "comparison.json").read_text())
    registry = load_transition_registry()
    for obs in observations:
        assert fits.getheader(directory / obs["name"] / BOUNDED / "unscaled.fits", 1)["TRNSHA"] == registry.digest
    rows = collect(directory, observations)
    with PdfPages(output / "comparison.pdf", metadata={"Title": "RT4 REST comparison • SALSA S.T2.3"}) as pdf:
        save(transfer(registry), pdf, output, "normalization")
        save(comparisons(rows), pdf, output, "measurements")
        for obs in sorted(observations, key=lambda o: (o[BOUNDED]["rest"] == o[NATIVE]["rest"], o["name"])):
            arrays = {}
            for mode in MODES:
                with np.load(directory / obs["name"] / mode / "diagnostics.npz") as data:
                    arrays[mode] = dict(data)
            variant, unit = ("calibrated", "Jy") if obs[NATIVE]["factors"] else ("unscaled", "K")
            save(spectra(obs, arrays, variant, unit), pdf, output, obs["name"])


if __name__ == "__main__":
    main()
