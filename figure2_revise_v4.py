#!/usr/bin/env python
"""
figure2_revise_v4.py -- Figure 2 fan (v3, Panel C omitted) in four Okabe-Ito hues.

Only the hue changes. The figure is drawn by figure2_revise.build_fan_v3
(unmodified) with kind="single_hue". That scheme's base colour is hard-coded as
Okabe-Ito blue in exactly two places -- _scheme_symmetric (the band fills and
median line) and _gradient_stops (the key's core stop) -- plus the colour name in
_KIND_LABEL (used in the title). For each variant those three are swapped for
the duration of one build, then restored. Everything else (bands, lightness
steps 0.88/0.68/0.46/0.16, ranked-ambition construction, legend key, caption
including "NOT a confidence interval") is the original code path.

The ramp stays monotonic: same lightness steps, light (outer) -> dark (inner),
in the same direction for every hue. No diverging palette.

Outputs (default figures_n2o_revise/):
    figure2_revise_fan_v4_{blue,vermillion,bluishgreen,purple}.{pdf,png}
    figure2_revise_fan_v4_notes.txt
Run:  python figure2_revise_v4.py [--outdir DIR]
"""
import argparse
import contextlib
import os

import matplotlib

matplotlib.use("Agg")

import figure_style as fs  # noqa: E402
import figure2_revise as f2  # noqa: E402

ORIGINAL_BASE = "#0072B2"
HUES = {   # suffix -> (Okabe-Ito colour, name used in the title)
    "blue": ("#0072B2", "Okabe-Ito blue"),
    "vermillion": ("#D55E00", "Okabe-Ito vermillion"),
    "bluishgreen": ("#009E73", "Okabe-Ito bluish green"),
    "purple": ("#CC79A7", "Okabe-Ito reddish purple"),
}


@contextlib.contextmanager
def single_hue_base(base, name):
    """Temporarily swap the single_hue base colour inside figure2_revise."""
    original_scheme = f2._scheme_symmetric
    original_stops = f2._gradient_stops
    original_label = f2._KIND_LABEL["single_hue"]

    def scheme(kind):
        if kind == "single_hue":   # identical to the original, base colour swapped
            return dict(outer=fs._set_lightness(base, 0.88), middle=fs._set_lightness(base, 0.68),
                        inner=fs._set_lightness(base, 0.46), center=fs._set_lightness(base, 0.16))
        return original_scheme(kind)

    def stops(scheme_result, kind):
        result = original_stops(scheme_result, kind)
        if kind == "single_hue":   # the only hard-coded colour in this function
            result["pct50"] = fs._set_lightness(base, 0.22)
        return result

    f2._scheme_symmetric = scheme
    f2._gradient_stops = stops
    f2._KIND_LABEL["single_hue"] = original_label.replace("Okabe-Ito blue", name)
    try:
        yield
    finally:
        f2._scheme_symmetric = original_scheme
        f2._gradient_stops = original_stops
        f2._KIND_LABEL["single_hue"] = original_label


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--outdir", default="figures_n2o_revise")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    if "Okabe-Ito blue" not in f2._KIND_LABEL["single_hue"]:
        raise ValueError("figure2_revise._KIND_LABEL['single_hue'] no longer names "
                         "'Okabe-Ito blue' -- the original script changed; re-check before swapping.")
    D = f2.load_all()
    written = []
    for suffix, (base, name) in HUES.items():
        out = f"figure2_revise_fan_v4_{suffix}"
        with single_hue_base(base, name):
            f2.build_fan_v3(D, "single_hue", args.outdir, out, show_panelC=False)
        written += [os.path.join(args.outdir, f"{out}.{e}") for e in ("pdf", "png")]

    notes = [
        "figure2_revise_fan_v4 -- hue variants of figure2_revise_fan_v3_single_hue_noC", "=" * 70, "",
        "Drawn by figure2_revise.build_fan_v3(kind='single_hue', show_panelC=False), unmodified.",
        "Only the base hue changes (lightness steps outer/middle/inner/median = 0.88/0.68/0.46/0.16,",
        "key core 0.22 -- same for every hue, so the ramp is monotonic light->dark everywhere).", "",
        *[f"  _v4_{s:<12} {b}  ({n})" for s, (b, n) in HUES.items()], "",
        "_v4_blue is the unchanged baseline (should match figure2_revise_fan_v3_single_hue_noC).",
    ]
    notes_path = os.path.join(args.outdir, "figure2_revise_fan_v4_notes.txt")
    with open(notes_path, "w") as f:
        f.write("\n".join(notes) + "\n")
    written.append(notes_path)
    print("Wrote:\n  " + "\n  ".join(written))


if __name__ == "__main__":
    main()
