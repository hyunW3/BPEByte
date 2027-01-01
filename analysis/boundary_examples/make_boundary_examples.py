#!/usr/bin/env python3
"""fig:boundary_examples_hs / fig:boundary_examples_arc: per-model parsing boundaries on one HellaSwag and one
ARC-Easy item, rendered as LaTeX from boundary5_starts.json (patch start byte offsets per model).

The submitted figures were typeset by hand from this JSON; this script writes the same LaTeX (verified
against the paper up to the blank line after \\begin{quote} in the HellaSwag figure). A highlighted byte
starts a parsing unit; offset 0 is never highlighted (the boundary before it belongs to BOS). BLT is the
"BLT-rel" entry (released threshold 1.335); "BLT-t1609" (theta=1.61) is used by
scripts/probes/ext_ci/make_blt_threshold_appendix.py.

    python analysis/boundary_examples/make_boundary_examples.py [<boundary5_starts.json>] [<out_dir>]
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = [("Llama", "Transformer"), ("AU-Net", "AUNet"), ("BPEByte", "BPEByte"), ("H-Net", "H-Net"), ("BLT-rel", "BLT")]
FIGS = [("hellaswag", "boundary_examples_hs", "a HellaSwag"), ("arc_easy", "boundary_examples_arc", "an ARC-Easy")]
ESC = {" ": r"\textvisiblespace{}", "\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "_": r"\_", "%": r"\%",
       "$": r"\$", "&": r"\&", "#": r"\#", "^": r"\^{}", "~": r"\~{}"}


def render(text, starts):
    s = set(starts) - {0}
    return "".join((f"\\bb{{{ESC.get(c, c)}}}" if i in s else ESC.get(c, c)) + r"\allowbreak{}" for i, c in enumerate(text))


def figure(item, label, name):
    t = item["text"]
    n = len(t.encode())
    out = [r"\begin{figure*}[t]", r"\begin{quote}\footnotesize\ttfamily\raggedright\setlength{\emergencystretch}{3em}"]
    for key, title in ROWS:
        s = item[key]
        out += [f"\\textbf{{{title}}} ({len(s)} patches, {n / len(s):.1f}~B/patch):\\\\[1pt]", render(t, s) + r"\\[6pt]"]
    out += [r"\end{quote}",
            r"\caption{\changed{\textbf{Parsing boundaries of each model on " + name + r" example.} Highlighted bytes (\bb{pink}) "
            r"follow the per-model convention of Appendix~\ref{app:boundary_examples}. The first byte is not highlighted: "
            r"the boundary before it belongs to BOS ($b_0{=}1$; Appendix~\ref{app:architecture}), which is omitted here.}}",
            f"\\label{{fig:{label}}}", r"\end{figure*}"]
    return "\n".join(out) + "\n"


def main():
    src = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "boundary5_starts.json")
    out = sys.argv[2] if len(sys.argv) > 2 else "figure_appendix"
    D = json.load(open(src))
    os.makedirs(out, exist_ok=True)
    for key, label, name in FIGS:
        p = os.path.join(out, f"{label}.tex")
        open(p, "w").write(figure(D[key], label, name))
        print("wrote", p)


if __name__ == "__main__":
    main()
