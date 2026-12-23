"""
gate_tex_xref.py -- class-independent source-integrity gate (r25).

Checks, WITHOUT needing any document class installed:
  X-1  every \\ref / \\eqref / \\cref target has a \\label
  X-2  every \\cite key has a \\bibitem
  X-3  every \\bibitem is cited at least once (no orphan references)
  X-4  no duplicate \\label
  X-5  \\begin/\\end balanced for every environment used
Optional (reported, never silently claimed):
  X-6  three-pass pdflatex build of the NORMATIVE source: PASS only if the
       class file resolves AND the log has no undefined references or
       citations and no fatal error; SKIPPED (explicitly) if the class is
       not installed.  X-6 certifies reference resolution only, NOT layout.
  X-7  layout audit of the X-6 log: FAIL on any "A float is stuck" or any
       overfull hbox/vbox above LAYOUT_PT (2 pt); underfull boxes reported.

Exit code (r28): 1 if any of X-1..X-5 fails OR X-6 returns FAIL.  X-6 SKIPPED alone
leaves the default exit code at 0 but is printed so it can never be mistaken for
PASS.  With --release, X-6 AND X-7 must be PASS: a SKIPPED build fails the gate.

usage: python3 gate_tex_xref.py <file.tex> [--release]
"""
import re, sys, os, subprocess, tempfile, shutil, collections

def audit(path):
    s = open(path, encoding="utf-8").read()
    body = re.sub(r"(?m)(?<!\\)%.*$", "", s)             # strip comments
    labels = re.findall(r"\\label\{([^}]*)\}", body)
    refs   = re.findall(r"\\(?:eq|c|C)?ref\{([^}]*)\}", body)
    cites  = [k.strip() for grp in re.findall(r"\\cite[tp]?\{([^}]*)\}", body) for k in grp.split(",")]
    bibs   = re.findall(r"\\bibitem(?:\[[^\]]*\])?\{([^}]*)\}", body)
    findings = []
    lab = set(labels); bib = set(bibs)
    dangling_refs  = sorted(set(r for r in refs if r not in lab))
    dangling_cites = sorted(set(c for c in cites if c not in bib))
    orphan_bibs    = sorted(b for b in bibs if b not in set(cites))
    dup_labels     = sorted(k for k, v in collections.Counter(labels).items() if v > 1)
    envs = collections.Counter(re.findall(r"\\begin\{([^}]*)\}", body))
    ends = collections.Counter(re.findall(r"\\end\{([^}]*)\}", body))
    unbalanced = sorted(e for e in set(envs) | set(ends) if envs[e] != ends[e])
    def rep(tag, ok, detail):
        print(f"[{'PASS' if ok else 'FAIL'}] {tag}" + (f"  ({detail})" if detail else ""))
        if not ok: findings.append(tag)
    rep("X-1 no dangling \\ref/\\eqref targets", not dangling_refs, f"{len(refs)} refs, {len(lab)} labels" + (f"; DANGLING: {dangling_refs}" if dangling_refs else ""))
    rep("X-2 no dangling \\cite keys",          not dangling_cites, f"{len(set(cites))} cited keys, {len(bib)} bibitems" + (f"; DANGLING: {dangling_cites}" if dangling_cites else ""))
    rep("X-3 no orphan \\bibitem",              not orphan_bibs,   f"ORPHAN: {orphan_bibs}" if orphan_bibs else "")
    rep("X-4 no duplicate \\label",             not dup_labels,    f"DUP: {dup_labels}" if dup_labels else "")
    rep("X-5 environments balanced",            not unbalanced,    f"UNBALANCED: {unbalanced}" if unbalanced else f"{len(envs)} environment types")
    return findings, s

LAYOUT_PT = 2.0   # overfull boxes above this (pt) fail in --release mode; underfull are reported only

def layout_audit(log):
    """X-7: layout audit of a REVTeX build log. Returns (ok, detail). Fatal: any stuck
    float; any overfull hbox/vbox above LAYOUT_PT. Underfull boxes are counted, not fatal."""
    stuck = len(re.findall(r"A float is stuck", log))
    over = [float(x) for x in re.findall(r"Overfull \\[hv]box \(([0-9.]+)pt too", log)]
    under = len(re.findall(r"Underfull \\[hv]box", log))
    big = [x for x in over if x > LAYOUT_PT]
    ok = stuck == 0 and not big
    detail = f"stuck floats={stuck}; overfull boxes={len(over)} (>{LAYOUT_PT}pt: {len(big)}" + (f", max {max(over):.2f}pt" if over else "") + f"); underfull={under}"
    return ok, detail

def try_build(path):
    cls = re.search(r"\\documentclass(?:\[[^\]]*\])?\{([^}]*)\}", open(path, encoding="utf-8").read()).group(1)
    have_cls = subprocess.run(["kpsewhich", cls + ".cls"], capture_output=True, text=True).stdout.strip()
    if not have_cls:
        print(f"[SKIPPED] X-6 normative build: class '{cls}' NOT installed here -- the normative build is NOT certified by this run")
        print(f"[SKIPPED] X-7 layout audit: no normative log")
        return "SKIPPED", "SKIPPED"
    d = tempfile.mkdtemp()
    src_dir = os.path.dirname(os.path.abspath(path))
    for f in os.listdir(src_dir):
        if f.endswith((".tex", ".png", ".pdf", ".jpg", ".bib", ".bst")):
            shutil.copy(os.path.join(src_dir, f), d)
    base = os.path.basename(path)
    for _ in range(3):   # three passes: floats and cross-references both need it
        subprocess.run(["pdflatex", "-interaction=nonstopmode", base], cwd=d, capture_output=True)
    log = open(os.path.join(d, base[:-4] + ".log"), errors="replace").read()
    undef = re.findall(r"(?:Reference|Citation) `([^']*)' .*undefined", log)
    fatal = "Fatal error" in log or "Emergency stop" in log
    ok = (not undef) and (not fatal) and os.path.exists(os.path.join(d, base[:-4] + ".pdf"))
    print(f"[{'PASS' if ok else 'FAIL'}] X-6 reference-resolved normative compilation with {cls} (3 passes): "
          + ("no undefined references/citations, no fatal error, PDF produced" if ok else f"undefined={sorted(set(undef))}, fatal={fatal}")
          + " -- X-6 says nothing about layout; see X-7")
    ok7, det7 = layout_audit(log)
    print(f"[{'PASS' if ok7 else 'FAIL'}] X-7 layout audit: {det7}")
    return ("PASS" if ok else "FAIL"), ("PASS" if ok7 else "FAIL")

if __name__ == "__main__":
    path = [a for a in sys.argv[1:] if not a.startswith("--")]
    path = path[0] if path else "spinor_transport_production.tex"
    findings, _ = audit(path)
    status6, status7 = try_build(path)
    n_static = 5
    release = "--release" in sys.argv
    print("=" * 70)
    print(f"SUMMARY: {n_static - len(findings)}/{n_static} static checks PASS; X-6 build: {status6}; X-7 layout: {status7}"
          + (f"  FAILURES: {findings}" if findings else "  -- static audit green"))
    fail = bool(findings) or status6 == "FAIL" or (release and (status6 != "PASS" or status7 != "PASS"))
    if release and status6 == "SKIPPED":
        print("[FAIL] release mode requires X-6 and X-7 PASS; the normative build was not run here")
    elif release and status7 == "FAIL":
        print("[FAIL] release mode: layout audit failed (stuck float or overfull box above threshold)")
    sys.exit(1 if fail else 0)
