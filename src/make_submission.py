"""Build a self-contained journal upload package from a journal copy's main.tex.

    python3 src/make_submission.py <journal dir> <zip name>
    e.g. python3 src/make_submission.py papers/01-architecture-comparison/mlwa paper1_mlwa_submission

Elsevier's submission system compiles the uploaded files in one folder, so a
main.tex that reads ../ files or sub-files does not compile there. This script
writes <journal dir>/submission/ and <journal dir>/<zip name>.zip with:

  main.tex   every \\input and \\tabrows file written in (recursively), and the
             compiled bibliography (.bbl) in place of \\bibliography
  figures and plot data, flat beside main.tex
  the Elsevier template files (cas-dc.cls, cas-common.sty, cas-model2-names.bst)
  and thumbnails/ copied byte for byte (cas-common.sty loads thumbnails/ itself)

The journal copy itself is not changed. The package is generated: edit the
journal copy and the shared files, then rerun. The script compiles the package
in an empty folder and stops if it fails or a reference is undefined.
"""
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

TEMPLATE = ["cas-dc.cls", "cas-common.sty", "cas-model2-names.bst"]
GRAPHIC_EXT = ["", ".pdf", ".png", ".jpg", ".jpeg"]


def split_comment(line):
    """(code, comment) at the first unescaped %."""
    m = re.search(r"(?<!\\)%", line)
    return (line, "") if m is None else (line[:m.start()], line[m.start():])


def on_code(text, fn):
    """Apply fn to the code part of every line, leaving comments alone."""
    out = []
    for line in text.split("\n"):
        code, com = split_comment(line)
        out.append(fn(code) + com)
    return "\n".join(out)


class Package:
    def __init__(self, jdir):
        self.jdir = jdir.resolve()
        self.search = [self.jdir]           # filled from \graphicspath
        self.assets = {}                    # flat name -> source path

    def find(self, name, base, exts):
        for d in [base] + self.search:
            for e in exts:
                p = (d / (name + e)).resolve()
                if p.is_file():
                    return p
        sys.exit(f"cannot find {name} (from {base})")

    def asset(self, path):
        flat = path.name
        if flat in self.assets and self.assets[flat] != path:
            sys.exit(f"two different files would both be named {flat}")
        self.assets[flat] = path
        return flat

    def expand(self, text, base, depth=0):
        if depth > 10:
            sys.exit("\\input nesting too deep")

        def inp(mo):
            p = self.find(mo.group(2), base, [".tex", ""])
            body = self.expand(p.read_text(encoding="utf-8"), base, depth + 1)
            if mo.group(1) == "tabrows":
                return body.rstrip("\n") + "\n"
            # LaTeX's \input gives a space for the file's last line end and another
            # for the rest of the calling line; the empty group keeps both, so the
            # spacing (e.g. of a centred figure) is exactly as in the journal copy
            return body.rstrip("\n") + "\n{}"

        def gfx(mo):
            p = self.find(mo.group(2), base, GRAPHIC_EXT)
            return mo.group(1) + "{" + self.asset(p) + "}"

        def dat(mo):
            p = self.find(mo.group(1), base, [""])
            return "{" + self.asset(p) + "}"

        def line(code):
            # figures and data first, so text written in below is not processed twice
            code = re.sub(r"(\\includegraphics(?:\[[^\]]*\])?)\{([^}]+)\}", gfx, code)
            code = re.sub(r"\{([^{}\s]+\.(?:dat|csv))\}", dat, code)
            code = re.sub(r"\\(input|tabrows)\{([^}]+)\}", inp, code)
            return code
        return on_code(text, line)

    def build(self, zipname):
        src = (self.jdir / "main.tex").read_text(encoding="utf-8")
        gp = re.search(r"^\\graphicspath\{((?:\{[^}]*\})+)\}\s*\n", src, re.M)
        if gp:
            self.search += [(self.jdir / d).resolve() for d in re.findall(r"\{([^}]*)\}", gp.group(1))]
            src = src.replace(gp.group(0), "")
        # the expandable-\input helper is no longer needed once rows are written in
        src = re.sub(r"^%[^\n]*Expandable \\input[^\n]*\n", "", src, flags=re.M)
        src = re.sub(r"^\\makeatletter\\newcommand\{\\tabrows\}[^\n]*\n", "", src, flags=re.M)
        bib = re.search(r"\\bibliography\{([^}]+)\}", src)
        bibs = [self.find(b.strip(), self.jdir, [".bib"]) for b in bib.group(1).split(",")]
        src = src.replace(bib.group(0), "\\bibliography{" + ",".join(f"bib{i}" for i in range(len(bibs))) + "}")
        src = self.expand(src, self.jdir)

        code = "\n".join(split_comment(l)[0] for l in src.split("\n"))
        bad = re.findall(r"\.\./[^\s}]+", code)
        if bad:
            sys.exit(f"paths outside the package remain: {bad}")

        out = self.jdir / "submission"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir()
        for f in TEMPLATE:
            shutil.copy2(self.jdir / f, out / f)
        shutil.copytree(self.jdir / "thumbnails", out / "thumbnails")
        for flat, p in self.assets.items():
            shutil.copy2(p, out / flat)

        # compile once with the .bib files to get the .bbl, then write it in
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            shutil.copytree(out, tmp, dirs_exist_ok=True)
            (tmp / "main.tex").write_text(src, encoding="utf-8")
            for i, b in enumerate(bibs):
                shutil.copy2(b, tmp / f"bib{i}.bib")
            r = subprocess.run(["tectonic", "-X", "compile", "--keep-intermediates", "main.tex"],
                               cwd=tmp, capture_output=True, text=True)
            if r.returncode != 0:
                sys.exit("first build failed:\n" + (r.stdout + r.stderr)[-3000:])
            bbl = (tmp / "main.bbl").read_text(encoding="utf-8")
        bibcmd = re.search(r"\\bibliography\{bib[^}]*\}", src).group(0)
        src = re.sub(r"^\\bibliographystyle\{[^}]*\}\n", "", src, flags=re.M)
        src = src.replace(bibcmd, "% bibliography (compiled from the .bib files)\n" + bbl.rstrip("\n"))
        src = ("%% SUBMISSION PACKAGE, generated by src/make_submission.py from the journal\n"
               "%% copy's main.tex and the files it reads. Do not edit here: edit the\n"
               "%% journal copy, then rerun the script.\n" + src)
        (out / "main.tex").write_text(src, encoding="utf-8")

        # check: compiles on its own in an empty folder
        with tempfile.TemporaryDirectory() as tmp:
            shutil.copytree(out, tmp, dirs_exist_ok=True)
            r = subprocess.run(["tectonic", "-X", "compile", "main.tex"],
                               cwd=tmp, capture_output=True, text=True)
            log = r.stdout + r.stderr
            if r.returncode != 0 or re.search(r"[Uu]ndefined", log):
                sys.exit("package build failed or has undefined references:\n" + log[-3000:])
            shutil.copy2(Path(tmp) / "main.pdf", out / "main.pdf")

        z = self.jdir / f"{zipname}.zip"
        if z.exists():
            z.unlink()
        n = 0
        with zipfile.ZipFile(z, "w", zipfile.ZIP_DEFLATED) as zf:
            for p in sorted(out.rglob("*")):
                if p.is_file() and p.name != "main.pdf":
                    zf.write(p, p.relative_to(out))
                    n += 1
        print(f"wrote {out} and {z.name}: {n} files")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    Package(Path(sys.argv[1])).build(sys.argv[2])
