"""Split the generated p*_tables.tex into one file per table (tab_<label>.tex) so each
can be placed next to its Part; wide tables are scaled to the text width."""
import re, pathlib
WIDE = {"p1c", "p2corr", "p2lag"}
for f in ["p1_tables.tex", "p2_tables.tex", "p3_tables.tex"]:
    s = pathlib.Path(f).read_text()
    for t in re.findall(r"\\begin\{table\}.*?\\end\{table\}", s, flags=re.S):
        lab = re.search(r"\\label\{tab:([a-z0-9]+)\}", t).group(1)
        if lab in WIDE:
            t = t.replace(r"\begin{tabular}", r"\resizebox{\linewidth}{!}{\begin{tabular}").replace(r"\end{tabular}", r"\end{tabular}}")
        pathlib.Path(f"tab_{lab}.tex").write_text(t + "\n")
        print("wrote", lab)
