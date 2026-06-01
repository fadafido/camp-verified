#!/usr/bin/env python3
"""Resolve @@bibkey@@ citation tokens in the CAMP A2 source markdown into
IEEE-numbered [n] citations (in order of first appearance) and generate the
reference list from ResearchRabbit.bib. Reports any token whose key is not in
the .bib. British English, vendor-neutral; does not invent references."""
import re, sys, pathlib

ROOT = pathlib.Path(__file__).parent
SRC = ROOT / "CAMP_A2_paper.src.md"
BIB = ROOT / "sources" / "ResearchRabbit.bib"
OUT = ROOT / "CAMP_A2_paper.md"


def parse_bib(text):
    entries = {}
    for m in re.finditer(r"@\w+\{([^,]+),(.*?)\n\}", text, re.S):
        key = m.group(1).strip()
        body = m.group(2)
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*\{(.*?)\}", body, re.S):
            fields[fm.group(1).strip().lower()] = " ".join(fm.group(2).split())
        entries[key] = fields
    return entries


def fmt_authors(raw):
    """Convert 'Last, First and Last, First' -> 'F. Last, G. Other'. IEEE style."""
    authors = [a.strip() for a in raw.split(" and ") if a.strip()]
    out = []
    for a in authors:
        if "," in a:
            last, first = [p.strip() for p in a.split(",", 1)]
        else:
            parts = a.split()
            last, first = parts[-1], " ".join(parts[:-1])
        initials = ""
        for tok in re.split(r"[\s\-]+", first):
            tok = tok.strip(".")
            if tok:
                initials += tok[0].upper() + ". "
        out.append((initials + last).strip())
    if len(out) > 6:
        return ", ".join(out[:6]) + ", et al."
    if len(out) > 1:
        return ", ".join(out[:-1]) + " and " + out[-1]
    return out[0] if out else "Anon."


def fmt_ref(n, f):
    title = re.sub(r"<[^>]+>", "", f.get("title", "")).strip().rstrip(".")
    title = title.replace("‐", "-")
    authors = fmt_authors(f.get("author", ""))
    journal = f.get("journal", "").strip()
    year = f.get("year", "").strip()
    doi = f.get("doi", "").strip()
    s = f"[{n}] {authors}, “{title},”"
    if journal:
        s += f" *{journal}*,"
    if year:
        s += f" {year},"
    s = s.rstrip(",") + "."
    if doi:
        s += f" doi: {doi}."
    return s


def main():
    bib = parse_bib(BIB.read_text())
    md = SRC.read_text()

    order = []
    missing = []

    def repl(m):
        key = m.group(1)
        if re.match(r"^(FIG|TABLE)\d+$", key):
            return m.group(0)  # figure/table placeholder, left for the docx builder
        if key not in bib:
            missing.append(key)
            return "[CITE-NEEDED]"
        if key not in order:
            order.append(key)
        return f"[{order.index(key) + 1}]"

    md = re.sub(r"@@([A-Za-z0-9_]+)@@", repl, md)

    # collapse "[1] [2] [3]" runs of adjacent citations into "[1], [2], [3]"
    md = re.sub(r"(\[\d+\])\s+(?=\[\d+\])", r"\1, ", md)

    refs = "\n\n".join(fmt_ref(i + 1, bib[k]) for i, k in enumerate(order))
    md = md.replace("<<REFERENCES>>", refs)

    # Intermediate kept WITH @@FIG@@/@@TABLE@@ placeholders for the docx builder.
    (ROOT / "CAMP_A2_paper.placeholders.md").write_text(md)

    # Human-readable deliverable: expand placeholders to captions + inline tables.
    FIGCAP = {
        "FIG1": "**Fig. 1.** End-to-end CAMP architecture (GraphSAGE encoder → MaskablePPO policy → eligibility mask → feasible next-term set). *[figure: figures/F1_architecture.png]*",
        "FIG2": "**Fig. 2.** RL training curves for the three per-institution CAMP policies. *[figure: figures/F2_rl_training_curves.png]*",
        "FIG3": "**Fig. 3.** Seven-model comparison on the 6,606-sample test set. *[figure: figures/F3_model_comparison_bars.png]*",
        "FIG4": "**Fig. 4.** Component ablation; removing the mask flips violations 0.000 → 0.414. *[figure: figures/F4_ablation.png]*",
        "FIG5": "**Fig. 5.** Representative institutional prerequisite DAG. *[figure: figures/F5_prereq_graph.png]*",
        "FIG6": "**Fig. 6.** Subgroup fairness; violation rate 0.000 in every subgroup. *[figure: figures/F6_fairness.png]*",
        "FIG7": "**Fig. 7.** Permutation feature importance for CAMP. *[figure: figures/F7_xai.png]*",
    }
    TBLFILE = {
        "TABLE1": ("tables/T1_dataset_overview.md", "**Table 1.** CAP-Bench per-institution overview."),
        "TABLE2": ("tables/T2_model_comparison.md", "**Table 2.** Seven-model comparison on the test split (n = 6,606)."),
        "TABLE3": ("tables/T3_ablation.md", "**Table 3.** Component ablation (CAMP-full 200k; variants 100k)."),
        "TABLE4": ("tables/T4_statistical_significance.md", "**Table 4.** Statistical significance, five-seed stability and ANOVA."),
        "TABLE5": ("tables/T5_fairness.md", "**Table 5.** Subgroup fairness across six attributes."),
        "TABLE6": ("tables/T6_per_institution.md", "**Table 6.** Per-institution CAMP results with Deep NN contrast."),
    }

    def expand(m):
        key = m.group(1)
        if key in FIGCAP:
            return FIGCAP[key]
        f, cap = TBLFILE[key]
        return cap + "\n\n" + (ROOT / f).read_text().strip()

    human = re.sub(r"@@(FIG\d|TABLE\d)@@", expand, md)
    OUT.write_text(human)

    print(f"Citations resolved: {len(order)} unique references, in order of appearance.")
    print(f"Tokens with no .bib entry (should be empty): {missing}")
    print("Reference keys used (IEEE order):")
    for i, k in enumerate(order):
        print(f"  [{i+1}] {k}")
    if missing:
        print("ERROR: missing keys present!", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
