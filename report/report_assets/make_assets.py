"""Generate TikZ concept diagrams and LaTeX tables for the report from results/."""
import csv
import json
from statistics import mean, stdev
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RES = ROOT.parent.parent / "results"
OR = r" $\lor$ "
OUT = ROOT / "generated"
OUT.mkdir(exist_ok=True)


def tex(s):
    # escape an attribute label for LaTeX
    s = s.replace("_", r"\_").replace("&", r"\&")
    s = s.replace("<=", r"$\le$").replace(" < ", r" $<$ ")
    return s


def covers(intents):
    # cover relation of the selected concepts ordered by intent inclusion
    sets = [set(i) for i in intents]
    res = []
    for j, child in enumerate(sets):
        for i, par in enumerate(sets):
            if par < child and not any(par < mid < child for mid in sets):
                res.append((i, j))
    return res


def color(purity, base):
    # red for concepts richer in the positive class than the base rate, blue otherwise
    diff = purity - base
    pct = int(min(abs(diff) / 0.4, 1) * 70) + 10
    return f"pos!{pct}" if diff > 0 else f"neg!{pct}"


def diagram(concepts, base, name, detailed, weights=None, hgap=1.25, vgap=2.6):
    intents = [tuple(c["intent"]) for c in concepts]
    levels = sorted({len(i) for i in intents})
    edges = covers(intents)
    pos = {}
    head = []
    for li, size in enumerate(levels):
        ids = [j for j, i in enumerate(intents) if len(i) == size]
        width = max(len([j for j, i in enumerate(intents) if len(i) == s]) for s in levels)
        offset = (width - len(ids)) / 2
        for k, j in enumerate(ids):
            if detailed:
                # levels are columns from left to right; each column is spread over the full height
                step = (width - 1) / max(len(ids) - 1, 1) if len(ids) > 1 else 0
                y = -(k * step if len(ids) > 1 else (width - 1) / 2) * vgap
                pos[j] = (li * hgap, y)
            else:
                pos[j] = ((offset + k) * hgap, li * vgap)
        if detailed:
            head.append(rf"\node[font=\small\itshape] at ({li*hgap:.2f},{0.9:.2f}) {{level {li+1}: $|B|={size}$}};")
        else:
            head.append(rf"\node[anchor=east,font=\scriptsize\itshape] at ({-0.8:.2f},{li*vgap:.2f}) {{$|B|={size}$}};")
    body = []
    for j, c in enumerate(concepts):
        x, y = pos[j]
        fill = color(c["purity"], base)
        if detailed:
            label = (rf"\textbf{{C{j+1}}}: " + r" $\lor$ ".join(tex(a) for a in c["intent"])
                     + rf"\\ $|A|={c['extent']}$, $p={c['purity']:.2f}$")
            body.append(rf"\node[draw,rounded corners,fill={fill},align=center,font=\scriptsize,text width=5.2cm] (c{j}) at ({x:.2f},{y:.2f}) {{{label}}};")
        else:
            body.append(rf"\node[circle,draw,fill={fill},inner sep=1.5pt,font=\tiny] (c{j}) at ({x:.2f},{y:.2f}) {{{j+1}}};")
    lines = []
    for i, j in edges:
        lab = ""
        if weights is not None and (i + 1) in weights.get(j + 1, {}):
            lab = rf" node[pos=0.82,fill=white,inner sep=1pt,font=\scriptsize] {{{weights[j+1][i+1]:.2f}}}"
        src = f"c{i}.east" if detailed else f"c{i}"
        dst = f"c{j}.west" if detailed else f"c{j}"
        lines.append(rf"\draw[->,gray!70,thick] ({src}) --{lab} ({dst});")
    out = [r"\begin{tikzpicture}[>=stealth]"] + head + body + lines + [r"\end{tikzpicture}"]
    (OUT / f"{name}.tex").write_text("\n".join(out) + "\n")


expl = json.loads((RES / "explanations.json").read_text())
budget = json.loads((RES / "budget_examples.json").read_text())
# positive share of the seed-42 training split (from results/cuts.csv)
base = {"heart": 83 / 181, "credit": 180 / 600}

for name, data in expl.items():
    if name == "heart":
        cs = [dict(intent=c["intent"], extent=c["extent_size"], purity=c["purity"])
              for c in data["concepts"]]
        weights = {c["id"]: {int(i): w for i,w in c["parent_weights"].items()}
                   for c in data["concepts"]}
        diagram(cs, base[name], "diagram_heart_10", True, weights, hgap=8.5, vgap=1.6)
    cs30 = [dict(intent=c["intent"], extent=c["extent"], purity=c["disease_or_risk"])
            for c in budget[name]["30"]]
    diagram(cs30, base[name], f"diagram_{name}_30", False, hgap=0.62, vgap=2.8)
    # appendix table of the 30 selected concepts
    rows = [r"\begin{longtable}{r p{0.68\textwidth} r r r}", r"\toprule",
            r"ID & Intent $B$ (disjunction of attributes) & $|A|$ & $p$ & $w_{\text{out}}$\\", r"\midrule\endhead"]
    for j, c in enumerate(budget[name]["30"]):
        rows.append(rf"C{j+1} & {OR.join(tex(a) for a in c['intent'])} & {c['extent']} & {c['disease_or_risk']:.2f} & {c['term']:+.2f}\\")
    rows += [r"\bottomrule", r"\end{longtable}"]
    (OUT / f"concepts_{name}_30.tex").write_text("\n".join(rows) + "\n")
    # neuron table for N = 10
    rows = []
    for c in data["concepts"]:
        rows.append(rf"C{c['id']} & {OR.join(tex(a) for a in c['intent'])} & {c['extent_size']} & {c['purity']:.2f} & {c['gate']:.2f} & {c['output_weight']:+.2f}\\")
    head = [r"\begin{tabular}{l p{0.55\textwidth} rrrr}", r"\toprule",
            r"ID & Intent & $|A|$ & $p$ & $\gamma$ & $o$\\", r"\midrule"]
    (OUT / f"neurons_{name}_10.tex").write_text("\n".join(head + rows + [r"\bottomrule", r"\end{tabular}"]) + "\n")


def slide_diagram(concepts, base, weights, name):
    # wide layout for slides: level 1 on the bottom row, level 2 on the top row
    intents = [tuple(c["intent"]) for c in concepts]
    levels = sorted({len(i) for i in intents})
    rows = [[j for j, i in enumerate(intents) if len(i) == s] for s in levels]
    width = max(len(r) for r in rows)
    hgap, vgap = 2.25, 3.3
    out = [r"\begin{tikzpicture}[>=stealth]"]
    for li, ids in enumerate(rows):
        offset = (width - len(ids)) / 2
        for k, j in enumerate(ids):
            c = concepts[j]
            label = (rf"\textbf{{C{j+1}}}\\ " + r" $\lor$ ".join(tex(a) for a in c["intent"])
                     + rf"\\ $p={c['purity']:.2f}$")
            out.append(rf"\node[draw,rounded corners,fill={color(c['purity'], base)},align=center,"
                       rf"font=\tiny,text width=2.05cm,inner sep=2pt] (c{j}) at ({(offset+k)*hgap:.2f},{li*vgap:.2f}) {{{label}}};")
    for i, j in covers(intents):
        lab = ""
        if (i + 1) in weights.get(j + 1, {}):
            lab = rf" node[pos=0.75,fill=white,inner sep=1pt,font=\tiny] {{{weights[j+1][i+1]:.2f}}}"
        out.append(rf"\draw[->,gray!70,thick] (c{i}.north) --{lab} (c{j}.south);")
    out.append(r"\end{tikzpicture}")
    (OUT / f"{name}.tex").write_text("\n".join(out) + "\n")


heart = expl["heart"]["concepts"]
slide_diagram([dict(intent=c["intent"], extent=c["extent_size"], purity=c["purity"]) for c in heart],
              base["heart"], {c["id"]: {int(k): v for k, v in c["parent_weights"].items()} for c in heart},
              "diagram_heart_10_slide")


def diagnostics():
    with (RES / "runs.csv").open() as f:
        runs = list(csv.DictReader(f))

    def select(ds, tag):
        return [r for r in runs if r["dataset"] == ds and r["experiment"] == tag]

    def values(rs, col):
        return [float(r[col]) for r in rs]

    parts = [
        r"\subsection*{Remaining one-factor comparisons}",
        r"\begin{tabular}{lcc}", r"\toprule",
        r"Setting & Cleveland F1 & German Credit F1\\", r"\midrule",
    ]
    for tag in ("Extent ratio", "Alpha 0.25", "LR 0.003", "LR 0.03"):
        scores = [values(select(ds, tag), "f1") for ds in ("heart", "credit")]
        parts.append(tag + " & " + " & ".join(
            f"${mean(v):.3f}\\pm{stdev(v):.3f}$" for v in scores) + r"\\")
    parts += [r"\bottomrule", r"\end{tabular}", r"\subsection*{Gate penalty sweep at $N=30$}",
              r"\begin{tabular}{llrrrr}", r"\toprule",
              r"Data & Penalty & Val.\ loss & Mean gate & Gates $<0.1$ & Chosen splits\\",
              r"\midrule"]
    for ds, title in [("heart", "Cleveland"), ("credit", "German Credit")]:
        sweep = select(ds, "Gate sweep")
        for p in (0.01, 0.1, 0.5, 1.0):
            rs = [r for r in sweep if float(r["penalty"]) == p]
            loss, gate, share = [mean(values(rs, k))
                                 for k in ("val_loss", "mean_gate", "below_point1")]
            count = sum(r["selected"] == "True" for r in rs)
            parts.append(f"{title} & {p:g} & {loss:.3f} & {gate:.3f} & {100*share:.1f}"
                         + rf"\% & {count}/3\\")
    parts += [r"\bottomrule", r"\end{tabular}",
              r"\par\smallskip Larger penalties reduce gate values on average. Validation loss chooses the source model.",
              r"\subsection*{Binary width and candidate count}",
              r"\begin{tabular}{llrrr}", r"\toprule",
              r"Data & Setting & Binary width & Candidates & Build, s\\",r"\midrule"]
    for ds, title in [("heart", "Cleveland"), ("credit", "German Credit")]:
        for tag in ("k=2", "Reference", "k=4", "Terciles", "MDL"):
            rs = select(ds, tag)
            m, n, secs = [mean(values(rs,k)) for k in ("attributes","candidates","lattice_s")]
            label = "Median, k=3" if tag == "Reference" else tag
            parts.append(rf"{title} & {label} & {m:.1f} & {n:,.0f} & {secs:.3f}\\")
    parts += [r"\bottomrule",r"\end{tabular}"]
    (OUT / "diagnostics.tex").write_text("\n".join(parts) + "\n")


diagnostics()


def result_rows():
    with (RES / "runs.csv").open() as f:
        runs = list(csv.DictReader(f))

    def select(**conditions):
        return [r for r in runs if all(r[k] == str(v) for k,v in conditions.items())]

    def avg(rs, col):
        return mean(float(r[col]) for r in rs)

    def write(name, rows):
        (OUT / f"{name}.tex").write_text("\n".join(" & ".join(r)+r"\\" for r in rows)+"\n")

    data = ("heart","credit")
    models = [(m,0) for m in ("Logistic regression","5-NN","Decision tree","Random forest")]
    models += [("Neural FCA",10),("Neural FCA",30),("Gated FCA",30)]
    for slide in (False,True):
        rows = []
        subset = [(m,n) for m,n in models if not slide or n!=10]
        for m,n in subset:
            label = m if n==0 else f"{m}, $N={n}$"
            row = [label]
            for ds in data:
                rs = select(dataset=ds,experiment="Main",model=m,n=n)
                for col in (("f1","auc") if slide else ("f1","accuracy","auc")):
                    v = avg(rs,col)
                    best = max(avg(select(dataset=ds,experiment="Main",model=a,n=b),col)
                               for a,b in subset)
                    val = f"{v:.3f}"
                    if col in ("f1","auc") and v==best:
                        val = r"\textbf{"+val+"}"
                    if col=="f1" and not slide:
                        val += r" $\pm$" + f"{stdev(float(r[col]) for r in rs):.3f}"
                    row.append(val)
            rows.append(row)
        write("quality_slides" if slide else "quality_report",rows)

    write("budget_report", [
        [str(n)] + [f"{avg(select(dataset=ds, experiment='Main', model='Neural FCA', n=n), col):.{digits}f}"
                    for ds in data for col, digits in (("f1",3),("params",0),("edges",1),("train_s",2))]
        for n in (5,10,20,30)
    ])

    pruning, slide_rows = [], []
    for ds,title in [("heart","Cleveland"),("credit","German Credit")]:
        source = select(dataset=ds,experiment="Gate sweep",selected=True)
        for t in (.1,.25,.5,.75):
            p = select(dataset=ds,experiment="Pruning",threshold=t,model="Pruned FCA")
            match = select(dataset=ds,experiment="Pruning",threshold=t,model="Small FCA")
            label = f"{t:.2f}"
            n = f"{avg(p,'actual_n'):.1f}"
            scores = [f"{avg(rs,'f1'):.3f}" for rs in (source,p,match)]
            pruning.append([title if t==.1 else "",label,n,*scores])
            if (ds,t) in (("heart",.5),("credit",.75)):
                slide_rows.append([title,label,n+"/30",*scores])
    write("pruning_report",pruning)
    write("pruning_slides",slide_rows)

    obj = next(o for o in expl["heart"]["objects"] if o["row"]==33)
    terms = ["$"+f"{x:+.2f}"+"$" for x in obj["contributions"]]
    write("trace_report",[[r"Term $o_jh_j$",*terms]])
    write("trace_slides",[["Term",*terms]])


result_rows()


def audit_rows():
    def read(name):
        with (RES / (name+".csv")).open() as f:
            return list(csv.DictReader(f))

    def write(name, rows):
        (OUT / f"{name}.tex").write_text("\n".join(" & ".join(r)+r"\\" for r in rows)+"\n")

    controls, policy, profiles, runs = [read(f) for f in (
        "same_source","validation_policy","concept_profiles","runs")]
    titles = {"heart":"Cleveland","credit":"German Credit"}
    case_rows = []
    for r in controls:
        n = int(r["kept"])
        if n in (0,30):
            continue
        case_rows.append([titles[r["dataset"]],r["seed"],f"{float(r['threshold']):.2f}",str(n),
                          f"{float(r['gate_f1']):.3f}",f"{float(r['ablation_f1']):.3f}",
                          f"{float(r['random_median']):.3f}",
                          f"{float(r['random_p10']):.3f}--{float(r['random_p90']):.3f}"])
    write("same_source_table",case_rows)
    selected_rows = [[titles[r["dataset"]],r["seed"],f"{float(r['threshold']):.2f}",
                      r["kept"],f"{float(r['source_f1']):.3f}",f"{float(r['f1']):.3f}"]
                     for r in policy]
    write("validation_policy_table",selected_rows)
    body = []
    for ds,title in titles.items():
        for n in (5,10,20,30):
            rs = [r for r in profiles if r["dataset"]==ds and int(r["n"])==n]
            def avg(col):
                return mean(float(r[col]) for r in rs)
            depth = lambda prefix: " / ".join(f"{avg(f'{prefix}_level_{k}'):.1f}" for k in (1,2,3))
            body.append([title if n==5 else "", str(n), depth("pool") if n==5 else "",
                         depth("selected"), f"{avg('mean_intent'):.2f}", f"{avg('mean_purity'):.3f}",
                         f"{avg('mean_extent_jaccard'):.3f}"])
    write("concept_profiles_table",body)
    body = []
    for ds,title in titles.items():
        for model in ("Logistic regression","5-NN","Decision tree","Random forest","Neural FCA","Gated FCA"):
            rs = [r for r in runs if r["dataset"]==ds and r["experiment"]=="Main" and r["model"]==model
                  and int(r["n"]) in (0,30)]
            counts = [sum(v) for v in zip(*(json.loads(r["confusion"]) for r in rs))]
            scores = [f"{mean(float(r[key]) for r in rs):.3f}" for key in ("precision","recall")]
            body.append([title if model=="Logistic regression" else "",model,*scores,*map(str,counts)])
    write("confusion_table",body)


audit_rows()
