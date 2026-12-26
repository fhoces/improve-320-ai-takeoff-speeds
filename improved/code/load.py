"""Read the posted inputs of the report. No value of the report is typed here."""
import html, json, os, re, sys
import numpy as np
import openpyxl

FILES = {"reports": "reports.html", "sheet": "parameters-sheet.xlsx",
         "alt": "alternative-distribution-sheet.xlsx", "curve": "training-requirements-curve.xlsx"}


def path(folder, key):
    p = os.path.join(folder, FILES[key])
    if not os.path.exists(p):
        sys.exit(f"STOP: input file missing: {FILES[key]} (see inputs/SOURCES.tsv)")
    return p


def page(folder):
    return open(path(folder, "reports"), encoding="utf-8", errors="replace").read()


def js_object(text, name, which=0):
    m = list(re.finditer(r"(?:let|var|const) %s = (?=[\[{])" % re.escape(name), text))[which]
    return json.JSONDecoder().raw_decode(text[m.end():])[0]


def tables(text):
    """All HTML tables of the page as lists of rows of cell texts, with their position."""
    out = []
    for m in re.finditer(r"(?s)<table.*?</table>", text):
        rows = []
        for r in re.findall(r"(?s)<tr.*?</tr>", m[0]):
            rows.append([html.unescape(re.sub(r"<[^>]+>", " ", c)).strip()
                         for c in re.findall(r"(?s)<t[dh][^>]*>(.*?)</t[dh]>", r)])
        out.append((m.start(), rows))
    return out


def names(text):
    n = {re.sub(r"\s+", " ", v).strip(): k for k, v in js_object(text, "param_names").items()}
    return n


def ranges(text, which):
    """Parameter values of Monte Carlo number `which` (0 first, 1 aggressive): id -> (cons, best, aggr)."""
    ids, found = names(text), []
    for _, rows in tables(text):
        if rows and any("Conservative" in c for c in rows[0]) and any("sampled from" in " ".join(r) for r in rows):
            found.append(rows)
    out = {}
    for r in found[which][1:]:
        k = ids[re.sub(r"\s+", " ", r[0])]
        v = [float(x) if re.fullmatch(r"[-+0-9.eE]+", x or "") else np.nan for x in (r[1:] + ["", "", ""])[:3]]
        out[k] = v
    return out


def rank_correlations(text, which=0):
    ids, found = names(text), []
    for _, rows in tables(text):
        if len(rows) > 50 and len(rows[0]) > 50:
            found.append(rows)
    rows = found[which]
    head = [ids[re.sub(r"\s+", " ", c)] for c in rows[0] if c]
    M = np.eye(len(head))
    for r in rows[1:]:
        i = head.index(ids[re.sub(r"\s+", " ", r[0])])
        for j, v in enumerate(r[1:]):
            if v:
                M[i, j] = M[j, i] = float(v)
    return head, M


def scenarios(text):
    inp = js_object(text, "inputs")
    num = lambda v: -1.0 if isinstance(v, str) else float(v)          # "(disabled)": no trade-off
    return {(a, b): {k: num(v) for k, v in d.items()} for a, x in inp.items() for b, d in x.items()}


def per_year(flop):
    """AGI runtime requirement in FLOP/year. The page prints FLOP/s in the scenarios and the second Monte Carlo, FLOP/year in the first
    (5.256e23 = 1.66667e16 x 31,536,000). The two units cannot be confused: the largest value in FLOP/s is 1e20, the smallest in FLOP/year 3e22."""
    flop = np.asarray(flop, float)
    return np.where(flop < 1e21, flop * 365 * 24 * 3600.0, flop)


def quantile_tables(text):
    """Printed results: list of (header, rows) of the tables whose first header cell is Quantile, and of the scenario table."""
    q, s = [], None
    for _, rows in tables(text):
        if rows and rows[0] and rows[0][0] == "Quantile":
            q.append(rows)
        if rows and len(rows[0]) > 3 and "20-100% economic automation" in rows[0]:
            s = rows
    return q, s


def cdf(folder, aggressive=False):
    if aggressive:
        ws = openpyxl.load_workbook(path(folder, "alt"), data_only=True, read_only=True)["aggr p(AGI training FLOP<=X)"]
    else:
        ws = openpyxl.load_workbook(path(folder, "sheet"), data_only=True, read_only=True)["Ajeya distribution of automatio"]
    x, p = [], []
    for a, b in ws.iter_rows(min_row=2, max_col=2, values_only=True):
        try:
            a, b = float(a), float(b)
        except (TypeError, ValueError):
            continue
        x.append(a); p.append(b)
    return np.array(x), np.array(p)


def curve_shape(folder):
    """Share of tasks and relative length of each segment (sheet linked in Part 1, p. 82)."""
    ws = openpyxl.load_workbook(path(folder, "curve"), data_only=True).worksheets[0]
    seg = [float(c.value) for c in ws[4][1:6]]
    pts = sorted(float(ws.cell(r, 1).value) for r in range(10, 16))
    return np.array(pts), np.array(seg)
