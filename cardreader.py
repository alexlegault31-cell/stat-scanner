"""Reads one NEHL player stat-card image (the 'Game Log' graphic) and returns the numbers on it.

Totals boxes (big digits) and per-game rows (small digits) are read by matching each digit's shape against saved
examples (digit_templates.npz) -- the card font never changes, so this is far more accurate than general OCR.
Only the player name, team and season number need Tesseract (a free OCR program).

Every card is self-checked: the per-game rows must add up to the totals boxes. A card that fails is returned with
valid=False and a list of problems, and is never imported without a human looking at it.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import tempfile
from collections import defaultdict

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
_T = np.load(os.path.join(HERE, "digit_templates.npz"))
_BIG_X = _T["X"].astype(np.float32)            # (n, 560) glyphs on a 28x20 canvas
_BIG_Y = _T["Y"]
_SMALL_X = np.array([cv2.resize(v.reshape(28, 20), (10, 14), interpolation=cv2.INTER_AREA).ravel() for v in _BIG_X])
_SMALL_Y = _BIG_Y
_SM = os.path.join(HERE, "small_templates.npz")
if os.path.exists(_SM):                      # real small digits, learned from cards that passed every check
    _S = np.load(_SM)
    _SMALL_X = np.vstack([_SMALL_X, _S["X"].astype(np.float32)])
    _SMALL_Y = np.concatenate([_SMALL_Y, _S["Y"]])

RIGHT_COL_X = 1270          # playoffs column starts here (pixels; cards are always rendered at this scale)
PLAYOFF_SHIFT = 1287        # the playoffs tables sit this many pixels right of the regular-season ones

SKATER_COLS = ["g", "a", "p", "pm", "toi", "twp", "shots", "d", "passpct", "fow", "fol", "hits", "ta", "ga", "bs", "int", "pim", "pd", "pkc"]
SKATER_X = [435, 478, 520, 563, 606, 648, 691, 733, 775, 819, 861, 904, 946, 989, 1032, 1074, 1117, 1160, 1202]
GOALIE_COLS = ["shots", "ga", "saves", "svpct", "gaa", "pkchk", "despsv", "bash", "basv", "bapct", "psa", "pssv", "pspct"]
GOALIE_X = [446, 509, 572, 636, 699, 763, 826, 889, 952, 1016, 1079, 1142, 1206]
TABLE_X0, TABLE_X1 = 417, 1250   # stat columns of the left-hand tables; letters (team, pos, class) sit left of this


# ---------------------------------------------------------------------------------------------- tesseract helpers
def _tesseract_exe() -> str | None:
    exe = shutil.which("tesseract")
    if exe:
        return exe
    for p in (r"C:\Program Files\Tesseract-OCR\tesseract.exe", r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
              "/opt/homebrew/bin/tesseract", "/usr/local/bin/tesseract", "/usr/bin/tesseract"):
        if os.path.exists(p):
            return p
    return None


def _ocr(img, psm: int = 6) -> str:
    exe = _tesseract_exe()
    if exe is None:
        raise RuntimeError("Tesseract is not installed (see README).")
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
        path = f.name
    try:
        cv2.imwrite(path, img)
        env = dict(os.environ, OMP_THREAD_LIMIT="1")    # one thread per Tesseract: several at once otherwise fight over the cores
        try:
            r = subprocess.run([exe, path, "-", "--psm", str(psm)], capture_output=True, text=True, env=env, timeout=40)
        except subprocess.TimeoutExpired:
            return ""                                   # a stuck read counts as "name/season not read", never hangs the scan
        return r.stdout
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# ---------------------------------------------------------------------------------------------------- glyph helpers
def _canvas(gray, x, y, w, h, cw, ch):
    crop = 255 - gray[max(0, y - 1):y + h + 1, max(0, x - 1):x + w + 1].astype(np.float32)
    crop = (crop - crop.min()) / (crop.max() - crop.min() + 1e-6)
    H, W = crop.shape
    cv = np.zeros((ch, cw), np.float32)
    yy, xx = (ch - min(H, ch)) // 2, (cw - min(W, cw)) // 2
    cv[yy:yy + min(H, ch), xx:xx + min(W, cw)] = crop[:ch, :cw]
    return cv.ravel()


_MODEL = None
_MP = os.path.join(HERE, "small_model.npz")
if os.path.exists(_MP):
    _M = np.load(_MP)
    _MODEL = (_M["W1"], _M["b1"], _M["W2"], _M["b2"], _M["classes"])


def _small_probs(vec):
    W1, b1, W2, b2, classes = _MODEL
    h = np.maximum(vec @ W1 + b1, 0)
    z = h @ W2 + b2
    z = np.exp(z - z.max())
    return classes, z / z.sum()


def _classify_small(vec):
    """(best label, [(label, prob) alternatives best-first]) for one small digit."""
    if _MODEL is None:
        lab = _classify(vec, _SMALL_X, _SMALL_Y)
        return lab, [(lab, 1.0)]
    classes, p = _small_probs(vec)
    order = np.argsort(-p)
    alts = [(str(classes[i]), float(p[i])) for i in order[:3]]
    return alts[0][0], alts


def _classify(vec, templates, labels) -> str:
    return str(labels[int(((templates - vec) ** 2).sum(1).argmin())])


def _components(bw, x0=0, y0=0):
    n, _lab, st, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
    return [(int(st[i][0]) + x0, int(st[i][1]) + y0, int(st[i][2]), int(st[i][3])) for i in range(1, n)]


# --------------------------------------------------------------------------------------------------- totals boxes
def _totals_rows(gray, bw):
    comps = _components(bw)
    big = [c for c in comps if 20 <= c[3] <= 42 and c[2] <= 34 and c[1] > 155]
    big.sort(key=lambda c: (c[0] >= RIGHT_COL_X, c[1]))
    groups = []
    for c in big:
        side = c[0] >= RIGHT_COL_X
        for g in groups:
            if g["side"] == side and abs(g["y"] - c[1]) <= 8:
                g["c"].append(c)
                break
        else:
            groups.append({"side": side, "y": c[1], "c": [c]})
    out = []
    for g in groups:
        if len(g["c"]) < 5:
            continue
        y0 = min(c[1] for c in g["c"]); y1 = max(c[1] + c[3] for c in g["c"])
        xs = [c[0] for c in g["c"]]
        small = [c for c in comps if c[3] <= 8 and min(xs) - 30 <= c[0] <= max(xs) + 30 and y0 + 2 <= c[1] <= y1 + 2 and (
            (3 <= c[2] <= 8 and 3 <= c[3] <= 8 and c[1] + c[3] >= y1 - 3) or (7 <= c[2] <= 16 and 2 <= c[3] <= 5))]
        cs = sorted(g["c"] + small, key=lambda c: c[0])
        cells, cur = [], [cs[0]]
        for c in cs[1:]:
            if c[0] - (cur[-1][0] + cur[-1][2]) > 26:
                cells.append(cur); cur = [c]
            else:
                cur.append(c)
        cells.append(cur)
        vals = []
        for cell in cells:
            s = ""
            for (x, y, w, h) in cell:
                if h > 14:
                    s += _classify(_canvas(gray, x, y, w, h, 20, 28), _BIG_X, _BIG_Y)
                else:
                    s += "-" if (w >= 7 and h <= 5) else "."
            vals.append(s)
        out.append({"side": "po" if g["side"] else "reg", "y1": y1, "vals": vals})
    return out


def _num(s):
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def _as_skater(v):
    n = [_num(x) for x in v]
    if len(n) != 7 or None in n:
        return None
    g, a, p, ppg, pm, pim, hits = n
    if abs(g + a - p) > 0.01:
        return None
    return {"g": int(g), "a": int(a), "p": int(p), "ppg": ppg, "pm": int(pm), "pim": int(pim), "hits": int(hits),
            "gp": int(round(p / ppg)) if ppg else None}


def _as_goalie(v):
    n = [_num(x) for x in v]
    if len(n) != 7 or None in n:
        return None
    w, l, ga, gaa, sv, svp, so = n
    if w + l <= 0 or abs(ga / (w + l) - gaa) > 0.011:
        return None
    if sv < 0 or ga < 0 or svp > 1 or gaa < 0:
        return None
    if sv + ga > 0 and abs(sv / (sv + ga) - svp) > 0.0011:
        return None
    return {"w": int(w), "l": int(l), "ga": int(ga), "gaa": gaa, "saves": int(sv), "svpct": svp, "so": int(so), "gp": int(w + l)}


# --------------------------------------------------------------------------------------------- per-game table rows
def _identity_ok(row, kind):
    try:
        if kind == "skater":
            return row["g"] + row["a"] == row["p"]
        return row["ga"] + row["saves"] == row["shots"]
    except (KeyError, TypeError):
        return False


def _repair(row, alts_by_col, kind):
    """A row whose identity fails (goals+assists != points, or GA+saves != shots) usually has ONE misread digit.
    Try the second-best reading of each digit in those three columns; accept only if exactly one fix works."""
    cols = ("g", "a", "p") if kind == "skater" else ("shots", "ga", "saves")
    found = []
    for col in cols:
        reads = alts_by_col.get(col) or []
        for i, (best, alts) in enumerate(reads):
            for lab, pr in alts[1:]:
                if pr < 0.003:
                    continue
                digits = [r[0] for r in reads]
                digits[i] = lab
                trial = dict(row)
                try:
                    trial[col] = int("".join(digits))
                except ValueError:
                    continue
                if _identity_ok(trial, kind):
                    found.append(trial)
    return found[0] if len(found) == 1 else None


def _split_touching(bw, c):
    """Two or three digits that touch (JPEG blur) come out as one wide blob: cut it at the thinnest columns."""
    x, y, w, h = c
    n = max(2, int(round(w / 8.0)))
    prof = bw[y:y + h, x:x + w].sum(axis=0)
    cuts = []
    for k in range(1, n):
        centre = int(round(w * k / n)); lo, hi = max(1, centre - 3), min(w - 1, centre + 4)
        cuts.append(lo + int(np.argmin(prof[lo:hi])))
    edges = [0] + cuts + [w]
    out = []
    for a, b in zip(edges, edges[1:]):
        if b - a >= 2:
            out.append((x + a, y, b - a, h))
    return out


def _game_rows(gray, bw, side: str, y_start: int, collect=None):
    """Group the small digits in one column into table rows, split each row into its numbers (by the gaps between
    them), and read the numbers left-to-right as table columns. 19 numbers = a skater row, 13 = a goalie row."""
    shift = PLAYOFF_SHIFT if side == "po" else 0
    x0, x1 = TABLE_X0 + shift, TABLE_X1 + shift
    h, w = bw.shape
    x1 = min(x1, w)
    out = {"skater": [], "goalie": [], "skipped": 0}
    if x0 >= w or y_start >= h:
        return out
    comps = _components(bw[y_start:, x0:x1], x0, y_start)
    digits = []
    for c in comps:
        if 9 <= c[3] <= 14:
            if c[2] <= 12:
                digits.append(c)
            elif c[2] <= 34:
                digits.extend(_split_touching(bw, c))
    small = [c for c in comps if c[3] <= 5 and c[2] <= 11]
    digits.sort(key=lambda c: c[1] + c[3] / 2)
    rows = []
    for c in digits:
        cy = c[1] + c[3] / 2
        if rows and abs(rows[-1]["cy"] - cy) <= 8:
            rows[-1]["c"].append(c); rows[-1]["cy"] = (rows[-1]["cy"] * (len(rows[-1]["c"]) - 1) + cy) / len(rows[-1]["c"])
        else:
            rows.append({"cy": cy, "c": [c]})
    for r in rows:
        if len(r["c"]) < 8:
            continue
        cy = r["cy"]
        parts = [(c, True) for c in r["c"]] + [(d, False) for d in small if abs((d[1] + d[3] / 2) - cy) <= 9]
        parts.sort(key=lambda t: t[0][0])
        nums, kind, names = None, None, None
        for gap in (8, 9, 10, 7, 11, 6, 12):
            cand, cur = [], [parts[0]]
            for t in parts[1:]:
                last = cur[-1][0]
                if t[0][0] - (last[0] + last[2]) > gap:
                    cand.append(cur); cur = [t]
                else:
                    cur.append(t)
            cand.append(cur)
            cand = [n for n in cand if any(is_digit for _c, is_digit in n)]   # stray specks are not numbers
            if len(cand) == 19:
                nums, kind, names = cand, "skater", SKATER_COLS
                break
            if len(cand) == 13:
                nums, kind, names = cand, "goalie", GOALIE_COLS
                break
        if nums is None:
            # one or two extra clusters on the left are leftover letters (Pos/Class) -- trim them
            for gap in (8, 9, 10):
                cand, cur = [], [parts[0]]
                for t in parts[1:]:
                    last = cur[-1][0]
                    if t[0][0] - (last[0] + last[2]) > gap:
                        cand.append(cur); cur = [t]
                    else:
                        cur.append(t)
                cand.append(cur)
                cand = [n for n in cand if any(is_digit for _c, is_digit in n)]
                if len(cand) in (20, 21):
                    nums, kind, names = cand[-19:], "skater", SKATER_COLS
                    break
                if len(cand) in (14, 15):
                    nums, kind, names = cand[-13:], "goalie", GOALIE_COLS
                    break
        if nums is None:
            out["skipped"] += 1
            continue
        row = {}
        alts_by_col = {}
        row_collect = []
        for name, num in zip(names, nums):
            if name in ("toi", "twp", "passpct", "svpct", "gaa", "bapct", "pspct"):
                continue
            vecs = [_canvas(gray, *c, 10, 14) for c, is_digit in num if is_digit]
            reads = [_classify_small(v) for v in vecs]
            s_ = "".join(r[0] for r in reads)
            row[name] = int(s_) if s_ else None
            alts_by_col[name] = reads
            row_collect.append((name, vecs, s_))
        bad = None in row.values()
        if kind == "skater" and not bad and row["g"] + row["a"] != row["p"]:
            bad = True
        if kind == "goalie" and not bad and row["ga"] + row["saves"] != row["shots"]:
            bad = True
        if bad and _MODEL is not None:
            fixed = _repair(row, alts_by_col, kind)
            if fixed is not None:
                row, bad = fixed, False
                row["_repaired"] = True
        row["_y"] = round(float(cy))
        if bad:
            row["_bad"] = True
        elif collect is not None:
            collect.extend(row_collect)
        out[kind].append(row)
    return out


# ------------------------------------------------------------------------------------------------------ main entry
def read_card(path: str) -> dict:
    im = cv2.imread(path)
    if im is None:
        return {"valid": False, "problems": ["could not open image"]}
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    result: dict = {"problems": [], "totals": {}, "rows": {}}
    if h < 300 or w < 1000:
        result["problems"].append("image too small to be a stat card")
        result["valid"] = False
        return result

    # --- header: name, team, season (Tesseract)
    try:
        hd = 255 - gray[30:135, 255:min(w, 780)]
        hd = cv2.resize(hd, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        lines = [x.strip() for x in _ocr(hd, 6).split("\n") if x.strip()]
        result["name"] = re.sub(r"^[^A-Za-z0-9]+", "", lines[0]) if lines else ""
        result["team"] = re.sub(r"^NEHL\s+", "", lines[1], flags=re.I).strip() if len(lines) > 1 else ""
        sec = cv2.resize(gray[150:min(h, 700), 0:min(w, 2576)], None, fx=1.4, fy=1.4, interpolation=cv2.INTER_CUBIC)
        m = re.search(r"Season\s*(\d{1,2})", _ocr(sec, 11))
        result["season"] = int(m.group(1)) if m else None
    except RuntimeError as e:
        raise
    if not result.get("name"):
        result["problems"].append("name not read")
    if not result.get("season"):
        result["problems"].append("season not read")

    # --- totals boxes
    bw = (gray < 150).astype(np.uint8)
    bw[:155, :] = 0
    last_y = {"reg": 0, "po": 0}
    for row in _totals_rows(gray, bw):
        sk, gl = _as_skater(row["vals"]), _as_goalie(row["vals"])
        if sk and not gl:
            kind, val = "skater", sk
        elif gl and not sk:
            kind, val = "goalie", gl
        else:
            result["problems"].append(f"{row['side']}: totals row {row['vals']} could not be told apart/validated")
            continue
        key = f"{row['side']}_{kind}"
        if key in result["totals"]:
            result["problems"].append(f"{key}: found twice")
            continue
        result["totals"][key] = val
        last_y[row["side"]] = max(last_y[row["side"]], row["y1"])
    if not result["totals"]:
        result["problems"].append("no totals boxes found")

    # --- per-game rows + sum checks
    for side in ("reg", "po"):
        has = [k for k in result["totals"] if k.startswith(side)]
        if not has:
            continue
        rows = _game_rows(gray, bw, side, last_y[side] + 60)
        for kind in ("skater", "goalie"):
            key = f"{side}_{kind}"
            if key not in result["totals"]:
                continue
            tot = result["totals"][key]
            good = [r for r in rows[kind] if not r.get("_bad")]
            excess = len(good) - (tot["gp"] or 0)
            if 0 < excess <= 2:                      # a table's column-header line can be mistaken for a game row
                good = sorted(good, key=lambda r: r["_y"])[excess:]
            result["rows"][key] = good
            summ = {}
            if kind == "skater":
                for col in ("g", "a", "hits", "pim", "shots", "d", "ta", "ga", "bs", "int", "pd", "pkc", "fow", "fol"):
                    summ[col] = sum(r.get(col, 0) for r in good)
                expect = {"g": tot["g"], "a": tot["a"], "hits": tot["hits"], "pim": tot["pim"]}
                nexp = tot["gp"]
            else:
                for col in ("shots", "ga", "saves", "pkchk", "despsv", "bash", "basv", "psa", "pssv"):
                    summ[col] = sum(r.get(col, 0) for r in good)
                expect = {"ga": tot["ga"], "saves": tot["saves"]}
                nexp = tot["gp"]
            result.setdefault("sums", {})[key] = summ
            bad_cols = [c for c, v in expect.items() if summ.get(c) != v]
            if len(good) != nexp:
                result["problems"].append(f"{key}: read {len(good)} game rows but totals say {nexp} games")
            if bad_cols:
                result["problems"].append(f"{key}: row sums disagree with totals on {', '.join(bad_cols)}")
    result["rows_valid"] = {k: not any(p.startswith(k + ":") for p in result["problems"]) for k in result["totals"]}
    result["valid"] = not result["problems"]
    return result


if __name__ == "__main__":
    import json
    import sys
    print(json.dumps(read_card(sys.argv[1]), indent=1))
