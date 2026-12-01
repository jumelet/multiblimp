"""TikZ version of the HTML decision tree plots (word_order/viz_tree.py), for the paper.

Mirrors the HTML: same layout (leaves evenly spaced, False branch left), rule labels
(readable_rule: in the paper's terms, relative to the child), node colours (class colour faded by entropy), "[id] n= H=" line, a bar card
with the order distribution under every node, and red/green False/True edges whose width
scales with the number of samples. Subtrees can be collapsed to keep the tree small;
collapsed nodes get a grey triangle with the number of hidden nodes.

From a notebook (with ../src on the path):
  import joblib
  from experiments.dt_tikz import dt_to_tikz
  model = joblib.load(".../WORD_ORDER/dt_df/nsubj/Dutch.joblib")
  print(dt_to_tikz(model, max_depth=4))
"""

import numpy as np
import seaborn as sns
from matplotlib.colors import to_hex

from word_order.entropy import order_entropy
from word_order.viz_tree import clean_rule, interpolate_color

FALSE_COLOR = "#dc2626"
TRUE_COLOR = "#16a34a"
# order colours, kept apart from the red/green edges: parent first, child first
# bar card geometry (cm)
CARD = dict(col_w=0.28, bar_w=0.16, bar_h=0.28, label_h=0.13, pad=0.04)
CARD_DEPTH = CARD["pad"] + CARD["bar_h"] + CARD["label_h"] + CARD["pad"]
PARENT_FIRST_COLOR = "#6f63b5"  # purple
CHILD_FIRST_COLOR = "#e0a030"  # amber


def parent_first(cls: str) -> bool | None:
    """Order classes (word_order.utils.shorten_cls) are a one-letter upper-case parent symbol
    and a lower-case child abbreviation: 'Vs', 'Vaux', 'Nacl:relcl' (parent first) or 'sV',
    'auxV' (child first). None for anything else."""
    if len(cls) >= 2 and cls[0].isupper() and cls[1:].islower():
        return True
    if len(cls) >= 2 and cls[-1].isupper() and cls[:-1].islower():
        return False
    return None


def default_colors(classes) -> dict:
    """Purple for parent-first orders ('Vs'), amber for child-first ('sV'), so the colours
    mean the same in every tree; husl (as in the HTML) for other class sets."""
    if all(parent_first(c) is not None for c in classes):
        return {c: PARENT_FIRST_COLOR if parent_first(c) else CHILD_FIRST_COLOR for c in classes}
    return dict(zip(classes, (to_hex(c) for c in sns.color_palette("husl", len(classes)))))


def _rgb(hex_color: str) -> str:
    h = hex_color.lstrip("#")
    r, g, b = (int(h[i : i + 2], 16) for i in (0, 2, 4))
    return f"{{rgb,255:red,{r};green,{g};blue,{b}}}"


def _tex(s: str) -> str:
    for a, b in [("\\", r"\textbackslash{}"), ("_", r"\_"), ("#", r"\#"), ("%", r"\%"), ("&", r"\&"), ("≤", r"$\leq$")]:
        s = s.replace(a, b)
    return s


def _counts(tree) -> np.ndarray:
    """Class counts per node; newer sklearn stores fractions in tree.value."""
    values = tree.value[:, 0, :]
    if np.allclose(values.sum(1), 1):
        values = values * tree.n_node_samples[:, None]
    return np.rint(values).astype(int)


# Readable rules, in the terms of the paper's feature figure: everything relative to the child.
# Feature columns are "{prefix}_{rest}", with prefix the child deprel (the child) or "head" (the parent).
RELATIVES = ["child", "parent", "grandparent", "great-grandparent", "great-great-grandparent"]
POSITIONS = {  # sibling (s) position relative to child (C) and parent (H)
    "sCH": "before {c} and {p}", "sHC": "before {c} and {p}", "CsH": "between {c} and {p}",
    "HsC": "between {c} and {p}", "CHs": "after {c} and {p}", "HCs": "after {c} and {p}",
}


def _tt(s: str) -> str:
    return rf"\texttt{{{_tex(s)}}}"


def _plain(tex: str) -> str:
    """Rough plain-text version of a label, for estimating its width."""
    import re

    s = re.sub(r"\\[a-zA-Z]+\{([^}]*)\}", r"\1", tex)
    return s.replace("\\", "").replace("--", "-").replace("$", "")


def readable_rule(name: str, threshold: float, input_columns, roles: dict | None = None) -> str:
    """LaTeX yes/no question for a split on encoded feature `name` (e.g. "cat__head_Mood_Ind").

    The True (right) branch of the split is the "yes" answer. Falls back to clean_rule for
    feature types it doesn't know.
    """
    roles = {"child": "child", "parent": "parent", **(roles or {})}
    rel = lambda k: roles.get(RELATIVES[k], RELATIVES[k])
    kind, _, encoded = name.partition("__")

    # split into input column and one-hot value
    if kind == "cat":
        column = max((c for c in input_columns if encoded.startswith(c + "_")), key=len)
        value = encoded[len(column) + 1 :]
    else:
        column, value = encoded, None
    missing = value in ("_missing", "None", "False")
    count = int(np.floor(threshold)) + 1  # numeric splits: x > threshold  <=>  x >= count

    if column == "in_question":
        return "in a question?"
    if column == "child_head_distance":
        return rf"{rel(0)}--{rel(1)} distance $\geq$ {count}?"

    prefix, _, rest = column.partition("_")
    k = 1 if prefix == "head" else 0
    node, up, up2 = rel(k), rel(k + 1), rel(k + 2)
    sibling = "sibling" if k == 0 else f"{node} sibling"
    parts = rest.split("_")
    n = "" if count <= 1 else rf"$\geq${count} "
    plural = "s" if count > 1 else ""

    def attribute(who, attr, val):
        if attr == "deprel":
            return f"{who} is root?" if val == "root" else f"{who} is {_tt(val)}?"
        if attr == "pos":
            return f"{who} is {_tt(val)}?"
        if attr == "deprel_subtype":
            return f"{who} has subtype {_tt(val)}?"
        return f"{who} has {_tex(attr)}={_tex(val)}?"  # UFeats, lemma, form

    def absent(who, attr):
        if attr in ("deprel", "pos"):
            return f"no {who}?"
        return f"{who} has no {_tex(attr.replace('_', ' '))}?"

    try:
        if parts[0] in ("head", "grandhead") and len(parts) == 2:
            who = up if parts[0] == "head" else up2
            return absent(who, parts[1]) if missing else attribute(who, parts[1], value)
        if parts[0] == "under":
            return f"{node} has {_tt(parts[1])} ancestor?"
        if parts[0] in ("sibling-deprel", "sibling-pos"):
            return f"{node} has {_tt(parts[1])} {sibling}?"
        if parts[0] in ("sibling-deprel-L", "sibling-deprel-R"):
            side = "left" if parts[0].endswith("L") else "right"
            return f"{n}{_tt(parts[1])} {sibling}{plural} {side} of {up}?"
        if parts[0].startswith(("sibling-deprel-", "sibling-pos-")):
            where = POSITIONS[parts[0].split("-")[-1]].format(c=node, p=up)
            return f"{_tt(parts[1])} {sibling} {where}?"
        if parts[0] == "sibling-feat":
            who = f"{_tt(parts[1])} {sibling}"
            return absent(who, parts[2]) if missing else attribute(who, parts[2], value)
        if parts[0] in ("sibling-feat-L1", "sibling-feat-R1"):
            side = "left" if "L" in parts[0] else "right"
            who = f"{_tt(parts[1])} {sibling} {side} of {up}"
            return absent(who, parts[2]) if missing else attribute(who, parts[2], value)
        if parts[0] in ("child-deprel", "child-pos"):
            has = "has no" if missing else "has"
            return f"{node} {has} {_tt(parts[1])} dependent?"
        if parts[0] == "child-feat":
            who = f"{node}'s {_tt(parts[1])} dependent"
            return absent(who, parts[2]) if missing else attribute(who, parts[2], value)
        if len(parts) == 1 or rest in ("deprel_subtype",):  # the node's own deprel, POS, UFeats, lemma, form
            return absent(node, rest) if missing else attribute(node, rest, value)
    except (IndexError, KeyError):
        pass
    return _tex(clean_rule(name, threshold=threshold, is_binary=threshold == 0.5))


def order_name(cls: str, roles: dict | None = None, short: bool = False) -> str:
    """'Vs', 'Vaux' -> 'parent--child'; 'sV', 'auxV' -> 'child--parent'; short: 'P-C'."""
    roles = {"child": "child", "parent": "parent", **(roles or {})}
    first = parent_first(cls)
    if first is None:
        return _tex(cls)
    names = [roles["parent"], roles["child"]] if first else [roles["child"], roles["parent"]]
    return "-".join(n[0].upper() for n in names) if short else "--".join(names)


def dt_to_tikz(
    model,
    max_depth: int | None = None,
    collapse=(),
    colors: dict | None = None,
    sep: float = 0.15,
    ysep: float = 1.2,
    font_pt: float = 5,
    show_ids: bool = False,
    roles: dict | None = None,
    labels: dict | None = None,
    highlight_below: float | None = None,
    title: str | None = None,
    min_line_width: float = 0.3,
    max_line_width: float = 2.0,
) -> str:
    """A tikzpicture of a fitted Pipeline("preprocessor", "clf") decision tree.

    Args:
        max_depth: collapse all internal nodes at this depth into leaves.
        collapse: node ids to collapse into leaves (as shown by [id] in the HTML).
            A collapsed node gets a grey triangle with the number of hidden nodes.
        colors: class -> hex colour; defaults to default_colors (not red/green, which the edges use).
        sep: minimal horizontal gap (cm) between neighbouring nodes.
        ysep: distance (cm) between levels.
        font_pt: font size of the rules; the "n= H=" line (0.9x) and card labels (0.75x) are smaller.
        show_ids: show the node id, so readers can find the node in the HTML tree.
        roles: names for the child and parent, e.g. {"child": "subject", "parent": "verb"};
            used in the rules and order labels ("verb--subject").
        labels: node id -> LaTeX label, to override the generated label of a node.
        title: LaTeX title centred above the tree.
        highlight_below: draw a green dashed outline around (real, not collapsed) leaves
            with H below this value, e.g. 0.1 for the strict leaves used for minimal pairs.
    """
    clf = model.named_steps["clf"]
    feature_names = model.named_steps["preprocessor"].get_feature_names_out()
    tree = clf.tree_
    classes = [str(c) for c in clf.classes_]
    if colors is None:
        colors = default_colors(classes)
    counts = _counts(tree)
    max_impurity = np.log2(len(classes)) or 1
    left, right = tree.children_left, tree.children_right
    input_columns = list(model.named_steps["preprocessor"].feature_names_in_)
    small = font_pt * 0.75  # card labels
    meta_pt = font_pt * 0.9  # the n= H= line

    # which nodes are drawn, and which of those are collapsed into leaves
    collapse = set(collapse)
    depth, parent, drawn, collapsed = {0: 0}, {}, [0], set()
    is_leaf = lambda i: left[i] == -1 or i in collapsed
    stack = [0]
    while stack:
        i = stack.pop()
        if left[i] != -1 and (i in collapse or (max_depth is not None and depth[i] >= max_depth)):
            collapsed.add(i)
        if is_leaf(i):
            continue
        for c in (left[i], right[i]):
            depth[c], parent[c] = depth[i] + 1, i
            drawn.append(c)
            stack.append(c)

    def subtree_size(i):
        return 1 if left[i] == -1 else 1 + subtree_size(left[i]) + subtree_size(right[i])

    # node texts, plain (for the width estimate) and as LaTeX
    node_label, meta, entropy = {}, {}, {}
    for i in drawn:
        dist = counts[i]
        if is_leaf(i):
            order = sorted(range(len(classes)), key=lambda k: -dist[k])
            node_label[i] = " / ".join(order_name(classes[k], roles) for k in order if dist[k] > 0 and dist[k] >= 0.5 * dist.max())
        else:
            threshold = tree.threshold[i]
            node_label[i] = readable_rule(feature_names[tree.feature[i]], threshold, input_columns, roles)
        node_label[i] = (labels or {}).get(i, node_label[i])
        entropy[i] = order_entropy(dist.max(), dist.sum() - dist.max())
        meta[i] = (f"[{i}]  " if show_ids else "") + f"n={tree.n_node_samples[i]}  H={entropy[i]:.2f}"

    # node widths in cm: monospace characters are 0.5em wide, plus inner sep
    pt = 0.03515
    width = {
        i: max(len(_plain(node_label[i])) * 0.5 * font_pt, len(meta[i]) * 0.5 * meta_pt) * 1.05 * pt + 2 * 1.8 * pt
        for i in drawn
    }

    # tidy tree layout: pack the right subtree against the left one level by level,
    # parent centred above its children; returns x per node and extents per depth
    def place(i):
        if is_leaf(i):
            return {i: 0.0}, {depth[i]: (-width[i] / 2, width[i] / 2)}
        xs_l, ext_l = place(left[i])
        xs_r, ext_r = place(right[i])
        shift = max(ext_l[d][1] - ext_r[d][0] + sep for d in ext_l.keys() & ext_r.keys())
        xs = {n: x - shift / 2 for n, x in xs_l.items()} | {n: x + shift / 2 for n, x in xs_r.items()}
        ext = {}
        for e, dx in ((ext_l, -shift / 2), (ext_r, shift / 2)):
            for d, (lo, hi) in e.items():
                old = ext.get(d, (np.inf, -np.inf))
                ext[d] = (min(old[0], lo + dx), max(old[1], hi + dx))
        ext[depth[i]] = (-width[i] / 2, width[i] / 2)
        xs[i] = 0.0
        return xs, ext

    xs, _ = place(0)
    x0 = min(xs[i] - width[i] / 2 for i in drawn)
    xs = {i: x - x0 for i, x in xs.items()}
    tree_width = max(xs[i] + width[i] / 2 for i in drawn)

    meta_font = rf"\ttfamily\fontsize{{{meta_pt:.2f}}}{{{meta_pt * 1.2:.1f}}}\selectfont"
    lines = [
        rf"\begin{{tikzpicture}}[x=1cm, y={ysep}cm, baseline=(current bounding box.north),",
        rf"  dtnode/.style={{draw=black!14, line width=0.4pt, inner sep=1.8pt, align=center, font=\sffamily\fontsize{{{font_pt}}}{{{font_pt * 1.2:.1f}}}\selectfont}},",
        r"  dtcard/.style={draw=black!13, line width=0.3pt, fill=white, rounded corners=0.6pt},",
        "]",
    ]

    # edges first, so nodes and cards are drawn on top
    max_n = max(tree.n_node_samples[i] for i in drawn if i != 0)
    for c in drawn[1:]:
        p = parent[c]
        line_width = min_line_width + (max_line_width - min_line_width) * tree.n_node_samples[c] / max_n
        color = FALSE_COLOR if c == left[p] else TRUE_COLOR
        lines.append(rf"\draw[line width={line_width:.2f}pt, draw={_rgb(color)}] ({xs[p]:.2f},{-depth[p]}) -- ({xs[c]:.2f},{-depth[c]});")

    for i in sorted(drawn):
        dist = counts[i]
        base = colors[classes[int(dist.argmax())]]
        fade = tree.impurity[i] / max_impurity
        meta_color = "white" if is_leaf(i) else "black!70"
        if is_leaf(i):  # leaves filled as in the HTML
            style = f"fill={_rgb(interpolate_color(base, '#ffffff', fade * 0.72))}"
        else:  # internal nodes: white with a thin border in the class colour (faded less, so it stays visible)
            style = f"fill=white, draw={_rgb(interpolate_color(base, '#ffffff', fade * 0.4))}, line width=0.5pt"
        meta_tex = _tex(meta[i]).replace("  ", "~~")
        if show_ids:
            meta_tex = meta_tex.replace(f"[{i}]", rf"\textbf{{[{i}]}}", 1)
        lines.append(
            rf"\node[dtnode, {style}] (n{i}) at ({xs[i]:.2f},{-depth[i]}) {{\textbf{{{node_label[i]}}}\\{{{meta_font}\color{{{meta_color}}}{meta_tex}}}}};"
        )
        lines += _card(i, dist, classes, colors, small, roles, hidden=subtree_size(i) - 1 if i in collapsed else 0)
        if highlight_below is not None and left[i] == -1 and entropy[i] < highlight_below:
            # around the node and its bar card (which ends CARD_DEPTH cm below the node)
            lines.append(
                rf"\draw[draw={_rgb(TRUE_COLOR)}, dashed, line width=0.6pt, rounded corners=1.5pt] "
                rf"([shift={{(-1.8pt,1.8pt)}}]n{i}.north west) rectangle ([shift={{(1.8pt,-{CARD_DEPTH}cm-1.8pt)}}]n{i}.south east);"
            )

    if title is not None:
        lines.append(
            rf"\node[anchor=south, inner sep=0pt, font=\sffamily\bfseries\fontsize{{{font_pt * 1.4:.1f}}}{{{font_pt * 1.7:.1f}}}\selectfont] "
            rf"at ({tree_width / 2:.2f},0 |- n0.north) [yshift=5pt] {{{title}}};"
        )
    lines.append(r"\end{tikzpicture}")
    return "\n".join(lines)


def _card(i, dist, classes, colors, font_pt, roles=None, hidden=0, col_w=CARD["col_w"], bar_w=CARD["bar_w"],
          bar_h=CARD["bar_h"], label_h=CARD["label_h"], pad=CARD["pad"]):
    """Bar card under node i: one bar per class, height relative to the largest class.

    If hidden > 0 (a collapsed subtree), a grey triangle with "+hidden" hangs below the card.
    """
    width = len(classes) * col_w + 2 * pad
    bottom = -(pad + bar_h)
    lines = [
        rf"\begin{{scope}}[shift={{(n{i}.south)}}]",
        rf"\draw[dtcard] ({-width / 2:.3f}cm,0cm) rectangle ({width / 2:.3f}cm,{bottom - label_h - pad:.3f}cm);",
    ]
    for k, cls in enumerate(classes):
        x = -width / 2 + pad + (k + 0.5) * col_w
        h = max(0.01, bar_h * dist[k] / max(dist.max(), 1))
        opacity = ", opacity=0.18" if dist[k] == 0 else ""
        lines.append(
            rf"\fill[fill={_rgb(colors[cls])}{opacity}] ({x - bar_w / 2:.3f}cm,{bottom:.3f}cm) rectangle ({x + bar_w / 2:.3f}cm,{bottom + h:.3f}cm);"
        )
        lines.append(
            rf"\node[inner sep=0pt, text=black!75{opacity}, font=\ttfamily\fontsize{{{font_pt * 0.9:.2f}}}{{{font_pt:.1f}}}\selectfont] at ({x:.3f}cm,{bottom - label_h / 2:.3f}cm) {{{order_name(cls, roles, short=True)}}};"
        )
    if hidden:
        top = bottom - label_h - pad - 0.04
        lines.append(rf"\draw[draw=black!30, fill=black!6, line width=0.3pt, line join=round] (0cm,{top:.3f}cm) -- (0.2cm,{top - 0.26:.3f}cm) -- (-0.2cm,{top - 0.26:.3f}cm) -- cycle;")
        lines.append(rf"\node[inner sep=0pt, text=black!60, font=\ttfamily\fontsize{{{font_pt * 0.9:.2f}}}{{{font_pt:.1f}}}\selectfont] at (0cm,{top - 0.18:.3f}cm) {{+{hidden}}};")
    lines.append(r"\end{scope}")
    return lines
