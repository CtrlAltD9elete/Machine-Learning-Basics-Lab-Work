"""ЛР №3. Асоціативні правила (Apriori, Eclat, FP-Growth) і система рекомендацій."""
from collections import Counter
from itertools import combinations
from pathlib import Path
from time import perf_counter
import csv
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth
from mlxtend.preprocessing import TransactionEncoder
from scipy.stats import false_discovery_control, hypergeom
from sklearn.model_selection import KFold, train_test_split

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 42
LEVELS = [.04, .02, .01, .005, .003]
MIN_CONFIDENCE = .3
BLUE, RED, GREEN, GREY, INK = "#1f56a0", "#d1571f", "#1fae8c", "#aab4bf", "#26313c"
UA = {"mineral water": "мінеральна вода", "eggs": "яйця", "spaghetti": "спагеті", "french fries": "картопля фрі",
      "chocolate": "шоколад", "green tea": "зелений чай", "milk": "молоко", "ground beef": "яловичий фарш",
      "frozen vegetables": "заморожені овочі", "pancakes": "млинці", "burgers": "бургери", "cake": "торт",
      "cookies": "печиво", "escalope": "ескалоп", "low fat yogurt": "нежирний йогурт", "shrimp": "креветки",
      "tomatoes": "помідори", "olive oil": "оливкова олія", "frozen smoothie": "заморожений смузі",
      "turkey": "індичка", "chicken": "курка", "whole wheat rice": "цільнозерновий рис",
      "grated cheese": "тертий сир", "cooking oil": "олія для смаження", "soup": "суп", "herb & pepper": "трави й перець",
      "honey": "мед", "champagne": "шампанське", "fresh bread": "свіжий хліб", "salmon": "лосось",
      "pasta": "паста", "tomato sauce": "томатний соус", "mushroom cream sauce": "грибний соус",
      "light cream": "нежирні вершки", "red wine": "червоне вино", "whole wheat pasta": "цільнозернова паста",
      "avocado": "авокадо", "hot dogs": "хот-доги", "fresh tuna": "свіжий тунець", "ham": "шинка",
      "cereals": "пластівці", "pepper": "перець", "parmesan cheese": "пармезан", "oil": "олія",
      "nonfat milk": "знежирене молоко", "brownies": "брауні", "butter": "масло", "rice": "рис",
      "french wine": "французьке вино", "meatballs": "фрикадельки", "almonds": "мигдаль"}


def ua(items):
    return ", ".join(UA.get(i, i) for i in sorted(items))


def save_table(name, records, index=False):
    pd.DataFrame(records).to_csv(OUT / (name + ".csv"), encoding="utf-8-sig", index=index)


# ------------------------------- дані -------------------------------

def load():
    with open(ROOT / "Market_Basket_Optimisation.csv", encoding="utf-8", newline="") as file:
        rows = list(csv.reader(file))
    baskets = [sorted({item.strip() for item in row if item.strip()}) for row in rows]
    assert len(baskets) == 7501 and all(baskets)
    encoder = TransactionEncoder()
    table = pd.DataFrame(encoder.fit(baskets).transform(baskets), columns=encoder.columns_)
    counts = Counter(item for basket in baskets for item in basket)
    lengths = np.array([len(b) for b in baskets])
    save_table("items", [dict(item=i, name=UA.get(i, ""), count=n, support=n / len(baskets))
                         for i, n in counts.most_common()])
    info = dict(transactions=len(baskets), items=len(counts), raw_items=len({i for r in rows for i in r}),
                repeated_items=sum(len({i.strip() for i in r}) < len(r) for r in rows),
                mean_length=lengths.mean(), median_length=float(np.median(lengths)), max_length=int(lengths.max()),
                single=int((lengths == 1).sum()), density=float(table.to_numpy().mean()))
    return baskets, table, counts, lengths, info


# --------------------------- навчальний приклад ---------------------------

def toy():
    """Приклад із п. 2.1.1-2.1.4 методичних вказівок: 10 кошиків, мінімальна підтримка 0,5."""
    data = pd.DataFrame({"Milk": [1, 0, 0, 1, 0, 1, 1, 1, 0, 1], "Apple": [1, 1, 0, 1, 1, 0, 0, 1, 1, 1],
                         "Butter": [1, 0, 0, 0, 1, 1, 1, 0, 0, 1], "Bread": [1, 1, 1, 0, 1, 1, 0, 1, 0, 1],
                         "Orange": [1, 1, 0, 1, 1, 1, 0, 1, 1, 1], "Spinach": [1, 1, 0, 1, 1, 0, 0, 0, 0, 0]}).astype(bool)
    rules = mine(apriori(data, min_support=.5, use_colnames=True), 0)
    save_table("toy_rules", [dict(antecedent=", ".join(sorted(r.antecedents)), consequent=", ".join(r.consequents),
                                  support=r.support, confidence=r.confidence, lift=r.lift)
                             for r in rules.itertuples()])


# ------------------------------- алгоритми -------------------------------

def eclat(baskets, min_support):
    """Eclat: вертикальні списки номерів чеків (tidset) і пошук у глибину через їх перетин."""
    tidsets = {}
    for number, basket in enumerate(baskets):
        for item in basket:
            tidsets.setdefault(item, set()).add(number)
    need = min_support * len(baskets)
    frequent, work = {}, 0

    def extend(prefix, candidates):
        nonlocal work
        for i, (item, tids) in enumerate(candidates):
            itemset = prefix + (item,)
            frequent[frozenset(itemset)] = len(tids) / len(baskets)
            following = []
            for other, other_tids in candidates[i + 1:]:
                work += 1
                common = tids & other_tids
                if len(common) >= need:
                    following.append((other, common))
            if following:
                extend(itemset, following)

    # Від найрідших товарів до найчастіших: так проміжні списки коротші.
    extend((), sorted(((i, t) for i, t in tidsets.items() if len(t) >= need), key=lambda p: (len(p[1]), p[0])))
    return frequent, work


def apriori_candidates(frequent):
    """Скільки кандидатів розміру 2 і більше перевіряє Apriori після відсікання за підмножинами."""
    levels = {}
    for itemset in frequent:
        levels.setdefault(len(itemset), set()).add(itemset)
    total, size = 0, 1
    while size in levels:
        ordered = sorted(tuple(sorted(s)) for s in levels[size])
        for a, b in combinations(ordered, 2):
            if a[:-1] == b[:-1]:
                union = frozenset(a) | {b[-1]}
                total += size == 1 or all(union - {x} in levels[size] for x in union)
        size += 1
    return total


def tree_nodes(baskets, counts, min_support):
    """Розмір FP-дерева: кількість вузлів і кількість товарних позицій, які воно стискає."""
    need, root, nodes, entries = min_support * len(baskets), {}, 0, 0
    for basket in baskets:
        node = root
        for item in sorted((i for i in basket if counts[i] >= need), key=lambda i: (-counts[i], i)):
            entries += 1
            if item not in node:
                node[item] = {}
                nodes += 1
            node = node[item]
    return nodes, entries


def compare(baskets, table, counts):
    def timed(function, repeats=5):
        times = []
        for _ in range(repeats):
            start = perf_counter()
            result = function()
            times.append(perf_counter() - start)
        return result, 1000 * float(np.median(times))

    records, by_level = [], {}
    for level in LEVELS:
        first, t_apriori = timed(lambda: apriori(table, min_support=level, use_colnames=True))
        third, t_growth = timed(lambda: fpgrowth(table, min_support=level, use_colnames=True))
        (second, work), t_eclat = timed(lambda: eclat(baskets, level))
        a, f = (dict(zip(t.itemsets, t.support)) for t in (first, third))
        assert a.keys() == second.keys() == f.keys()
        assert all(abs(a[s] - second[s]) < 1e-12 and abs(a[s] - f[s]) < 1e-12 for s in a)
        rules = mine(first)
        nodes, entries = tree_nodes(baskets, counts, level)
        sizes = Counter(map(len, a))
        records.append(dict(min_support=level, itemsets=len(a), size1=sizes[1], size2=sizes[2],
                            size3plus=len(a) - sizes[1] - sizes[2], rules=len(rules),
                            water=int((rules.consequent == "mineral water").sum()),
                            consequents=rules.consequent.nunique(), max_lift=rules.lift.max(),
                            apriori_candidates=apriori_candidates(a), eclat_intersections=work,
                            fp_nodes=nodes, fp_entries=entries,
                            apriori_ms=t_apriori, eclat_ms=t_eclat, fpgrowth_ms=t_growth))
        by_level[level] = first, rules
    save_table("levels", records)
    itemsets = by_level[.04][0]
    save_table("itemsets_4", [dict(itemset=", ".join(sorted(s)), size=len(s), support=v) for s, v in
                              sorted(zip(itemsets.itemsets, itemsets.support), key=lambda p: -p[1])])
    return pd.DataFrame(records), by_level


# -------------------------------- правила --------------------------------

def mine(itemsets, min_confidence=MIN_CONFIDENCE):
    """Правила з одним товаром у наслідку: саме такий товар можна порадити."""
    rules = association_rules(itemsets, metric="confidence", min_threshold=min_confidence)
    rules = rules[rules.consequents.map(len) == 1].copy()
    rules["consequent"] = rules.consequents.map(lambda s: next(iter(s)))
    # Останні ключі роблять порядок однозначним за однакових показників.
    rules["text"] = rules.antecedents.map(lambda s: ", ".join(sorted(s)))
    return rules.sort_values(["confidence", "support", "lift", "text", "consequent"],
                             ascending=[False, False, False, True, True]).reset_index(drop=True)


def check(rules, n):
    """Точний односторонній тест Фішера з поправкою Бенджаміні-Хохберга та пошук надлишкових правил.

    Поправка має враховувати всі перевірені правила, тому сюди передають правила без порога впевненості.
    """
    both = (rules.support * n).round().astype(int)
    left = (rules["antecedent support"] * n).round().astype(int)
    right = (rules["consequent support"] * n).round().astype(int)
    rules["p_value"] = hypergeom.sf(both - 1, n, right, left)
    rules["q_value"] = false_discovery_control(rules.p_value)
    known = {(r.antecedents, r.consequent): r.confidence for r in rules.itertuples()}
    rules["redundant"] = [any(known.get((frozenset(part), r.consequent), 0) >= r.confidence
                              for size in range(1, len(r.antecedents))
                              for part in combinations(r.antecedents, size)) for r in rules.itertuples()]
    return rules


def export(name, rules):
    columns = ["support", "confidence", "lift", "leverage", "conviction"]
    extra = [c for c in ("p_value", "q_value", "redundant") if c in rules]
    save_table(name, rules.assign(antecedent=rules.antecedents.map(lambda s: ", ".join(sorted(s))),
                                  antecedent_ua=rules.antecedents.map(ua), consequent_ua=rules.consequent.map(
                                      lambda i: UA.get(i, i)))[
        ["antecedent", "consequent", "antecedent_ua", "consequent_ua"] + columns + extra])


# ------------------------------ рекомендації ------------------------------

class Recommender:
    """Радить товари за правилами, що спрацювали для кошика; вільні місця заповнює популярними."""

    def __init__(self, table, min_support=None, min_confidence=MIN_CONFIDENCE, rank="confidence"):
        X = table.to_numpy()
        self.popularity = X.mean(0)
        self.rules = min_support is not None
        if self.rules:
            found = mine(fpgrowth(table, min_support=min_support, use_colnames=True), min_confidence)
            place = {item: i for i, item in enumerate(table.columns)}
            self.left = np.zeros((len(found), X.shape[1]), np.float32)
            for row, items in enumerate(found.antecedents):
                self.left[row, [place[i] for i in items]] = 1
            self.size, self.value = self.left.sum(1), found[rank].to_numpy()
            self.right = found.consequent.map(place).to_numpy()

    def scores(self, queries):
        total = np.tile(self.popularity, (len(queries), 1))
        fired = np.zeros(queries.shape, bool)
        if self.rules and len(self.size):
            match = queries.astype(np.float32) @ self.left.T == self.size
            for item in np.unique(self.right):
                rules = self.right == item
                best = np.where(match[:, rules], self.value[rules], 0).max(1)
                fired[:, item] = best > 0
                # Будь-яке правило важливіше за популярність.
                total[:, item] = np.where(best > 0, 10 + best, total[:, item])
        total[queries] = -1
        return total, fired & ~queries


def hidden_item_test(model, table, top=(1, 3, 5), step=2000):
    """Кожен товар чека по черзі приховуємо і перевіряємо, чи потрапить він до списку порад."""
    X = table.to_numpy()
    X = X[X.sum(1) >= 2]
    rows, hidden = np.nonzero(X)
    hits, active, shown = {n: [] for n in top}, [], set()
    for start in range(0, len(rows), step):
        part = slice(start, start + step)
        queries = X[rows[part]].copy()
        queries[np.arange(len(queries)), hidden[part]] = False
        total, fired = model.scores(queries)
        order = np.argsort(-total, axis=1, kind="stable")[:, :max(top)]
        for n in top:
            hits[n].append((order[:, :n] == hidden[part][:, None]).any(1))
        active.append(fired.any(1))
        shown.update(np.unique(order[:, :3]).tolist())
    hits = {n: np.concatenate(v) for n, v in hits.items()}
    active = np.concatenate(active)
    row = {f"hit{n}": v.mean() for n, v in hits.items()}
    row.update(queries=len(rows), rule_share=active.mean(), distinct_items=len(shown))
    return row, hits, active, rows


def evaluate(table):
    train, test = train_test_split(table, test_size=.2, random_state=SEED)
    grid = [dict(min_support=s, min_confidence=c, rank=r) for s in LEVELS for c in (.3, .2, .1)
            for r in ("confidence", "lift")]
    folds = list(KFold(5, shuffle=True, random_state=SEED).split(train))
    trials = []
    for params in [{}] + grid:
        found = [hidden_item_test(Recommender(train.iloc[a], **params), train.iloc[b])[0] for a, b in folds]
        trials.append(dict(params, **{k: np.mean([f[k] for f in found])
                                      for k in ("hit1", "hit3", "hit5", "rule_share", "distinct_items")}))
    save_table("tuning", trials)
    best = max(trials[1:], key=lambda t: t["hit3"])
    chosen = {k: best[k] for k in ("min_support", "min_confidence", "rank")}

    models = {"Популярні товари": {}, "Правила, підтримка 4 %": dict(min_support=.04),
              "Правила, підтримка 1 %": dict(min_support=.01), "Найкращі правила": chosen,
              "Ті самі, за lift": dict(chosen, rank="lift")}
    records, base = [], None
    rng = np.random.default_rng(SEED)
    for name, params in models.items():
        row, hits, active, baskets = hidden_item_test(Recommender(train, **params), test)
        if base is None:
            base = hits[3]
            groups = [np.flatnonzero(baskets == b) for b in np.unique(baskets)]
            samples = [np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
                       for _ in range(1000)]
        # Довірчий інтервал різниці: бутстреп за чеками, бо позиції одного чека залежні.
        gain = [(hits[3][s].mean() - base[s].mean()) for s in samples]
        records.append(dict(model=name, **{k: params.get(k) for k in ("min_support", "min_confidence", "rank")}, **row,
                            hit3_fired=hits[3][active].mean() if active.any() else np.nan,
                            base_fired=base[active].mean() if active.any() else np.nan,
                            gain=hits[3].mean() - base.mean(), low=np.quantile(gain, .025), high=np.quantile(gain, .975)))
    save_table("recommendations", records)

    # Чи зберігаються правила на чеках, яких не було під час пошуку?
    found = mine(fpgrowth(train, min_support=.005, use_colnames=True))
    fresh = []
    for rule in found.itertuples():
        left = test[list(rule.antecedents)].all(axis=1)
        right = test[rule.consequent]
        confidence = (left & right).sum() / left.sum() if left.sum() else np.nan
        fresh.append(dict(antecedent=", ".join(sorted(rule.antecedents)), consequent=rule.consequent,
                          support=rule.support, confidence=rule.confidence, lift=rule.lift, test_cases=int(left.sum()),
                          test_confidence=confidence, test_lift=confidence / right.mean()))
    save_table("rules_on_test", fresh)
    return pd.DataFrame(trials), pd.DataFrame(records), chosen, pd.DataFrame(fresh)


def examples(table, params):
    model = Recommender(table, **params)
    baskets = [["ground beef"], ["pasta"], ["olive oil", "tomatoes"], ["herb & pepper", "spaghetti"],
               ["burgers", "french fries"], ["frozen vegetables", "mineral water"]]
    records = []
    for basket in baskets:
        total, fired = model.scores(table.columns.isin(basket)[None, :])
        for place, i in enumerate(np.argsort(-total[0], kind="stable")[:3], 1):
            item = table.columns[i]
            together = table[basket].all(axis=1)
            records.append(dict(basket=", ".join(basket), basket_ua=ua(basket), place=place, item=item,
                                item_ua=UA.get(item, item), by_rule=bool(fired[0, i]), baskets=int(together.sum()),
                                confidence=table.loc[together, item].mean(),
                                lift=table.loc[together, item].mean() / table[item].mean()))
    save_table("examples", records)


# -------------------------------- графіки --------------------------------

def plots(counts, lengths, levels, rules, scores, n):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "axes.edgecolor": "#8093a4", "legend.frameon": False,
                         "axes.titlesize": 12, "grid.color": "#dde4ec", "text.color": INK})
    decimal = plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ","))
    comma = lambda v, d=1: f"{v:.{d}f}".replace(".", ",")

    def save(fig, filename):
        fig.savefig(OUT / (filename + ".png"), dpi=220, bbox_inches="tight", pad_inches=.08)
        plt.close(fig)

    # 1. Товари та довжина чеків
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.3), layout="constrained", width_ratios=[1.35, 1])
    top = counts.most_common(15)[::-1]
    values = [100 * c / n for _, c in top]
    axes[0].barh([ua([i]) for i, _ in top], values, color=BLUE, height=.68)
    for y, v in enumerate(values):
        axes[0].text(v + .3, y, comma(v), va="center", fontsize=9.5)
    axes[0].set(title="Частка чеків із товаром, %", xlim=(0, 27))
    axes[0].tick_params(axis="y", length=0)
    share = np.bincount(np.minimum(lengths, 12), minlength=13)[1:]
    axes[1].bar(range(1, 13), share, color=BLUE, width=.8)
    axes[1].set(title="Кількість товарів у чеку", ylabel="Кількість чеків", xticks=[1, 3, 5, 7, 9, 12],
                xticklabels=["1", "3", "5", "7", "9", "12+"])
    axes[1].grid(axis="y")
    save(fig, "items")

    # 2. Вплив порога підтримки
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained")
    x = np.arange(len(levels))
    names = [comma(100 * s, 1).replace(",0", "") for s in levels.min_support]
    bottom = np.zeros(len(levels))
    for col, color, label in zip(["size1", "size2", "size3plus"], [BLUE, "#7fa9d0", "#c5d8ea"],
                                 ["1 товар", "2 товари", "3 і більше"]):
        axes[0].bar(x, levels[col], bottom=bottom, color=color, label=label, width=.62, edgecolor="white", linewidth=1.2)
        bottom += levels[col]
    other = levels.rules - levels.water
    axes[1].bar(x, levels.water, color=GREY, label="радять мінеральну воду", width=.62, edgecolor="white", linewidth=1.2)
    axes[1].bar(x, other, bottom=levels.water, color=RED, label="радять інший товар", width=.62, edgecolor="white", linewidth=1.2)
    for ax, total, title in zip(axes, [bottom, levels.rules], ["Часті набори", "Правила з confidence від 0,3"]):
        for i, v in enumerate(total):
            ax.text(i, v + max(total) * .02, str(int(v)), ha="center", fontsize=10)
        ax.set(title=title, xticks=x, xticklabels=names, xlabel="Мінімальна підтримка, %")
        ax.legend(loc="upper left", fontsize=9.5)
        ax.grid(axis="y")
    save(fig, "levels")

    # 3. Час роботи алгоритмів
    fig, ax = plt.subplots(figsize=(9.2, 3.3), layout="constrained")
    for col, color, marker, label in zip(["apriori_ms", "eclat_ms", "fpgrowth_ms"], [BLUE, RED, GREEN], "os^",
                                         ["Apriori", "Eclat", "FP-Growth"]):
        ax.plot(x, levels[col], marker + "-", color=color, lw=2, ms=7, label=label)
        ax.annotate(f"{levels[col].iloc[-1]:.0f}", (x[-1], levels[col].iloc[-1]), xytext=(9, -4),
                    textcoords="offset points", fontsize=10)
    ax.set(ylabel="Час виконання, мс", xticks=x, xticklabels=names, xlabel="Мінімальна підтримка, %")
    ax.set_ylim(0)
    ax.legend(loc="upper left")
    ax.grid(axis="y")
    save(fig, "algorithms")

    # 4. Підтримка, впевненість, lift
    fig, ax = plt.subplots(figsize=(9.2, 4.5), layout="constrained")
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#c5d8ea", BLUE, "#0b2447"])
    data = rules.sort_values("lift")
    dots = ax.scatter(100 * data.support, data.confidence, c=data.lift, cmap=ramp, s=30, vmin=1, vmax=5,
                      edgecolor="white", linewidth=.5)
    marks = {("pasta", "escalope"): (8, 6), ("herb & pepper", "ground beef"): (8, 4), ("ground beef", "spaghetti"): (8, 4),
             ("ground beef", "mineral water"): (-6, 9), ("spaghetti", "mineral water"): (-88, 10),
             ("chocolate", "mineral water"): (-60, -15), ("milk", "mineral water"): (-40, 10)}
    for rule in data.itertuples():
        key = (", ".join(sorted(rule.antecedents)), rule.consequent)
        if key in marks:
            ax.annotate(f"{ua(rule.antecedents)} → {ua([rule.consequent])}", (100 * rule.support, rule.confidence),
                        xytext=marks[key], textcoords="offset points", fontsize=9,
                        bbox=dict(facecolor="white", edgecolor="none", alpha=.8, pad=.5))
    ax.set(xlabel="Підтримка (support), %", ylabel="Впевненість (confidence)", xlim=(.3, 6.6))
    ax.yaxis.set_major_formatter(decimal)
    ax.grid()
    bar = fig.colorbar(dots, ax=ax, shrink=.85)
    bar.outline.set_visible(False)
    bar.ax.yaxis.set_major_formatter(decimal)
    bar.set_label("lift")
    save(fig, "rules")

    # 5. Мережа правил між окремими товарами: ліворуч умова, праворуч порада
    pairs = rules[(rules.antecedents.map(len) == 1) & (rules.consequent != "mineral water")]
    graph = nx.DiGraph()
    for rule in pairs.itertuples():
        graph.add_edge(("if", next(iter(rule.antecedents))), ("then", rule.consequent), lift=rule.lift)
    targets = sorted((i for i in graph if i[0] == "then"), key=lambda i: (graph.in_degree(i), i))
    # Умови впорядковано за сусідами, щоб лінії менше перетиналися.
    center = {i: np.mean([targets.index(j) for j in graph[i]]) for i in graph if i[0] == "if"}
    sources = sorted(center, key=lambda i: (center[i], i))
    place = {i: (0, y) for i, y in zip(sources, np.linspace(0, 1, len(sources)))}
    place |= {i: (1, y) for i, y in zip(targets, np.linspace(.06, .94, len(targets)))}
    fig, ax = plt.subplots(figsize=(9.2, 6.6), layout="constrained")
    nx.draw_networkx_edges(graph, place, ax=ax, edge_color=[d["lift"] for *_, d in graph.edges(data=True)],
                           edge_cmap=ramp, edge_vmin=1, edge_vmax=5, width=2, arrowsize=12, node_size=150)
    nx.draw_networkx_nodes(graph, place, ax=ax, node_size=[60 if i[0] == "if" else 150 for i in graph],
                           node_color=[GREY if i[0] == "if" else RED for i in graph], linewidths=0)
    for (side, item), (a, b) in place.items():
        ax.text(a + (-.03 if side == "if" else .035), b, ua([item]), va="center", fontsize=10,
                ha="right" if side == "if" else "left", weight="normal" if side == "if" else "bold")
    ax.text(0, 1.045, "Якщо в чеку є", ha="center", fontsize=11)
    ax.text(1, 1.045, "порадити", ha="center", fontsize=11)
    ax.set(xlim=(-.42, 1.4), ylim=(-.03, 1.07))
    ax.axis("off")
    bar = fig.colorbar(plt.cm.ScalarMappable(plt.Normalize(1, 5), ramp), ax=ax, shrink=.6)
    bar.outline.set_visible(False)
    bar.ax.yaxis.set_major_formatter(decimal)
    bar.set_label("lift")
    save(fig, "network")

    # 6. Якість рекомендацій
    fig, ax = plt.subplots(figsize=(9.2, 3.2), layout="constrained")
    data = scores.iloc[::-1].reset_index(drop=True)
    ax.barh(data.index, 100 * data.hit3, height=.6,
            color=[GREY if m == "Популярні товари" else RED if m == "Найкращі правила" else BLUE for m in data.model])
    for y, v in enumerate(100 * data.hit3):
        ax.text(v + .3, y, comma(v, 1), va="center", fontsize=10)
    ax.set(yticks=data.index, yticklabels=data.model, xlabel="Прихований товар серед трьох порад, % випадків",
           xlim=(0, 100 * data.hit3.max() * 1.12))
    ax.tick_params(axis="y", length=0)
    save(fig, "quality")


def main():
    OUT.mkdir(exist_ok=True)
    baskets, table, counts, lengths, info = load()
    print(info, flush=True)
    toy()
    levels, by_level = compare(baskets, table, counts)
    print(levels.round(3).to_string(index=False), flush=True)
    for level, name in ((.04, "rules_4"), (.01, "rules_1")):
        export(name, by_level[level][1])
    tested = check(mine(by_level[.005][0], 0), len(table))
    rules = tested[tested.confidence >= MIN_CONFIDENCE].reset_index(drop=True)
    assert len(rules) == len(by_level[.005][1])
    export("rules_05", rules)
    info.update(tested_rules=len(tested), rules=len(rules), significant=int((rules.q_value < .05).sum()), max_q=rules.q_value.max(),
                redundant=int(rules.redundant.sum()))
    trials, scores, chosen, fresh = evaluate(table)
    examples(table, chosen)
    print(scores.round(4).to_string(index=False), flush=True)
    info.update(chosen=chosen, rules_found=len(fresh), kept_lift=float((fresh.test_lift > 1).mean()),
                train_confidence=fresh.confidence.mean(), test_confidence=fresh.test_confidence.mean(),
                train_lift=fresh.lift.mean(), test_lift=fresh.test_lift.mean())
    (OUT / "summary.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
    plots(counts, lengths, levels, rules, scores, len(table))


if __name__ == "__main__":
    main()
