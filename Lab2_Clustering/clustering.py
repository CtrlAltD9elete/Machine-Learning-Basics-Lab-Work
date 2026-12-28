"""ЛР №2. Порівняння методів кластеризації на даних власників кредитних карток."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from joblib import Parallel, delayed
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from sklearn.cluster import DBSCAN, KMeans, MeanShift, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.impute import KNNImputer
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score)
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 42
JOBS = 3                       # три потоки, щоб не перевантажувати пам'ять
K_FINAL = 4                    # обґрунтування вибору наведено у звіті
KM = dict(init="random", n_init=10, max_iter=300, random_state=SEED)
MONEY = ["balance", "purchases", "oneoff_purchases", "installments_purchases", "cash_advance",
         "cash_advance_trx", "purchases_trx", "credit_limit", "payments", "minimum_payments"]
COLORS = ["#1f56a0", "#d1571f", "#1fae8c", "#a45fc4"]
BLUE, RED, GREEN, VIOLET = COLORS
GREY, INK = "#aab4bf", "#26313c"


def save_table(name, records, index=False):
    pd.DataFrame(records).to_csv(OUT / (name + ".csv"), encoding="utf-8-sig", index=index)


def parallel(function, tasks):
    return Parallel(n_jobs=JOBS, backend="threading")(delayed(function)(*t) for t in tasks)


def silhouettes(X, partitions, step=500):
    """Силует кожного об'єкта для кількох розбиттів за один прохід матрицею відстаней.

    Формула та сама, що в sklearn.metrics.silhouette_samples, але відстані не обчислюються повторно.
    """
    codes = [np.unique(labels, return_inverse=True)[1] for labels in partitions]
    onehot = [np.eye(code.max() + 1)[code] for code in codes]
    edges = np.cumsum([0] + [h.shape[1] for h in onehot])
    joined, result = np.hstack(onehot), [np.zeros(len(X)) for _ in codes]
    for start in range(0, len(X), step):
        rows = np.arange(start, min(start + step, len(X)))
        distances = euclidean_distances(X[rows], X)
        distances[np.arange(len(rows)), rows] = 0
        sums = distances @ joined
        for n, code in enumerate(codes):
            own, size = code[rows], onehot[n].sum(0)
            part = sums[:, edges[n]:edges[n + 1]].copy()
            line = np.arange(len(rows))
            inner = part[line, own] / np.maximum(size[own] - 1, 1)
            part /= size
            part[line, own] = np.inf
            outer = part.min(1)
            result[n][rows] = np.where(size[own] > 1, (outer - inner) / np.maximum(inner, outer), 0)
    return result


def scores(X, partitions):
    """Внутрішні критерії. Шум DBSCAN (-1) враховано як окрему групу, як у методичці."""
    partitions = [np.asarray(labels) for labels in partitions]
    valid = [labels for labels in partitions if len(np.unique(labels)) > 1]
    sil = iter(silhouettes(X, valid))
    rows = []
    for labels in partitions:
        sizes = np.sort(np.unique(labels, return_counts=True)[1])[::-1]
        row = dict(groups=len(sizes), largest=sizes[0], largest_share=sizes[0] / len(labels),
                   sizes=" / ".join(map(str, sizes[:10])))
        if len(sizes) > 1:
            row.update(silhouette=next(sil).mean(), ch=calinski_harabasz_score(X, labels),
                       db=davies_bouldin_score(X, labels))
        rows.append(row)
    return rows


def prepare():
    raw = pd.read_csv(ROOT / "Customer_Data.csv")
    raw.columns = raw.columns.str.lower()
    assert raw.shape == (8950, 18) and raw.cust_id.is_unique and not raw.duplicated().any()
    data = raw[raw.credit_limit.notna()].drop(columns="cust_id").reset_index(drop=True)
    gaps = data.minimum_payments.isna()
    info = dict(missing=raw.isna().sum()[lambda s: s > 0].to_dict(), rows=len(data),
                gaps_without_payments=int((data.payments[gaps] == 0).sum()),
                frequency_above_one=int((data.cash_advance_frequency > 1).sum()),
                no_purchases=int((data.purchases == 0).sum()),
                no_cash_advance=int((data.cash_advance == 0).sum()))
    clean = pd.DataFrame(KNNImputer().fit_transform(data), columns=data.columns)
    assert not clean.isna().any().any()
    stats = clean.describe().T.assign(skew=clean.skew())
    save_table("describe", stats, index=True)
    save_table("correlation", clean.corr(), index=True)
    return clean, StandardScaler().fit_transform(clean), info


def kmeans_study(X):
    fits = {k: KMeans(k, **KM).fit(X) for k in range(1, 11)}
    rng = [np.random.default_rng([1, b]).choice(len(X), len(X) // 2, replace=False)
           for b in range(50)]

    def repeat(k, rows):
        # Навчання на половині клієнтів, прогноз для всіх і порівняння з повною моделлю.
        labels = KMeans(k, **KM).fit(X[rows]).predict(X)
        return adjusted_rand_score(fits[k].labels_, labels)

    records, stability = [], {}
    quality = scores(X, [model.labels_ for model in fits.values()])
    for (k, model), row in zip(fits.items(), quality):
        row = dict(k=k, inertia=model.inertia_, **row)
        if 2 <= k <= 7:
            ari = np.array(parallel(repeat, [(k, rows) for rows in rng]))
            stability[k] = ari
            row.update(ari_mean=ari.mean(), ari_min=ari.min(), ari_below_08=(ari < .8).mean())
        records.append(row)
    save_table("kmeans", records)
    save_table("stability", stability)
    # Одиничні запуски показують, як часто знаходиться найкраще розбиття на три групи.
    starts = [KMeans(3, init="random", n_init=1, random_state=s).fit(X) for s in range(40)]
    quality = scores(X, [m.labels_ for m in starts])
    save_table("starts", [dict(start=s, inertia=m.inertia_, silhouette=q["silhouette"], sizes=q["sizes"])
                          for s, (m, q) in enumerate(zip(starts, quality))])
    return fits, pd.DataFrame(records), stability


def minibatch_study(X):
    fits = [MiniBatchKMeans(k, random_state=SEED).fit(X) for k in range(2, 11)]
    save_table("minibatch", [dict(k=m.n_clusters, inertia=m.inertia_, **row)
                             for m, row in zip(fits, scores(X, [m.labels_ for m in fits]))])


def gmm_study(X):
    def fit(k, kind):
        return GaussianMixture(k, covariance_type=kind, random_state=SEED).fit(X)
    grid = [(k, kind) for kind in ("spherical", "tied", "diag", "full") for k in range(1, 11)]
    models = parallel(fit, grid)
    table = pd.DataFrame([dict(k=k, covariance=kind, bic=m.bic(X)) for (k, kind), m in zip(grid, models)])
    full = models[-10:]
    # Кількість компонент, у яких найменша дисперсія впала до технічної межі 1e-6.
    table.loc[table.index[-10:], "degenerate"] = [
        sum(np.linalg.eigvalsh(c)[0] < 2e-6 for c in m.covariances_) for m in full]
    table = table.join(pd.DataFrame(scores(X, [m.predict(X) for m in full]), index=table.index[-10:]))
    save_table("gmm", table)
    return table


def meanshift_study(X):
    def fit(width):
        return MeanShift(bandwidth=width, bin_seeding=True).fit(X).labels_
    widths = (6, 8, 10, 12, 14)
    found = parallel(fit, [(w,) for w in widths])
    save_table("meanshift", [dict(bandwidth=w, **row) for w, row in zip(widths, scores(X, found))])
    return dict(zip(widths, found))


def dbscan_study(X):
    distances = np.sort(NearestNeighbors(n_neighbors=40).fit(X).kneighbors(X)[0][:, -1])

    # Навчання послідовне: списки сусідів для великого eps займають багато пам'яті.
    grid = [(e, m) for e in (1., 2., 3., 3.5, 4., 5.) for m in (20, 30, 40)]
    found = [DBSCAN(eps=e, min_samples=m).fit_predict(X) for e, m in grid]
    quality = scores(X, found)
    table = pd.DataFrame([dict(eps=e, min_samples=m, noise=int((labels == -1).sum()),
                               clusters=int(labels.max() + 1), **row)
                          for (e, m), labels, row in zip(grid, found, quality)])
    save_table("dbscan", table)
    return table, distances


def hierarchy_study(X):
    tree = linkage(X, method="ward")
    quality = scores(X, [fcluster(tree, k, "maxclust") for k in range(2, 15)])
    records = [dict(k=k, **row) for k, row in zip(range(2, 15), quality)]
    save_table("agglomerative", records)
    return tree, pd.DataFrame(records)


def trivial_check(X):
    """Контрольне правило без кластеризації: відокремити n найвіддаленіших від центра клієнтів."""
    order = np.argsort(np.linalg.norm(X, axis=1))[::-1]
    counts = (3, 30, 221)
    partitions = [np.isin(np.arange(len(X)), order[:n]) for n in counts]
    save_table("trivial", [dict(separated=n, **row) for n, row in zip(counts, scores(X, partitions))])


def ordered(labels, clean):
    """Фіксує порядок сегментів: за зростанням медіани обігу покупок і готівки."""
    turnover = clean.purchases + clean.cash_advance
    order = turnover.groupby(labels).median().sort_values().index
    return pd.Series(labels).map({old: new for new, old in enumerate(order)}).to_numpy()


def profile(clean, X, labels):
    groups = clean.groupby(labels)
    table = pd.concat({"mean": groups.mean().T, "median": groups.median().T}, axis=1)
    table.columns = [f"{kind}_{group + 1}" for kind, group in table.columns]
    save_table("segments", table.assign(all_mean=clean.mean(), all_median=clean.median()), index=True)
    sil = silhouettes(X, [labels])[0]
    save_table("segment_quality", [dict(
        segment=g + 1, clients=int((labels == g).sum()), share=(labels == g).mean(),
        silhouette=sil[labels == g].mean(), negative=(sil[labels == g] < 0).mean(),
        purchases_share=clean.purchases[labels == g].sum() / clean.purchases.sum(),
        cash_share=clean.cash_advance[labels == g].sum() / clean.cash_advance.sum(),
        no_purchases=(clean.purchases[labels == g] == 0).mean(),
        no_cash=(clean.cash_advance[labels == g] == 0).mean()) for g in range(labels.max() + 1)])
    save_table("clusters", clean.assign(segment=labels + 1, silhouette=sil))
    return pd.DataFrame(X, columns=clean.columns).groupby(labels).mean()


def log_check(clean, X):
    logged = clean.copy()
    logged[MONEY] = np.log1p(logged[MONEY])
    Z = StandardScaler().fit_transform(logged)

    counts = range(2, 7)
    logged_labels = [KMeans(k, **KM).fit_predict(Z) for k in counts]
    save_table("log_scale", [dict(k=k, ari_with_original=adjusted_rand_score(
        KMeans(k, **KM).fit_predict(X), labels), **row)
        for k, labels, row in zip(counts, logged_labels, scores(Z, logged_labels))])


def main():
    OUT.mkdir(exist_ok=True)
    clean, X, info = prepare()
    print("Дані:", info, flush=True)
    fits, km, stability = kmeans_study(X)
    minibatch_study(X)
    gmm = gmm_study(X)
    shift = meanshift_study(X)
    dbscan, distances = dbscan_study(X)
    tree, agg = hierarchy_study(X)
    trivial_check(X)
    log_check(clean, X)

    final = ordered(fits[K_FINAL].labels_, clean)
    chosen = {
        "K-means, k = 3": fits[3].labels_,
        "K-means, k = 4": final,
        "MiniBatch K-means, k = 3": MiniBatchKMeans(3, random_state=SEED).fit_predict(X),
        "GMM, 2 компоненти": GaussianMixture(2, random_state=SEED).fit_predict(X),
        "Mean Shift, h = 12": shift[12],
        "DBSCAN, eps = 3,5": DBSCAN(eps=3.5, min_samples=40).fit_predict(X),
        "Ієрархічна, k = 2": fcluster(tree, 2, "maxclust")}
    quality = scores(X, chosen.values())
    table = pd.DataFrame([dict(model=name, **row, ari_with_final=adjusted_rand_score(final, labels))
                          for (name, labels), row in zip(chosen.items(), quality)])
    save_table("comparison", table)
    print(table.drop(columns="sizes").round(4).to_string(index=False), flush=True)
    centers = profile(clean, X, final)
    pca = PCA(2).fit(X)
    info.update(pca=pca.explained_variance_ratio_.tolist(), k=K_FINAL)
    (OUT / "summary.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    plots(clean, pca.transform(X), chosen, km, stability, gmm, distances, dbscan, tree, agg, centers)


def plots(clean, points, chosen, km, stability, gmm, distances, dbscan, tree, agg, centers):
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.axisbelow": True, "axes.edgecolor": "#8093a4", "legend.frameon": False,
                         "axes.titlesize": 12, "grid.color": "#dde4ec", "text.color": INK})

    def save(fig, filename):
        fig.savefig(OUT / (filename + ".png"), dpi=220, bbox_inches="tight", pad_inches=.08)
        plt.close(fig)

    def comma(value, digits):
        return f"{value:.{digits}f}".replace(".", ",").replace("-", "−")

    decimal = plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))

    # 1. Розподіли
    fig, axes = plt.subplots(1, 3, figsize=(9.2, 2.9), layout="constrained")
    for ax, col, title in zip(axes, ["purchases_frequency", "purchases_installments_frequency", "purchases"],
                              ["Частота покупок", "Частота розстрочок", "Сума покупок"]):
        ax.hist(clean[col].clip(upper=6000), bins=24, color=BLUE, edgecolor="white", linewidth=.8)
        ax.set_title(title)
        ax.xaxis.set_major_formatter(decimal)
        ax.grid(axis="y")
    axes[0].set_ylabel("Кількість клієнтів")
    axes[2].set_xlabel("Останній стовпець: 6000 і більше", fontsize=9)
    save(fig, "distributions")

    # 2. Кореляції
    corr = clean.corr()
    fig, ax = plt.subplots(figsize=(9.2, 6.9), layout="constrained")
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("d", [RED, "#f3f3f1", BLUE])
    image = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1)
    for (i, j), value in np.ndenumerate(corr.to_numpy()):
        if abs(value) < .295:      # слабкі зв'язки видно за кольором
            continue
        ax.text(j, i, comma(value, 2), ha="center", va="center", fontsize=7.5,
                color="white" if abs(value) > .7 else INK)
    ax.set_xticks(range(len(corr)), corr.columns, rotation=55, ha="right", fontsize=9)
    ax.set_yticks(range(len(corr)), corr.columns, fontsize=9)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    fig.colorbar(image, ax=ax, shrink=.8, format=decimal).outline.set_visible(False)
    save(fig, "correlation")

    # 3. Вибір k
    fig, axes = plt.subplots(2, 2, figsize=(9.2, 5.6), layout="constrained")
    for ax, col, title in zip(axes.flat, ["inertia", "silhouette", "ch"],
                              ["Інерція, тис.", "Коефіцієнт силуету", "Індекс Калінського–Харабаза"]):
        part = km.dropna(subset=col)
        values = part[col] / (1000 if col == "inertia" else 1)
        ax.plot(part.k, values, "o-", color=BLUE, lw=2, ms=5)
        for k, color in ((3, RED), (4, GREEN)):
            ax.plot(k, values[part.k == k], "o", color=color, ms=9)
        ax.set(title=title, xticks=range(1, 11))
        ax.yaxis.set_major_formatter(decimal)
        ax.grid(axis="y")
    ax = axes[1, 1]
    for k, ari in stability.items():
        color = {3: RED, 4: GREEN}.get(k, BLUE)
        jitter = np.linspace(-.16, .16, len(ari))
        ax.scatter(k + jitter, ari, s=9, color=color, alpha=.5, linewidth=0)
        ax.hlines(ari.mean(), k - .28, k + .28, color=INK, lw=2)
    ax.set(title="Стійкість: ARI для 50 підвибірок", xticks=list(stability), ylim=(0, 1.04))
    ax.yaxis.set_major_formatter(decimal)
    ax.grid(axis="y")
    for ax in axes[1]:
        ax.set_xlabel("Кількість кластерів k")
    save(fig, "kmeans")

    # 4. GMM
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    for kind, color, label in zip(["full", "diag", "tied", "spherical"], COLORS,
                                  ["повна", "діагональна", "спільна", "сферична"]):
        part = gmm[gmm.covariance == kind]
        axes[0].plot(part.k, part.bic / 1000, "o-", color=color, lw=2, ms=4, label=label)
    axes[0].set(title="BIC, тис.", xlabel="Кількість компонент", xticks=range(1, 11))
    axes[0].legend(title="Матриця коваріації", fontsize=9, title_fontsize=9, loc="center right",
                   ncols=2, bbox_to_anchor=(1.02, .55), columnspacing=1)
    full = gmm[gmm.covariance == "full"].dropna(subset="silhouette")
    axes[1].plot(full.k, full.silhouette, "o-", color=BLUE, lw=2, ms=5)
    axes[1].axhline(0, color=GREY, lw=1)
    axes[1].set(title="Силует для повної матриці", xlabel="Кількість компонент", xticks=range(2, 11))
    for ax in axes:
        ax.grid(axis="y")
        ax.yaxis.set_major_formatter(decimal)
    save(fig, "gmm")

    # 5. DBSCAN
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.4), layout="constrained")
    axes[0].plot(distances, color=BLUE, lw=2)
    axes[0].axhline(3.5, color=RED, ls="--", lw=1.5)
    axes[0].text(150, 4.3, "eps = 3,5", color=INK)
    axes[0].set(title="Відстань до 40-го сусіда", xlabel="Клієнти за зростанням відстані", ylim=(0, 31))
    axes[0].grid(axis="y")
    pivot = dbscan.pivot(index="min_samples", columns="eps", values="silhouette")
    noise = dbscan.pivot(index="min_samples", columns="eps", values="noise")
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("s", ["#eef4fa", BLUE])
    axes[1].imshow(pivot, cmap=ramp, vmin=0, vmax=.8, aspect="auto")
    for (i, j), value in np.ndenumerate(pivot.to_numpy()):
        axes[1].text(j, i, f"{comma(value, 2)}\nшум {noise.iat[i, j]}", ha="center", va="center",
                     fontsize=9, color="white" if value > .5 else INK)
    axes[1].set(title="Силует і кількість точок шуму", xlabel="eps", ylabel="min_samples",
                xticks=range(pivot.shape[1]), yticks=range(3), yticklabels=pivot.index,
                xticklabels=[f"{e:g}".replace(".", ",") for e in pivot.columns])
    axes[1].spines[:].set_visible(False)
    axes[1].tick_params(length=0)
    save(fig, "dbscan")

    # 6. Дендрограма
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.5), layout="constrained", width_ratios=[1.5, 1])
    dendrogram(tree, truncate_mode="lastp", p=24, ax=axes[0], no_labels=True,
               color_threshold=0, above_threshold_color=BLUE)
    cut = (tree[-1, 2] + tree[-2, 2]) / 2
    axes[0].axhline(cut, color=RED, ls="--", lw=1.5)
    axes[0].set(title="Дендрограма, останні 24 групи", ylabel="Відстань Ворда")
    axes[1].plot(agg.k, agg.silhouette, "o-", color=BLUE, lw=2, ms=5)
    axes[1].set(title="Коефіцієнт силуету", xlabel="Кількість кластерів k", xticks=range(2, 15, 2))
    axes[1].yaxis.set_major_formatter(decimal)
    axes[1].grid(axis="y")
    save(fig, "hierarchy")

    # 7. Розміри груп: найбільша темна, решта світліші
    fig, ax = plt.subplots(figsize=(9.2, 3.5), layout="constrained")
    shades = [BLUE, "#7fa9d0", "#b5cde4", "#d6e3f0"]
    for i, (name, labels) in enumerate(reversed(chosen.items())):
        sizes = np.sort(np.unique(labels, return_counts=True)[1])[::-1] / len(labels) * 100
        left = 0
        for j, size in enumerate(sizes):
            ax.barh(i, size, left=left, height=.62, color=shades[min(j, 3)], edgecolor="white", lw=1.5)
            if size > 4:
                ax.text(left + size / 2, i, comma(size, 1), ha="center", va="center", fontsize=9.5,
                        color="white" if j == 0 else INK)
            left += size
    ax.set(yticks=range(len(chosen)), yticklabels=list(chosen)[::-1], xlim=(0, 100),
           xlabel="Частка клієнтів, %")
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    save(fig, "sizes")

    # 8. Проєкції
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 3.8), layout="constrained", sharey=True)
    shuffled = np.random.default_rng(SEED).permutation(len(points))
    for ax, name in zip(axes, ["K-means, k = 4", "Mean Shift, h = 12", "DBSCAN, eps = 3,5"]):
        labels = chosen[name]
        if name.startswith("K-means"):
            colors = np.array(COLORS)[labels]
            legend = [(c, f"Сегмент {i + 1}") for i, c in enumerate(COLORS)]
        else:
            main_group = np.argmax(np.bincount(labels + 1)) - 1
            colors = np.where(labels == main_group, GREY, RED)
            rest = "Чотири малі групи" if name.startswith("Mean") else "Шум"
            legend = [(GREY, "Основна група"), (RED, rest)]
        order = shuffled if name.startswith("K-means") else np.argsort(colors == RED, kind="stable")
        ax.scatter(*points[order].T, s=5, c=colors[order], alpha=.55, linewidth=0)
        ax.set(title=name, xlabel="Перша компонента")
        ax.xaxis.set_major_formatter(decimal)
        ax.legend(handles=[plt.Line2D([], [], marker="o", ls="", color=c, label=t) for c, t in legend],
                  fontsize=8.5, loc="upper right", handletextpad=0)
    axes[0].set_ylabel("Друга компонента")
    axes[0].yaxis.set_major_formatter(decimal)
    save(fig, "projection")

    # 9. Профілі сегментів
    fig, ax = plt.subplots(figsize=(9.2, 5.2), layout="constrained")
    image = ax.imshow(centers.T, cmap=cmap, vmin=-3, vmax=3, aspect="auto")
    for (i, j), value in np.ndenumerate(centers.T.to_numpy()):
        ax.text(j, i, comma(value, 2), ha="center", va="center", fontsize=9,
                color="white" if abs(value) > 1.9 else INK)
    ax.set_yticks(range(centers.shape[1]), centers.columns, fontsize=9)
    ax.set_xticks(range(len(centers)), [f"Сегмент {i + 1}" for i in range(len(centers))])
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    bar = fig.colorbar(image, ax=ax, shrink=.8, format=decimal)
    bar.outline.set_visible(False)
    bar.set_label("Відхилення від середнього, ст. відх.")
    save(fig, "segments")


if __name__ == "__main__":
    sklearn.set_config(working_memory=96)
    with threadpool_limits(limits=1):
        main()
