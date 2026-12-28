"""ЛР №1. Порівняння класифікаторів на даних UCI Mushroom."""
from pathlib import Path
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, adjusted_rand_score, classification_report,
                             confusion_matrix, f1_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, LeaveOneGroupOut, StratifiedKFold,
                                     cross_val_predict, train_test_split)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, export_text
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
SEED = 4
REPEATS = 30     # запусків групової перевірки для методів, що залежать від генератора
MARGIN = .01     # менша різниця macro-F1 не вважається перевагою
SIMPLE = ["DT", "LR", "NB", "k-NN", "SVM", "RF"]    # від найпростішого для пояснення
NAMES = {"LR": "Логістична регресія", "NB": "Гаусівський Байєс",
         "SVM": "SVM", "RF": "Випадковий ліс", "DT": "Дерево рішень", "k-NN": "k-NN"}


def save_table(name, records):
    pd.DataFrame(records).to_csv(OUT / (name + ".csv"), encoding="utf-8-sig", index=False)


def models():
    # Перша комбінація в кожній сітці відповідає базовій моделі.
    return {
        "LR": (LogisticRegression(), {"alpha": [1., .1, .01, 10.]}),
        "NB": (GaussianNB(), {"var_smoothing": [1e-9, 1e-5, .001, .01, .1, 1.]}),
        "SVM": (SVC(), {"kernel": ["rbf", "linear", "poly"], "C": [1., .1, 10.]}),
        "RF": (RandomForestClassifier(random_state=SEED),
               {"n_estimators": [100, 50], "max_features": ["sqrt", "log2"],
                "min_samples_leaf": [1, 3]}),
        "DT": (DecisionTreeClassifier(random_state=SEED),
               {"criterion": ["gini", "entropy"], "max_depth": [None, 5, 7, 9],
                "min_samples_leaf": [1, 3]}),
        "k-NN": (KNeighborsClassifier(),
                 {"n_neighbors": [5, 1, 3, 7, 11, 15, 21], "weights": ["uniform", "distance"]})
    }


def encoder():
    # Усі категорії рівноправні, зокрема невідомий тип основи ніжки.
    return OneHotEncoder(handle_unknown="ignore", sparse_output=False)


def explore(X, y):
    encoded = encoder().fit_transform(X)
    pca = PCA(svd_solver="full")
    points = pca.fit_transform(encoded)[:, :2]
    cumulative = pca.explained_variance_ratio_.cumsum()
    clusters = KMeans(n_clusters=2, n_init=10, random_state=SEED).fit_predict(encoded)
    stats = dict(features=encoded.shape[1], pc90=int(np.searchsorted(cumulative, .9)+1),
                 pc2=float(cumulative[1]), pc17=float(cumulative[16]),
                 ari=adjusted_rand_score(y, clusters))
    print("PCA, KMeans:", stats)
    save_table("pca", {"component": np.arange(1, len(cumulative)+1),
                       "variance": pca.explained_variance_ratio_, "cumulative": cumulative})
    pd.crosstab(X.odor, y).to_csv(OUT / "odor_train.csv")
    return stats, (points, clusters, cumulative)


def group_check(pipe, X, y, seed=None):
    """Кожне середовище зростання по черзі повністю вилучаємо з навчання."""
    if seed is not None:
        pipe = clone(pipe).set_params(clf__random_state=seed)
    pred = cross_val_predict(pipe, X, y, groups=X.habitat, cv=LeaveOneGroupOut())
    counts = {g: confusion_matrix(y[X.habitat == g], pred[X.habitat == g], labels=[0, 1]).ravel()
              for g in sorted(X.habitat.unique())}
    return f1_score(y, pred, average="macro"), pd.DataFrame(counts, index=["TN", "FP", "FN", "TP"]).T


def tune(X, y):
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    selected, trials, transfer, repeats, records = {}, [], [], [], []
    for key, (estimator, grid) in models().items():
        print("Навчання", key, flush=True)
        pipe = Pipeline([("encode", encoder()), ("clf", estimator)])
        search = GridSearchCV(pipe, {"clf__"+k: v for k, v in grid.items()},
                              scoring="f1_macro", cv=cv, error_score="raise")
        search.fit(X, y)
        result = search.cv_results_
        for i, params in enumerate(result["params"]):
            clean = {k.split("__")[1]: v for k, v in params.items()}
            trials.append(dict(model=key, params=json.dumps(clean), best=i == search.best_index_,
                               mean=result["mean_test_score"][i], sd=result["std_test_score"][i],
                               **{f"fold{j+1}": result[f"split{j}_test_score"][i] for j in range(5)}))
        # Додатковий критерій за рівності F1. Дерево й ліс залежать від початкового
        # значення генератора, тому для них перевірку повторено й усереднено.
        best = search.best_estimator_
        if key in ("DT", "RF"):
            seeds = range(REPEATS)
            runs = Parallel(n_jobs=4)(delayed(group_check)(best, X, y, s) for s in seeds)
        else:
            seeds, runs = [None], [group_check(best, X, y)]
        f1 = np.array([score for score, _ in runs])
        counts = sum(table for _, table in runs) / len(runs)
        transfer += [dict(model=key, habitat=g, **row) for g, row in counts.iterrows()]
        if len(runs) > 1:
            repeats += [dict(model=key, seed=s, macro_f1=score, FP=table.FP.sum(), FN=table.FN.sum())
                        for s, (score, table) in zip(seeds, runs)]
        records.append(dict(model=key, base_cv=result["mean_test_score"][0],
                            best_cv=search.best_score_, std=result["std_test_score"][search.best_index_],
                            group_f1=f1.mean(), group_min=f1.min(), group_max=f1.max(),
                            FN=counts.FN.sum(), FP=counts.FP.sum()))
        selected[key] = (clone(pipe).fit(X, y), best)
        print(records[-1], search.best_params_, flush=True)
    save_table("grid", trials)
    save_table("habitats", transfer)
    save_table("validation", records)
    save_table("seeds", repeats)
    # Серед методів із найкращою оцінкою та майже однаковим груповим macro-F1 беремо найпростіший.
    top = [r for r in records if r["best_cv"] == max(q["best_cv"] for q in records)]
    limit = max(r["group_f1"] for r in top) - MARGIN
    winner = min((r["model"] for r in top if r["group_f1"] >= limit), key=SIMPLE.index)
    return selected, winner, trials


def test(selected, X, y):
    scores, details, curves = [], [], {}
    predictions = pd.DataFrame({"row": X.index + 1, "truth": y})
    for key, pair in selected.items():
        for version, pipe in zip(["base", "tuned"], pair):
            predicted = pipe.predict(X)
            score = (pipe.decision_function(X) if key == "SVM"
                     else pipe.predict_proba(X)[:, 1])
            predictions[key+"_"+version] = predicted
            predictions[key+"_"+version+"_score"] = score
            tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
            report = classification_report(y, predicted, output_dict=True, zero_division=0)
            auc = roc_auc_score(y, score)
            scores.append(dict(model=key, version=version, accuracy=accuracy_score(y, predicted),
                               macro_f1=report["macro avg"]["f1-score"], auc=auc,
                               TN=tn, FP=fp, FN=fn, TP=tp))
            for label in ("0", "1", "macro avg", "weighted avg"):
                details.append(dict(model=key, version=version, label=label, **report[label]))
            curves[key, version] = (*roc_curve(y, score)[:2], auc)
            if key == "DT" and version == "tuned":
                tree = pipe["clf"]
                names = list(pipe["encode"].get_feature_names_out())
                rules = export_text(tree, feature_names=names, max_depth=tree.get_depth())
                (OUT / "tree.txt").write_text(rules, encoding="utf-8")
                print("Глибина і кількість листків", tree.get_depth(), tree.get_n_leaves())
    save_table("metrics", scores)
    save_table("by_class", details)
    save_table("predictions", predictions)
    # Для аналізу помилок зберігаємо номер запису й вихідні категорії.
    errors = []
    for key in selected:
        col = key + "_tuned"
        missed = predictions[col] != predictions["truth"]
        rows = predictions.loc[missed, ["row", "truth", col]].rename(columns={col: "predicted"})
        errors.append(rows.assign(model=key).join(X))
    save_table("errors", pd.concat(errors))
    print(pd.DataFrame(scores).to_string(index=False))
    return scores, curves


def main():
    OUT.mkdir(exist_ok=True)
    data = pd.read_csv(ROOT / "mushrooms.csv")
    assert data.shape == (8124, 23) and not data.isna().any().any()
    assert set(data["class"]) == {"p", "e"} and data["veil-type"].nunique() == 1
    X = data.drop(columns=["class", "veil-type"]).replace("?", "unknown")
    y = data["class"].eq("p").astype(int)
    assert not X.duplicated().any()
    train, test_x, labels, test_y = train_test_split(X, y, test_size=.2,
                                                   random_state=SEED, stratify=y)
    assert train.index.intersection(test_x.index).empty
    print("Пропуски:", int((data == "?").sum().sum()), "Дублікати:", data.duplicated().sum())
    print("Навчання та тест:", labels.value_counts().to_dict(), test_y.value_counts().to_dict())
    stats, projection = explore(train, labels)
    selected, winner, trials = tune(train, labels)
    print("Вибір до оцінювання на тесті:", winner)
    scores, curves = test(selected, test_x, test_y)
    (OUT / "summary.json").write_text(json.dumps(dict(stats, winner=winner), indent=2), encoding="utf-8")
    plots(projection, labels, scores, curves, trials)


def plots(projection, labels, scores, curves, trials):
    points, clusters, cumulative = projection
    blue, red, green = "#224E79", "#BB481E", "#00796F"
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.axisbelow": True,
                         "axes.edgecolor": "#8093a4", "legend.frameon": False})

    def save(fig, filename):
        fig.savefig(OUT / (filename + ".png"), dpi=230, bbox_inches="tight", pad_inches=.08)
        plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(8.5, 3.9), layout="constrained")
    for ax, values, title, names in zip(axes, [labels.to_numpy(), clusters],
                                       ["Відомі класи", "Кластери K-means"],
                                       [("Клас e", "Клас p"), ("Група 1", "Група 2")]):
        for i, color in enumerate([blue, red]):
            x, y = points[values == i].T
            ax.scatter(x, y, s=6, alpha=.46, color=color, linewidth=0, label=names[i])
        ax.set(xlabel="Перша компонента", title=title, ylim=(-2.5, 3.5))
        ax.legend(loc="upper center", ncols=2, markerscale=3, columnspacing=.8, handletextpad=0)
    axes[0].set_ylabel("Друга компонента")
    save(fig, "projection")

    fig, ax = plt.subplots(figsize=(8.4, 3.15), layout="constrained")
    ax.plot(np.arange(1, len(cumulative)+1), 100*cumulative, color=blue, lw=2)
    n = np.searchsorted(cumulative, .90) + 1
    ax.axhline(90, ls="--", color=red)
    ax.vlines(n, 0, 90, ls="--", color=red)
    ax.text(n+2, 65, f"Поріг 90 % при m = {n}", color=red)
    ax.set(xlim=(1,len(cumulative)), ylim=(0,105), xlabel="Кількість компонент",
           ylabel="Сумарна дисперсія, %")
    save(fig, "variance")

    fig, ax = plt.subplots(figsize=(8.4, 3.1), layout="constrained")
    for weight, label, style, color in [("uniform", "Рівні ваги", "o-", blue),
                                        ("distance", "Ваги за відстанню", "s--", red)]:
        pairs = sorted((json.loads(t["params"])["n_neighbors"], t["mean"]) for t in trials
                       if t["model"] == "k-NN" and json.loads(t["params"])["weights"] == weight)
        x, y = zip(*pairs)
        ax.plot(x, y, style, color=color, label=label, linewidth=2)
    ax.ticklabel_format(axis="y", useOffset=False, style="plain")
    ax.set(xlabel="Кількість сусідів k", ylabel="Середній macro-F1", xticks=x)
    ax.grid(axis="y", color="#dde4ec")
    ax.legend(loc="lower left")
    save(fig, "knn")

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1), layout="constrained")
    for i, ax in enumerate(axes):
        if not i:
            ax.plot([0, 1], [0, 1], "--", color="#8e99a3")
        for key, version, color, txt in [("NB", "base", red, "NB до підбору"),
                                         ("NB", "tuned", green, "NB після підбору"),
                                         ("DT", "tuned", blue, "Інші п’ять")]:
            fpr, tpr, auc = curves[key, version]
            ax.step(fpr, tpr, where="post", color=color, lw=2, label=f"{txt}  {auc:.5f}")
        ax.set(xlabel="Частка хибних спрацювань", title=["ROC та площа AUC", "Збільшений фрагмент"][i])
        ax.grid(color="#dde4ec")
        if i:
            ax.set(xlim=(-.001, .08), ylim=(.97, 1.001))
        else:
            ax.legend(loc="lower right", fontsize=10)
            ax.set_ylabel("Повнота класу p")
    save(fig, "roc")

    fig, axes = plt.subplots(1, 3, figsize=(9.3, 3), layout="constrained")
    for ax, key, ver, title in zip(axes, ["NB", "NB", "DT"], ["base", "tuned", "tuned"],
                                  ["Байєс до підбору", "Байєс після підбору", "Дерево рішень"]):
        row = next(r for r in scores if r["model"] == key and r["version"] == ver)
        cm = np.array([[row["TN"], row["FP"]], [row["FN"], row["TP"]]])
        ax.imshow(cm, cmap="Blues", vmin=0, vmax=900)
        for (i, j), value in np.ndenumerate(cm):
            ax.text(j, i, str(value), ha="center", va="center", weight="bold", fontsize=16,
                    color="white" if i == j else (red if value else blue))
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["e", "p"], yticklabels=["e", "p"],
               xlabel="Прогноз", title=title)
    axes[0].set_ylabel("Фактичний клас")
    save(fig, "confusion")

    val = pd.read_csv(OUT / "validation.csv").sort_values("group_f1")
    fig, ax = plt.subplots(figsize=(8.5, 2.9), layout="constrained")
    pos = np.arange(len(val))
    ax.barh(pos, val.FP, color=blue, label="Хибні спрацювання (FP)", height=.6)
    ax.barh(pos, val.FN, left=val.FP, color=red, label="Пропуски класу p (FN)", height=.6)
    for i, n in enumerate(val.FP + val.FN):
        ax.text(n+30, i, f"{n:.0f}", va="center")
    ax.set(yticks=pos, yticklabels=val.model.map(NAMES), xlim=(0, 2500),
           xlabel="Кількість помилок на 6 499 прогнозах (для дерева й лісу середня за 30 запусків)")
    ax.legend(ncols=2, loc="lower center", bbox_to_anchor=(.46, 1))
    save(fig, "habitats")


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
