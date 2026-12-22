"""家族が決まる早さ(AdoptionSpeed 0=当日〜4=100日たっても未決定)をどこまで当てられるかを測る。
使い方: python analyze.py [train.csv] --only full & python analyze.py [train.csv] --only lite & wait
--only を省くと両方を順に計算。--fake で架空データ(本番と同じ約1.5万件)の動作確認。
検証は保護主(RescuerID)が学習側と検証側にまたがらない5分割。"""
import sys, json, time
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import cohen_kappa_score, roc_auc_score

HERE = Path(__file__).parent
CAT = ["Type", "Breed1", "Breed2", "Gender", "Color1", "Color2", "Color3", "Vaccinated",
       "Dewormed", "Sterilized", "Health", "State"]
NUM = ["Age", "MaturitySize", "FurLength", "Quantity", "Fee", "PhotoAmt", "VideoAmt",
       "DescLen", "DescWords", "HasName", "Mixed"]
# サイトの入力欄に出せる項目だけ(州や動画数などを除く)
LITE = ["Type", "Gender", "Vaccinated", "Dewormed", "Sterilized", "Health", "Age",
        "MaturitySize", "FurLength", "Quantity", "Fee", "PhotoAmt", "DescLen", "Mixed"]


def fake(n=14993, seed=0):
    r = np.random.default_rng(seed)
    d = pd.DataFrame({c: r.integers(1, 4, n) for c in CAT + ["MaturitySize", "FurLength"]})
    d["Type"] = r.integers(1, 3, n); d["Breed1"] = r.choice([307, 265, 266, 10], n)
    d["Breed2"] = r.choice([0, 307], n); d["Age"] = r.exponential(10, n).astype(int)
    d["Quantity"] = 1; d["Fee"] = 0; d["PhotoAmt"] = r.integers(0, 10, n); d["VideoAmt"] = 0
    d["Name"] = "x"; d["Description"] = "a b c"; d["RescuerID"] = r.integers(0, 400, n).astype(str)
    z = 0.06 * d.Age - 0.1 * d.PhotoAmt + r.normal(0, 1, n)
    d["AdoptionSpeed"] = pd.qcut(z, [0, .03, .24, .51, .73, 1], labels=False)
    return d


def features(d):
    d = d.copy(); s = d.Description.fillna("").astype(str)
    d["DescLen"] = s.str.len(); d["DescWords"] = s.str.split().str.len()
    d["HasName"] = d.Name.notna().astype(int)
    d["Mixed"] = ((d.Breed1 == 307) | (d.Breed2 > 0)).astype(int)  # 307=雑種
    X = d[CAT + NUM].copy()
    for c in CAT: X[c] = X[c].astype("category")
    return X


def pair_accuracy(y, score, groups=None, n=200_000, seed=1):
    """早さが違う2匹を無作為に選び、先に決まるほうを当てた割合(ゲームの正答率と同じ意味)。"""
    r = np.random.default_rng(seed); i, j = r.integers(0, len(y), (2, n))
    k = y[i] != y[j] if groups is None else (y[i] != y[j]) & (groups[i] == groups[j])
    i, j = i[k], j[k]; a, b = score[i] - score[j], y[i] - y[j]
    return float(np.mean(np.where(a == 0, .5, np.sign(a) == np.sign(b)))), a, b


def to_classes(train_score, train_y, score):
    q = np.cumsum(np.bincount(train_y, minlength=5) / len(train_y))[:-1]
    return np.digitize(score, np.quantile(train_score, q))


def main():
    t = time.time(); args = sys.argv[1:]
    only = args.pop(args.index("--only") + 1) if "--only" in args else None
    args = [a for a in args if a != "--only"]
    default = HERE / "data" / "petfinder-adoption-prediction" / "train" / "train.csv"
    is_fake = "--fake" in args
    d = fake() if is_fake else pd.read_csv(args[0] if args else default)
    y = d.AdoptionSpeed.to_numpy().astype(int); X = features(d); g = d.RescuerID.to_numpy()
    folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g))
    P = dict(objective="regression", n_estimators=300, learning_rate=.04, num_leaves=24,
             min_child_samples=30, subsample=.8, subsample_freq=1, colsample_bytree=.6,
             cat_smooth=30, reg_lambda=5, n_jobs=1, force_col_wise=True, verbose=-1, random_state=0)
    oof = {"age_only": X.Age.to_numpy(float)}; cls = {}
    for name, cols in {"full": CAT + NUM, "lite": LITE}.items():
        if only and name != only: continue
        p, c = np.zeros(len(y)), np.zeros(len(y), int)
        for tr, va in folds:
            assert not set(g[tr]) & set(g[va])
            m = lgb.LGBMRegressor(**P).fit(X.iloc[tr][cols], y[tr]); p[va] = m.predict(X.iloc[va][cols])
            # 境目は学習側の予測の分布から決める(検証側の正解は見ない)
            c[va] = to_classes(m.predict(X.iloc[tr][cols]), y[tr], p[va])
        oof[name], cls[name] = p, c
    res = {"fake": is_fake, "rows": len(y), "rescuers": int(len(set(g))),
           "class_share": np.round(np.bincount(y, minlength=5) / len(y), 3).tolist(), "models": {}}
    typ = d.Type.to_numpy()
    for name, s in oof.items():
        acc, a, b = pair_accuracy(y, s); same, *_ = pair_accuracy(y, s, typ)
        o = np.argsort(-np.abs(a)); top = o[:len(o) // 4]
        r = {"pair_acc": acc, "pair_acc_same_species": same,
             "pair_acc_confident_quarter": float(np.mean(np.sign(a[top]) == np.sign(b[top]))),
             "auc_waits_100days": float(roc_auc_score(y == 4, s))}
        if name in cls: r["qwk"] = float(cohen_kappa_score(y, cls[name], weights="quadratic"))
        per = [pair_accuracy(y[va], s[va], n=40_000)[0] for _, va in folds]
        r["pair_acc_fold_min_max"] = [min(per), max(per)]
        res["models"][name] = {k: np.round(v, 4).tolist() for k, v in r.items()}
    res["seconds"] = round(time.time() - t, 1)
    out = HERE / "out"; out.mkdir(exist_ok=True)
    (out / (("fake" if is_fake else "baseline") + (f"_{only}" if only else "") + ".json")).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


main()
