# %% md
# # Home First: who waits the longest for a home?
#
# This notebook builds and tests the model behind [Home First](https://taka52208-glitch.github.io/home-first/), a daily guessing game that funds animal rescue ([code](https://github.com/taka52208-glitch/home-first)).
#
# The model estimates the chance that a listed pet has a home within 30 days. The product uses it in three places:
#
# 1. It sets the difficulty of each pair in the game.
# 2. It chooses which pet receives the day's money.
# 3. It scores a new listing that a rescuer types in.
#
# Each use is tested below on real past listings. Only totals and averages are printed, never single listings.
# %% code
import glob, json, os, time, warnings
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"): os.environ[v] = "1"   # small data: one thread is faster
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
warnings.filterwarnings("ignore")
T0 = time.time()
paths = [p for s in ("", "*/") for p in glob.glob(f"/kaggle/input/{s}petfinder-ai-fur-good/petfinder-adoption-prediction/train/train.csv")] + glob.glob(globals().get("LOCAL", "") or "none")
raw = pd.read_csv(paths[0])
d = raw[raw.Quantity == 1].reset_index(drop=True)
print(f"{len(raw):,} listings, {len(d):,} of them for a single pet, {d.RescuerID.nunique():,} rescuers")
print("AdoptionSpeed: 0 same day, 1 first week, 2 first month, 3 second or third month, 4 no adoption after 100 days")
print((d.AdoptionSpeed.value_counts(normalize=True).sort_index() * 100).round(1).to_dict(), "% of single pets")
# %% md
# ## Target and features
#
# The target is 1 when `AdoptionSpeed` is 0, 1 or 2, which means a home within 30 days. Group listings are left out because the game shows one animal at a time.
#
# The **small** model uses only the 13 facts a rescuer can type into a form. The **wide** model adds breed, colour, state and video count. It shows how much accuracy the small form gives up.
# %% code
d["DescLen"] = d.Description.fillna("").str.len()
d["Mixed"] = ((d.Breed1 == 307) | (d.Breed2 > 0)).astype(int)   # 307 = mixed breed
SMALL = ["Type", "Age", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
         "Sterilized", "Health", "Fee", "PhotoAmt", "DescLen", "Mixed"]
WIDE = SMALL + ["Breed1", "Breed2", "Color1", "Color2", "Color3", "State", "VideoAmt"]
X = d[WIDE].astype(float)
y = (d.AdoptionSpeed <= 2).astype(int).to_numpy()
rescuer = d.RescuerID.to_numpy()
FOLDS = list(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, rescuer))
assert all(not set(rescuer[a]) & set(rescuer[b]) for a, b in FOLDS)
print(f"Home within 30 days: {y.mean():.1%}. No rescuer is in both train and test.")
# %% md
# ## Does the model beat simple rules?
#
# The baselines are a constant, a rule that uses age alone, and a logistic regression on the same 13 facts. "Pair accuracy" is the game's own measure: take two random pets, one with a home within 30 days and one without, and check that the model ranks them correctly. It is equal to AUC.
# %% code
PARAMS = dict(n_estimators=140, learning_rate=.05, num_leaves=8, min_child_samples=60, subsample=.8,
              subsample_freq=1, colsample_bytree=.7, reg_lambda=5, n_jobs=1, force_col_wise=True,
              verbose=-1, random_state=0)
def oof(make, cols, folds=FOLDS):
    p = np.zeros(len(y))
    for tr, te in folds:
        p[te] = make().fit(X.iloc[tr][cols], y[tr]).predict_proba(X.iloc[te][cols])[:, 1]
    return p
gbm = lambda: lgb.LGBMClassifier(**PARAMS)
const = np.zeros(len(y))
for tr, te in FOLDS: const[te] = y[tr].mean()
P = {"constant": const,
     "age only (LightGBM)": oof(gbm, ["Age"]),
     "logistic, 13 facts": oof(lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=500)), SMALL),
     "small LightGBM, 13 facts (used)": oof(gbm, SMALL),
     "wide LightGBM, 20 facts": oof(gbm, WIDE)}
SITE = P["small LightGBM, 13 facts (used)"]
table = pd.DataFrame({k: {"pair accuracy (AUC)": roc_auc_score(y, p) if p.std() > .01 else .5, "Brier": brier_score_loss(y, p),
                          "log loss": log_loss(y, p)} for k, p in P.items()}).T.round(4)
print(table.to_string())
# %% code
# Uncertainty: resample whole rescuers, because one rescuer's pets are not independent.
def fast_auc(yy, p):
    r = pd.Series(p).rank().to_numpy(); n1 = yy.sum(); n0 = len(yy) - n1
    return (r[yy == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
codes = pd.factorize(rescuer)[0]; order = np.argsort(codes, kind="stable")
parts = np.split(order, np.cumsum(np.bincount(codes))[:-1]); rs = np.random.default_rng(0); gaps = []
for _ in range(300):
    i = np.concatenate([parts[k] for k in rs.integers(0, len(parts), len(parts))])
    a = {k: fast_auc(y[i], P[k][i]) for k in list(P)[1:]}; s = a["small LightGBM, 13 facts (used)"]
    gaps.append([s, s - a["age only (LightGBM)"], s - a["logistic, 13 facts"], a["wide LightGBM, 20 facts"] - s])
ci = pd.DataFrame(np.percentile(gaps, [2.5, 50, 97.5], axis=0).T.round(3), columns=["2.5%", "median", "97.5%"],
                  index=["used model AUC", "gain over age only", "gain over logistic", "lost by not using the wide model"])
print(ci.to_string())
rnd = oof(gbm, SMALL, list(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y)))
print(f"\nSame model with a plain random split: AUC {roc_auc_score(y, rnd):.4f}. Split by rescuer: {roc_auc_score(y, SITE):.4f}. We report the second.")
# %% md
# ## Can the percentages be shown to players?
#
# The game prints a percentage under each pet, so the number itself must be right, not only the order.
# %% code
b = pd.qcut(SITE, 10, labels=False)
cal = pd.DataFrame({"predicted": SITE, "real": y}).groupby(b).mean(); cal["gap"] = cal.real - cal.predicted; cal["n"] = np.bincount(b)
print(cal.round(3).to_string()); print(f"\nLargest gap in any tenth: {cal.gap.abs().max():.3f}")
# %% plot
import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(5, 5)); ax.plot([.15, .85], [.15, .85], color="#b9a688", lw=1)
ax.plot(cal.predicted, cal.real, "o-", color="#1f6f5c", lw=2); ax.set(xlabel="Predicted chance of a home in 30 days", ylabel="Real share with a home in 30 days", title="Predicted and real rates agree in every tenth", xlim=(.15, .85), ylim=(.15, .85))
for s in ("top", "right"): ax.spines[s].set_visible(False)
plt.tight_layout(); plt.show()
# %% md
# ## Use 1: is the game's difficulty real?
#
# Each day has five pairs. The predicted gap between the two pets shrinks from 36 to 10 points. If the model is useful here, real pairs with a large predicted gap should be easier. We take real pairs of the same species near each gap where exactly one pet had a home within 30 days.
# %% code
r = np.random.default_rng(1); i, j = r.integers(0, len(y), (2, 1_000_000)); typ = d.Type.to_numpy()
k = (typ[i] == typ[j]) & (y[i] != y[j]) & (rescuer[i] != rescuer[j]); i, j = i[k], j[k]
g = SITE[i] - SITE[j]; right = np.sign(g) == np.sign(y[i] - y[j]); rows = []
for n, gap in enumerate([.36, .28, .21, .15, .10], 1):
    m = np.abs(np.abs(g) - gap) < .01
    rows.append([n, gap, round(right[m].mean(), 3), int(m.sum())])
print(pd.DataFrame(rows, columns=["round", "predicted gap", "favourite really was home first", "real pairs"]).to_string(index=False))
# %% md
# ## Use 2: does the money reach pets that really wait?
#
# Every day the money goes to the pet with the longest predicted wait. We rank unseen listings, take the 10% with the lowest predicted chance, and look at what happened to them. The other rules choose the same number of pets.
# %% code
n = len(y) // 10; late, never = 1 - y, (d.AdoptionSpeed == 4).to_numpy().astype(int); r = np.random.default_rng(2)
jit = r.random(len(y)) * 1e-6
rules = {"random pet": r.permutation(len(y))[:n], "oldest pet": np.argsort(-(d.Age.to_numpy() + jit))[:n],
         "fewest photos": np.argsort(d.PhotoAmt.to_numpy() + jit)[:n], "model (used)": np.argsort(SITE + jit)[:n]}
print(pd.DataFrame({k: {"no home after 30 days": late[v].mean(), "no home after 100 days": never[v].mean()} for k, v in rules.items()}).T.round(3).to_string())
# One day in the game: ten pets, one is chosen.
day = r.integers(0, len(y), (20000, 10)); pick = day[np.arange(20000), SITE[day].argmin(1)]; old = day[np.arange(20000), (d.Age.to_numpy() + jit)[day].argmax(1)]
print(f"\nPick 1 of 10 at random each day: no home after 100 days {never[day].mean():.1%}. Oldest of 10: {never[old].mean():.1%}. Model's choice: {never[pick].mean():.1%}.")
# %% md
# ## Where the model is weak
# %% code
grp = {"dogs": typ == 1, "cats": typ == 2}
for name, lo, hi in [("0-2 months", 0, 2), ("3-5 months", 3, 5), ("6-11 months", 6, 11), ("1-3 years", 12, 35), ("3 years and over", 36, 999)]: grp[name] = d.Age.between(lo, hi).to_numpy()
grp["no photo"] = (d.PhotoAmt == 0).to_numpy(); grp["injured"] = (d.Health > 1).to_numpy(); grp["has a fee"] = (d.Fee > 0).to_numpy()
cnt = pd.Series(rescuer).map(pd.Series(rescuer).value_counts()).to_numpy(); grp["rescuer with 1 listing"] = cnt == 1; grp["rescuer with 20 or more"] = cnt >= 20
print(pd.DataFrame({k: {"n": m.sum(), "real rate": y[m].mean(), "predicted": SITE[m].mean(), "gap": y[m].mean() - SITE[m].mean(), "AUC": roc_auc_score(y[m], SITE[m])} for k, m in grp.items()}).T.round(3).to_string())
# %% code
# What the model relies on: shuffle one fact in the test folds and see how much AUC is lost.
r = np.random.default_rng(3); base = roc_auc_score(y, SITE); shuf = {c: np.zeros(len(y)) for c in SMALL}
for tr, te in FOLDS:
    m = gbm().fit(X.iloc[tr][SMALL], y[tr])
    for c in SMALL:
        Z = X.iloc[te][SMALL].copy(); Z[c] = r.permutation(Z[c].to_numpy()); shuf[c][te] = m.predict_proba(Z)[:, 1]
imp = pd.Series({c: base - roc_auc_score(y, p) for c, p in shuf.items()}).sort_values(ascending=False)
print("AUC lost when a fact is shuffled"); print(imp.round(4).to_string())
# %% md
# These are patterns in past listings, not causes. Neutered pets waited longer in this data, for example, but the data cannot tell us why. The site says this next to the numbers and never tells a rescuer to skip care.
#
# ## The model that ships
#
# The final model is fitted on all single-pet listings and saved as plain JSON trees. The browser reads them directly, so inference costs nothing. We check that the JSON trees give the same answer as LightGBM.
# %% code
final = gbm().fit(X[SMALL], y)
def pack(t):
    if "leaf_value" in t: return round(t["leaf_value"], 6)
    assert t["decision_type"] == "<="
    return [t["split_feature"], t["threshold"], pack(t["left_child"]), pack(t["right_child"])]
trees = [pack(t["tree_structure"]) for t in final.booster_.dump_model()["tree_info"]]
def walk(t, x):
    while isinstance(t, list): t = t[2] if x[t[0]] <= t[1] else t[3]
    return t
S = X[SMALL].sample(300, random_state=0); mine = [1 / (1 + np.exp(-sum(walk(t, x) for t in trees))) for x in S.to_numpy()]
print("Largest difference from LightGBM:", f"{np.abs(mine - final.predict_proba(S)[:, 1]).max():.1e}")
Path("model.json").write_text(json.dumps({"features": SMALL, "trees": trees}, separators=(",", ":"))); print("model.json:", Path("model.json").stat().st_size, "bytes")
# %% md
# ## Money: cost and income per 1,000 monthly players
#
# Ad prices and the top giving rate come from published secondary sources. Everything else is our assumption and needs a live test.
# %% code
S3 = {"low": (1.8, 2, .4, .002, 2.5), "base": (3, 4, .7, .005, 5), "high": (4, 8, 1, .016, 5)}; out = {}
for k3, (cpm, sess, fill, give, gift) in S3.items():
    sponsor = 1000 * sess * fill * 5 * cpm / 1000; gifts = 1000 * give * (gift - gift * .03 - .25); host = 1000 * sess * 60 / 1e6 * .15 + .05
    out[k3] = {"ad price per 1,000 views $": cpm, "games per player": sess, "sponsored share": fill, "share giving": give, "sponsor $": sponsor, "gifts after card fees $": gifts, "hosting $": host, "inference $": 0, "net $": sponsor + gifts - host}
print(pd.DataFrame(out).round(3).to_string())
# %% md
# ## Limits
#
# - The listings are several years old and from one country. A live version must be refitted and its percentages checked again.
# - `AdoptionSpeed` shows when a listing ended in adoption. It does not show why, and a sponsored bowl has not been shown to speed up adoption. The money pays for care while a pet waits.
# - The model ranks pairs correctly about two times in three. The game says its answers are estimates.
# - Pets in the public game are fictional, because competition data may not be shown to people outside the competition.
# %% code
print(f"Finished in {time.time() - T0:.0f} seconds")
