"""サイト用モデル: 1匹だけの掲載について「30日以内に家族が決まる確率」を予測し、木をJSONに書き出す。
検証は保護主をまたがない5分割。配布データの行や写真は書き出さない(木と集計値だけ)。"""
import json
from pathlib import Path
import numpy as np, pandas as pd, lightgbm as lgb
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import roc_auc_score, brier_score_loss

H = Path(__file__).parent
F = ["Type", "Age", "Gender", "MaturitySize", "FurLength", "Vaccinated", "Dewormed",
     "Sterilized", "Health", "Fee", "PhotoAmt", "DescLen", "Mixed"]
d = pd.read_csv(H / "data/petfinder-adoption-prediction/train/train.csv")
d = d[d.Quantity == 1].reset_index(drop=True)
d["DescLen"] = d.Description.fillna("").str.len()
d["Mixed"] = ((d.Breed1 == 307) | (d.Breed2 > 0)).astype(int)
X, y, g = d[F].astype(float), (d.AdoptionSpeed <= 2).astype(int).to_numpy(), d.RescuerID.to_numpy()
P = dict(n_estimators=140, learning_rate=.05, num_leaves=8, min_child_samples=60, subsample=.8,
         subsample_freq=1, colsample_bytree=.7, reg_lambda=5, n_jobs=1, force_col_wise=True,
         verbose=-1, random_state=0)
p = np.zeros(len(y)); aucs = []
for tr, va in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(X, y, g):
    p[va] = lgb.LGBMClassifier(**P).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[va])[:, 1]
    aucs.append(roc_auc_score(y[va], p[va]))
bins = pd.qcut(p, 10, labels=False)
cal = [[round(float(p[bins == b].mean()), 3), round(float(y[bins == b].mean()), 3)] for b in range(10)]
met = {"rows": len(y), "base_rate": round(float(y.mean()), 4), "auc": round(roc_auc_score(y, p), 4),
       "auc_folds": [round(a, 3) for a in aucs], "auc_age_only": round(roc_auc_score(y, -X.Age), 4),
       "brier": round(brier_score_loss(y, p), 4), "brier_base": round(float(y.mean() * (1 - y.mean())), 4),
       "calibration_pred_vs_real": cal}
m = lgb.LGBMClassifier(**P).fit(X, y)

def pack(n):
    if "leaf_value" in n: return round(n["leaf_value"], 6)
    assert n["decision_type"] == "<="
    return [n["split_feature"], n["threshold"], pack(n["left_child"]), pack(n["right_child"])]

trees = [pack(t["tree_structure"]) for t in m.booster_.dump_model()["tree_info"]]
(H / "site/model.js").write_text("export const MODEL=" + json.dumps({"features": F, "trees": trees, "metrics": met}, separators=(",", ":")) + ";\n")
# JS側と同じ答えになるかの照合用(乱数で作った架空の入力だけ)
r = np.random.default_rng(0); n = 300
Z = pd.DataFrame({"Type": r.integers(1, 3, n), "Age": r.integers(0, 120, n), "Gender": r.integers(1, 3, n),
    "MaturitySize": r.integers(1, 5, n), "FurLength": r.integers(1, 4, n), "Vaccinated": r.integers(1, 4, n),
    "Dewormed": r.integers(1, 4, n), "Sterilized": r.integers(1, 4, n), "Health": r.integers(1, 4, n),
    "Fee": r.choice([0, 50, 200], n), "PhotoAmt": r.integers(0, 12, n), "DescLen": r.integers(0, 1500, n),
    "Mixed": r.integers(0, 2, n)})[F].astype(float)
(H / "test/parity.json").write_text(json.dumps({"x": Z.values.tolist(), "p": m.predict_proba(Z)[:, 1].tolist()}))
(H / "test/metrics.json").write_text(json.dumps(met, indent=1))
print(json.dumps(met)); print((H / "site/model.js").stat().st_size, "bytes")
