"""ML event-reaction model: predict next-day abnormal return after central bank decisions
(Ridge baseline vs Gradient Boosting, walk-forward CV, permutation importance)."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.model_selection import TimeSeriesSplit
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error
rng = np.random.default_rng(5); n = 900
df = pd.DataFrame({"rate_surprise_bp": rng.normal(0, 10, n), "vol_index": rng.lognormal(2.9, .3, n),
                   "prior_5d_ret": rng.normal(0, .02, n), "rate_sensitivity": rng.choice([.5, 1, 1.6], n),
                   "curve_slope": rng.normal(.5, .6, n)})
# true reaction is NON-linear: shocks are amplified when volatility is high and the surprise is large
amp = 1 + (df.vol_index > 22) * (df.rate_surprise_bp.abs() > 12) * 1.8
df["abn_ret_next"] = (-0.0006 * df.rate_surprise_bp * df.rate_sensitivity * amp - 0.05 * df.prior_5d_ret * (df.vol_index > 22)
                      + rng.normal(0, .006, n))
X, y = df.drop(columns="abn_ret_next"), df.abn_ret_next
models = {"Ridge (linear)": Ridge(1.0), "GradientBoosting": GradientBoostingRegressor(n_estimators=250, max_depth=3, learning_rate=.05, subsample=.8, random_state=0)}
res = {k: {"rmse": [], "dir_acc": []} for k in models}
for tr, te in TimeSeriesSplit(5).split(X):                       # walk-forward: never train on the future
    for k, m in models.items():
        p = m.fit(X.iloc[tr], y.iloc[tr]).predict(X.iloc[te])
        res[k]["rmse"].append(np.sqrt(mean_squared_error(y.iloc[te], p))); res[k]["dir_acc"].append((np.sign(p) == np.sign(y.iloc[te])).mean())
base = np.sqrt((y ** 2).mean())
print(f"Naive zero-forecast RMSE: {base:.4f}")
print(pd.DataFrame({k: {m: np.mean(v) for m, v in r.items()} for k, r in res.items()}).T.round(4))

tr, te = X.index[:int(n * .75)], X.index[int(n * .75):]
gb = models["GradientBoosting"].fit(X.loc[tr], y.loc[tr])
pi = permutation_importance(gb, X.loc[te], y.loc[te], n_repeats=20, random_state=0)
imp = pd.Series(pi.importances_mean, index=X.columns).sort_values(ascending=False)
print("\nPermutation importance (what drives the reaction):\n", imp.round(5))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.5))
ax[0].scatter(y.loc[te], gb.predict(X.loc[te]), s=8, alpha=.6); ax[0].plot([-.05, .05], [-.05, .05], "r--"); ax[0].set_xlabel("Actual"); ax[0].set_ylabel("Predicted"); ax[0].set_title("Out-of-sample reaction")
imp[::-1].plot.barh(ax=ax[1], color="#1f4e79"); ax[1].set_title("Permutation importance"); plt.tight_layout(); plt.savefig("event_ml.png", dpi=150)
