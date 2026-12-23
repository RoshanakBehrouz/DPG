from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_iris
from dpg import DPGExplainer

X, y = load_iris(return_X_y=True, as_frame=True)

model = RandomForestClassifier(
    n_estimators=5,
    random_state=42
).fit(X, y)

explainer = DPGExplainer(
    model,
    feature_names=X.columns.tolist(),
    target_names=["setosa", "versicolor", "virginica"],
    dpg_config={
        "dpg": {
            "default": {
                "perc_var": 1e-9,
                "decimal_threshold": 2,
                "n_jobs": -1,
            }
        }
    },
)

explanation = explainer.explain_global(
    X.values,
    communities=True
)

print(explanation.node_metrics)
print(explanation.edge_metrics)

explainer.plot(
    "iris_dpg",
    explanation,
    save_dir="results"
)