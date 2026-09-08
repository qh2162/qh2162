from __future__ import annotations

import argparse
import json
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DEFAULT_NON_FEATURE_COLUMNS = {
    "patient_id",
    "image_path",
    "mask_path",
    "os_time",
    "os_event",
    "cohort",
    "timepoint",
    "scan_date",
    "baseline_scan_date",
    "followup_scan_date",
    "image_exists",
    "mask_exists",
    "OS",
    "OS_CNSR",
    "OS12M",
    "BOR",
    "AVALC",
    "SerialCTRS_Score",
    "Assess",
    "n_lesions",
    "mask_voxels",
    "baseline_n_lesions",
    "followup_n_lesions",
    "baseline_mask_voxels",
    "followup_mask_voxels",
    "matched_tl_count",
    "matched_ntl_count",
    "matched_lesion_count",
    "baseline_lung_qc_pass",
    "followup_lung_qc_pass",
    "lung_qc_pass",
    "landmark_weeks",
    "landmark12_at_risk",
    "original_masks",
    "chai_patient_id",
    "annotated",
    "GENDER",
    "Age_index",
    "race_group",
    "smoking_adv_dx",
    "stage_initial_dx",
    "Denovo",
    "ptn_histology",
    "regimen_lot1_cat2",
    "index_date",
    "last_activity",
    "DATE_OF_DEATH",
    "censor_date",
    "os_end_date",
    "wks_base_to_index",
    "wks_index_to_post1_4w12w",
    "wks_base_to_post1_4w12w",
    "tp1_image_date",
    "tp1_sumdiam",
    "tp1_pcbsd",
    "tp1_pcnsd",
    "tp1_sumvol",
    "tp1_target_response",
    "tp1_nontarget_response",
    "tp1_new_lesion",
    "tp1_overall_response",
    "tp1_status",
    "tp1_reference",
}


@dataclass
class SplitData:
    train: pd.DataFrame
    test: pd.DataFrame


def _require_survival_packages() -> None:
    missing: list[str] = []
    for package, import_name in [
        ("lifelines", "lifelines"),
        ("scikit-survival", "sksurv"),
    ]:
        try:
            __import__(import_name)
        except ImportError:
            missing.append(package)
    if missing:
        raise SystemExit(
            "Missing survival packages: "
            + ", ".join(missing)
            + ". Install with: python -m pip install -r requirements.txt"
        )


def _make_survival_y(frame: pd.DataFrame, time_col: str, event_col: str):
    from sksurv.util import Surv

    return Surv.from_arrays(
        event=frame[event_col].astype(bool).to_numpy(),
        time=frame[time_col].astype(float).to_numpy(),
    )


def _c_index(y, risk_scores: np.ndarray) -> float:
    from sksurv.metrics import concordance_index_censored

    return float(concordance_index_censored(y["event"], y["time"], risk_scores)[0])


def _numeric_feature_columns(
    frame: pd.DataFrame,
    excluded: Iterable[str],
    clinical_cols: list[str],
) -> list[str]:
    excluded_set = set(excluded)
    candidates = [
        column
        for column in frame.columns
        if column not in excluded_set
        and column not in clinical_cols
        and not column.startswith("diagnostics_")
    ]
    numeric_candidates = frame[candidates].apply(pd.to_numeric, errors="coerce")
    keep = [column for column in numeric_candidates.columns if numeric_candidates[column].notna().any()]
    frame.loc[:, keep] = numeric_candidates[keep]
    return keep


def _split_data(
    frame: pd.DataFrame,
    cohort_col: str | None,
    event_col: str,
    test_size: float,
    random_state: int,
) -> SplitData:
    if cohort_col and cohort_col in frame.columns:
        labels = frame[cohort_col].astype(str).str.lower()
        train = frame[labels.isin({"train", "training", "development"})].copy()
        test = frame[labels.isin({"test", "validation", "valid", "external"})].copy()
        if len(train) and len(test):
            return SplitData(train=train, test=test)

    splitter = StratifiedShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
    train_index, test_index = next(splitter.split(frame, frame[event_col].astype(int)))
    return SplitData(train=frame.iloc[train_index].copy(), test=frame.iloc[test_index].copy())


def _build_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
    pca_components: int | None = None,
    random_state: int = 17,
) -> ColumnTransformer:
    numeric_steps = [
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ]
    if pca_components:
        numeric_steps.append(("pca", PCA(n_components=pca_components, random_state=random_state)))
    numeric_pipe = Pipeline(
        steps=numeric_steps
    )
    categorical_pipe = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipe, numeric_cols),
            ("categorical", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def _get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    return list(preprocessor.get_feature_names_out())


def _immune_filter(
    train: pd.DataFrame,
    frame: pd.DataFrame,
    feature_cols: list[str],
    id_col: str,
    immune_module_path: str | None,
    immune_score_col: str,
    p_threshold: float,
    r_threshold: float,
) -> list[str]:
    if not immune_module_path:
        return feature_cols

    from scipy.stats import spearmanr

    immune = pd.read_csv(immune_module_path)
    if id_col not in immune.columns or immune_score_col not in immune.columns:
        raise SystemExit(f"Immune module CSV must contain {id_col!r} and {immune_score_col!r}.")

    merged = train[[id_col] + feature_cols].merge(immune[[id_col, immune_score_col]], on=id_col, how="inner")
    if len(merged) < 10:
        raise SystemExit("Need at least 10 matched cases for immune anchoring.")

    keep: list[str] = []
    records: list[dict[str, float | str]] = []
    for column in feature_cols:
        values = pd.to_numeric(merged[column], errors="coerce")
        score = pd.to_numeric(merged[immune_score_col], errors="coerce")
        valid = values.notna() & score.notna()
        if valid.sum() < 10:
            continue
        rho, p_value = spearmanr(values[valid], score[valid])
        if np.isfinite(rho) and np.isfinite(p_value):
            records.append({"feature": column, "spearman_r": float(rho), "p_value": float(p_value)})
            if abs(rho) >= r_threshold and p_value <= p_threshold:
                keep.append(column)

    out = Path("outputs/immune_feature_correlations.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).sort_values("p_value").to_csv(out, index=False)
    if not keep:
        raise SystemExit("Immune anchoring removed all features. Relax thresholds or skip --immune-module.")

    unused = [column for column in feature_cols if column not in keep]
    frame.drop(columns=unused, inplace=True)
    return keep


def _select_survival_features(
    train: pd.DataFrame,
    frame: pd.DataFrame,
    feature_cols: list[str],
    time_col: str,
    event_col: str,
    select_k: int | None,
    out_path: Path | None = None,
) -> list[str]:
    if not select_k or select_k >= len(feature_cols):
        return feature_cols

    y_train = _make_survival_y(train, time_col, event_col)
    records: list[dict[str, float | str]] = []
    for column in feature_cols:
        values = pd.to_numeric(train[column], errors="coerce")
        valid = values.notna()
        if valid.sum() < 10 or values[valid].nunique() <= 1:
            continue
        imputed = values.fillna(values.median()).to_numpy(dtype=float)
        if not np.isfinite(imputed).all():
            continue
        c_pos = _c_index(y_train, imputed)
        c_neg = _c_index(y_train, -imputed)
        if not np.isfinite(c_pos) or not np.isfinite(c_neg):
            continue
        if c_pos >= c_neg:
            best_c = c_pos
            direction = 1.0
        else:
            best_c = c_neg
            direction = -1.0
        records.append(
            {
                "feature": column,
                "train_univariate_c_index": float(best_c),
                "abs_c_index_minus_half": float(abs(best_c - 0.5)),
                "direction": direction,
                "n_nonmissing_train": float(valid.sum()),
            }
        )

    ranked = pd.DataFrame(records).sort_values(
        ["abs_c_index_minus_half", "train_univariate_c_index"],
        ascending=False,
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        ranked.to_csv(out_path, index=False)
    keep = ranked["feature"].head(select_k).tolist()
    if not keep:
        raise SystemExit("Feature selection removed all features.")
    unused = [column for column in feature_cols if column not in keep]
    frame.drop(columns=unused, inplace=True)
    return keep


def _fit_coxnet_model(
    x_train: np.ndarray,
    y_train,
    x_test: np.ndarray,
    y_test,
    l1_ratio: float,
    random_state: int,
) -> tuple[object, dict[str, float], np.ndarray, np.ndarray]:
    from sksurv.linear_model import CoxnetSurvivalAnalysis
    from sklearn.exceptions import ConvergenceWarning

    alphas = 10.0 ** np.linspace(-3, 1, 45)
    best_alpha = None
    best_cv_c = -np.inf

    events = y_train["event"].astype(int)
    event_counts = np.bincount(events, minlength=2)
    n_splits = int(min(5, event_counts.min())) if event_counts.min() >= 2 else 0
    if n_splits >= 2:
        cv_splits = list(
            StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state).split(x_train, events)
        )
    else:
        cv_splits = [(np.arange(len(y_train)), np.arange(len(y_train)))]

    for alpha in alphas:
        fold_scores: list[float] = []
        for fit_index, valid_index in cv_splits:
            model = CoxnetSurvivalAnalysis(
                l1_ratio=l1_ratio,
                alphas=[alpha],
                max_iter=100000,
                tol=1e-7,
                fit_baseline_model=False,
            )
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    warnings.simplefilter("ignore", UserWarning)
                    model.fit(x_train[fit_index], y_train[fit_index])
                valid_risk = model.predict(x_train[valid_index])
                fold_scores.append(_c_index(y_train[valid_index], valid_risk))
            except (ArithmeticError, ValueError):
                continue
        if fold_scores and float(np.mean(fold_scores)) > best_cv_c:
            best_alpha = alpha
            best_cv_c = float(np.mean(fold_scores))

    if best_alpha is None:
        raise RuntimeError(f"Coxnet l1_ratio={l1_ratio} failed for all alphas.")

    best_model = None
    final_alpha = best_alpha
    for candidate_alpha in alphas[alphas >= best_alpha]:
        candidate = CoxnetSurvivalAnalysis(
            l1_ratio=l1_ratio,
            alphas=[candidate_alpha],
            max_iter=100000,
            tol=1e-7,
            fit_baseline_model=False,
        )
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                warnings.simplefilter("ignore", UserWarning)
                candidate.fit(x_train, y_train)
            best_model = candidate
            final_alpha = candidate_alpha
            break
        except ArithmeticError:
            continue

    if best_model is None:
        raise RuntimeError(f"Coxnet l1_ratio={l1_ratio} failed final fit for all alphas >= {best_alpha}.")

    best_train_risk = best_model.predict(x_train)
    best_test_risk = best_model.predict(x_test)
    metrics = {
        "alpha": float(final_alpha),
        "cv_selected_alpha": float(best_alpha),
        "cv_c_index": float(best_cv_c),
        "train_c_index": _c_index(y_train, best_train_risk),
        "test_c_index": _c_index(y_test, best_test_risk),
        "random_state": float(random_state),
    }
    return best_model, metrics, best_train_risk, best_test_risk


def _fit_rsf_model(
    x_train: np.ndarray,
    y_train,
    x_test: np.ndarray,
    y_test,
    random_state: int,
    n_jobs: int,
) -> tuple[object, dict[str, float], np.ndarray, np.ndarray]:
    from sksurv.ensemble import RandomSurvivalForest

    model = RandomSurvivalForest(
        n_estimators=500,
        min_samples_split=10,
        min_samples_leaf=6,
        max_features="sqrt",
        n_jobs=n_jobs,
        random_state=random_state,
    )
    model.fit(x_train, y_train)
    train_risk = model.predict(x_train)
    test_risk = model.predict(x_test)
    metrics = {
        "train_c_index": _c_index(y_train, train_risk),
        "test_c_index": _c_index(y_test, test_risk),
    }
    return model, metrics, train_risk, test_risk


def _select_rsf_features(
    model: object,
    x_train: np.ndarray,
    y_train,
    feature_names: list[str],
    n_signature: int,
    random_state: int,
    n_jobs: int,
) -> list[str]:
    result = permutation_importance(
        model,
        x_train,
        y_train,
        n_repeats=12,
        random_state=random_state,
        n_jobs=n_jobs,
    )
    ranking = np.argsort(result.importances_mean)[::-1]
    return [feature_names[index] for index in ranking[:n_signature] if result.importances_mean[index] > 0]


def _fit_ct_radscore(
    x_train: pd.DataFrame,
    x_test: pd.DataFrame,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
    selected_features: list[str],
    time_col: str,
    event_col: str,
) -> tuple[object, dict[str, float], pd.DataFrame, np.ndarray, np.ndarray]:
    from lifelines import CoxPHFitter

    if not selected_features:
        selected_features = list(x_train.columns[: min(12, x_train.shape[1])])

    train_for_cox = pd.concat(
        [train_frame[[time_col, event_col]].reset_index(drop=True), x_train[selected_features].reset_index(drop=True)],
        axis=1,
    )
    model = CoxPHFitter(penalizer=0.1)
    model.fit(train_for_cox, duration_col=time_col, event_col=event_col)
    train_risk = model.predict_partial_hazard(x_train[selected_features]).to_numpy().reshape(-1)
    test_risk = model.predict_partial_hazard(x_test[selected_features]).to_numpy().reshape(-1)
    train_y = _make_survival_y(train_frame, time_col, event_col)
    test_y = _make_survival_y(test_frame, time_col, event_col)
    metrics = {
        "train_c_index": _c_index(train_y, train_risk),
        "test_c_index": _c_index(test_y, test_risk),
        "n_features": float(len(selected_features)),
    }
    signature = (
        model.summary.reset_index()
        .rename(columns={"covariate": "feature"})
        [["feature", "coef", "exp(coef)", "p"]]
        .sort_values("p")
    )
    return model, metrics, signature, train_risk, test_risk


def _write_km_plot(predictions: pd.DataFrame, time_col: str, event_col: str, risk_col: str, out_path: Path) -> None:
    from lifelines import KaplanMeierFitter
    from lifelines.statistics import logrank_test
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    kmf = KaplanMeierFitter()
    low = predictions[risk_col] == "low"
    high = predictions[risk_col] == "high"
    for label, mask in [("low CT-RadScore", low), ("high CT-RadScore", high)]:
        if mask.sum() == 0:
            continue
        kmf.fit(predictions.loc[mask, time_col], predictions.loc[mask, event_col], label=label)
        kmf.plot_survival_function(ax=ax, ci_show=True)

    p_value = np.nan
    if low.sum() and high.sum():
        result = logrank_test(
            predictions.loc[low, time_col],
            predictions.loc[high, time_col],
            predictions.loc[low, event_col],
            predictions.loc[high, event_col],
        )
        p_value = float(result.p_value)

    ax.set_title(f"CT-RadScore risk groups (log-rank p={p_value:.3g})")
    ax.set_xlabel("Follow-up time")
    ax.set_ylabel("Overall survival probability")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CT-RadScore style OS models.")
    parser.add_argument("--features", required=True, help="CSV from extract_features.py or equivalent tabular features.")
    parser.add_argument("--out-dir", required=True, help="Output directory.")
    parser.add_argument("--id-col", default="patient_id")
    parser.add_argument("--time-col", default="os_time")
    parser.add_argument("--event-col", default="os_event")
    parser.add_argument("--cohort-col", default="cohort")
    parser.add_argument("--clinical-cols", nargs="*", default=[])
    parser.add_argument("--immune-module", default=None, help="Optional CSV with patient_id and immune module score.")
    parser.add_argument("--immune-score-col", default="immune_module_score")
    parser.add_argument("--immune-p-threshold", type=float, default=0.05)
    parser.add_argument("--immune-r-threshold", type=float, default=0.25)
    parser.add_argument("--n-signature", type=int, default=12, help="Number of RSF-ranked features for CT-RadScore.")
    parser.add_argument("--n-jobs", type=int, default=1, help="Parallel workers for RSF/permutation importance.")
    parser.add_argument("--pca-components", type=int, default=None, help="Optional PCA components after numeric scaling.")
    parser.add_argument(
        "--select-k",
        type=int,
        default=None,
        help="Optional train-only univariate survival feature selection before preprocessing/PCA.",
    )
    parser.add_argument("--test-size", type=float, default=0.3)
    parser.add_argument("--random-state", type=int, default=17)
    args = parser.parse_args()

    _require_survival_packages()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(args.features)
    required = [args.id_col, args.time_col, args.event_col]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise SystemExit(f"Features CSV is missing required columns: {missing}")

    frame = frame.dropna(subset=[args.time_col, args.event_col]).copy()
    frame[args.event_col] = frame[args.event_col].astype(int)
    frame[args.time_col] = frame[args.time_col].astype(float)
    split = _split_data(frame, args.cohort_col, args.event_col, args.test_size, args.random_state)

    excluded = DEFAULT_NON_FEATURE_COLUMNS | {args.id_col, args.time_col, args.event_col, args.cohort_col}
    feature_cols = _numeric_feature_columns(frame, excluded, args.clinical_cols)
    n_candidate_features_before_selection = len(feature_cols)
    feature_cols = _immune_filter(
        train=split.train,
        frame=frame,
        feature_cols=feature_cols,
        id_col=args.id_col,
        immune_module_path=args.immune_module,
        immune_score_col=args.immune_score_col,
        p_threshold=args.immune_p_threshold,
        r_threshold=args.immune_r_threshold,
    )
    feature_cols = _select_survival_features(
        train=split.train,
        frame=frame,
        feature_cols=feature_cols,
        time_col=args.time_col,
        event_col=args.event_col,
        select_k=args.select_k,
        out_path=out_dir / "feature_selection_ranking.csv" if args.select_k else None,
    )

    categorical_clinical = [
        column for column in args.clinical_cols if column in frame.columns and not pd.api.types.is_numeric_dtype(frame[column])
    ]
    numeric_clinical = [
        column for column in args.clinical_cols if column in frame.columns and column not in categorical_clinical
    ]
    numeric_cols = feature_cols + numeric_clinical
    max_pca_components = min(len(split.train), len(numeric_cols)) if numeric_cols else 0
    if args.pca_components is not None and args.pca_components > max_pca_components:
        raise SystemExit(f"--pca-components must be <= {max_pca_components} for this split.")
    preprocessor = _build_preprocessor(numeric_cols, categorical_clinical, args.pca_components, args.random_state)
    x_train = preprocessor.fit_transform(split.train)
    x_test = preprocessor.transform(split.test)
    feature_names = _get_feature_names(preprocessor)
    y_train = _make_survival_y(split.train, args.time_col, args.event_col)
    y_test = _make_survival_y(split.test, args.time_col, args.event_col)

    lasso_model, lasso_metrics, lasso_train, lasso_test = _fit_coxnet_model(
        x_train, y_train, x_test, y_test, l1_ratio=1.0, random_state=args.random_state
    )
    enet_model, enet_metrics, enet_train, enet_test = _fit_coxnet_model(
        x_train, y_train, x_test, y_test, l1_ratio=0.5, random_state=args.random_state
    )
    rsf_model, rsf_metrics, rsf_train, rsf_test = _fit_rsf_model(
        x_train, y_train, x_test, y_test, args.random_state, args.n_jobs
    )

    selected_features = _select_rsf_features(
        rsf_model, x_train, y_train, feature_names, args.n_signature, args.random_state, args.n_jobs
    )
    train_design = pd.DataFrame(x_train, columns=feature_names)
    test_design = pd.DataFrame(x_test, columns=feature_names)
    _, ct_metrics, signature, ct_train, ct_test = _fit_ct_radscore(
        train_design,
        test_design,
        split.train.reset_index(drop=True),
        split.test.reset_index(drop=True),
        selected_features,
        args.time_col,
        args.event_col,
    )

    train_cutoff = float(np.median(ct_train))
    train_predictions = split.train[[args.id_col, args.time_col, args.event_col]].copy()
    train_predictions["split"] = "train"
    train_predictions["ct_radscore"] = ct_train
    train_predictions["lasso_cox_risk"] = lasso_train
    train_predictions["elastic_net_cox_risk"] = enet_train
    train_predictions["rsf_risk"] = rsf_train

    test_predictions = split.test[[args.id_col, args.time_col, args.event_col]].copy()
    test_predictions["split"] = "test"
    test_predictions["ct_radscore"] = ct_test
    test_predictions["lasso_cox_risk"] = lasso_test
    test_predictions["elastic_net_cox_risk"] = enet_test
    test_predictions["rsf_risk"] = rsf_test

    predictions = pd.concat([train_predictions, test_predictions], ignore_index=True)
    predictions["ct_radscore_group"] = np.where(predictions["ct_radscore"] >= train_cutoff, "high", "low")

    metrics = {
        "n_cases": int(len(frame)),
        "n_train": int(len(split.train)),
        "n_test": int(len(split.test)),
        "n_candidate_features": int(n_candidate_features_before_selection),
        "n_model_features_before_pca": int(len(feature_cols)),
        "feature_selection_k": int(args.select_k) if args.select_k else None,
        "pca_components": int(args.pca_components) if args.pca_components else None,
        "lasso_cox": lasso_metrics,
        "elastic_net_cox": enet_metrics,
        "random_survival_forest": rsf_metrics,
        "ct_radscore_cox_on_rsf_features": ct_metrics,
        "ct_radscore_train_median_cutoff": train_cutoff,
    }

    predictions.to_csv(out_dir / "predictions.csv", index=False)
    signature.to_csv(out_dir / "signature_features.csv", index=False)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    _write_km_plot(predictions, args.time_col, args.event_col, "ct_radscore_group", out_dir / "km_ct_radscore.png")

    print(json.dumps(metrics, indent=2))
    print(f"Wrote CT-RadScore outputs to {out_dir}")


if __name__ == "__main__":
    main()
