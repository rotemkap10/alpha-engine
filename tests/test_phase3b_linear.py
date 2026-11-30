from datetime import date, datetime
from hashlib import sha256
import json

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from alpha_engine.features.linear_metrics import scores, top_weights
from alpha_engine.features.linear_models import LinearModel, Regression, Transform, design, fit_baseline, fit_transforms
from alpha_engine.features.linear_study import TARGET, feature_allowlist, inner_folds, load_panel, read_registration
from alpha_engine.features.regimes import CLOCK_STEP, HOLDOUT_START
from alpha_engine.features.source import grid
from alpha_engine.features.study import build_folds, fold_masks, load_protocol


def build_fixture(root, *, holdout_decision=False, invalid_mask=False, heldout_maturity=False):
    protocol, checksum = load_protocol()
    policy, _ = read_registration()
    calendar = grid(date.fromisoformat(protocol["source_start"]), HOLDOUT_START)
    days, opens, positions = calendar
    splits = build_folds(protocol, days)
    features = [n for names in policy["feature_groups"].values() for n in names]
    rows = []
    for k, day in enumerate((date(2017, 1, 5), date(2018, 1, 9), date(2019, 1, 3), date(2020, 2, 12))):
        i = positions[day]
        j = i + 31
        decision, available = opens[i-1] + CLOCK_STEP, opens[i-1]
        train, val = fold_masks(day, days[j+1], splits)
        rows.append({
            "event_id": str(k), "cik": k, "security_id": f"SEC{k}", "event_accession": f"acc{k}",
            "period_end": days[i-4], "decision_session": day, "decision_at": decision,
            "sec_acceptance_proxy_at": available, "market_available_at": available, "context_available_at": available,
            "market_observation_session": days[i-1], "mode": "exploratory", "protocol_version": protocol["version"],
            "fundamental_clock_basis": "sec_acceptance_proxy", "market_clock_basis": protocol["context_clock_basis"],
            "fundamental_snapshot_ids": [str(k)], "revenue_surprise_version_ids": [str(k)],
            "context_regime": "above_trend.normal_vol", "entry_session_30": days[i+1], "exit_session_30": days[j],
            "label_available_at_30": opens[j], "iwm_status_30": "eligible", "train_fold_mask_30": train,
            "validation_fold_mask_30": val, TARGET: .03 + k / 100,
            **{n: float(k) for n in features},
        })
    if holdout_decision:
        rows[-1]["decision_session"] = HOLDOUT_START
    if invalid_mask:
        rows[-1]["validation_fold_mask_30"] = 0
    if heldout_maturity:
        rows[-1]["label_available_at_30"] = datetime.fromisoformat("2023-01-03T14:30:00+00:00")
    p = root / "reports"
    p.mkdir()
    data = p / policy["dataset_name"]
    pq.write_table(pa.Table.from_pylist(rows), data)
    policy["dataset_sha256"] = sha256(data.read_bytes()).hexdigest()
    manifest = {"protocol": protocol, "protocol_sha256": checksum, "holdout_labels_enabled": False,
                "dataset_sha256": policy["dataset_sha256"], "predictor_columns": features, "folds": splits, "events": len(rows)}
    raw = json.dumps(manifest, default=str).encode()
    (p / policy["manifest_name"]).write_bytes(raw)
    policy["manifest_sha256"] = sha256(raw).hexdigest()
    return policy, manifest


def test_training_only_transforms_handle_missing_and_validation_extremes():
    policy, _ = read_registration()
    policy.update(min_feature_observations=2, min_missing_indicator_class=2)
    train = {"sue": np.array([1., 2., 3., 4., np.nan, np.nan]), "beta": np.full(6, np.nan)}
    transforms = fit_transforms(train, ["sue", "beta"], policy, indicators=True)
    assert [x.name for x in transforms] == ["sue", "sue__missing"]
    spec = transforms[0]
    assert spec.median == 2.5 and spec.upper < 4
    new = {"sue": np.array([1e8, np.nan])}
    prepared = design(new, transforms)
    assert prepared[0, 0] == pytest.approx((spec.upper-spec.center)/spec.scale)
    assert prepared[1, 0] == pytest.approx((spec.median-spec.center)/spec.scale)
    assert np.isfinite(prepared).all()
    assert transforms == fit_transforms(train, ["sue", "beta"], policy, indicators=True)


def test_regularization_matches_orthogonal_closed_form_and_intercept():
    x = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=float)
    y = 0.25 + x[:, 0] - 0.1*x[:, 1]
    specs = [Transform("x", 0, 1, -1, 1), Transform("z", 0, 1, -1, 1)]
    rx = Regression.prepare(x, y)
    ridge, _ = rx.solve(specs, penalty=1., ratio=0., tolerance=1e-10, max_iterations=10)
    net, diag = rx.solve(specs, penalty=.4, ratio=.5, tolerance=1e-10, max_iterations=100)
    assert ridge.coefficients == pytest.approx((.5, -.05))
    assert net.coefficients == pytest.approx((.8/1.2, 0))
    assert ridge.intercept == net.intercept == pytest.approx(.25)
    assert diag["kkt_error"] < 1e-10
    with pytest.raises(ValueError, match="observed targets"):
        Regression.prepare(x, np.r_[y[:3], np.nan])
    serialized = LinearModel.restore(json.loads(json.dumps(net.record())))
    features = {"x": x[:, 0], "z": x[:, 1]}
    np.testing.assert_array_equal(net.predict(features), serialized.predict(features))
    other, _ = rx.solve(specs, penalty=.4, ratio=.5, tolerance=1e-10, max_iterations=100)
    assert net == other


def test_baselines_share_rows_and_sue_missing_uses_training_mean():
    policy, _ = read_registration()
    policy["min_feature_observations"] = 2
    y = np.array([.10, .20, .50, .45])
    x = {"sue": np.array([-1., 0., np.nan, 1.]), "revenue_yoy_growth": np.array([.1, .1, .3, .2]),
         "relative_return_iwm_20": np.array([1, 2, 3, 4.])}
    base, count = fit_baseline("sue", x, y, policy)
    assert count == 3 and base.predict(x)[2] == pytest.approx(y.mean())
    mean, _ = fit_baseline("mean", x, y, policy)
    zero, _ = fit_baseline("zero", x, y, policy)
    rule, _ = fit_baseline("rule", x, y, policy)
    assert all(len(m.predict(x)) == len(y) for m in (base, mean, zero, rule))
    np.testing.assert_array_equal(mean.predict(x), np.full(4, y.mean()))
    assert len(rule.coefficients) == 3


@pytest.mark.parametrize("change,match", [("holdout_decision", "holdout decision"), ("heldout_maturity", "holdout label maturity"),
                                         ("invalid_mask", "fold mask")])
def test_reject_clock_or_fold_violation_before_reading_target(tmp_path, monkeypatch, change, match):
    policy, _ = build_fixture(tmp_path, **{change: True})
    original = pq.ParquetFile
    reads = []

    class Guard:
        def __init__(self, handle):
            self.file = original(handle)

        def read(self, *, columns, use_threads):
            reads.append(columns)
            assert TARGET not in columns
            return self.file.read(columns=columns, use_threads=use_threads)

    monkeypatch.setattr(pq, "ParquetFile", Guard)
    with pytest.raises(ValueError, match=match):
        load_panel(tmp_path, policy)
    assert len(reads) == 1


def test_future_outcome_perturbation_and_predictor_allowlist(tmp_path):
    policy, manifest = build_fixture(tmp_path)
    held_out = tmp_path / "reports" / "decoy_holdout.parquet"
    pq.write_table(pa.table({TARGET: [30.], "decision_session": [HOLDOUT_START]}), held_out)
    before, _ = load_panel(tmp_path, policy)
    pq.write_table(pa.table({TARGET: [-90.], "decision_session": [HOLDOUT_START]}), held_out)
    after, _ = load_panel(tmp_path, policy)
    for name in before.features:
        np.testing.assert_array_equal(before.features[name], after.features[name])
    np.testing.assert_array_equal(before.target, after.target)
    np.testing.assert_array_equal(before.train, after.train)
    observed = (before.train & 1) != 0
    policy["min_feature_observations"] = 2
    names = ("sue",)
    def fit(panel):
        values = {n: panel.features[n][observed] for n in names}
        prep = fit_transforms(values, names, policy, indicators=False)
        return Regression.prepare(design(values, prep), panel.target[observed]).solve(
            prep, penalty=1., ratio=0., tolerance=1e-10, max_iterations=10)[0]
    assert fit(before) == fit(after)
    manifest["predictor_columns"].append(TARGET)
    with pytest.raises(ValueError, match="allowlist"):
        feature_allowlist(policy, manifest)
    changed = tmp_path / "reports" / policy["dataset_name"]
    with changed.open("ab") as handle:
        handle.write(b"future return")
    with pytest.raises(ValueError, match="SHA-256"):
        load_panel(tmp_path, policy)


def test_inner_train_and_validation_purge_targets_at_their_boundaries(tmp_path):
    policy, _ = build_fixture(tmp_path)
    panel, protocol = load_panel(tmp_path, policy)
    n = len(panel.days)
    panel.sessions = np.arange(n)
    panel.maturity = panel.sessions + 32
    outer = panel.folds[-1]
    train = panel.maturity < panel.days.index(outer["train_before"])
    for a, b, info in inner_folds(panel, train, outer, policy, protocol["embargo_sessions"]):
        assert panel.maturity[a].max() < panel.days.index(info["training_before"])
        assert panel.maturity[b].max() < panel.days.index(info["validation_before"])
        assert not np.any(a & b)


def test_oos_error_formula_top_tie_handling_and_constant_ranks():
    y = np.array([1., 2., 3.])
    p = np.array([0., 2., 4.])
    b = np.full(3, 0.)
    stats = scores(y, p, b)
    assert stats["mae"] == pytest.approx(2/3)
    assert stats["rmse"] == pytest.approx(np.sqrt(2/3))
    assert stats["oos_r2_vs_fold_mean"] == pytest.approx(1-2/14)
    assert scores(y, b, b)["oos_r2_vs_fold_mean"] == 0
    assert scores(y, b, b)["spearman"] is None
    np.testing.assert_allclose(top_weights(np.array([1, 3, 3, 3, 2]), .2), [0, 1/3, 1/3, 1/3, 0])


def test_elastic_active_orthant_refinement_resolves_duplicate_columns():
    col = np.tile([-1., 1.], 10)
    x = np.column_stack((col, col))
    y = 3 + col
    transforms = [Transform("a", 0, 1), Transform("b", 0, 1)]
    model, diag = Regression.prepare(x, y).solve(transforms, penalty=.0005, ratio=.75,
                                                   tolerance=1e-10, max_iterations=64)
    expected = (1-.0005*.75) / (2+.0005*.25)
    assert model.coefficients == pytest.approx((expected, expected))
    assert model.intercept == pytest.approx(3)
    assert diag["kkt_error"] < 1e-10
