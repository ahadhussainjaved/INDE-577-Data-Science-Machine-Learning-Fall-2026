"""Check exploratory scope, retained settings, and defensible metric handling."""

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from pandas.testing import assert_frame_equal

from dsm_project.data.mall_customers import MallCustomersData
from dsm_project.experiments.structure import evaluate_mall_structure, evaluate_wine_pca


def _mall_fixture() -> MallCustomersData:
    rng = np.random.default_rng(438)
    return MallCustomersData(
        pd.DataFrame(
            {
                "CustomerID": np.arange(1, 21),
                "Gender": ["Male", "Female"] * 10,
                "Age": rng.integers(20, 70, 20),
                "Annual Income (k$)": np.r_[
                    rng.normal(20, 1, 10), rng.normal(80, 1, 10)
                ],
                "Spending Score (1-100)": np.r_[
                    rng.normal(20, 1, 10), rng.normal(80, 1, 10)
                ],
            }
        )
    )


def test_pca_retains_every_count_with_correct_baseline_and_projection() -> None:
    inputs = np.random.default_rng(12).normal(size=(20, 4))
    original = inputs.copy()
    result = evaluate_wine_pca(inputs, component_counts=(1, 2, 4))
    assert result.metrics.n_components.tolist() == [1, 2, 4]
    assert set(result.models) == {1, 2, 4}
    assert len(result.stability) == 15
    assert set(result.stability.subsample_observations) == {16}
    assert_allclose(result.mean_reconstruction_mse, 1)
    assert np.all(np.diff(result.metrics.reconstruction_mse) <= 1e-14)
    assert result.metrics.reconstruction_mse.iloc[-1] < 1e-25
    assert result.metrics.projector_max_abs_difference.max() < 1e-12
    assert_allclose(inputs, original)
    assert_allclose(result.scaler.mean_, inputs.mean(axis=0))


def test_mall_retains_losing_settings_and_reproducible_overlap_evidence() -> None:
    mall = _mall_fixture()
    original = mall.observations.copy(deep=True)
    settings = dict(
        cluster_counts=(2, 3),
        eps_values=(0.01, 1.0),
        min_samples_values=(3,),
        stability_seeds=(439, 440),
    )
    result = evaluate_mall_structure(mall, **settings)
    assert result.kmeans_results.n_clusters.tolist() == [2, 3]
    assert len(result.dbscan_results) == 2
    assert len(result.initialization_sensitivity) == 4
    assert len(result.stability) == 8
    assert set(result.stability.sampled_observations) == {16}
    assert len(result.kmeans_models[2].labels_) == 20
    assert_allclose(
        result.scalers["kmeans"].mean_, mall.numeric_features().mean(axis=0)
    )
    assert result.scalers["kmeans"].n_features_in_ == 2
    assert result.scalers["dbscan"].n_features_in_ == 3
    all_noise = result.dbscan_results.loc[result.dbscan_results.eps == 0.01].iloc[0]
    assert all_noise.noise_fraction == 1
    assert not all_noise.silhouette_defined
    assert np.isnan(all_noise.silhouette_excluding_noise)
    assert result.dbscan_results.reference_noise_disagreements.sum() == 0
    assert_frame_equal(mall.observations, original)
    # Excluded attributes cannot affect model geometry or assignments.
    mall.observations["CustomerID"] += 100
    mall.observations["Gender"] = "Female"
    repeated = evaluate_mall_structure(mall, **settings)
    for name in ("kmeans_results", "dbscan_results"):
        assert_frame_equal(
            getattr(result, name).drop(columns="fit_seconds"),
            getattr(repeated, name).drop(columns="fit_seconds"),
        )
    assert_frame_equal(result.stability, repeated.stability)


@pytest.mark.parametrize("counts", [(), (1, 1), (0,), (True,), (30,)])
def test_invalid_pca_component_grids(counts: tuple) -> None:
    with pytest.raises(ValueError):
        evaluate_wine_pca(np.eye(4), component_counts=counts)


@pytest.mark.parametrize(
    "settings",
    [
        {"cluster_counts": (1, 30)},
        {"eps_values": (0,)},
        {"eps_values": (0.5, 0.5)},
        {"min_samples_values": (True,)},
        {"stability_seeds": ()},
        {"random_state": -1},
    ],
)
def test_invalid_mall_grids(settings: dict) -> None:
    with pytest.raises(ValueError):
        evaluate_mall_structure(_mall_fixture(), **settings)
