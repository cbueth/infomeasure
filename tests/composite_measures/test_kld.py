"""Tests for the Kulback-Leibler Divergence (KLD) module."""

import numpy as np
import pytest

import infomeasure as im
from infomeasure.backends import common
from infomeasure.utils.exceptions import (
    TheoreticalInconsistencyError,
    UnsupportedBackendOperationError,
)
from tests.conftest import (
    generate_autoregressive_series,
    discrete_random_variables,
)

FLOAT_DISCRETE_WARNING = (
    "The data looks like a float array (float64). Make sure it is properly "
    "symbolized or discretized for the entropy estimation."
)
NO_COMMON_SUPPORT_WARNING = "No common support between the two distributions."


def test_kld_discrete(default_rng):
    """Test the Kulback-Leibler Divergence (KLD) estimator with discrete approach."""
    data_x = default_rng.choice([0, 1, 2, 3, 4, 8, 1, 3, 4], size=1000)
    data_y = default_rng.choice([0, 3, 5, 6, 7, 1, 2, 3, 4], size=1000)

    im.kld(data_x, data_y, approach="discrete")


@pytest.mark.parametrize("embedding_dim", [1, 2, 3, 4, 6])
def test_kld_permutation(default_rng, embedding_dim):
    """Test the Kulback-Leibler Divergence (KLD) estimator with permutation approach."""
    data_x = default_rng.normal(size=(1000))
    data_y = default_rng.normal(size=(1000))
    im.kld(data_x, data_y, approach="permutation", embedding_dim=embedding_dim)


@pytest.mark.parametrize(
    "rng_int,approach,kwargs,expected",
    [
        (1, "discrete", {}, 0.003003442),
        (2, "discrete", {}, 0.0002397373),
        (3, "discrete", {}, 0.005162126),
        (4, "discrete", {}, 0.005725246),
        (1, "miller_madow", {}, 0.0030034420084321667),
        (2, "miller_madow", {}, 0.00023973733136206654),
        (3, "miller_madow", {}, 0.005162126648452281),
        (4, "miller_madow", {}, 0.005725246746834056),
        (1, "mm", {}, 0.0030034420084321667),
        (2, "mm", {}, 0.00023973733136206654),
        (3, "mm", {}, 0.005162126648452281),
        (4, "mm", {}, 0.005725246746834056),
        (1, "permutation", {"embedding_dim": 1}, 0.0),
        (1, "permutation", {"embedding_dim": 2}, -0.01243173),
        (1, "permutation", {"embedding_dim": 3}, -0.03144439),
        (
            1,
            "permutation",
            {"embedding_dim": 4, "stable": True},
            (0.031130479, 0.056176056),
        ),
        (
            1,
            "permutation",
            {"embedding_dim": 5, "stable": True},
            (0.009108079, 0.0570636788),
        ),
        (1, "permutation", {"embedding_dim": 20}, -6.88857245),
        # Bayes tests with varying alpha
        (1, "bayes", {"alpha": 0.5}, 0.0029917680032702787),
        (1, "bayes", {"alpha": 1.0}, 0.0029801619954685776),
        (1, "bayes", {"alpha": 2.0}, 0.002957151866825658),
        (2, "bayes", {"alpha": 0.5}, 0.0002387735390183554),
        (2, "bayes", {"alpha": 1.0}, 0.00023781554775981206),
        (2, "bayes", {"alpha": 2.0}, 0.00023591678308876318),
        (3, "bayes", {"alpha": 0.5}, 0.005141647145739059),
        (3, "bayes", {"alpha": 1.0}, 0.005121289474049773),
        (3, "bayes", {"alpha": 2.0}, 0.005080935769454342),
        (4, "bayes", {"alpha": 0.5}, 0.005702539021492203),
        (4, "bayes", {"alpha": 1.0}, 0.005679966182226881),
        (4, "bayes", {"alpha": 2.0}, 0.00563522090586055),
    ],
)
def test_kld_explicit_discrete(rng_int, approach, kwargs, expected):
    """Test the Kulback-Leibler Divergence (KLD) estimator with explicit values."""
    data_x, data_y = discrete_random_variables(rng_int)
    expected = expected if isinstance(expected, tuple) else (expected,)
    assert any(
        im.kld(data_x, data_y, approach=approach, **kwargs) == pytest.approx(e)
        for e in expected
    )


@pytest.mark.parametrize(
    "rng_int,approach,kwargs,expected",
    [
        (5, "kernel", {"bandwidth": 0.01, "kernel": "gaussian"}, 0.42526766),
        (5, "kernel", {"bandwidth": 0.01, "kernel": "box"}, -1.6972311),
        (5, "kernel", {"bandwidth": 0.1, "kernel": "gaussian"}, 0.09027321),
        (5, "kernel", {"bandwidth": 0.1, "kernel": "box"}, -0.1024642),
        (5, "kernel", {"bandwidth": 1, "kernel": "gaussian"}, 0.16238586),
        (5, "kernel", {"bandwidth": 1, "kernel": "box"}, 0.11077146),
        (5, "kl", {"k": 4}, 0.0470393061),
        (5, "kl", {"k": 2}, 0.0420279784),
        (5, "kl", {"k": 5}, 0.0408217178),
        (5, "renyi", {"alpha": 1}, 0.0480398062),
        (5, "renyi", {"alpha": 0.9}, 0.0304874111),
        (5, "renyi", {"alpha": 2}, 0.1552842100),
        (5, "tsallis", {"q": 1}, 0.0480398062),
        (5, "tsallis", {"q": 0.8}, 0.0233009700),
        (5, "tsallis", {"q": 2}, 0.0035068097),
    ],
)
def test_kld_explicit_continuous(rng_int, approach, kwargs, expected):
    """Test the Kulback-Leibler Divergence (KLD) estimator with explicit values."""
    data_x, data_y = generate_autoregressive_series(rng_int, 0.5, 0.6, 0.4)
    assert im.kld(data_x, data_y, approach=approach, **kwargs) == pytest.approx(
        expected
    )


@pytest.mark.parametrize("approach", [None, "unknown"])
def test_kld_invalid_approach(approach):
    """Test the Kulback-Leibler Divergence (KLD) estimator with invalid approach."""
    with pytest.raises(ValueError):
        im.kld([1, 2, 3], [4, 5, 6], approach=approach)


@pytest.mark.parametrize("approach", ["metric", "kl"])
def test_kld_k1(approach):
    """Test KLD with a single nearest neighbor."""
    data_p = [0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0]
    data_q = [0.1, 1.2, 2.9, 6.1, 9.8, 15.2, 21.1, 27.9]

    result = im.kld(
        data_p,
        data_q,
        approach=approach,
        k=1,
        noise_level=0,
    )

    assert result == pytest.approx(-3.108300070417241)


@pytest.mark.parametrize(
    "approach,param,expected",
    [
        ("renyi", {"alpha": 1.5}, -2.8692235734787577),
        ("tsallis", {"q": 1.5}, -0.6049258072910904),
    ],
)
def test_kld_k1_exponential_family(approach, param, expected):
    """Test KLD with k=1 and an explicit evaluation point set."""
    data_p = [0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0]
    data_q = [0.1, 1.2, 2.9, 6.1, 9.8, 15.2, 21.1, 27.9]
    result = im.kld(data_p, data_q, approach=approach, k=1, **param)
    assert result == pytest.approx(expected)


@pytest.mark.parametrize(
    "approach,kwargs,p,q",
    [
        (
            "discrete",
            {},
            np.array([0, 0, 0, 1, 1, 2, 2, 2, 2]),
            np.array([0, 1, 1, 1, 2, 2, 3]),
        ),
        (
            "miller_madow",
            {},
            np.array([0, 0, 0, 1, 1, 2, 2, 2, 2]),
            np.array([0, 1, 1, 1, 2, 2, 3]),
        ),
        (
            "bayes",
            {"alpha": 1.0},
            np.array([0, 0, 0, 1, 1, 2, 2, 2, 2]),
            np.array([0, 1, 1, 1, 2, 2, 3]),
        ),
        (
            "kernel",
            {"bandwidth": 0.5, "kernel": "gaussian"},
            np.array([0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]),
            np.array([0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7]),
        ),
        (
            "ordinal",
            {"embedding_dim": 2, "stable": True},
            np.array([1.0, 3.0, 2.0, 4.0, 1.0, 3.0, 2.0, 5.0]),
            np.array([2.0, 1.0, 1.0, 2.0, 1.0, 1.0, 2.0, 3.0]),
        ),
        (
            "metric",
            {"k": 1, "noise_level": 0},
            np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0]),
            np.array([0.1, 1.2, 2.9, 6.1, 9.8, 15.2, 21.1, 27.9]),
        ),
        (
            "renyi",
            {"alpha": 1.5},
            np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0]),
            np.array([0.1, 1.2, 2.9, 6.1, 9.8, 15.2, 21.1, 27.9]),
        ),
        (
            "tsallis",
            {"q": 1.5},
            np.array([0.0, 1.0, 3.0, 6.0, 10.0, 15.0, 21.0, 28.0]),
            np.array([0.1, 1.2, 2.9, 6.1, 9.8, 15.2, 21.1, 27.9]),
        ),
    ],
)
@pytest.mark.parametrize("base", ["e", 2])
def test_kld_auto_matches_python_reference(approach, kwargs, p, q, base):
    """Auto (including native-orchestrated paths) matches the Python reference."""
    with im.backend("python"):
        expected = im.kld(p, q, approach=approach, base=base, **kwargs)
    with im.backend("auto"):
        value = im.kld(p, q, approach=approach, base=base, **kwargs)
    assert value == pytest.approx(expected)


@pytest.mark.parametrize(
    "approach,kwargs,p,q",
    [
        (
            "discrete",
            {},
            np.array([1, 1, 2, 2, 2]),
            np.array([3, 3, 4, 4]),
        ),
        (
            "ordinal",
            {"embedding_dim": 2},
            np.array([6.0, 5.0, 4.0, 3.0, 2.0, 1.0]),
            np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0]),
        ),
    ],
)
@pytest.mark.parametrize("backend", ["python", "auto"])
def test_kld_no_common_support_warning_once(caplog, approach, kwargs, p, q, backend):
    """Disjoint supports warn once and produce the same result on every path."""
    with im.backend("python"):
        expected = im.kld(p, q, approach=approach, **kwargs)
    caplog.clear()

    with caplog.at_level("WARNING"), im.backend(backend):
        value = im.kld(p, q, approach=approach, **kwargs)

    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if "No common support" in record.getMessage()
    ]
    assert warning_messages == ["No common support between the two distributions."]
    assert value == pytest.approx(expected)


@pytest.mark.parametrize("backend", ["python", "auto"])
def test_kld_logs_debug_values(caplog, backend):
    """The public KLD debug log line is emitted on both execution paths."""
    p = np.array([0, 0, 0, 1, 1, 2, 2, 2, 2])
    q = np.array([0, 1, 1, 1, 2, 2, 3])
    caplog.clear()

    with caplog.at_level("DEBUG"), im.backend(backend):
        value = im.kld(p, q, approach="discrete")

    debug_messages = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("KLD: H_Q(P)=")
    ]
    assert len(debug_messages) == 1
    assert ", H(P) = " in debug_messages[0]


@pytest.mark.parametrize("selected_backend", ["python", "auto"])
def test_kld_float_discrete_fallback_preserves_constructor_warning_order(
    monkeypatch, caplog, selected_backend
):
    monkeypatch.setattr(common, "load_native", lambda: None)
    data_p = np.array([1.0, 1.0, 2.0, 2.0])
    data_q = np.array([3.0, 3.0, 4.0, 4.0])
    with im.backend("python"):
        expected = -im.entropy(data_p, approach="discrete")
    caplog.clear()

    with caplog.at_level("WARNING"), im.backend(selected_backend):
        value = im.kld(data_p, data_q, approach="discrete")

    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING"
    ]
    assert warning_messages == [
        FLOAT_DISCRETE_WARNING,
        FLOAT_DISCRETE_WARNING,
        NO_COMMON_SUPPORT_WARNING,
        FLOAT_DISCRETE_WARNING,
    ]
    assert value == pytest.approx(expected)


@pytest.mark.parametrize("selected_backend", ["python", "auto"])
def test_kld_float_shrink_error_preserves_two_constructor_warnings(
    monkeypatch, caplog, selected_backend
):
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("shrink KLD must not load native"),
    )
    data_p = np.array([1.0, 1.0, 2.0, 2.0])
    data_q = np.array([3.0, 3.0, 4.0, 4.0])
    caplog.clear()

    with (
        caplog.at_level("WARNING"),
        im.backend(selected_backend),
        pytest.raises(TheoreticalInconsistencyError),
    ):
        im.kld(data_p, data_q, approach="shrink")

    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING"
    ]
    assert warning_messages == [
        FLOAT_DISCRETE_WARNING,
        FLOAT_DISCRETE_WARNING,
    ]


def test_kld_float_shrink_rust_error_preserves_two_constructor_warnings(
    monkeypatch, caplog
):
    monkeypatch.setattr(
        common,
        "load_native",
        lambda: pytest.fail("shrink KLD must not load native"),
    )
    data_p = np.array([1.0, 1.0, 2.0, 2.0])
    data_q = np.array([3.0, 3.0, 4.0, 4.0])
    caplog.clear()

    with (
        caplog.at_level("WARNING"),
        im.backend("rust"),
        pytest.raises(
            UnsupportedBackendOperationError,
            match="does not support ShrinkEntropyEstimator",
        ),
    ):
        im.kld(data_p, data_q, approach="shrink")

    warning_messages = [
        record.getMessage()
        for record in caplog.records
        if record.levelname == "WARNING"
    ]
    assert warning_messages == [
        FLOAT_DISCRETE_WARNING,
        FLOAT_DISCRETE_WARNING,
    ]
