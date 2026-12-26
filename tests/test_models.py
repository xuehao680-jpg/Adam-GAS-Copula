import numpy as np
import pandas as pd
import pytest
from empirical import copula_extension as cp
from empirical.common import panel
from empirical.portfolio_core import log_portfolio_return
from simulation import core
from verify import config_checks, usd_scores, REF


def test_simulation_seed_and_predictability():
    p = core.Parameters(-0.06, 0.97, 0.12, 0.08)
    y, f, _ = core.simulate(100, p, "student_t", 8.0, (81, 4), burn=40)
    y2, _, _ = core.simulate(100, p, "student_t", 8.0, (81, 4), burn=40)
    np.testing.assert_array_equal(y, y2)
    u = core.path(y, p, "student_t", 8.0, initial_f=f)
    y2[30] = -20.0
    v = core.path(y2, p, "student_t", 8.0, initial_f=f)
    np.testing.assert_array_equal(u[:31, 2], v[:31, 2])
    assert u[31, 2] != v[31, 2] and (u[:, 2] > 0).all()


@pytest.mark.parametrize("family", ["gaussian", "student_t", "clayton"])
def test_clipping_downside_and_state_continuation(family):
    pit = np.array([[0.2, 0.4], [0.6, 0.1], [0.25, 0.86], [0.8, 0.65]])
    z = np.array([[-4.0, -0.5], [-4.01, 1.0], [1.0, -1.0], [0.1, 0.3]])
    theta = (0.2, 0.72, 0.08, 0.15)

    def replay(a, b, **kw):
        return cp.replay(
            cp.prepare(pit[a:b], family, 8), "gas_adam_downside_relax", theta, z[a:b], **kw
        )

    result = replay(0, 4)
    np.testing.assert_array_equal(result.score_caps, [10, 50, 10, 10])
    np.testing.assert_allclose(result.downside_signals, [0.5, 0.0, 0.0, 0.0])
    ref = replay(0, 4, reference=True)
    np.testing.assert_allclose(result.states, ref.states, atol=1e-11)
    tail = replay(2, 4, initial_state=replay(0, 2).terminal_state)
    np.testing.assert_allclose(result.states[2:], tail.states, atol=1e-12)


def test_equal_value_portfolio():
    r = np.array([[10.0, -10.0], [3.0, 3.0]])
    np.testing.assert_allclose(
        log_portfolio_return(r, 0.5), 100 * np.log(np.exp(r / 100).mean(axis=1))
    )


def test_duplicate_trading_days(tmp_path):
    (tmp_path / "m.csv").write_text("date,returns\n2020-03-05,0\n2020-03-05,1\n")
    with pytest.raises(ValueError, match="dates"):
        panel(tmp_path, "m")


def test_reference_scores():
    keys = config_checks()
    scores = pd.read_csv(REF / "usd.csv")
    result = usd_scores(scores, keys)
    assert result.shape == (2, 3)
    with pytest.raises(ValueError):
        usd_scores(scores.iloc[1:], keys)
