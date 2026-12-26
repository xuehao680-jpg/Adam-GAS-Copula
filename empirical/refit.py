"""Optional fresh fits with the published marginal specifications and fixed starts."""

from .common import check_stop
from .copula_extension import prepare
from .fit import fit_candidate
from .validation import validate_calibration
from .margins.simulation_optimizer import fit_copula_matched
from .pairs import family_spec


def refit(prefix, partner, year, key, model):
    if (
        prefix.empty
        or not prefix.role.eq("calibration").all()
        or prefix.date.dt.year.max() > year - 4
    ):
        raise ValueError("Expected the calibration prefix only")
    pit = prefix[["pit_a", "pit_b"]].to_numpy()
    family, df = family_spec(key)
    row = dict(partner=partner, year=year, family=key, model=model)
    if model == "gas":
        try:
            fit = fit_copula_matched(pit, family, model, degrees_of_freedom=df, use_numba=True)
        except RuntimeError as exc:
            return dict(**row, valid=False, reason=str(exc))
        trial = fit.best_trial
        return dict(
            **row,
            valid=trial.valid,
            parameters=list(trial.fitted),
            kkt=trial.projected_gradient_norm
        )
    frame = prefix.rename(
        columns={"standardized_residual_a": "z_a", "standardized_residual_b": "z_b"}
    )
    case = dict(
        **row,
        family_class=family,
        df=df,
        calibration_rows=len(prefix),
        calibration_frame=frame,
        old_adam={"valid": False}
    )
    fit = fit_candidate(
        case, model, prepare(pit, family, df), frame[["z_a", "z_b"]].to_numpy(), check_stop
    )
    if not fit["valid"]:
        return dict(**row, valid=False, reason=fit["status"])
    cert = validate_calibration(
        case, model, fit["parameters"], fit["calibration_nll"], fit["analytic_gradient"]
    )
    return dict(
        **row,
        valid=cert["passed"],
        parameters=fit["parameters"],
        kkt=fit["analytic_projected_kkt"],
        reason=" ".join(cert["reasons"])
    )
