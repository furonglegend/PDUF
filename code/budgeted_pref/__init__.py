"""Fixed-budget preference-data auditing and allocation."""

__version__ = "0.1.0"

RANDOM_STRONG_VOTE_METHOD = "random_strong_vote"
RANDOM_STRONG_CAP2_METHOD = "random_strong_cap2"
STRONG_POSTERIOR_UPDATE_RISK_METHOD = "strong_posterior_update_risk"
STRONG_STATIC_UPDATE_RISK_METHOD = "strong_static_update_risk"
POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD = "posterior_first_random_second_cap2"

RANDOM_STRONG_METHODS = frozenset({RANDOM_STRONG_VOTE_METHOD, RANDOM_STRONG_CAP2_METHOD})
STRONG_UPDATE_RISK_METHODS = frozenset({
    STRONG_POSTERIOR_UPDATE_RISK_METHOD, STRONG_STATIC_UPDATE_RISK_METHOD,
})
IMPROVEMENT2_EXPERIMENT_ID = "development512_improvement2"
IMPROVEMENT2_RANDOM_SEED = 13
IMPROVEMENT2_METHODS = frozenset({
    POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
    RANDOM_STRONG_CAP2_METHOD,
    RANDOM_STRONG_VOTE_METHOD,
})

METHODS = (
    "uniform_hard",
    "uniform_soft",
    "uncertainty",
    "fixed_cascade",
    "sensitivity_only",
    "sharp_adapted",
    "w_sharp_adapted",
    "update_risk",
    "active_dpo_strong_vote_adapted",
    RANDOM_STRONG_VOTE_METHOD,
    STRONG_POSTERIOR_UPDATE_RISK_METHOD,
    RANDOM_STRONG_CAP2_METHOD,
    STRONG_STATIC_UPDATE_RISK_METHOD,
    POSTERIOR_FIRST_RANDOM_SECOND_CAP2_METHOD,
)
