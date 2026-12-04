"""Paper labels and visual groups for the TALENT methods in this benchmark."""

try:
    from TALENT.model.method_names import METHOD_DISPLAY_NAMES as TALENT_NAMES
except ModuleNotFoundError as exc:
    if exc.name != "TALENT.model.method_names":
        raise
    # The frozen paper containers predate TALENT's display-name registry.
    from TALENT.model.method_registry import METHOD_REGISTRY
    TALENT_NAMES = {key: key for key in METHOD_REGISTRY}

# ``causilo`` is the key this benchmark actually ran: the 1.5.0 backend with eight
# estimators on every fold. It carries the plain figure label. TALENT's separate
# ``causilo_v1_5`` registry entry, which no experiment here enables, is qualified
# instead so the two cannot collapse to the same label on a chart.
METHOD_DISPLAY_NAMES = {**TALENT_NAMES, "LogReg": "log. reg", "LinearRegression": "lin. reg",
                        "causilo": "Causilo 1.5",
                        "causilo_v1_5": "Causilo 1.5 (TALENT default)"}


N_SELECTED_TFMS = 3


def display_name(method) -> str:
    return METHOD_DISPLAY_NAMES.get(str(method), str(method))


# ---------------------------------------------------------------------------
#  Method CLASSES -- the bar colour code for every many-method figure
# ---------------------------------------------------------------------------
# Bar charts that show ~30 methods used to be coloured by a green->red value
# gradient, which duplicated information already printed on each bar. Colouring
# by MODEL CLASS instead makes the family structure readable at a glance ("do
# the foundation models cluster at the top?"), which is the actual question
# those figures answer. Foundation models keep their crimson NAME on the tick
# axis, so the two codes complement rather than compete.

FOUNDATION = "Foundation model"
BOOSTING = "Gradient boosting"
DEEP = "Deep tabular"
CLASSICAL = "Classical ML"

#: Class ORDER for legends (most to least "modern"); also the colour order.
METHOD_CLASS_ORDER = (FOUNDATION, BOOSTING, DEEP, CLASSICAL)

#: Okabe-Ito-derived, colour-blind-safe, and deliberately distinct from both
#: the crimson foundation-name highlight and the observed/predicted blues.
METHOD_CLASS_COLORS: dict[str, str] = {
    FOUNDATION: "#0072B2",   # blue
    BOOSTING: "#E69F00",     # orange
    DEEP: "#009E73",         # green
    CLASSICAL: "#999999",    # grey
}

_METHOD_CLASSES: dict[str, str] = {
    # ---- Foundation models / in-context learners --------------------------
    **{m: FOUNDATION for m in (
        "tabpfn", "tabpfn_v2", "tabpfn_v2_5", "tabpfn_v3", "tabpfn_real",
        "tabicl", "tabicl_v2", "tabdpt", "mitra", "limix", "hyperfast",
        "tabptm", "tabfm",
        "tabpfn_v3_5", "tabdpt_v1_3", "mitra_v2", "limix_v2", "limix_v2_1016",
        "causilo", "causilo_v1_0", "causilo_v1_5", "exaone_tabular", "inpriora", "kumo_tabular", "seldon", "seldon_mini", "tabldm",
    )},
    # ---- Gradient boosting (the credit-risk industry baselines) -----------
    **{m: BOOSTING for m in ("xgboost", "catboost", "lightgbm")},
    # ---- Deep tabular networks (transformers, MLPs, tree-mimics, ...) -----
    **{m: DEEP for m in (
        "ftt", "autoint", "excelformer", "amformer", "t2gformer", "ptarl",
        "saint", "tabtransformer", "trompt",
        "mlp", "resnet", "snn", "realmlp", "mlp_plr", "danets", "switchtab",
        "tabnet", "dcn2", "tabm", "node", "grownet", "grande",
        "tangos", "modernNCA", "tabcaps", "bishop", "protogate", "tabr",
        "dnnr", "tabautopnpnet",
    )},
    # ---- Classical ML ------------------------------------------------------
    **{m: CLASSICAL for m in (
        "LogReg", "LinearRegression", "knn", "RandomForest", "svm",
        "NaiveBayes", "NCM", "dummy", "rfm", "xrfm",
    )},
}


def method_class(method) -> str:
    """Model class of ``method`` (unknown methods -> ``"Classical ML"``).

    The fallback is deliberate: an unmapped method is far more likely to be a
    newly added baseline than a foundation model, and mislabelling something as
    a foundation model would misrepresent a figure.
    """
    return _METHOD_CLASSES.get(str(method), CLASSICAL)


def method_class_color(method) -> str:
    """Bar colour for ``method``, by model class."""
    return METHOD_CLASS_COLORS[method_class(method)]


__all__ = [
    "METHOD_DISPLAY_NAMES", "display_name",
    "FOUNDATION", "BOOSTING", "DEEP", "CLASSICAL",
    "METHOD_CLASS_ORDER", "METHOD_CLASS_COLORS",
    "method_class", "method_class_color",
]
