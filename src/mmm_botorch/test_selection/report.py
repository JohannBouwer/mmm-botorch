"""Tables to read."""

import pandas as pd

COLUMNS = {
    "test": "Test",
    "evoi": "EVOI",
    "cost": "Cost",
    "net": "Net",
    "net_52w_half_life": "Net, 52-week half-life",
    "net_vs_moving_now": "Net against moving now",
    "eig": "EIG",
    "share_high_khat": "Unreliable",
}
FORM_COLUMNS = {"eig_form": "Form EIG", "p_correct_form": "Right model picked"}


def ranking_table(ranked: pd.DataFrame, forms: bool = False) -> pd.DataFrame:
    columns = COLUMNS | (FORM_COLUMNS if forms else {})
    return ranked[list(columns)].rename(columns=columns)


def confusion_table(row: pd.Series, names: list[str]) -> pd.DataFrame:
    """Rows are the true model, columns the average probability given to each model."""
    return pd.DataFrame(
        row["confusion"],
        index=pd.Index(names, name="True model"),
        columns=pd.Index(names, name="Probability of"),
    )
