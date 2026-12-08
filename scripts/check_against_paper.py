import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from flagged_review.core import OUTPUTS, ROOT


def decimals(text):
    return len(text.split(".")[1]) if "." in text else 0


def computed_value(tables, table, row, column):
    t = tables[(tables.table == table) & (tables.row == row)].set_index("column").value
    if ":" in column:
        op, configs = column.split(":")
        values = t if configs == "all" else t.reindex(configs.split(","))
        return values.min() if op == "min" else values.max()
    return t.get(column, float("nan"))


def main():
    expected = pd.read_csv(ROOT / "paper_values.csv", dtype=str)
    tables = pd.concat([pd.read_csv(f) for f in sorted((OUTPUTS / "tables").glob("*.csv")) if f.name != "all_tables.csv"])
    rows = []
    for _, e in expected.iterrows():
        if not (tables.table == e.table).any():
            continue
        value = computed_value(tables, e.table, e.row, e.column)
        tolerance = 0.5 * 10 ** -decimals(e.printed) + 1e-9
        rows.append(dict(table=e.table, row=e.row, column=e.column, printed=e.printed, computed=value,
                         match=abs(value - float(e.printed)) <= tolerance))
    report = pd.DataFrame(rows)
    report.to_csv(OUTPUTS / "check_against_paper.csv", index=False)
    print(report.groupby("table").match.agg(["sum", "count"]).to_string())
    bad = report[~report.match]
    if len(bad):
        print("\nValues that differ from the manuscript at the printed precision:")
        print(bad.to_string(index=False))
    print(f"\n{int(report.match.sum())} of {len(report)} printed values reproduced")


if __name__ == "__main__":
    main()
