"""Run context.sql on the feature table. Run: python -m src.context"""
import duckdb

import config
from src.features import DB_PATH

SQL_PATH = config.ROOT / "src" / "context.sql"


def add_context(con):
    con.execute(SQL_PATH.read_text())


if __name__ == "__main__":
    with duckdb.connect(str(DB_PATH)) as con:
        add_context(con)
        columns = len(con.execute("DESCRIBE context").fetchall())
        rows = con.execute("SELECT count(*) FROM context").fetchone()[0]
    print(f"Saved {rows:,} rows and {columns} columns to the context table")
