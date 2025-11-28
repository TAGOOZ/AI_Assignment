import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).parent.parent / "data" / "northwind.sqlite"


def get_connection() -> sqlite3.Connection:
    return sqlite3.connect(DB_PATH)


def get_schema() -> str:
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")
    tables = [row[0] for row in cursor.fetchall()]
    
    schema_parts = []
    for table in tables:
        cursor.execute(f"PRAGMA table_info(\"{table}\")")
        cols = cursor.fetchall()
        col_defs = ", ".join([f"{c[1]} {c[2]}" for c in cols])
        schema_parts.append(f"{table}({col_defs})")
    
    conn.close()
    return "\n".join(schema_parts)


def execute_query(sql: str) -> dict[str, Any]:
    conn = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute(sql)
        columns = [desc[0] for desc in cursor.description] if cursor.description else []
        rows = cursor.fetchall()
        conn.close()
        return {"success": True, "columns": columns, "rows": rows, "error": None}
    except Exception as e:
        conn.close()
        return {"success": False, "columns": [], "rows": [], "error": str(e)}


def get_tables_used(sql: str) -> list[str]:
    sql_upper = sql.upper()
    known_tables = ["Orders", "Order Details", "Products", "Customers", "Categories", "Suppliers", "Employees", "Shippers"]
    used = []
    for t in known_tables:
        if t.upper() in sql_upper or f'"{t}"' in sql:
            used.append(t)
    return used
