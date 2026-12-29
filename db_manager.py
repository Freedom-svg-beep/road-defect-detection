import os
import sqlite3
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "road_inspection.db")


def get_conn():
    return sqlite3.connect(DB_PATH)


def init_db():
    with get_conn() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS inspection_records (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                filename TEXT NOT NULL,
                model_name TEXT NOT NULL,
                total_count INTEGER NOT NULL,
                alligator_cnt INTEGER NOT NULL,
                lateral_cnt INTEGER NOT NULL,
                longitudinal_cnt INTEGER NOT NULL,
                pothole_cnt INTEGER NOT NULL,
                cost_ms REAL NOT NULL,
                risk_level TEXT NOT NULL
            )
            """
        )
        conn.commit()


def save_record(filename, model_name, records, cost_ms, risk_text):
    counts = {"龟裂": 0, "横向裂缝": 0, "纵向裂缝": 0, "坑槽": 0}
    for r in records:
        label = r["病害类别"]
        for key in counts:
            if key in label:
                counts[key] += 1
                break

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with get_conn() as conn:
        conn.execute(
            """
            INSERT INTO inspection_records (
                created_at, filename, model_name, total_count,
                alligator_cnt, lateral_cnt, longitudinal_cnt, pothole_cnt,
                cost_ms, risk_level
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                now_str,
                filename,
                model_name,
                len(records),
                counts["龟裂"],
                counts["横向裂缝"],
                counts["纵向裂缝"],
                counts["坑槽"],
                round(cost_ms, 1),
                risk_text,
            ),
        )
        conn.commit()


def query_records(risk_filter="全部", keyword=""):
    sql = "SELECT * FROM inspection_records WHERE 1=1"
    params = []
    if risk_filter != "全部":
        sql += " AND risk_level LIKE ?"
        params.append(f"%{risk_filter}%")
    if keyword.strip():
        sql += " AND filename LIKE ?"
        params.append(f"%{keyword.strip()}%")
    sql += " ORDER BY id DESC"

    with get_conn() as conn:
        cur = conn.execute(sql, params)
        cols = [d[0] for d in cur.description]
        return [dict(zip(cols, row)) for row in cur.fetchall()]


def delete_record(record_id):
    with get_conn() as conn:
        conn.execute("DELETE FROM inspection_records WHERE id = ?", (int(record_id),))
        conn.commit()
