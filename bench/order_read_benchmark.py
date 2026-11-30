"""办单挂单读取量对比基准（优化前 vs 优化后）。

构造一场含数万张只减仓挂单的演练，其中本笔穿仓单只需缩 1 张挂单，对比：

- 旧路径（v1）：把整场演练的挂单全部读入内存，再由纯引擎计算收缩；
- 新路径（v2）：覆盖索引按户 SUM 汇总，仅对超额户倒序打开游标，
  缩满超额即停，其余挂单由 SQLite 在索引上直接跳过。

运行：python3 bench/order_read_benchmark.py [挂单规模]
"""
from __future__ import annotations

import os
import sys
import tempfile
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as app_module  # noqa: E402
import db  # noqa: E402
import engine  # noqa: E402
from engine import LiquidationRequest, ReduceOrder, plan_liquidation  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests"))
from test_targeted_reads import CountingConnection, big_payload  # noqa: E402


def run(n_orders: int) -> None:
    db_path = os.path.join(tempfile.mkdtemp(prefix="desk-bench-"), "bench.sqlite3")
    application = app_module.create_app({"TESTING": True, "DATABASE": db_path})
    accounts_payload, orders_payload = big_payload(n_orders)
    total_orders = len(orders_payload)
    request = LiquidationRequest("LQ-BENCH", "long", 100, 10400, 9600)
    body = request.as_payload()

    with application.test_client() as client:
        response = client.post(
            "/api/scenarios",
            json={"symbol": "BENCH", "accounts": accounts_payload, "orders": orders_payload},
        )
        assert response.status_code == 201, response.get_json()
        scenario_id = response.get_json()["scenario"]["id"]

    # ---------- 旧路径：全量读取挂单后纯计算 ----------
    old_conn = CountingConnection(db.connect(db_path))
    started = time.perf_counter()
    rows = old_conn.execute(
        "SELECT seq, account_no, side, qty FROM orders "
        "WHERE scenario_id = ? ORDER BY seq",
        (scenario_id,),
    ).fetchall()
    orders = [ReduceOrder(r["seq"], r["account_no"], r["side"], r["qty"]) for r in rows]
    accounts = [
        engine.Account(
            account_no=r["account_no"],
            side=r["side"],
            qty=r["qty"],
            open_price=r["open_price"],
        )
        for r in old_conn.execute(
            "SELECT account_no, side, qty, open_price FROM accounts "
            "WHERE scenario_id = ? ORDER BY account_no",
            (scenario_id,),
        )
    ]
    old_plan = plan_liquidation(accounts, orders, request)
    old_elapsed = time.perf_counter() - started
    old_fetched = old_conn.fetched_order_rows
    old_conn.close()

    # ---------- 新路径：定向读取，直接走办单事务 ----------
    new_conn = CountingConnection(db.connect(db_path))
    started = time.perf_counter()
    receipt, replayed = db.process_liquidation(new_conn, scenario_id, body)
    new_elapsed = time.perf_counter() - started
    new_fetched = new_conn.fetched_order_rows
    new_conn.close()

    assert replayed is False
    assert receipt["order_changes"] == old_plan["order_changes"]
    assert len(receipt["order_changes"]) == 1
    change = receipt["order_changes"][0]
    assert change["qty_before"] == 1 and change["qty_after"] == 0

    print(f"演练挂单总量：{total_orders} 张（其中需缩撤：1 张）")
    print(f"  旧路径（全量读入内存）：读取挂单明细 {old_fetched} 行，用时 {old_elapsed * 1000:.1f} ms")
    print(f"  新路径（索引定向读取）：读取挂单明细 {new_fetched} 行，用时 {new_elapsed * 1000:.1f} ms")
    print(f"  读取量对比：{old_fetched} -> {new_fetched}（下降 {old_fetched / max(new_fetched, 1):.0f} 倍）")
    print(f"  两路径收缩结果一致：seq={change['seq']} 1 手 -> 0（撤单）")


if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 30_000
    run(size)
