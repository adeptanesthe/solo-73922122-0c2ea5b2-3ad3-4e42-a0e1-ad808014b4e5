"""挂单定向读取、旧库迁移与连续办理/失败重试的专项测试。"""
import sqlite3

import pytest

import app as app_module
import db
import engine
from engine import LiquidationRequest, ReduceOrder, plan_liquidation


# ---------- 工具 ----------


def make_app(database):
    return app_module.create_app({"TESTING": True, "DATABASE": database})


def create_scenario(client, accounts, orders, symbol="BTCUSDT-PERP"):
    response = client.post(
        "/api/scenarios",
        json={"symbol": symbol, "accounts": accounts, "orders": orders},
    )
    assert response.status_code == 201, response.get_json()
    return response.get_json()["scenario"]["id"]


def liquidate(client, scenario_id, body):
    return client.post(f"/api/scenarios/{scenario_id}/liquidations", json=body)


def order_rows(conn, scenario_id):
    return {
        row["seq"]: (row["account_no"], row["qty"])
        for row in conn.execute(
            "SELECT seq, account_no, qty FROM orders WHERE scenario_id = ? ORDER BY seq",
            (scenario_id,),
        )
    }


def account_qty(conn, scenario_id):
    return {
        row["account_no"]: row["qty"]
        for row in conn.execute(
            "SELECT account_no, qty FROM accounts WHERE scenario_id = ?",
            (scenario_id,),
        )
    }


def index_names(conn):
    return {
        row[0]
        for row in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")
    }


def big_payload(n_orders=30_000):
    """3 万张挂单的演练：缩单只落在 1001 一户，其余挂单必须被索引跳过。

    1001 持有 n+100 手持仓与 n+1 张挂单（每张 1 手），减 100 手后超额 1 张，
    只需缩它最新的那一张；1002 的 n-1 张挂单与 1003 的挂单完全不触及。
    """
    accounts = [
        {"account_no": 1001, "side": "short", "qty": n_orders + 100, "open_price": 10500},
        {"account_no": 1002, "side": "short", "qty": n_orders, "open_price": 10500},
        {"account_no": 1003, "side": "long", "qty": 100, "open_price": 9800},
    ]
    orders = [{"account_no": 1001, "qty": 1} for _ in range(n_orders + 1)]
    orders += [{"account_no": 1002, "qty": 1} for _ in range(n_orders - 1)]
    orders.append({"account_no": 1003, "qty": 100})
    return accounts, orders


class CountingCursor:
    """游标包装器：统计 orders 查询实际拉出的行数。

    本身就是迭代器（__iter__ 返回 self、__next__ 逐行计数），消费方在超额
    补满后 break 时不会触发额外预读——剩余行不计数，等价于 SQLite 未读出。
    """

    def __init__(self, cursor, counter):
        self._cursor = cursor
        self._counter = counter

    def __iter__(self):
        return self

    def __next__(self):
        row = next(self._cursor)
        self._counter._bump()
        return row

    def fetchone(self):
        row = self._cursor.fetchone()
        if row is not None:
            self._counter._bump()
        return row

    def fetchall(self):
        rows = self._cursor.fetchall()
        for _ in rows:
            self._counter._bump()
        return rows

    def fetchmany(self, size=1):
        rows = self._cursor.fetchmany(size)
        for _ in rows:
            self._counter._bump()
        return rows

    def close(self):
        self._cursor.close()

    def __getattr__(self, name):
        return getattr(self._cursor, name)


class CountingConnection:
    """连接包装器：统计经它拉取的 orders 表行数。

    sqlite3.Connection 的内置方法只读、不能直接打补丁，因此用包装对象代理。
    db 层只用到 execute/close 等少数方法，其余属性透传。
    """

    def __init__(self, conn):
        object.__setattr__(self, "_conn", conn)
        object.__setattr__(self, "fetched_order_rows", 0)

    def execute(self, sql, parameters=()):
        conn = object.__getattribute__(self, "_conn")
        cursor = conn.execute(sql, parameters)
        # 只统计挂单明细行的读取；SUM(...) 聚合查询返回的是按户汇总行，
        # 不对应任何具体挂单，不计入“挂单读取量”。
        if " FROM orders" in sql and "SELECT" in sql.upper() and "SUM(" not in sql.upper():
            return CountingCursor(cursor, self)
        return cursor

    def _bump(self):
        object.__setattr__(
            self,
            "fetched_order_rows",
            object.__getattribute__(self, "fetched_order_rows") + 1,
        )

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_conn"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_conn"), name, value)


# ---------- 挂单读取量：只缩一张 ----------


def test_shrink_one_order_reads_only_target_rows(tmp_path):
    database = str(tmp_path / "big.sqlite3")
    application = make_app(database)
    n_orders = 30_000
    with application.test_client() as client:
        scenario_id = create_scenario(client, *big_payload(n_orders))

    body = {
        "order_no": "LQ-1",
        "direction": "long",
        "lots": 100,
        "mark_price": 10400,
        "bankruptcy_price": 9600,
    }

    conn = CountingConnection(db.connect(database))
    try:
        receipt, replayed = db.process_liquidation(conn, scenario_id, body)
        fetched = conn.fetched_order_rows
    finally:
        conn.close()

    assert replayed is False
    assert receipt["status"] == engine.FILLED
    # 1001 减后 n_orders 手，挂单合计 n_orders+1 -> 超额 1，只缩其最新 1 张。
    assert len(receipt["order_changes"]) == 1
    change = receipt["order_changes"][0]
    assert change["account_no"] == 1001
    assert change["qty_before"] == 1
    assert change["qty_after"] == 0
    assert change["action"] == "cancelled"
    # 实际拉取的挂单行只有被缩的那 1 张；SUM 聚合走覆盖索引、不产生行级读取。
    assert fetched == 1


def test_old_path_would_have_read_every_order(tmp_path):
    """对照基线：旧实现全量加载挂单时，同一场演练要读全部 30002 行。"""
    database = str(tmp_path / "big-old.sqlite3")
    application = make_app(database)
    n_orders = 30_000
    with application.test_client() as client:
        scenario_id = create_scenario(client, *big_payload(n_orders))
        request = LiquidationRequest("LQ-1", "long", 100, 10400, 9600)

    conn = CountingConnection(db.connect(database))
    try:
        # 旧实现的等价动作：把整场演练的挂单全部读入内存再做纯计算。
        rows = conn.execute(
            "SELECT seq, account_no, side, qty FROM orders "
            "WHERE scenario_id = ? ORDER BY seq",
            (scenario_id,),
        ).fetchall()
        orders = [
            ReduceOrder(r["seq"], r["account_no"], r["side"], r["qty"]) for r in rows
        ]
        accounts = [
            engine.Account(
                account_no=r["account_no"],
                side=r["side"],
                qty=r["qty"],
                open_price=r["open_price"],
            )
            for r in conn.execute(
                "SELECT account_no, side, qty, open_price FROM accounts "
                "WHERE scenario_id = ? ORDER BY account_no",
                (scenario_id,),
            )
        ]
        plan = plan_liquidation(accounts, orders, request)
        fetched = conn.fetched_order_rows
    finally:
        conn.close()

    assert fetched == 2 * n_orders + 1
    assert len(plan["order_changes"]) == 1
    assert plan["order_changes"][0]["action"] == "cancelled"


def test_queries_use_covering_index(tmp_path):
    database = str(tmp_path / "big-plan.sqlite3")
    application = make_app(database)
    with application.test_client() as client:
        scenario_id = create_scenario(client, *big_payload(1_000))

    conn = db.connect(database)
    try:
        plans = conn.execute(
            "EXPLAIN QUERY PLAN "
            "SELECT account_no, SUM(qty) FROM orders "
            "WHERE scenario_id = ? GROUP BY account_no",
            (scenario_id,),
        ).fetchall()
        detail = " ".join(row[-1] for row in plans)
        assert "idx_orders_scenario_account_seq" in detail
        assert "SCAN orders" not in detail

        plans = conn.execute(
            "EXPLAIN QUERY PLAN "
            "SELECT seq, account_no, side, qty FROM orders "
            "WHERE scenario_id = ? AND account_no = ? ORDER BY seq DESC",
            (scenario_id, 1001),
        ).fetchall()
        detail = " ".join(row[-1] for row in plans)
        assert "idx_orders_scenario_account_seq" in detail
    finally:
        conn.close()


# ---------- 与纯引擎对拍：新事务路径结果等价 ----------


def test_db_path_matches_pure_engine_random(tmp_path):
    import random

    rng = random.Random(20261130)
    database = str(tmp_path / "equiv.sqlite3")
    application = make_app(database)
    with application.test_client() as client:
        for round_no in range(40):
            account_nos = rng.sample(range(1, 30), rng.randint(1, 5))
            accounts = [
                {
                    "account_no": no,
                    "side": rng.choice(engine.SIDES),
                    "qty": rng.randint(1, 12),
                    "open_price": rng.randint(80, 120),
                }
                for no in account_nos
            ]
            orders = []
            for account in accounts:
                remaining = account["qty"]
                for _ in range(rng.randint(0, 3)):
                    if remaining <= 0:
                        break
                    qty = rng.randint(1, remaining)
                    orders.append({"account_no": account["account_no"], "qty": qty})
                    remaining -= qty
            scenario_id = create_scenario(
                client, accounts, orders, symbol=f"ROUND-{round_no}"
            )
            side_by_no = {a["account_no"]: a["side"] for a in accounts}

            request = LiquidationRequest(
                f"LQ-{round_no}",
                rng.choice(engine.SIDES),
                rng.randint(1, 20),
                rng.randint(90, 110),
                rng.randint(80, 130),
            )

            conn = db.connect(database)
            try:
                receipt, _ = db.process_liquidation(
                    conn, scenario_id, request.as_payload()
                )
            finally:
                conn.close()

            engine_accounts = [engine.Account(**a) for a in accounts]
            engine_orders = [
                ReduceOrder(
                    seq=i + 1,
                    account_no=o["account_no"],
                    side=side_by_no[o["account_no"]],
                    qty=o["qty"],
                )
                for i, o in enumerate(orders)
            ]
            expected = plan_liquidation(engine_accounts, engine_orders, request)
            assert receipt["status"] == expected["status"]
            assert receipt["reductions"] == expected["reductions"]
            assert receipt["order_changes"] == expected["order_changes"]
            assert receipt["total_pnl"] == expected["total_pnl"]


# ---------- 连续两次缩同一张单 ----------


def shrink_body(order_no, lots):
    return {
        "order_no": order_no,
        "direction": "long",
        "lots": lots,
        "mark_price": 10400,
        "bankruptcy_price": 9600,
    }


def test_two_consecutive_liquidations_shrink_same_order(tmp_path):
    database = str(tmp_path / "chain.sqlite3")
    application = make_app(database)
    accounts = [
        {"account_no": 1001, "side": "short", "qty": 100, "open_price": 10500},
    ]
    # 1001 只有一张 100 手挂单；仓位每减 10 手，挂单就从同一张最新单缩 10 手。
    orders = [{"account_no": 1001, "qty": 100}]
    with application.test_client() as client:
        scenario_id = create_scenario(client, accounts, orders)

        r1 = liquidate(client, scenario_id, shrink_body("LQ-1", 10)).get_json()
        assert r1["order_changes"] == [
            {
                "seq": 1,
                "account_no": 1001,
                "side": "short",
                "qty_before": 100,
                "qty_after": 90,
                "action": "reduced",
            }
        ]

        # 下一笔按扣减后的挂单余量（90）与账面仓位（90）继续办理。
        r2 = liquidate(client, scenario_id, shrink_body("LQ-2", 10)).get_json()
        assert r2["order_changes"] == [
            {
                "seq": 1,
                "account_no": 1001,
                "side": "short",
                "qty_before": 90,
                "qty_after": 80,
                "action": "reduced",
            }
        ]

    conn = db.connect(database)
    try:
        assert order_rows(conn, scenario_id) == {1: (1001, 80)}
        assert account_qty(conn, scenario_id) == {1001: 80}
        assert (
            conn.execute(
                "SELECT COUNT(*) AS n FROM receipts WHERE scenario_id = ?",
                (scenario_id,),
            ).fetchone()["n"]
            == 2
        )
    finally:
        conn.close()


def test_repeated_shrink_until_order_cancelled(tmp_path):
    """连续缩到归零：最后一笔把同一张单撤销。"""
    database = str(tmp_path / "chain2.sqlite3")
    application = make_app(database)
    accounts = [{"account_no": 7, "side": "short", "qty": 20, "open_price": 10500}]
    orders = [{"account_no": 7, "qty": 20}]
    with application.test_client() as client:
        scenario_id = create_scenario(client, accounts, orders)
        last = None
        for idx in (1, 2):
            response = liquidate(client, scenario_id, shrink_body(f"LQ-{idx}", 10))
            assert response.status_code == 200
            last = response.get_json()
        assert last["order_changes"][0]["qty_before"] == 10
        assert last["order_changes"][0]["qty_after"] == 0
        assert last["order_changes"][0]["action"] == "cancelled"

    conn = db.connect(database)
    try:
        assert order_rows(conn, scenario_id) == {}
        assert account_qty(conn, scenario_id) == {7: 0}
    finally:
        conn.close()


# ---------- 入账中途失败后重试：结果与一次办成相同 ----------


def test_retry_after_mid_flight_failure_is_equivalent(tmp_path):
    database = str(tmp_path / "retry.sqlite3")
    application = make_app(database)
    accounts = [
        {"account_no": 1001, "side": "short", "qty": 100, "open_price": 10500},
        {"account_no": 1002, "side": "short", "qty": 80, "open_price": 10500},
    ]
    orders = [
        {"account_no": 1001, "qty": 60},
        {"account_no": 1002, "qty": 80},
    ]
    body = shrink_body("LQ-RETRY", 50)
    with application.test_client() as client:
        scenario_id = create_scenario(client, accounts, orders)
        snapshot_before = client.get(f"/api/scenarios/{scenario_id}").get_json()

    # 触发器让 1002 的挂单更新在写入阶段失败：1001 的仓位已先行写入，
    # 事务必须整体回滚。
    setup = db.connect(database)
    setup.execute(
        """
        CREATE TRIGGER fail_order_update
        BEFORE UPDATE OF qty ON orders
        WHEN NEW.account_no = 1002
        BEGIN
            SELECT RAISE(ABORT, 'boom mid-flight');
        END
        """
    )
    setup.commit()
    setup.close()

    failing = db.connect(database)
    # RAISE(ABORT) 在 Python 绑定里表现为 IntegrityError（均属 sqlite3 错误，
    # 应用统一按可重试的数据库错误处理）。
    with pytest.raises(sqlite3.DatabaseError, match="boom mid-flight"):
        db.process_liquidation(failing, scenario_id, body)
    failing.close()

    # 失败后账面、挂单、回执全部保持原样。
    with application.test_client() as client:
        after_failure = client.get(f"/api/scenarios/{scenario_id}").get_json()
    assert after_failure["accounts"] == snapshot_before["accounts"]
    assert after_failure["orders"] == snapshot_before["orders"]
    assert after_failure["receipts"] == []

    # 撤掉触发器后用同一请求重试：应与从未失败、一次办成完全相同。
    setup = db.connect(database)
    setup.execute("DROP TRIGGER fail_order_update")
    setup.commit()
    setup.close()

    retry_conn = db.connect(database)
    try:
        receipt, replayed = db.process_liquidation(retry_conn, scenario_id, body)
    finally:
        retry_conn.close()
    assert replayed is False  # 首份回执在失败事务里并未落库

    expected = plan_liquidation(
        [engine.Account(**a) for a in accounts],
        [ReduceOrder(1, 1001, "short", 60), ReduceOrder(2, 1002, "short", 80)],
        engine.normalize_liquidation(body),
    )
    assert receipt["reductions"] == expected["reductions"]
    assert receipt["order_changes"] == expected["order_changes"]

    check = db.connect(database)
    try:
        # 同浮盈逐手并列、按编号优先的真实贪心结果：1001 减 35、1002 减 15。
        assert account_qty(check, scenario_id) == {1001: 65, 1002: 65}
        # 1001 减后 65 仍覆盖挂单 60，不动；1002 减后 65、挂单 80 -> seq 2 缩到 65。
        assert order_rows(check, scenario_id) == {1: (1001, 60), 2: (1002, 65)}
        assert (
            check.execute(
                "SELECT COUNT(*) AS n FROM receipts WHERE scenario_id = ?",
                (scenario_id,),
            ).fetchone()["n"]
            == 1
        )
    finally:
        check.close()


# ---------- 旧 SQLite 库升级后续办 ----------

LEGACY_SCHEMA = """
CREATE TABLE scenarios (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE accounts (
    scenario_id INTEGER NOT NULL REFERENCES scenarios(id) ON DELETE CASCADE,
    account_no INTEGER NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('long', 'short')),
    qty INTEGER NOT NULL CHECK (qty >= 0),
    open_price INTEGER NOT NULL CHECK (open_price >= 0),
    PRIMARY KEY (scenario_id, account_no)
);
CREATE TABLE orders (
    scenario_id INTEGER NOT NULL REFERENCES scenarios(id) ON DELETE CASCADE,
    seq INTEGER NOT NULL,
    account_no INTEGER NOT NULL,
    side TEXT NOT NULL CHECK (side IN ('long', 'short')),
    qty INTEGER NOT NULL CHECK (qty > 0),
    PRIMARY KEY (scenario_id, seq),
    FOREIGN KEY (scenario_id, account_no)
        REFERENCES accounts(scenario_id, account_no) ON DELETE CASCADE
);
CREATE TABLE receipts (
    scenario_id INTEGER NOT NULL REFERENCES scenarios(id) ON DELETE CASCADE,
    order_no TEXT NOT NULL,
    receipt_no INTEGER NOT NULL,
    request_hash TEXT NOT NULL,
    request_json TEXT NOT NULL,
    response_json TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY (scenario_id, order_no),
    UNIQUE (scenario_id, receipt_no)
);
"""


def build_legacy_database(path, symbol, accounts, orders):
    """按历史 schema（无覆盖索引、user_version=0）手工建库并写入一场演练。"""
    conn = sqlite3.connect(path)
    try:
        conn.executescript(LEGACY_SCHEMA)
        conn.execute(
            "INSERT INTO scenarios (symbol, created_at) VALUES (?, ?)",
            (symbol, "2026-11-29T00:00:00+00:00"),
        )
        conn.executemany(
            "INSERT INTO accounts (scenario_id, account_no, side, qty, open_price) "
            "VALUES (1, ?, ?, ?, ?)",
            [
                (a["account_no"], a["side"], a["qty"], a["open_price"])
                for a in accounts
            ],
        )
        side_by_no = {a["account_no"]: a["side"] for a in accounts}
        conn.executemany(
            "INSERT INTO orders (scenario_id, seq, account_no, side, qty) "
            "VALUES (1, ?, ?, ?, ?)",
            [
                (i + 1, o["account_no"], side_by_no[o["account_no"]], o["qty"])
                for i, o in enumerate(orders)
            ],
        )
        conn.commit()
    finally:
        conn.close()


def test_legacy_database_upgrades_and_continues(tmp_path):
    path = str(tmp_path / "legacy.sqlite3")
    accounts = [
        {"account_no": 1001, "side": "short", "qty": 100, "open_price": 10500},
        {"account_no": 1002, "side": "short", "qty": 80, "open_price": 10500},
    ]
    orders = [
        {"account_no": 1001, "qty": 60},
        {"account_no": 1002, "qty": 80},
    ]
    first_body = shrink_body("LQ-OLD", 20)

    build_legacy_database(path, "LEGACY", accounts, orders)
    raw = sqlite3.connect(path)
    try:
        assert "idx_orders_scenario_account_seq" not in index_names(raw)
        assert raw.execute("PRAGMA user_version").fetchone()[0] == 0
    finally:
        raw.close()

    # 首次启动应用即触发迁移并办理第一笔。
    app = make_app(path)
    with app.test_client() as client:
        first = liquidate(client, 1, first_body)
        assert first.status_code == 200
        first_receipt = first.get_json()

    upgraded = sqlite3.connect(path)
    try:
        assert upgraded.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION
        assert "idx_orders_scenario_account_seq" in index_names(upgraded)
    finally:
        upgraded.close()

    # 重启后按账面余量续办，旧回执仍可幂等重放。
    restarted = make_app(path)
    with restarted.test_client() as client:
        replay = liquidate(client, 1, first_body)
        assert replay.status_code == 200
        assert replay.headers.get("X-Idempotent-Replay") == "true"
        assert replay.get_json() == first_receipt

        second = liquidate(client, 1, shrink_body("LQ-NEW", 30))
        assert second.status_code == 200
        assert second.get_json()["status"] == engine.FILLED

        current = client.get("/api/scenarios/1").get_json()

    positions = {r["account_no"]: r["qty"] for r in current["accounts"]}
    # 第一笔 20 手：两户同浮盈，按编号全落 1001 -> 80/80；第二笔 30 手在 80/80
    # 上逐手并列 -> 1001 减 15、1002 减 15。最终两户各剩 65。
    assert positions == {1001: 65, 1002: 65}
    # 第一笔后 1001 仓位 80 覆盖挂单 60；1002 仓位 80 与挂单 80 持平，均不缩。
    # 第二笔后两户各 65：1001 挂单 60 仍被覆盖；1002 挂单 80 -> seq 2 缩到 65。
    live_orders = {r["seq"]: r["qty"] for r in current["orders"]}
    assert live_orders == {1: 60, 2: 65}
    assert len(current["receipts"]) == 2


def test_init_db_is_idempotent(tmp_path):
    path = str(tmp_path / "idem.sqlite3")
    db.init_db(path)
    db.init_db(path)
    conn = sqlite3.connect(path)
    try:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == db.SCHEMA_VERSION
    finally:
        conn.close()
