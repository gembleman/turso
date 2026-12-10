use crate::assertions::{AssertColumn, Cell};
use crate::common::{limbo_exec_rows, TempDatabase};
use asserting::prelude::*;
#[test]
fn large_indexed_in_list_uses_seek_loop() {
    let tmp_db = TempDatabase::new_empty();
    let conn = tmp_db.connect_limbo();

    limbo_exec_rows(
        &conn,
        "CREATE TABLE t(id INTEGER PRIMARY KEY, x INTEGER, v TEXT)",
    );
    limbo_exec_rows(&conn, "CREATE INDEX t_x ON t(x)");
    limbo_exec_rows(
        &conn,
        "INSERT INTO t
        SELECT value, value, 'v' || value
        FROM generate_series(1, 10000)",
    );
    limbo_exec_rows(&conn, "ANALYZE");

    let values = (1..=5000)
        .map(|i| i.to_string())
        .collect::<Vec<_>>()
        .join(",");
    let query = format!("SELECT count(*) FROM t WHERE x IN ({values})");

    assert_that!(limbo_exec_rows(
        &conn,
        &format!("EXPLAIN QUERY PLAN {query}")
    ))
    .described_as("expected IN-list to drive indexed seeks, not a residual scan")
    .column(3)
    .contains(Cell::from("SEARCH t USING COVERING INDEX t_x (x=?)"));
}

#[test]
fn indexed_in_list_after_equality_prefix_uses_seek_loop() {
    let tmp_db = TempDatabase::new_empty();
    let conn = tmp_db.connect_limbo();

    limbo_exec_rows(
        &conn,
        "CREATE TABLE t(id INTEGER PRIMARY KEY, source TEXT, item_id INTEGER, v TEXT)",
    );
    limbo_exec_rows(&conn, "CREATE INDEX t_source_item ON t(source, item_id)");
    limbo_exec_rows(
        &conn,
        "INSERT INTO t
        SELECT value, 'a', value, 'v' || value
        FROM generate_series(1, 20000)",
    );
    limbo_exec_rows(&conn, "ANALYZE");

    let values = (1..=500)
        .map(|i| (i * 7).to_string())
        .collect::<Vec<_>>()
        .join(",");
    let query = format!("SELECT count(*) FROM t WHERE source = 'a' AND item_id IN ({values})");

    assert_that!(limbo_exec_rows(
        &conn,
        &format!("EXPLAIN QUERY PLAN {query}")
    ))
    .described_as("expected the IN list to seek (source, item_id), not scan the source prefix")
    .column(3)
    .contains(Cell::from(
        "SEARCH t USING COVERING INDEX t_source_item (source=? AND item_id=?)",
    ));
    assert_that!(limbo_exec_rows(&conn, &query))
        .described_as("every listed item_id is stored once")
        .column(0)
        .contains(Cell::from(500));

    let subquery = "SELECT count(*) FROM t
        WHERE source = 'a'
        AND item_id IN (SELECT value * 7 FROM generate_series(1, 500))";
    assert_that!(limbo_exec_rows(
        &conn,
        &format!("EXPLAIN QUERY PLAN {subquery}")
    ))
    .described_as("expected the IN subquery to seek (source, item_id)")
    .column(3)
    .contains(Cell::from(
        "SEARCH t USING COVERING INDEX t_source_item (source=? AND item_id=?)",
    ));
    assert_that!(limbo_exec_rows(&conn, subquery))
        .column(0)
        .contains(Cell::from(500));
}

fn multi_column_in_db() -> (TempDatabase, std::sync::Arc<turso_core::Connection>) {
    let tmp_db = TempDatabase::new_empty();
    let conn = tmp_db.connect_limbo();
    limbo_exec_rows(
        &conn,
        "CREATE TABLE t(id INTEGER PRIMARY KEY, a INTEGER, b INTEGER, c INTEGER, v TEXT)",
    );
    limbo_exec_rows(&conn, "CREATE INDEX t_abc ON t(a, b, c)");
    limbo_exec_rows(
        &conn,
        "INSERT INTO t
        SELECT value, value % 10, (value / 10) % 200, value % 7, 'v' || value
        FROM generate_series(1, 20000)",
    );
    limbo_exec_rows(
        &conn,
        "INSERT INTO t VALUES
        (30001, NULL, 4, 1, 'n1'), (30002, 1, NULL, 1, 'n2'),
        (30003, NULL, NULL, 1, 'n3'), (30004, 1, 4, NULL, 'n4')",
    );
    limbo_exec_rows(&conn, "ANALYZE");
    (tmp_db, conn)
}

fn set_index_stats(conn: &std::sync::Arc<turso_core::Connection>, stat: &str) {
    limbo_exec_rows(conn, "DELETE FROM sqlite_stat1 WHERE idx = 't_abc'");
    limbo_exec_rows(
        conn,
        &format!("INSERT INTO sqlite_stat1 VALUES ('t', 't_abc', '{stat}')"),
    );
    limbo_exec_rows(conn, "CREATE TABLE IF NOT EXISTS other(x)");
    limbo_exec_rows(conn, "ANALYZE other");
}

fn plan_lines(conn: &std::sync::Arc<turso_core::Connection>, query: &str) -> Vec<String> {
    limbo_exec_rows(conn, &format!("EXPLAIN QUERY PLAN {query}"))
        .into_iter()
        .map(|row| format!("{:?}", row[3]))
        .collect()
}

fn assert_plan_has(conn: &std::sync::Arc<turso_core::Connection>, query: &str, constraint: &str) {
    let plan = plan_lines(conn, query);
    assert!(
        plan.iter().any(|line| line.contains(constraint)),
        "expected {constraint} in the plan of {query}, got {plan:?}"
    );
}

fn assert_same_as_scan(
    conn: &std::sync::Arc<turso_core::Connection>,
    select: &str,
    where_clause: &str,
    order_by: &str,
) -> usize {
    let seek = limbo_exec_rows(
        conn,
        &format!("SELECT {select} FROM t WHERE {where_clause} ORDER BY {order_by}"),
    );
    let scan = limbo_exec_rows(
        conn,
        &format!("SELECT {select} FROM t NOT INDEXED WHERE {where_clause} ORDER BY {order_by}"),
    );
    assert_eq!(seek, scan, "WHERE {where_clause}");
    seek.len()
}

#[test]
fn in_list_on_two_index_columns_seeks_both() {
    let (_db, conn) = multi_column_in_db();
    let where_clause = "a IN (1, 3, 5) AND b IN (4, 5, 6, 7, 100, 150, 199)";
    assert_plan_has(
        &conn,
        &format!("SELECT id FROM t WHERE {where_clause}"),
        "(a=? AND b=?)",
    );
    let rows = assert_same_as_scan(&conn, "id", where_clause, "id");
    assert!(rows > 0);
}

#[test]
fn equality_then_two_in_lists_seeks_all_three_columns() {
    let (_db, conn) = multi_column_in_db();
    set_index_stats(&conn, "20000 2000 1000 5");
    let where_clause = "a = 3 AND b IN (4, 5, 6, 7, 100) AND c IN (0, 1, 2, 3)";
    assert_plan_has(
        &conn,
        &format!("SELECT id FROM t WHERE {where_clause}"),
        "(a=? AND b=? AND c=?)",
    );
    assert_same_as_scan(&conn, "id", where_clause, "id");
}

#[test]
fn in_list_then_equality_then_in_list_seeks_all_three_columns() {
    let (_db, conn) = multi_column_in_db();
    set_index_stats(&conn, "20000 2000 1000 5");
    let where_clause = "a IN (1, 3, 5) AND b = 5 AND c IN (0, 1, 2, 3)";
    assert_plan_has(
        &conn,
        &format!("SELECT id FROM t WHERE {where_clause}"),
        "(a=? AND b=? AND c=?)",
    );
    assert_same_as_scan(&conn, "id", where_clause, "id");
}

#[test]
fn two_in_lists_with_order_by_keep_the_order() {
    let (_db, conn) = multi_column_in_db();
    let where_clause = "a IN (5, 1, 3) AND b IN (199, 4, 100, 5, 6, 7, 150)";
    for order_by in ["a, b, id", "b DESC, a, id", "id DESC", "c, a, b, id"] {
        let rows = assert_same_as_scan(&conn, "a, b, c, id", where_clause, order_by);
        assert!(rows > 0);
    }
}

#[test]
fn in_lists_with_nulls_and_duplicates_match_a_scan() {
    let (_db, conn) = multi_column_in_db();
    for where_clause in [
        "a IN (1, NULL, 1, 3) AND b IN (4, NULL, 4, 5, 4)",
        "a IN (NULL) AND b IN (4, 5)",
        "a IN (1, 3) AND b IN (NULL, NULL)",
        "a IN (1, 1, 1) AND b IN (4, 4, 4) AND c IN (1, 1, NULL)",
        "a = 1 AND b IN (4, NULL, 4) AND c IN (NULL, 1, 1)",
        "a IN (1, '1', 1.0) AND b IN (4, '4', 4.0)",
    ] {
        assert_same_as_scan(&conn, "id", where_clause, "id");
    }
    let rows = assert_same_as_scan(&conn, "id", "a IN (1, NULL, 1) AND b IN (4, NULL, 4)", "id");
    assert!(rows > 0, "the non-NULL values match rows");
}

#[test]
fn empty_in_list_on_one_of_two_columns_returns_nothing() {
    let (_db, conn) = multi_column_in_db();
    for where_clause in [
        "a IN () AND b IN (4, 5)",
        "a IN (1, 3) AND b IN ()",
        "a IN (SELECT 1 WHERE 0) AND b IN (4, 5)",
        "a IN (1, 3) AND b IN (SELECT 1 WHERE 0)",
    ] {
        let rows = assert_same_as_scan(&conn, "id", where_clause, "id");
        assert_eq!(rows, 0, "WHERE {where_clause}");
    }
}

#[test]
fn in_subqueries_on_two_index_columns_match_a_scan() {
    let (_db, conn) = multi_column_in_db();
    set_index_stats(&conn, "20000 10000 10 1");
    for statement in [
        "CREATE TABLE sa(x)",
        "INSERT INTO sa VALUES (1), (3), (5)",
        "CREATE TABLE sb(y)",
        "INSERT INTO sb SELECT value * 3 FROM generate_series(1, 60)",
        "ANALYZE sa",
        "ANALYZE sb",
    ] {
        limbo_exec_rows(&conn, statement);
    }
    let where_clause = "a IN (SELECT x FROM sa) AND b IN (SELECT y FROM sb)";
    assert_plan_has(
        &conn,
        &format!("SELECT id FROM t WHERE {where_clause}"),
        "(a=? AND b=?)",
    );
    let rows = assert_same_as_scan(&conn, "id", where_clause, "id");
    assert!(rows > 0);
}

#[test]
fn in_lists_on_two_columns_of_a_left_joined_table_match_a_scan() {
    let (_db, conn) = multi_column_in_db();
    limbo_exec_rows(&conn, "CREATE TABLE l(k INTEGER)");
    limbo_exec_rows(
        &conn,
        "INSERT INTO l VALUES (0), (1), (2), (3), (9), (NULL)",
    );
    for join in [
        "l LEFT JOIN t NOT INDEXED ON t.a IN (1, 2) AND t.b IN (3, 4, NULL) AND t.c = l.k",
        "l LEFT JOIN t NOT INDEXED ON t.a IN (1, 2) AND t.b IN (3, 4, NULL)",
        "l LEFT JOIN t NOT INDEXED ON t.c = l.k WHERE t.a IN (1, 2) AND t.b IN (3, 4)",
        "l LEFT JOIN t NOT INDEXED ON t.c = l.k WHERE t.a IN (1, 2) AND t.b IS NULL",
    ] {
        let scan = limbo_exec_rows(
            &conn,
            &format!("SELECT l.k, t.id FROM {join} ORDER BY l.k, t.id"),
        );
        let seek = limbo_exec_rows(
            &conn,
            &format!(
                "SELECT l.k, t.id FROM {} ORDER BY l.k, t.id",
                join.replace("NOT INDEXED ", "")
            ),
        );
        assert_eq!(seek, scan, "FROM {join}");
    }
    let unmatched = limbo_exec_rows(
        &conn,
        "SELECT count(*) FROM l LEFT JOIN t ON t.a IN (1, 2) AND t.b IN (3, 4) AND t.c = l.k + 100",
    );
    assert_that!(unmatched).column(0).contains(Cell::from(6));
}

#[test]
fn text_keys_seek_both_in_columns_of_a_unique_index() {
    let tmp_db = TempDatabase::new_empty();
    let conn = tmp_db.connect_limbo();
    limbo_exec_rows(
        &conn,
        "CREATE TABLE t(
            id INTEGER, a INTEGER NOT NULL, k TEXT NOT NULL,
            x TEXT, y TEXT,
            UNIQUE(a, k))",
    );
    limbo_exec_rows(
        &conn,
        "INSERT INTO t
        SELECT value, value % 7, 'k' || value, CASE WHEN value % 3 = 0 THEN '' ELSE 'u' || value END,
            't' || value
        FROM generate_series(1, 30000)",
    );
    limbo_exec_rows(&conn, "ANALYZE");

    let keys = (1..=60)
        .map(|i| format!("'k{}'", i * 97))
        .collect::<Vec<_>>()
        .join(",");
    let query = |table: &str| {
        format!(
            "SELECT a, k FROM {table}
            WHERE a IN (1, 2, 3) AND k IN ({keys})
            AND x IS NOT NULL AND x <> ''
            ORDER BY 1, 2"
        )
    };
    assert_plan_has(
        &conn,
        &query("t"),
        "SEARCH t USING INDEX sqlite_autoindex_t_1 (a=? AND k=?)",
    );
    let seek = limbo_exec_rows(&conn, &query("t"));
    let scan = limbo_exec_rows(&conn, &query("t NOT INDEXED"));
    assert_eq!(seek, scan);
    assert!(!seek.is_empty());
}
