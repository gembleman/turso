use std::sync::Arc;

use crate::assertions::{AssertQueryPlan, PlanDetails};
use crate::common::{limbo_exec_rows, sqlite_exec_rows, TempDatabase};
use asserting::prelude::*;

/// Return the rows of `EXPLAIN QUERY PLAN`.
fn explain(
    connection: &Arc<turso_core::Connection>,
    sql: &str,
) -> Vec<Vec<rusqlite::types::Value>> {
    limbo_exec_rows(connection, &format!("EXPLAIN QUERY PLAN {sql}"))
}

/// Compute the same average once per key, not once per outer row.
#[test]
fn correlated_average_uses_one_grouped_table() -> anyhow::Result<()> {
    let database =
        TempDatabase::new_with_rusqlite("CREATE TABLE outer_rows(id INT, key1 INT, amount INT)");
    let connection = database.connect_limbo();
    connection.execute("CREATE TABLE inner_rows(key1 INT, amount INT)")?;

    let details = explain(
        &connection,
        "SELECT id FROM outer_rows o
         WHERE amount < (
             SELECT 0.2 * avg(i.amount)
             FROM inner_rows i
             WHERE i.key1 = o.key1
         )",
    );

    assert_that!(details)
        .has_step_containing("scalar_subquery")
        .has_step_containing("GROUP BY")
        .has_no_step_containing("CORRELATED");
    Ok(())
}

/// Keep one index search when the outer query reads one row.
#[test]
fn indexed_average_for_one_outer_row_stays_a_subquery() -> anyhow::Result<()> {
    let database = TempDatabase::new_with_rusqlite(
        "CREATE TABLE outer_rows(id INTEGER PRIMARY KEY, amount INT)",
    );
    let connection = database.connect_limbo();
    connection.execute("CREATE TABLE inner_rows(key1 INT, amount INT)")?;
    connection.execute("CREATE INDEX inner_rows_key1 ON inner_rows(key1)")?;

    let details = explain(
        &connection,
        "SELECT id FROM outer_rows o
         WHERE o.id = 1
           AND amount < (
               SELECT avg(i.amount)
               FROM inner_rows i
               WHERE i.key1 = o.id
           )",
    );

    assert_that!(details)
        .has_step_containing("CORRELATED")
        .has_step_containing("inner_rows_key1 (key1=?)");
    Ok(())
}

/// Keep the index search when the search uses a unique key of the outer
/// table. All calls together then read each inner row at most one time, while
/// group-first reads every inner row to build its grouped table.
#[test]
fn indexed_count_per_unique_outer_key_stays_a_subquery() -> anyhow::Result<()> {
    let database = TempDatabase::new_with_rusqlite(
        "CREATE TABLE outer_rows(id INTEGER PRIMARY KEY, code INT UNIQUE)",
    );
    let connection = database.connect_limbo();
    connection.execute("CREATE TABLE inner_rows(outer_id INT, code INT)")?;
    connection.execute("CREATE INDEX inner_rows_outer_id ON inner_rows(outer_id)")?;
    connection.execute("CREATE INDEX inner_rows_code ON inner_rows(code)")?;

    let unique_key_queries = [
        (
            "SELECT id FROM outer_rows o
             WHERE id % 100 = 0
               AND (SELECT count(*) FROM inner_rows i WHERE i.outer_id = o.id) >= 3",
            "inner_rows_outer_id (outer_id=?)",
        ),
        (
            "SELECT (SELECT count(*) FROM inner_rows i WHERE i.code = o.code)
             FROM outer_rows o",
            "inner_rows_code (code=?)",
        ),
    ];
    for (query, search) in unique_key_queries {
        assert_that!(explain(&connection, query))
            .named(format!("query plan of {query}"))
            .has_step_containing("CORRELATED")
            .has_step_containing(search)
            .has_no_step_containing("scalar_subquery");
    }
    Ok(())
}

/// The cost comparison still decides when the correlated form can read more
/// rows than group-first, or when statistics give the comparison real input.
#[test]
fn cost_comparison_decides_outside_the_unique_key_case() -> anyhow::Result<()> {
    let database = TempDatabase::new_with_rusqlite(
        "CREATE TABLE outer_rows(
             id INTEGER PRIMARY KEY, code TEXT COLLATE NOCASE, a INT, b INT, k INT, g INT,
             UNIQUE(a, b))",
    );
    let connection = database.connect_limbo();
    for sql in [
        "CREATE UNIQUE INDEX outer_rows_code_binary ON outer_rows(code COLLATE BINARY)",
        "CREATE UNIQUE INDEX outer_rows_k ON outer_rows(k) WHERE k > 0",
        "CREATE TABLE inner_rows(outer_id INT, code TEXT COLLATE NOCASE, a INT, k INT, status INT)",
        "CREATE INDEX inner_rows_outer_id ON inner_rows(outer_id)",
        "CREATE INDEX inner_rows_code ON inner_rows(code)",
        "CREATE INDEX inner_rows_a ON inner_rows(a)",
        "CREATE INDEX inner_rows_k ON inner_rows(k)",
        "CREATE TABLE analyzed_inner(outer_id INT)",
        "CREATE INDEX analyzed_inner_outer_id ON analyzed_inner(outer_id)",
        "INSERT INTO analyzed_inner VALUES (1), (2), (3)",
        "ANALYZE analyzed_inner",
        "CREATE TABLE groups(g INT)",
    ] {
        connection.execute(sql)?;
    }

    let count_in_where = |inner: &str, link: &str| {
        format!(
            "SELECT id FROM outer_rows o
             WHERE id % 100 = 0 AND (SELECT count(*) FROM {inner} i WHERE {link}) >= 3"
        )
    };
    let queries = [
        // The unique index uses BINARY, but the search uses NOCASE, so 'a'
        // and 'A' search for the same rows.
        count_in_where("inner_rows", "i.code = o.code"),
        // `a` alone is not unique.
        count_in_where("inner_rows", "i.a = o.a"),
        // A partial index is unique only for some rows.
        count_in_where("inner_rows", "i.k = o.k"),
        // The search does not use `status = 7`, but group-first can.
        count_in_where("inner_rows", "i.outer_id = o.id AND i.status = 7"),
        // ANALYZE stored a row count for the inner table.
        count_in_where("analyzed_inner", "i.outer_id = o.id"),
        // The middle query runs once for each row of `groups`.
        "SELECT (SELECT count(*) FROM outer_rows o
                 WHERE o.g = x.g
                   AND (SELECT count(*) FROM inner_rows i WHERE i.outer_id = o.id) >= 3)
         FROM groups x"
            .to_string(),
    ];
    for query in queries {
        assert_that!(explain(&connection, &query))
            .named(format!("query plan of {query}"))
            .has_step_containing("scalar_subquery");
    }
    Ok(())
}

/// Keep the index search when each key is asked for at most once: a rowid
/// range or a rowid lookup that drives lookups into other tables, with an inner
/// term on a column of the search key. Group-first would read the whole inner
/// table again for every range.
#[test]
fn lookups_of_a_driving_table_keep_the_subquery() -> anyhow::Result<()> {
    let database = TempDatabase::new_with_rusqlite(
        "CREATE TABLE editions(
             id INTEGER PRIMARY KEY, platform INT NOT NULL, product TEXT COLLATE NOCASE NOT NULL,
             book INT, UNIQUE(platform, product))",
    );
    let connection = database.connect_limbo();
    for sql in [
        "CREATE TABLE books(book INTEGER PRIMARY KEY, title TEXT)",
        "CREATE TABLE shelves(platform INT NOT NULL, product TEXT COLLATE NOCASE NOT NULL,
             shelf TEXT, PRIMARY KEY(platform, product, shelf))",
        "INSERT INTO books VALUES (10, 'ten'), (30, 'thirty')",
        "INSERT INTO editions VALUES (1, 1, 'A', 10), (2, 1, 'b', 20), (3, 4, 'C', NULL),
             (4, 2, 'A', 30), (5, 4, 'd', 10), (6, 1, 'none', NULL)",
        "INSERT INTO shelves VALUES (1, 'a', 'home'), (1, 'a', 'maniax'), (1, 'B', NULL),
             (4, 'c', 'tora'), (2, 'A', 'home'), (4, 'd', 'joshi'), (4, 'd', 'Tora'),
             (9, 'none', 'home')",
    ] {
        connection.execute(sql)?;
    }

    let lookup = |aggregate: &str| {
        format!(
            "(SELECT {aggregate} FROM shelves x WHERE x.platform = e.platform
              AND x.product = e.product AND x.platform IN (1, 4))"
        )
    };
    let select = format!(
        "SELECT e.id, b.title, {}, {}",
        lookup("max(x.shelf)"),
        lookup("count(*)")
    );
    let queries = [
        format!(
            "{select} FROM editions e LEFT JOIN books b ON b.book = e.book
             WHERE e.id >= 1 AND e.id < 100 ORDER BY e.id"
        ),
        format!(
            "{select} FROM editions e LEFT JOIN books b ON b.book = e.book
             WHERE e.id = 3"
        ),
        format!("{select} FROM editions e LEFT JOIN books b ON b.book = e.book ORDER BY e.id"),
        format!(
            "{select} FROM json_each('[4, 1, 4, 99]') j CROSS JOIN editions e ON e.id = j.value
             LEFT JOIN books b ON b.book = e.book"
        ),
        format!(
            "{select} FROM json_each('[4, 1, 99]') j CROSS JOIN editions e
             LEFT JOIN books b ON b.book = e.book WHERE j.value = e.id"
        ),
        format!(
            "{select} FROM json_each('[4, 1, 99]') j LEFT JOIN editions e ON e.id = j.value
             LEFT JOIN books b ON b.book = e.book"
        ),
        // A list that repeats a value asks for its key again.
        format!(
            "{select} FROM json_each('[4, 4, 4, 1, 1]') j CROSS JOIN editions e ON e.id = j.value
             LEFT JOIN books b ON b.book = e.book"
        ),
    ];
    let sqlite = rusqlite::Connection::open(&database.path)?;
    for query in queries {
        assert_that!(explain(&connection, &query))
            .named(format!("query plan of {query}"))
            .has_step_containing("CORRELATED")
            .has_step_containing("(platform=? AND product=?)")
            .has_no_step_containing("scalar_subquery");
        assert_eq!(
            limbo_exec_rows(&connection, &query),
            sqlite_exec_rows(&sqlite, &query),
            "{query}"
        );
    }
    Ok(())
}

/// Use the grouped table when the number of calls for one key has no limit from
/// the tables, or the subquery does not search by such a key. Each query here is
/// one that the cost estimate gives to the grouped table.
#[test]
fn calls_that_can_repeat_a_key_use_the_grouped_table() -> anyhow::Result<()> {
    let database = TempDatabase::new_with_rusqlite(
        "CREATE TABLE editions(
             id INTEGER PRIMARY KEY, platform INT NOT NULL, product TEXT COLLATE NOCASE NOT NULL,
             book INT, UNIQUE(platform, product))",
    );
    let connection = database.connect_limbo();
    for sql in [
        "CREATE TABLE books(book INTEGER PRIMARY KEY, title TEXT)",
        "CREATE TABLE shelves(platform INT NOT NULL, product TEXT COLLATE NOCASE NOT NULL,
             shelf TEXT, PRIMARY KEY(platform, product, shelf))",
        "CREATE TABLE raw(cat, v INT)",
        "CREATE INDEX raw_cat ON raw(cat)",
        "CREATE TABLE sales(book INT, v INT)",
        "CREATE INDEX sales_book ON sales(book)",
        "CREATE TABLE named(book INT, name TEXT, v INT)",
        "CREATE INDEX named_book_name ON named(book, (name || ''))",
        "CREATE TABLE left_rows(a INT, b INT)",
        "CREATE TABLE right_rows(id INTEGER PRIMARY KEY, b INT)",
        "CREATE TABLE paths(id INTEGER PRIMARY KEY, path TEXT UNIQUE)",
        "INSERT INTO paths VALUES (1, '$')",
        "INSERT INTO books VALUES (1, 'ten'), (4, 'forty')",
        "INSERT INTO editions VALUES (1, 1, 'A', 1), (2, 1, 'b', 4), (3, 4, 'C', NULL),
             (4, 2, 'A', 1), (5, 4, 'd', 5)",
        "INSERT INTO shelves VALUES (1, 'a', 'home'), (1, 'a', 'maniax'), (1, 'B', NULL),
             (4, 'c', 'tora'), (2, 'A', 'home')",
        "INSERT INTO raw VALUES (4, 1), (4, 2), (1, 3), ('4', 4)",
        "INSERT INTO sales VALUES (1, 1), (1, 2), (4, 3), (5, 4), (NULL, 5)",
        "INSERT INTO named VALUES (1, 'a', 1), (1, 'b', 2), (4, 'a', 3)",
        "INSERT INTO left_rows VALUES (1, 1), (4, 2), (5, NULL)",
        "INSERT INTO right_rows VALUES (1, 1), (4, 2), (5, 2)",
    ] {
        connection.execute(sql)?;
    }

    // Two subqueries with the same search.
    let pair = |table: &str, column: &str, terms: &str| {
        format!(
            "(SELECT max(x.{column}) FROM {table} x WHERE {terms}),
             (SELECT count(*) FROM {table} x WHERE {terms})"
        )
    };
    let shelf_terms = "x.platform = e.platform AND x.product = e.product AND x.platform IN (1, 4)";
    let list = "FROM json_each('[4, 1, 4, 99]') j";
    let lookups = "CROSS JOIN editions e ON e.id = j.value LEFT JOIN books b ON b.book = e.book";
    let queries = [
        // The key comes straight from the function.
        format!(
            "SELECT j.value, {} {list}",
            pair("raw", "v", "x.cat = j.value AND x.cat IN (1, 4)")
        ),
        // Many editions lead to one book.
        format!(
            "SELECT e.id, {} {list} {lookups}",
            pair("sales", "v", "x.book = b.book AND x.book IN (1, 4)")
        ),
        // Every row of the list leads to the same edition.
        format!(
            "SELECT j.value, {} {list} CROSS JOIN editions e ON e.id = 1",
            pair("shelves", "shelf", shelf_terms)
        ),
        // The term that reads the list is the ON term of another table.
        format!(
            "SELECT j.value, {} {list} CROSS JOIN editions e ON e.id = 1
             LEFT JOIN books b ON b.book = e.book AND e.id = j.value",
            pair("shelves", "shelf", shelf_terms)
        ),
        // A hidden column of a function holds its argument, which all rows share.
        format!(
            "SELECT p.id, {} FROM json_each('[4, 1]', '$') j CROSS JOIN paths p
             ON p.id = 1 AND p.path = j.root",
            pair("sales", "v", "x.book = p.id AND x.book IN (1, 4)")
        ),
        // The search is on a constant, and the outer column is only a filter.
        // One grouped table serves the two equal subqueries.
        format!(
            "SELECT {one}, {one} FROM editions e WHERE e.id = 2",
            one = "(SELECT max(x.v) FROM sales x WHERE x.book = 5 AND x.book = e.book)"
        ),
        // An unused term reads a column that is not in the search key.
        format!(
            "SELECT e.id, {} FROM editions e WHERE e.id >= 1 AND e.id < 100",
            pair(
                "shelves",
                "shelf",
                "x.platform = e.platform AND x.product = e.product AND x.shelf <> 'home'"
            )
        ),
        // An expression column of the search key is not the rowid.
        format!(
            "SELECT e.id, {} FROM editions e WHERE e.id >= 1 AND e.id < 100",
            pair(
                "named",
                "v",
                "x.book = e.id AND x.name || '' = 'a' AND x.rowid <> 0"
            )
        ),
        // Two tables read many rows: a row of `right_rows` comes back for each
        // matching row of `left_rows`.
        format!(
            "SELECT p.a, {} FROM left_rows p JOIN right_rows q ON p.b = q.b",
            pair("sales", "v", "x.book = q.id AND x.book IN (1, 4)")
        ),
    ];
    let sqlite = rusqlite::Connection::open(&database.path)?;
    for query in queries {
        assert_that!(explain(&connection, &query))
            .named(format!("query plan of {query}"))
            .has_step_containing("scalar_subquery");
        let mut turso_rows = limbo_exec_rows(&connection, &query);
        let mut sqlite_rows = sqlite_exec_rows(&sqlite, &query);
        // The queries set no order.
        turso_rows.sort_by_key(|row| format!("{row:?}"));
        sqlite_rows.sort_by_key(|row| format!("{row:?}"));
        assert_that!(sqlite_rows.len())
            .named(&query)
            .is_greater_than(0);
        assert_eq!(turso_rows, sqlite_rows, "{query}");
    }
    Ok(())
}

/// A one-table query that a custom index method reads has no table plan. Its
/// subqueries stay correlated.
#[cfg(all(feature = "fts", not(target_family = "wasm")))]
#[test]
fn index_method_read_keeps_the_subquery() -> anyhow::Result<()> {
    let database = TempDatabase::builder()
        .with_opts(turso_core::DatabaseOpts::new().with_index_method(true))
        .build();
    let connection = database.connect_limbo();
    for sql in [
        "CREATE TABLE docs(id INTEGER PRIMARY KEY, body TEXT)",
        "CREATE INDEX docs_fts ON docs USING fts(body)",
        "CREATE TABLE notes(doc INT, v INT)",
        "CREATE INDEX notes_doc ON notes(doc)",
        "INSERT INTO docs VALUES (1, 'hello'), (2, 'other')",
        "INSERT INTO notes VALUES (1, 5), (1, 7), (2, 9)",
    ] {
        connection.execute(sql)?;
    }
    let query = "SELECT d.id, (SELECT max(n.v) FROM notes n WHERE n.doc = d.id)
                 FROM docs d WHERE fts_match(d.body, 'hello')";

    assert_that!(explain(&connection, query))
        .has_step_containing("INDEX METHOD")
        .has_step_containing("CORRELATED")
        .has_no_step_containing("scalar_subquery");
    assert_eq!(
        limbo_exec_rows(&connection, query),
        vec![vec![
            rusqlite::types::Value::Integer(1),
            rusqlite::types::Value::Integer(7)
        ]]
    );
    Ok(())
}

/// Group-first still computes each key once when the outer query can ask for a
/// key many times.
#[test]
fn repeated_outer_keys_still_use_one_grouped_table() -> anyhow::Result<()> {
    let database = TempDatabase::new_with_rusqlite(
        "CREATE TABLE outer_rows(id INTEGER PRIMARY KEY, k INT, book INT)",
    );
    let connection = database.connect_limbo();
    for sql in [
        "CREATE TABLE books(book INTEGER PRIMARY KEY, title TEXT)",
        "CREATE TABLE tags(book INT, tag TEXT)",
        "CREATE INDEX tags_book ON tags(book)",
        "CREATE TABLE inner_rows(k INT, v INT)",
        "CREATE INDEX inner_rows_k ON inner_rows(k)",
        "INSERT INTO books VALUES (1, 'one'), (2, 'two')",
        "INSERT INTO outer_rows VALUES (1, 7, 1), (2, 7, 2), (3, 8, 3), (4, NULL, NULL)",
        "INSERT INTO tags VALUES (1, 'x'), (1, 'y'), (2, 'z')",
        "INSERT INTO inner_rows VALUES (7, 1), (7, 2), (NULL, 3), (1, 4)",
    ] {
        connection.execute(sql)?;
    }

    let queries = [
        // `k` repeats in the outer table.
        "SELECT o.id, b.title, (SELECT max(i.v) FROM inner_rows i WHERE i.k = o.k)
         FROM outer_rows o LEFT JOIN books b ON b.book = o.book ORDER BY o.id",
        // The join to `tags` repeats each outer row.
        "SELECT o.id, t.tag, (SELECT max(i.v) FROM inner_rows i WHERE i.k = o.id)
         FROM outer_rows o LEFT JOIN tags t ON t.book = o.book ORDER BY o.id, t.tag",
    ];
    let sqlite = rusqlite::Connection::open(&database.path)?;
    for query in queries {
        assert_that!(explain(&connection, query))
            .named(format!("query plan of {query}"))
            .has_step_containing("scalar_subquery")
            .has_no_step_containing("CORRELATED");
        assert_eq!(
            limbo_exec_rows(&connection, query),
            sqlite_exec_rows(&sqlite, query),
            "{query}"
        );
    }
    Ok(())
}

/// A TPC-H Q2 query should compute its minimum values once.
#[test]
fn minimum_over_a_join_becomes_a_joined_table() -> anyhow::Result<()> {
    let database = TempDatabase::new_with_rusqlite(
        "CREATE TABLE partsupp(partkey INT, suppkey INT, supplycost INT)",
    );
    let connection = database.connect_limbo();
    connection.execute("CREATE TABLE supplier(suppkey INT, region INT)")?;

    let details = explain(
        &connection,
        "SELECT ps.partkey, ps.suppkey
         FROM partsupp ps JOIN supplier s ON s.suppkey = ps.suppkey
         WHERE ps.supplycost = (
             SELECT min(ps2.supplycost)
             FROM partsupp ps2 JOIN supplier s2 ON s2.suppkey = ps2.suppkey
             WHERE ps2.partkey = ps.partkey AND s2.region = 1
         )",
    );

    assert_that!(details)
        .has_step_containing("scalar_subquery")
        .has_no_step_containing("CORRELATED");
    Ok(())
}

/// A grouped table can use a NULL outer value and a text order.
#[test]
fn grouped_table_can_use_null_and_text_order() -> anyhow::Result<()> {
    let database = TempDatabase::new_with_rusqlite("CREATE TABLE outer_rows(id INT, key1 INT)");
    let connection = database.connect_limbo();
    connection.execute("CREATE TABLE outer_key2(id INT, key2 INT)")?;
    connection.execute("CREATE TABLE inner_rows(key1 INT, key2 INT, amount INT)")?;
    connection.execute("CREATE TABLE nocase_outer(key1 TEXT COLLATE NOCASE)")?;
    connection.execute("CREATE TABLE nocase_inner(key1 TEXT COLLATE NOCASE, amount INT)")?;

    let queries = [
        "SELECT o.id, (SELECT count(*) FROM inner_rows i WHERE i.key2 = x.key2)
         FROM outer_rows o LEFT JOIN outer_key2 x ON x.id = o.id",
        "SELECT (SELECT avg(i.amount) FROM nocase_inner i WHERE o.key1 = i.key1)
         FROM nocase_outer o",
    ];

    for query in queries {
        assert_that!(explain(&connection, query))
            .named(format!("query plan of {query}"))
            .has_step_containing("scalar_subquery")
            .has_no_step_containing("CORRELATED");
    }
    Ok(())
}

/// A direct positive `IN` can use the inner table as a semi-join.
#[test]
fn correlated_in_uses_a_semi_join() -> anyhow::Result<()> {
    let database =
        TempDatabase::new_with_rusqlite("CREATE TABLE outer_rows(id INT, key1 INT, amount INT)");
    let connection = database.connect_limbo();
    connection.execute("CREATE TABLE inner_rows(key1 INT, amount INT)")?;

    let details = explain(
        &connection,
        "SELECT id FROM outer_rows o
         WHERE amount IN (
             SELECT i.amount FROM inner_rows i WHERE i.key1 = o.key1
         )",
    );

    assert_that!(details.plan_details())
        .named("query plan")
        .any_satisfies(|step| step.contains("inner_rows") && step.contains("key1=?"));
    assert_that!(details).has_no_step_containing("CORRELATED");
    Ok(())
}

/// An indexed `EXISTS` keeps the index search after it becomes a semi-join.
#[test]
fn indexed_correlated_exists_uses_a_semi_join() -> anyhow::Result<()> {
    let database =
        TempDatabase::new_with_rusqlite("CREATE TABLE outer_rows(id INTEGER PRIMARY KEY)");
    let connection = database.connect_limbo();
    connection.execute("CREATE TABLE inner_rows(outer_id INT, value INT)")?;
    connection.execute("CREATE INDEX inner_rows_outer_id ON inner_rows(outer_id)")?;

    let details = explain(
        &connection,
        "SELECT id FROM outer_rows o
         WHERE EXISTS (
             SELECT 1 FROM inner_rows i
             WHERE i.outer_id = o.id AND i.value > 10
         )",
    );

    assert_that!(details)
        .has_no_step_containing("CORRELATED")
        .has_step_containing("inner_rows_outer_id (outer_id=?)");
    Ok(())
}

/// A comparison of `count(*)` with 0 or 1 that only asks whether a row
/// matches becomes a semi-join or an anti-join that keeps the index search.
/// A SQLite CAST in the inner WHERE cannot fail, so it keeps the rewrite.
#[test]
fn count_comparison_uses_a_semi_or_anti_join() -> anyhow::Result<()> {
    let database =
        TempDatabase::new_with_rusqlite("CREATE TABLE outer_rows(id INTEGER PRIMARY KEY)");
    let connection = database.connect_limbo();
    connection.execute("CREATE TABLE inner_rows(outer_id INT, value INT)")?;
    connection.execute("CREATE INDEX inner_rows_outer_id ON inner_rows(outer_id)")?;

    let count = "(SELECT count(*) FROM inner_rows i WHERE i.outer_id = o.id)";
    let count_with_cast = "(SELECT count(*) FROM inner_rows i
                            WHERE i.outer_id = o.id AND CAST(i.value AS INTEGER) > 2)";
    for test in [
        format!("{count} > 0"),
        format!("1 <= {count}"),
        format!("0 < {count}"),
        format!("{count} = 0"),
        format!("{count} <= 0"),
        format!("{count_with_cast} > 0"),
    ] {
        let query = format!("SELECT id FROM outer_rows o WHERE id % 100 = 0 AND {test}");
        assert_that!(explain(&connection, &query))
            .named(format!("query plan of {query}"))
            .has_no_step_containing("CORRELATED")
            .has_no_step_containing("scalar_subquery")
            // Join-first, the fallback, reads the inner table with a LEFT JOIN.
            .has_no_step_containing("LEFT-JOIN")
            .has_step_containing("inner_rows_outer_id (outer_id=?)");
    }
    Ok(())
}

/// Cases that the rewrite does not support must stay as subqueries.
#[test]
fn subqueries_that_cannot_be_rewritten_stay_correlated() -> anyhow::Result<()> {
    let database =
        TempDatabase::new_with_rusqlite("CREATE TABLE outer_rows(id INT, key1 INT, amount INT)");
    let connection = database.connect_limbo();
    connection.execute("CREATE TABLE inner_rows(key1 INT, amount INT)")?;
    connection.execute("CREATE TABLE outer_key2(id INT, key2 INT)")?;
    connection.execute("CREATE TABLE text_inner(key1 TEXT, amount INT)")?;
    connection.execute("CREATE TABLE nocase_outer(key1 TEXT COLLATE NOCASE)")?;
    connection.execute("CREATE TABLE binary_inner(key1 TEXT COLLATE BINARY, amount INT)")?;

    let queries = [
        "SELECT id FROM outer_rows o WHERE amount <
         (SELECT avg(i.amount) FROM inner_rows i WHERE i.key1 < o.key1)",
        "SELECT id FROM outer_rows o WHERE amount =
         (SELECT max(i.amount) FROM inner_rows i WHERE i.key1 IS o.key1)",
        "SELECT id FROM outer_rows o WHERE amount =
         (SELECT coalesce(sum(i.amount), 0) FROM inner_rows i WHERE i.key1 = o.key1)",
        "SELECT id FROM outer_rows o WHERE amount NOT IN
         (SELECT i.amount FROM inner_rows i WHERE i.key1 = o.key1)",
        "SELECT id FROM outer_rows o WHERE id = 1 OR amount IN
         (SELECT i.amount FROM inner_rows i WHERE i.key1 = o.key1)",
        "SELECT id FROM outer_rows o WHERE amount =
         (SELECT sum(i.amount) + random() FROM inner_rows i WHERE i.key1 = o.key1)",
        "SELECT id FROM outer_rows o WHERE random() IN
         (SELECT i.amount FROM inner_rows i WHERE i.key1 = o.key1)",
        "SELECT id FROM outer_rows o WHERE amount =
         (SELECT i.amount FROM inner_rows i WHERE i.key1 = o.key1)",
        "SELECT id FROM outer_rows o WHERE amount =
         (SELECT sum(i.amount) FROM inner_rows i WHERE i.key1 = o.key1 GROUP BY i.key1)",
        "SELECT o.id FROM outer_rows o LEFT JOIN outer_key2 x
         ON x.key2 = (SELECT min(i.amount) FROM inner_rows i WHERE i.key1 = o.key1)",
        "SELECT (SELECT sum(i.amount) FROM text_inner i WHERE i.key1 = o.key1)
         FROM outer_rows o",
        "SELECT (SELECT sum(i.amount) FROM binary_inner i WHERE o.key1 = i.key1)
         FROM nocase_outer o",
    ];

    for query in queries {
        assert_that!(explain(&connection, query))
            .named(format!("query plan of {query}"))
            .has_step_containing("CORRELATED");
    }
    Ok(())
}

/// NULL values and repeated keys must give the same rows as SQLite.
#[test]
fn one_value_and_in_results_match_sqlite_on_nulls_and_repeated_keys() -> anyhow::Result<()> {
    let database =
        TempDatabase::new_with_rusqlite("CREATE TABLE outer_rows(id INT, key1 INT, amount INT)");
    let connection = database.connect_limbo();
    connection.execute("CREATE TABLE inner_rows(key1 INT, amount INT)")?;
    connection
        .execute("INSERT INTO outer_rows VALUES (1,1,10),(2,1,11),(3,2,6),(4,3,9),(5,NULL,NULL)")?;
    connection
        .execute("INSERT INTO inner_rows VALUES (1,10),(1,10),(1,20),(2,6),(2,NULL),(NULL,NULL)")?;

    assert_that!(limbo_exec_rows(
        &connection,
        "SELECT id,
                coalesce((SELECT avg(i.amount) FROM inner_rows i WHERE i.key1 = o.key1), -1.0),
                (SELECT count(*) FROM inner_rows i WHERE i.key1 = o.key1)
         FROM outer_rows o ORDER BY id",
    ))
    .is_equal_to(vec![
        row![1, 40.0 / 3.0, 3],
        row![2, 40.0 / 3.0, 3],
        row![3, 6.0, 2],
        row![4, -1.0, 0],
        row![5, -1.0, 0],
    ]);

    assert_that!(limbo_exec_rows(
        &connection,
        "SELECT id FROM outer_rows o
         WHERE amount IN (SELECT i.amount FROM inner_rows i WHERE i.key1 = o.key1)
         ORDER BY id",
    ))
    .is_equal_to(vec![row![1], row![3]]);
    Ok(())
}
