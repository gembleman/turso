use crate::ast;
use crate::namespace::NamespaceId;
use crate::schema::ident::Ident;
use crate::schema::Index;
use crate::stats::{AnalyzeStats, IndexStat};
use crate::sync::Arc;
use crate::translate::expr::{walk_expr, WalkControl};
use crate::translate::optimizer::constraints::RangeConstraintRef;
use crate::translate::plan::JoinedTable;

use super::constraints::{Constraint, ConstraintOperator, EqConstraintRef};
use super::cost_params::CostModelParams;

/// A simple newtype wrapper over a f64 that represents the cost of an operation.
///
/// This is used to estimate the cost of scans, seeks, and joins.
#[derive(Debug, Clone, Copy, PartialEq, PartialOrd)]
pub struct Cost(pub f64);

/// Count the operations needed to check one `WHERE` expression.
pub(super) fn where_expr_steps(expr: &ast::Expr) -> usize {
    let mut steps = 0;
    walk_expr(expr, &mut |expr| {
        steps += where_node_steps(expr);
        Ok(WalkControl::Continue)
    })
    .expect("counting WHERE operations cannot fail");
    steps.max(1)
}

fn where_node_steps(expr: &ast::Expr) -> usize {
    match expr {
        ast::Expr::Between {
            lhs: _lhs,
            not: _not,
            start: _start,
            end: _end,
        } => 2,
        ast::Expr::InList {
            rhs,
            lhs: _lhs,
            not: _not,
        } => rhs.len().max(1),
        ast::Expr::Case {
            when_then_pairs,
            base: _base,
            else_expr: _else_expr,
        } => when_then_pairs.len().max(1),
        ast::Expr::Register { .. }
        | ast::Expr::Collate(..)
        | ast::Expr::DoublyQualified(..)
        | ast::Expr::Id(_)
        | ast::Expr::Column { .. }
        | ast::Expr::RowId { .. }
        | ast::Expr::Literal(_)
        | ast::Expr::Name(_)
        | ast::Expr::Parenthesized(_)
        | ast::Expr::Qualified(..)
        | ast::Expr::Parameter(_)
        | ast::Expr::Default => 0,
        _ => 1,
    }
}

impl std::ops::Add for Cost {
    type Output = Cost;

    fn add(self, other: Cost) -> Cost {
        Cost(self.0 + other.0)
    }
}

impl std::ops::Deref for Cost {
    type Target = f64;

    fn deref(&self) -> &f64 {
        &self.0
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IndexInfo {
    pub(super) unique: bool,
    pub(super) column_count: usize,
    /// Whether the index satisfies the query without table lookups.
    /// True for genuinely covering indexes and for multi-index branches
    /// that only harvest rowids into a RowSet.
    pub(super) covering: bool,
    /// Estimated rows per index leaf page, derived from the column count
    /// ratio between the index and its parent table.
    pub(super) rows_per_leaf_page: f64,
    /// Whether the index is built during the query (automatic index, materialized subquery).
    /// Without stats its row estimate keeps the per-constraint selectivity, not SQLite's
    /// default rows for a real index prefix.
    pub ephemeral: bool,
}

/// Estimate rows per index leaf page based on the index/table width ratio.
/// Narrower indexes have smaller entries, fitting more rows per page.
fn index_leaf_rows_per_page(
    index_column_count: usize,
    table_column_count: usize,
    has_rowid_alias: bool,
    rows_per_table_page: f64,
) -> f64 {
    // Table width: all columns + implicit rowid (unless one column IS the rowid alias).
    let table_width = table_column_count as f64 + if has_rowid_alias { 0.0 } else { 1.0 };
    // Index width: indexed columns + rowid suffix (always present).
    let index_width = index_column_count as f64 + 1.0;
    (rows_per_table_page * table_width / index_width).max(1.0)
}

/// Compute `rows_per_leaf_page` for an index on the given table.
pub(super) fn rows_per_leaf_page_for_index(
    index_column_count: usize,
    rhs_table: &JoinedTable,
    rows_per_table_page: f64,
) -> f64 {
    let table_column_count = rhs_table.columns().len();
    let has_rowid_alias = rhs_table
        .btree()
        .is_some_and(|bt| bt.get_rowid_alias_column().is_some());
    index_leaf_rows_per_page(
        index_column_count,
        table_column_count,
        has_rowid_alias,
        rows_per_table_page,
    )
}

/// Estimate IO and CPU cost for a full table scan.
///
/// # Arguments
/// * `base_row_count` - Total rows in the table
/// * `num_scans` - Number of times we scan the table (e.g., from outer loop in nested loop join)
/// * `params` - Cost model parameters
pub(super) fn estimate_scan_cost(
    base_row_count: f64,
    num_scans: f64,
    params: &CostModelParams,
) -> Cost {
    let table_pages = (base_row_count / params.rows_per_table_page).max(1.0);

    // First scan reads all pages; subsequent scans benefit from caching
    let io_cost = if num_scans <= 1.0 {
        table_pages
    } else {
        // First scan + discounted cost for subsequent scans
        table_pages + (num_scans - 1.0) * table_pages * params.cache_reuse_factor
    };

    // CPU cost for processing all rows on each scan
    let cpu_cost = num_scans * base_row_count * params.cpu_cost_per_row;

    Cost(io_cost + cpu_cost)
}

/// Estimate the work to add every row to a new in-memory index.
///
/// Each insert searches the part of the index that was already built. A
/// balanced index needs about log2(rows) comparisons per insert.
pub(super) fn estimate_ephemeral_index_build_cost(
    row_count: f64,
    params: &CostModelParams,
) -> Cost {
    let comparisons_per_row = row_count.max(2.0).log2();
    Cost(row_count * comparisons_per_row * params.cpu_cost_per_seek)
}

pub(super) fn estimate_sort_cpu_cost(row_count: f64, params: &CostModelParams) -> Cost {
    Cost(row_count * row_count.max(1.0).log2() * params.sort_cpu_per_row)
}

/// The share of the rows that a query with a row count unknown at plan time is
/// expected to take. PostgreSQL uses the same share in `preprocess_limit`.
const UNKNOWN_LIMIT_FRACTION: f64 = 0.1;

/// How many rows a LIMIT clause lets a query take.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum RowLimit {
    /// A count that is written as a literal.
    Rows(f64),
    /// A count that the planner cannot know, such as a bound parameter or an
    /// expression. The planner does not read bound values, because a prepared
    /// statement runs again with other values.
    Unknown,
}

impl RowLimit {
    /// The expected rows that the query takes out of `all_rows`.
    pub(super) fn rows_taken(self, all_rows: f64) -> f64 {
        match self {
            RowLimit::Rows(rows) => rows.min(all_rows),
            RowLimit::Unknown => all_rows * UNKNOWN_LIMIT_FRACTION,
        }
    }
}

/// Lower the cost of an ordered read that stops when it has the rows of `limit`.
///
/// A filter that the read does not consume drops rows after the read has paid
/// for them. The read passes `unconsumed_selectivity` of the rows, so it reads
/// about `rows taken / unconsumed_selectivity` rows before it stops, and never
/// more than `scanned_rows`. The cost never falls below one descent of the tree.
pub(super) fn estimate_limit_stopped_cost(
    cost: Cost,
    scanned_rows: f64,
    unconsumed_selectivity: f64,
    limit: RowLimit,
    tree_depth: f64,
) -> Cost {
    if scanned_rows <= 0.0 {
        return cost;
    }
    let selectivity = unconsumed_selectivity.max(f64::EPSILON);
    let rows_read = (limit.rows_taken(scanned_rows * selectivity) / selectivity).min(scanned_rows);
    let read_fraction = rows_read / scanned_rows;
    Cost((cost.0 * read_fraction).max(tree_depth.min(cost.0)))
}

/// Estimate how many B-tree levels an index search reads.
pub(super) fn estimate_btree_depth(row_count: f64, rows_per_page: f64) -> f64 {
    if row_count <= 1.0 {
        1.0
    } else {
        (row_count.ln() / rows_per_page.ln()).ceil().max(1.0)
    }
}

/// Estimate IO and CPU cost for index-based access.
///
/// This properly separates the number of B-tree seeks from the number of rows
/// returned per seek. A range scan does ONE seek followed by sequential leaf
/// page reads, not one seek per row.
///
/// The descent of the first seek reads `tree_depth` pages, and the last of them
/// is the first leaf page that has rows of the seek. A later seek reads the root
/// from the cache and the other `tree_depth - 1` pages again. The leaf pages
/// after the first one are extra, and later seeks find them in the cache.
///
/// A full index scan is a seek that returns every row, so it has the same
/// formula. Thus the cost never falls when the rows or the seeks grow, and a
/// seek of one row never costs more than a seek of several rows.
///
/// # Arguments
/// * `base_row_count` - Total rows in the table (for estimating tree depth and page counts)
/// * `tree_depth` - Number of B-tree pages read by the first search
/// * `index_info` - Index properties (covering, unique, etc.)
/// * `input_cardinality` - Number of searches, usually one per outer row
/// * `rows_per_seek` - Expected rows returned per seek (1 for point lookup, more for range)
/// * `params` - Cost model parameters
pub(super) fn estimate_index_cost(
    base_row_count: f64,
    tree_depth: f64,
    index_info: IndexInfo,
    input_cardinality: f64,
    rows_per_seek: f64,
    params: &CostModelParams,
) -> Cost {
    let extra_leaf_pages = (rows_per_seek / index_info.rows_per_leaf_page).max(1.0) - 1.0;
    let (seek_cost, leaf_scan_cost) = if input_cardinality <= 1.0 {
        (input_cardinality * tree_depth, extra_leaf_pages)
    } else {
        let later_seeks = input_cardinality - 1.0;
        let later_descent_cost = tree_depth - 1.0 + params.cache_reuse_factor;
        (
            tree_depth + later_seeks * later_descent_cost,
            extra_leaf_pages * (1.0 + later_seeks * params.cache_reuse_factor),
        )
    };

    // For non-covering indexes, we need to fetch from the table for each row.
    let table_lookup_cost = if index_info.covering {
        0.0
    } else {
        let table_pages_count = (base_row_count / params.rows_per_table_page).max(1.0);
        let selectivity = rows_per_seek / base_row_count.max(1.0);
        input_cardinality * selectivity * table_pages_count
    };

    let io_cost = seek_cost + leaf_scan_cost + table_lookup_cost;

    // CPU cost: key comparisons during seeks + row processing
    let total_rows = input_cardinality * rows_per_seek;
    let cpu_cost =
        input_cardinality * params.cpu_cost_per_seek + total_rows * params.cpu_cost_per_row;

    Cost((io_cost + cpu_cost - params.index_bonus).max(0.001))
}

fn is_unique_point_lookup(
    index_info: IndexInfo,
    usable_constraint_refs: &[RangeConstraintRef],
) -> bool {
    // Only plain `=` equalities count. An `IS` equality matches NULL keys, and
    // a UNIQUE index can store many NULL keys, so a key with an `IS` component
    // can return many rows. An IN seeks once for each value, so it can also
    // return many rows.
    let eq_count = usable_constraint_refs
        .iter()
        .take_while(|cref| {
            cref.eq
                .as_ref()
                .is_some_and(|eq| !eq.null_matching && eq.in_values.is_none())
        })
        .count();
    index_info.unique && eq_count >= index_info.column_count
}

/// Returns true when one index search can return at most one row.
///
/// A rowid search is unique when `index` is `None` and a plain `=` constrains the rowid.
/// A secondary-index search is unique only when `=` constrains every column of a unique index.
/// `IS` does not qualify because a unique index can contain many `NULL` values.
pub(super) fn index_access_is_unique_point_lookup(
    index: Option<&Index>,
    usable_constraint_refs: &[RangeConstraintRef],
) -> bool {
    let index_info = match index {
        Some(index) => IndexInfo {
            unique: index.unique,
            column_count: index.columns.len(),
            covering: false,
            rows_per_leaf_page: 0.0,
            ephemeral: index.ephemeral,
        },
        None => IndexInfo {
            unique: true,
            column_count: 1,
            covering: false,
            rows_per_leaf_page: 0.0,
            ephemeral: false,
        },
    };
    is_unique_point_lookup(index_info, usable_constraint_refs)
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum RowCountEstimate {
    HardcodedFallback(f64),
    AnalyzeStats(f64),
}

impl RowCountEstimate {
    /// Create a hardcoded fallback using the given params.
    pub(super) fn hardcoded_fallback(params: &CostModelParams) -> Self {
        RowCountEstimate::HardcodedFallback(params.rows_per_table_fallback)
    }
}

impl std::ops::Deref for RowCountEstimate {
    type Target = f64;

    fn deref(&self) -> &f64 {
        match self {
            RowCountEstimate::HardcodedFallback(val) => val,
            RowCountEstimate::AnalyzeStats(val) => val,
        }
    }
}

/// ANALYZE-based context for cost estimation.
/// Uses sqlite_stat1 histogram data for row estimates when available,
/// otherwise falls through to heuristic selectivity multipliers.
pub struct AnalyzeCtx<'a> {
    pub(super) rhs_table: &'a JoinedTable,
    pub index: Option<&'a Arc<Index>>,
    pub(super) stats: &'a AnalyzeStats,
}

pub(super) fn estimate_rows_per_seek(
    index_info: IndexInfo,
    constraints: &[Constraint],
    usable_constraint_refs: &[RangeConstraintRef],
    base_row_count: RowCountEstimate,
    analyze_ctx: Option<&AnalyzeCtx>,
) -> f64 {
    let join_probe_constant_selectivity =
        join_probe_constant_selectivity(constraints, usable_constraint_refs);
    if is_unique_point_lookup(index_info, usable_constraint_refs) {
        return join_probe_constant_selectivity;
    }

    if let Some(ctx) = analyze_ctx {
        if !usable_constraint_refs.is_empty() {
            if let Some(eq_prefix_rows) =
                estimate_rows_from_analyze_stats(ctx, usable_constraint_refs)
            {
                // Apply range selectivity for any trailing non-equality constraints
                // beyond the equality prefix. SQLite does this via whereRangeAdjust
                // which divides by ~4 per range bound.
                let eq_prefix_len = usable_constraint_refs
                    .iter()
                    .take_while(|cref| cref.eq.is_some())
                    .count();
                let range_selectivity: f64 =
                    range_selectivity(constraints, &usable_constraint_refs[eq_prefix_len..]);
                return (eq_prefix_rows * range_selectivity).max(1.0)
                    * join_probe_constant_selectivity;
            }
        }
    }

    // With stats that are too short for the prefix, the index still has real
    // numbers, so the defaults would contradict them.
    let index_has_stats = analyze_ctx.is_some_and(|ctx| {
        ctx.index.is_some_and(|index| {
            index_stat(
                ctx.stats,
                ctx.rhs_table.namespace.id,
                ctx.rhs_table.table.name(),
                &index.name,
            )
            .is_some()
        })
    });
    if !index_info.ephemeral && !index_has_stats {
        if let Some(rows) =
            default_rows_for_join_probe_prefix(constraints, usable_constraint_refs, base_row_count)
        {
            return rows;
        }
    }

    if let Some(rows) = default_rows_for_first_column_of_unique_key(
        index_info,
        constraints,
        usable_constraint_refs,
        base_row_count,
    ) {
        return rows * join_probe_constant_selectivity;
    }

    let selectivity_multiplier: f64 = usable_constraint_refs
        .iter()
        .map(|cref| {
            if let Some(ref eq) = cref.eq {
                return key_selectivity(&constraints[eq.constraint_pos], eq);
            }
            let mut selectivity = 1.0;
            if let Some(lower_bound) = cref.lower_bound {
                selectivity *= constraints[lower_bound].selectivity;
            }
            if let Some(upper_bound) = cref.upper_bound {
                selectivity *= constraints[upper_bound].selectivity;
            }
            selectivity
        })
        .product();

    (selectivity_multiplier * *base_row_count).max(1.0) * join_probe_constant_selectivity
}

/// Default number of rows that match `=` on the first column of an index
/// without ANALYZE stats. This is the value SQLite's sqlite3DefaultRowEst()
/// uses for a one-column prefix.
const DEFAULT_ROWS_PER_FIRST_COLUMN_OF_INDEX: f64 = 10.0;

/// Default rows that match `=` on the first k columns of an index without
/// ANALYZE stats, for k = 1..6. Longer prefixes use the last entry (5). These are
/// the values of SQLite's sqlite3DefaultRowEst(), without its 1 row for a
/// prefix that covers a whole UNIQUE key (`is_unique_point_lookup` does that).
const DEFAULT_ROWS_PER_INDEX_PREFIX: [f64; 6] = [
    DEFAULT_ROWS_PER_FIRST_COLUMN_OF_INDEX,
    9.0,
    8.0,
    7.0,
    6.0,
    5.0,
];

/// Rows per seek when the first equality is a join probe and ANALYZE has no
/// stats. Returns `None` for any other seek.
///
/// The per-column estimates multiply, so a constant column after the probe
/// column cut the estimate by a tenth. A 2-column prefix of a non-unique index
/// then looked as selective as a full unique key and won against it. SQLite
/// does not multiply: each extra equality column removes only one row from the
/// default, and only a full unique key gives 1 row. The estimate is that
/// default times the selectivity of any range constraint on the next column.
/// It applies to real indexes without any stats only; an ephemeral index has no
/// SQLite default to match.
/// It does not apply to a null-matching (`IS`) equality, which can match many NULL keys.
fn default_rows_for_join_probe_prefix(
    constraints: &[Constraint],
    usable_constraint_refs: &[RangeConstraintRef],
    base_row_count: RowCountEstimate,
) -> Option<f64> {
    let first_eq = usable_constraint_refs.first()?.eq.as_ref()?;
    if !constraints[first_eq.constraint_pos].is_join_probe {
        return None;
    }
    // SQLite's default rows say nothing about a key that can be NULL, and
    // `estimate_rows_from_analyze_stats` declines it too.
    if eq_prefix_has_null_matching(usable_constraint_refs) {
        return None;
    }
    let eq_prefix_len = usable_constraint_refs
        .iter()
        .take_while(|cref| cref.eq.is_some())
        .count();
    let default_rows = DEFAULT_ROWS_PER_INDEX_PREFIX
        [(eq_prefix_len - 1).min(DEFAULT_ROWS_PER_INDEX_PREFIX.len() - 1)];
    let range_selectivity: f64 =
        range_selectivity(constraints, &usable_constraint_refs[eq_prefix_len..]);
    Some(
        (default_rows * in_seeks_per_search(usable_constraint_refs) * range_selectivity)
            .min(*base_row_count)
            .max(1.0),
    )
}

/// Rows per seek with `=` on only the first column of a unique index with
/// several columns, such as a composite primary key, when ANALYZE has no
/// stats. Returns `None` for any other seek.
///
/// The per-column estimate for that column is a fixed fraction of the table,
/// so `l_orderkey = ?` on TPC-H's PRIMARY KEY (l_orderkey, l_linenumber)
/// estimates thousands of rows of a 6M-row lineitem table, where the first
/// key column usually matches a few rows. Like SQLite, the estimate is 10
/// rows, times the selectivity of any range constraint on the next column.
/// Longer prefixes keep the product of the per-column estimates, which
/// includes the factor of every column that leads no index.
fn default_rows_for_first_column_of_unique_key(
    index_info: IndexInfo,
    constraints: &[Constraint],
    usable_constraint_refs: &[RangeConstraintRef],
    base_row_count: RowCountEstimate,
) -> Option<f64> {
    if !index_info.unique || index_info.column_count < 2 {
        return None;
    }
    let eq_prefix_len = usable_constraint_refs
        .iter()
        .take_while(|cref| cref.eq.is_some())
        .count();
    if eq_prefix_len != 1 {
        return None;
    }
    let range_selectivity: f64 = range_selectivity(constraints, &usable_constraint_refs[1..]);
    Some(
        (DEFAULT_ROWS_PER_FIRST_COLUMN_OF_INDEX * range_selectivity)
            .min(*base_row_count)
            .max(1.0),
    )
}

/// Product of the range bound selectivities of `refs`, the index columns after
/// the equality prefix of a seek.
fn range_selectivity(constraints: &[Constraint], refs: &[RangeConstraintRef]) -> f64 {
    refs.iter()
        .map(|cref| {
            let mut selectivity = 1.0;
            if let Some(lower_bound) = cref.lower_bound {
                selectivity *= constraints[lower_bound].selectivity;
            }
            if let Some(upper_bound) = cref.upper_bound {
                selectivity *= constraints[upper_bound].selectivity;
            }
            selectivity
        })
        .product()
}

fn join_probe_constant_selectivity(
    constraints: &[Constraint],
    usable_constraint_refs: &[RangeConstraintRef],
) -> f64 {
    let equality_constraints = usable_constraint_refs
        .iter()
        .take_while(|constraint| constraint.eq.is_some())
        .map(|constraint| &constraints[constraint.eq.as_ref().unwrap().constraint_pos]);
    if !equality_constraints
        .clone()
        .any(|constraint| !constraint.lhs_mask.is_empty())
    {
        return 1.0;
    }
    equality_constraints
        .filter(|constraint| constraint.lhs_mask.is_empty())
        .map(|constraint| match constraint.operator {
            // The row count of the key already has one key for each IN
            // value, so the constant counts with the selectivity of one value.
            ConstraintOperator::In {
                value_selectivity, ..
            } => value_selectivity,
            _ => constraint.selectivity,
        })
        .product()
}

/// The selectivity of the key column `eq` of the key.
///
/// The selectivity of an IN term supposes that each IN value matches one
/// row. In a key, an IN reads the rows of one key for each IN value, as `=`
/// reads the rows of one key, so it counts the selectivity of `=` for each
/// value. The key columns multiply: a key with two IN columns reads the rows
/// of one key for each combination of their values.
fn key_selectivity(constraint: &Constraint, eq: &EqConstraintRef) -> f64 {
    match (constraint.operator, eq.in_values) {
        (
            ConstraintOperator::In {
                value_selectivity, ..
            },
            Some(in_values),
        ) => (value_selectivity * in_values.max(1.0)).min(1.0),
        _ => constraint.selectivity,
    }
}

/// The ANALYZE stats of an index, if sqlite_stat1 has an entry for it.
pub(crate) fn index_stat<'a>(
    stats: &'a AnalyzeStats,
    namespace: NamespaceId,
    table_name: &str,
    index_name: &Ident,
) -> Option<&'a IndexStat> {
    stats
        .table_stats(namespace, table_name)?
        .index_stat(index_name)
}

/// Whether an equality in the leading equality prefix is null-matching (`IS`).
fn eq_prefix_has_null_matching(constraint_refs: &[RangeConstraintRef]) -> bool {
    constraint_refs
        .iter()
        .map_while(|cref| cref.eq.as_ref())
        .any(|eq| eq.null_matching)
}

/// Estimate rows per seek using ANALYZE stats (sqlite_stat1 histogram data).
/// Returns `None` when no actual stats exist for this index, signaling the
/// caller to fall back to selectivity-based estimation.
fn estimate_rows_from_analyze_stats(
    ctx: &AnalyzeCtx,
    constraint_refs: &[RangeConstraintRef],
) -> Option<f64> {
    let index = ctx.index?;

    // Only count leading equality-constrained columns. ANALYZE stats give
    // avg rows per distinct prefix value, which is only meaningful for
    // equality lookups. A range constraint (>, <, >=, <=) scans a portion
    // of the index rather than fixing a prefix value, so it should not
    // consume a prefix position in the stats lookup.
    let eq_prefix_len = constraint_refs
        .iter()
        .take_while(|cref| cref.eq.is_some())
        .count();

    // The per-key average must not be applied to a key that can be NULL:
    // NULL keys pile up in one bucket (think `deleted_at IS NULL` matching
    // most of the table), so the average across all keys says nothing about
    // that bucket. Decline, so the caller falls back to the pessimistic
    // heuristic estimate for `IS`.
    if eq_prefix_has_null_matching(constraint_refs) {
        return None;
    }

    if eq_prefix_len == 0 {
        // Pure range scan — ANALYZE per-distinct-value stats don't apply.
        return None;
    }

    let idx_stats = index_stat(
        ctx.stats,
        ctx.rhs_table.namespace.id,
        ctx.rhs_table.table.name(),
        &index.name,
    )?;

    if eq_prefix_len <= idx_stats.avg_rows_per_distinct_prefix.len() {
        // The average is for one key. An IN column gives one key for each
        // IN value.
        Some(
            idx_stats.avg_rows_per_distinct_prefix[eq_prefix_len - 1] as f64
                * in_seeks_per_search(constraint_refs),
        )
    } else {
        // Stats exist for this index but don't cover the equality prefix length.
        // Return None to fall through to selectivity-based estimation.
        None
    }
}

/// The row count estimate of a table, with the costs that depend only on it.
///
/// The join order search costs each table once for each set of tables that
/// can come before it. The B-tree depth takes two logarithms, so the search
/// computes it once for each table.
#[derive(Debug, Clone, Copy)]
pub struct TableRows {
    pub rows: RowCountEstimate,
    /// [estimate_btree_depth] of `rows` and `rows_per_table_page`.
    pub(super) btree_depth: f64,
}

impl TableRows {
    pub fn new(rows: RowCountEstimate, params: &CostModelParams) -> Self {
        Self {
            rows,
            btree_depth: estimate_btree_depth(*rows, params.rows_per_table_page),
        }
    }
}

/// Estimate the cost of a scan or seek operation.
#[expect(clippy::too_many_arguments)]
pub(super) fn estimate_cost_for_scan_or_seek(
    index_info: Option<IndexInfo>,
    constraints: &[Constraint],
    usable_constraint_refs: &[RangeConstraintRef],
    input_cardinality: f64,
    base_row_count: RowCountEstimate,
    is_index_ordered: bool,
    params: &CostModelParams,
    analyze_ctx: Option<&AnalyzeCtx>,
) -> Cost {
    let Some(index_info) = index_info else {
        // Full table scan (no index)
        return estimate_scan_cost(*base_row_count, input_cardinality, params);
    };
    let tree_depth = estimate_btree_depth(*base_row_count, params.rows_per_table_page);
    estimate_seek_cost(
        index_info,
        constraints,
        usable_constraint_refs,
        input_cardinality,
        base_row_count,
        tree_depth,
        is_index_ordered,
        params,
        analyze_ctx,
    )
}

/// [estimate_cost_for_scan_or_seek] with an index, where `tree_depth` is the
/// [estimate_btree_depth] of `base_row_count` and `rows_per_table_page`.
#[expect(clippy::too_many_arguments)]
#[turso_macros::spec(
    requires: tree_depth == estimate_btree_depth(*base_row_count, params.rows_per_table_page)
)]
pub(super) fn estimate_seek_cost(
    index_info: IndexInfo,
    constraints: &[Constraint],
    usable_constraint_refs: &[RangeConstraintRef],
    input_cardinality: f64,
    base_row_count: RowCountEstimate,
    tree_depth: f64,
    is_index_ordered: bool,
    params: &CostModelParams,
    analyze_ctx: Option<&AnalyzeCtx>,
) -> Cost {
    let base_row_count = *base_row_count;

    if is_unique_point_lookup(index_info, usable_constraint_refs) {
        // Unique point lookup: 1 seek per input row, 1 row returned per seek
        return estimate_index_cost(
            base_row_count,
            tree_depth,
            index_info,
            input_cardinality, // num_seeks = outer cardinality
            1.0,               // rows_per_seek = 1 for unique point lookup
            params,
        );
    }

    let rows_per_seek = estimate_rows_per_seek(
        index_info,
        constraints,
        usable_constraint_refs,
        RowCountEstimate::AnalyzeStats(base_row_count),
        analyze_ctx,
    );

    // An IN column makes one seek for each IN value. `rows_per_seek` counts
    // the rows of all of these seeks. The IN values of one search have the
    // same key before the IN column, so their seeks read the pages that the
    // first seek read. These pages are in the cache, and a seek after the
    // first one costs only the comparisons of a binary search in each page.
    let in_seeks = in_seeks_per_search(usable_constraint_refs);
    let comparisons_per_seek = tree_depth * index_info.rows_per_leaf_page.max(2.0).log2();
    let base_cost = estimate_index_cost(
        base_row_count,
        tree_depth,
        index_info,
        input_cardinality, // num_seeks = outer cardinality
        rows_per_seek,
        params,
    ) + Cost(
        input_cardinality * (in_seeks - 1.0) * comparisons_per_seek * params.cpu_cost_per_seek,
    );

    let is_full_scan = usable_constraint_refs.is_empty();
    // Penalize non-covering indexes doing full scans when not ordered by the index.
    // Without ordering benefit, a full scan on a non-covering index requires random
    // table lookups for each row, which is expensive.
    if !index_info.covering && is_full_scan && !is_index_ordered {
        // Full index scan without ordering benefit - prefer table scan instead
        Cost(base_cost.0 * 2.0)
    } else {
        base_cost
    }
}

/// The number of index seeks that one search makes: the product of the
/// estimated value counts of the IN columns of the key, or 1 when the key has
/// no IN column.
fn in_seeks_per_search(usable_constraint_refs: &[RangeConstraintRef]) -> f64 {
    usable_constraint_refs
        .iter()
        .filter_map(|cref| cref.eq.as_ref()?.in_values)
        .map(|values| values.max(1.0))
        .product()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::schema::ident::SqliteIdentRules;
    use crate::translate::optimizer::constraints::BinaryExprSide;
    use crate::translate::optimizer::cost_params::DEFAULT_PARAMS;
    use crate::translate::planner::TableMask;

    fn covering_index() -> IndexInfo {
        IndexInfo {
            unique: false,
            column_count: 2,
            covering: true,
            rows_per_leaf_page: 100.0,
            ephemeral: false,
        }
    }

    #[test]
    fn repeated_point_seeks_keep_non_root_page_costs() {
        let cost =
            estimate_index_cost(100_000.0, 4.0, covering_index(), 10.0, 1.0, &DEFAULT_PARAMS);
        let repeated_tree_search_cost = 3.0 + DEFAULT_PARAMS.cache_reuse_factor;
        let expected_tree_search_cost = 4.0 + 9.0 * repeated_tree_search_cost;
        let expected_cpu_cost =
            10.0 * DEFAULT_PARAMS.cpu_cost_per_seek + 10.0 * DEFAULT_PARAMS.cpu_cost_per_row;
        let expected = expected_tree_search_cost + expected_cpu_cost - DEFAULT_PARAMS.index_bonus;
        assert!((cost.0 - expected).abs() < f64::EPSILON);
    }

    #[test]
    fn repeated_range_seeks_reuse_cached_root_and_extra_leaf_pages() {
        let cost = estimate_index_cost(
            100_000.0,
            4.0,
            covering_index(),
            10.0,
            300.0,
            &DEFAULT_PARAMS,
        );
        let repeated_tree_search_cost = 3.0 + DEFAULT_PARAMS.cache_reuse_factor;
        let expected_tree_search_cost = 4.0 + 9.0 * repeated_tree_search_cost;
        // The descent reads the first of the three leaf pages.
        let expected_leaf_cost = 2.0 * (1.0 + 9.0 * DEFAULT_PARAMS.cache_reuse_factor);
        let expected_cpu_cost =
            10.0 * DEFAULT_PARAMS.cpu_cost_per_seek + 3_000.0 * DEFAULT_PARAMS.cpu_cost_per_row;
        let expected = expected_tree_search_cost + expected_leaf_cost + expected_cpu_cost
            - DEFAULT_PARAMS.index_bonus;
        assert!((cost.0 - expected).abs() < 1e-9);
    }

    /// Calls `check` for tables of each tree depth, with covering and
    /// non-covering indexes of different widths.
    fn for_each_index_shape(mut check: impl FnMut(f64, f64, IndexInfo)) {
        for base_row_count in [1.0, 2.0, 40.0, 60.0, 2_000.0, 100_000.0, 10_000_000.0] {
            let tree_depth =
                estimate_btree_depth(base_row_count, DEFAULT_PARAMS.rows_per_table_page);
            for covering in [false, true] {
                for rows_per_leaf_page in [50.0, 100.0, 250.0] {
                    let index_info = IndexInfo {
                        covering,
                        rows_per_leaf_page,
                        ..covering_index()
                    };
                    check(base_row_count, tree_depth, index_info);
                }
            }
        }
    }

    const LOOP_COUNTS: [f64; 9] = [0.0, 0.5, 1.0, 1.5, 2.0, 10.0, 1_000.0, 122_649.0, 1e7];
    const ROWS_PER_SEEK: [f64; 12] = [
        1.0, 1.001, 2.0, 10.0, 49.0, 59.0, 60.0, 101.0, 2_000.0, 99_999.0, 100_000.0, 1e7,
    ];

    #[test]
    fn index_cost_never_falls_when_rows_or_seeks_grow() {
        for_each_index_shape(|base_row_count, tree_depth, index_info| {
            let cost = |loops, rows| {
                estimate_index_cost(
                    base_row_count,
                    tree_depth,
                    index_info,
                    loops,
                    rows,
                    &DEFAULT_PARAMS,
                )
            };
            for loops in LOOP_COUNTS {
                for rows in ROWS_PER_SEEK.windows(2) {
                    assert!(
                        cost(loops, rows[0]) <= cost(loops, rows[1]),
                        "base={base_row_count} {index_info:?} loops={loops} rows={rows:?}"
                    );
                }
            }
            for rows in ROWS_PER_SEEK {
                for loops in LOOP_COUNTS.windows(2) {
                    assert!(
                        cost(loops[0], rows) <= cost(loops[1], rows),
                        "base={base_row_count} {index_info:?} rows={rows} loops={loops:?}"
                    );
                }
            }
        });
    }

    #[test]
    fn unique_point_seek_is_not_dearer_than_range_seek() {
        for_each_index_shape(|base_row_count, tree_depth, range_index| {
            // A unique key has more columns, so fewer of its entries fit on a page.
            let unique_index = IndexInfo {
                unique: true,
                rows_per_leaf_page: range_index.rows_per_leaf_page / 2.0,
                ..range_index
            };
            for loops in LOOP_COUNTS {
                let cost = |index_info, rows| {
                    estimate_index_cost(
                        base_row_count,
                        tree_depth,
                        index_info,
                        loops,
                        rows,
                        &DEFAULT_PARAMS,
                    )
                };
                for rows in ROWS_PER_SEEK {
                    assert!(
                        cost(unique_index, 1.0) <= cost(range_index, rows),
                        "base={base_row_count} {range_index:?} loops={loops} rows={rows}"
                    );
                }
            }
        });
    }

    #[test]
    fn lower_cache_reuse_factor_reduces_repeated_read_cost() {
        let low_reuse_cost = CostModelParams {
            cache_reuse_factor: 0.8,
            ..DEFAULT_PARAMS.clone()
        };
        let high_reuse_cost = CostModelParams {
            cache_reuse_factor: 0.2,
            ..DEFAULT_PARAMS.clone()
        };

        assert!(
            estimate_scan_cost(100_000.0, 10.0, &high_reuse_cost)
                < estimate_scan_cost(100_000.0, 10.0, &low_reuse_cost)
        );
        for rows_per_seek in [1.0, 100.0] {
            assert!(
                estimate_index_cost(
                    100_000.0,
                    4.0,
                    covering_index(),
                    10.0,
                    rows_per_seek,
                    &high_reuse_cost,
                ) < estimate_index_cost(
                    100_000.0,
                    4.0,
                    covering_index(),
                    10.0,
                    rows_per_seek,
                    &low_reuse_cost,
                )
            );
        }
    }

    fn join_probe_equality(null_matching: bool) -> Constraint {
        Constraint {
            where_clause_pos: (0, BinaryExprSide::Rhs),
            operator: ast::Operator::Equals.into(),
            table_col_pos: Some(0),
            expr: None,
            constraining_expr: None,
            lhs_mask: TableMask::default(),
            is_join_probe: true,
            selectivity: DEFAULT_PARAMS.sel_eq_indexed,
            usable: true,
            outer_join_compatible: true,
            is_rowid: false,
            comparison_affinity: None,
            null_matching,
            collation: None,
            typed: false,
            constraining_expr_is_volatile: false,
        }
    }

    fn equality_ref(null_matching: bool) -> RangeConstraintRef {
        RangeConstraintRef {
            table_col_pos: Some(0),
            index_col_pos: 0,
            sort_order: ast::SortOrder::Asc,
            nulls_order: ast::NullsOrder::First,
            eq: Some(EqConstraintRef {
                constraint_pos: 0,
                null_matching,
                in_values: None,
            }),
            lower_bound: None,
            upper_bound: None,
        }
    }

    #[test]
    fn join_probe_prefix_uses_sqlite_default_rows() {
        let rows = default_rows_for_join_probe_prefix(
            &[join_probe_equality(false)],
            &[equality_ref(false)],
            RowCountEstimate::HardcodedFallback(1_000_000.0),
        );
        assert_eq!(rows, Some(DEFAULT_ROWS_PER_FIRST_COLUMN_OF_INDEX));
    }

    #[test]
    fn null_matching_join_probe_prefix_has_no_default_rows() {
        let rows = default_rows_for_join_probe_prefix(
            &[join_probe_equality(true)],
            &[equality_ref(true)],
            RowCountEstimate::HardcodedFallback(1_000_000.0),
        );
        assert_eq!(rows, None);
    }

    #[test]
    fn index_stat_needs_an_entry_for_the_index() {
        let t_ab = Ident::internal("t_ab".to_string());
        let t_other = Ident::internal("t_other".to_string());
        let mut stats = AnalyzeStats::default();
        assert!(index_stat(&stats, NamespaceId::ROOT, "t", &t_ab).is_none());

        let table_stat = stats.table_stats_mut(NamespaceId::ROOT, "t");
        table_stat.row_count = Some(1_000_000);
        assert!(index_stat(&stats, NamespaceId::ROOT, "t", &t_ab).is_none());

        stats
            .table_stats_mut(NamespaceId::ROOT, "t")
            .index_stats_mut(SqliteIdentRules::get(), "t_ab")
            .avg_rows_per_distinct_prefix = vec![2];
        assert!(index_stat(&stats, NamespaceId::ROOT, "t", &t_ab).is_some());
        assert!(index_stat(&stats, NamespaceId::ROOT, "t", &t_other).is_none());
    }
}
