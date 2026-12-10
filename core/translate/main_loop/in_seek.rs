use super::*;
use crate::schema::ident::Ident;
use crate::translate::emitter::InSeekLoop;
use crate::translate::plan::{InSeekEq, InSeekKey};

/// Emit the start of the nested loops for an `IN` search.
///
/// Each `IN` of `key` has a loop that reads one value of its list. The loops
/// nest in key order, and the innermost one reads all table or index rows that
/// match the current combination of values.
/// The main loop and the unmatched-right read use this bytecode shape.
///
/// Each seek key is one value for each column of `key`. The `=` terms are
/// evaluated once, before the outer loop, and a NULL value ends the loop at
/// once because `=` never matches NULL.
#[expect(clippy::too_many_arguments)]
pub(super) fn emit_in_seek_start(
    program: &mut ProgramBuilder,
    table_references: &TableReferences,
    resolver: &Resolver<'_>,
    index: Option<&Arc<Index>>,
    key: &[InSeekKey],
    table_cursor_id: Option<CursorID>,
    index_cursor_id: Option<CursorID>,
    loop_start: BranchOffset,
    loop_end: BranchOffset,
) -> Result<InSeekMetadata> {
    let mut source_cursor_ids = Vec::new();
    for (col_pos, term) in key.iter().enumerate() {
        if let InSeekKey::In(source) = term {
            let cursor_id = open_in_seek_source_cursor(
                program,
                table_references,
                resolver,
                index,
                source,
                col_pos,
            )?;
            program.emit_insn(Insn::NullRow { cursor_id });
            source_cursor_ids.push(cursor_id);
        }
    }
    // Each `=` term is checked before `Rewind`: a NULL value leaves the source
    // cursors on their NULL rows, so the outer loop's `Next` ends at once when
    // an outer join re-enters the loop body to emit its NULL-extended row.
    let key_start = program.alloc_registers(key.len());
    emit_in_seek_eq_terms(
        program,
        table_references,
        resolver,
        index,
        key,
        key_start,
        loop_end,
    )?;

    let mut loops: Vec<InSeekLoop> = Vec::with_capacity(source_cursor_ids.len());
    let mut sources = key
        .iter()
        .enumerate()
        .filter_map(|(col_pos, term)| term.source().map(|source| (col_pos, source)));
    for cursor_id in source_cursor_ids {
        let (col_pos, source) = sources.next().expect("each source has a cursor");
        let pc_if_empty = loops.last().map_or(loop_end, |outer| outer.next_val_label);
        program.emit_insn(Insn::Rewind {
            cursor_id,
            pc_if_empty,
        });
        let loop_start_label = program.allocate_label();
        program.preassign_label_to_next_insn(loop_start_label);
        let next_value = program.allocate_label();
        emit_in_seek_key(
            program,
            table_references,
            resolver,
            index,
            source,
            cursor_id,
            next_value,
            key_start + col_pos,
            col_pos,
        )?;
        loops.push(InSeekLoop {
            ephemeral_cursor_id: cursor_id,
            outer_loop_start: loop_start_label,
            next_val_label: next_value,
        });
    }

    let num_regs = key.len();
    let innermost_next_value = loops
        .last()
        .expect("an IN seek has an IN term")
        .next_val_label;
    if index.is_none() {
        program.emit_insn(Insn::SeekRowid {
            cursor_id: table_cursor_id.expect("a rowid IN search must have a table cursor"),
            src_reg: key_start,
            target_pc: innermost_next_value,
        });
    } else {
        let index_cursor_id =
            index_cursor_id.expect("an indexed IN search must have an index cursor");
        program.emit_insn(Insn::SeekGE {
            cursor_id: index_cursor_id,
            start_reg: key_start,
            num_regs,
            target_pc: innermost_next_value,
            is_index: true,
            eq_only: false,
            null_matching_mask: Default::default(),
        });
        program.preassign_label_to_next_insn(loop_start);
        program.emit_insn(Insn::IdxGT {
            cursor_id: index_cursor_id,
            start_reg: key_start,
            num_regs,
            target_pc: innermost_next_value,
        });
        if let Some(table_cursor_id) = table_cursor_id {
            program.emit_deferred_seek(index_cursor_id, table_cursor_id);
        }
    }

    Ok(InSeekMetadata { loops })
}

/// Evaluate the `=` terms of an `IN` seek into `key_start..` as seek key
/// components. A NULL value jumps to `loop_end`. An index holds encoded values
/// and compares with affinity-converted keys, so each run of `=` terms is
/// prepared as for any other index seek.
fn emit_in_seek_eq_terms(
    program: &mut ProgramBuilder,
    table_references: &TableReferences,
    resolver: &Resolver<'_>,
    index: Option<&Arc<Index>>,
    key: &[InSeekKey],
    key_start: usize,
    loop_end: BranchOffset,
) -> Result<()> {
    let mut col_pos = 0;
    for run in key.chunk_by(|a, b| a.eq().is_some() == b.eq().is_some()) {
        let eqs: Vec<&InSeekEq> = run.iter().filter_map(InSeekKey::eq).collect();
        if !eqs.is_empty() {
            emit_in_seek_eq_run(
                program,
                table_references,
                resolver,
                index,
                &eqs,
                col_pos,
                key_start + col_pos,
                loop_end,
            )?;
        }
        col_pos += run.len();
    }
    Ok(())
}

/// Evaluate consecutive `=` terms that start at index column `col_pos`.
#[expect(clippy::too_many_arguments)]
fn emit_in_seek_eq_run(
    program: &mut ProgramBuilder,
    table_references: &TableReferences,
    resolver: &Resolver<'_>,
    index: Option<&Arc<Index>>,
    run: &[&InSeekEq],
    col_pos: usize,
    key_start: usize,
    loop_end: BranchOffset,
) -> Result<()> {
    for (i, term) in run.iter().enumerate() {
        let reg = key_start + i;
        translate_seek_key_expr(program, table_references, resolver, &term.expr, reg)?;
        emit_seek_key_null_exit(
            program,
            table_references,
            resolver,
            &term.expr,
            reg,
            loop_end,
        );
    }
    let Some(index) = index else {
        return Ok(());
    };
    encode_seek_keys_for_custom_types(
        program,
        table_references,
        index,
        key_start,
        run.iter().map(|term| Some(&term.expr)),
        col_pos,
        None,
        resolver,
    )?;
    let affinities: String = run
        .iter()
        .map(|term| {
            if term.affinity.expr_needs_no_affinity_change(&term.expr) {
                affinity::SQLITE_AFF_BLOB
            } else {
                term.affinity.aff_mask()
            }
        })
        .collect();
    emit_seek_key_affinity(program, key_start, run.len(), affinities);
    Ok(())
}

/// Read the current `IN` value into `seek_reg`, which follows `prefix_len`
/// prefix registers. A NULL value matches nothing, so it jumps to
/// `next_value`. An index holds encoded values, so the key is encoded as for
/// any other index seek. Values of a literal list are encoded when they are
/// inserted into the ephemeral index, so they are not encoded again here.
#[allow(clippy::too_many_arguments)]
pub(super) fn emit_in_seek_key(
    program: &mut ProgramBuilder,
    table_references: &TableReferences,
    resolver: &Resolver<'_>,
    index: Option<&Arc<Index>>,
    source: &InSeekSource,
    source_cursor_id: CursorID,
    next_value: BranchOffset,
    seek_reg: usize,
    prefix_len: usize,
) -> Result<()> {
    program.emit_insn(Insn::Column {
        cursor_id: source_cursor_id,
        column: 0,
        dest: seek_reg,
        default: None,
    });
    program.emit_insn(Insn::IsNull {
        reg: seek_reg,
        target_pc: next_value,
    });
    if let (Some(index), InSeekSource::Subquery { .. }) = (index, source) {
        encode_seek_keys_for_custom_types(
            program,
            table_references,
            index,
            seek_reg,
            [None],
            prefix_len,
            None,
            resolver,
        )?;
    }
    Ok(())
}

/// Open or reuse the ephemeral cursor that supplies RHS values for an IN-seek.
///
/// Literal lists are materialized once into a unique ephemeral index so both
/// ordinary `Search::InSeek` and multi-index OR branches can drive repeated
/// equality seeks from the same bytecode pattern. Each literal gets the
/// comparison affinity and, when the seek uses an index, is then encoded
/// before it is inserted, so two spellings of one value (`'12:00'` and
/// `'12:00:00'` for a time) become one entry and the matching rows are read
/// once. IN-subqueries already have an ephemeral cursor from subquery
/// translation, so they are reused directly. `prefix_len` is the number of
/// index columns before the one the `IN` constrains.
pub(super) fn open_in_seek_source_cursor(
    program: &mut ProgramBuilder,
    table_references: &TableReferences,
    resolver: &Resolver<'_>,
    index: Option<&Arc<Index>>,
    source: &InSeekSource,
    prefix_len: usize,
) -> Result<CursorID> {
    match source {
        InSeekSource::LiteralList { values, affinity } => {
            let label_once_end = if values.iter().all(|value| value.is_constant(resolver)) {
                let label_once_end = program.allocate_label();
                program.emit_insn(Insn::Once {
                    target_pc_when_reentered: label_once_end,
                });
                Some(label_once_end)
            } else {
                None
            };
            let collation = index
                .as_ref()
                .and_then(|idx| idx.columns.get(prefix_len))
                .map_or(CollationSeq::BINARY, |c| c.collation.clone());
            let ephemeral_index = Arc::new(Index {
                name: Ident::internal(String::new()),
                table_name: String::new(),
                root_page: 0,
                columns: crate::alloc::try_vec![IndexColumn {
                    name: String::new(),
                    order: SortOrder::Asc,
                    nulls_order: None,
                    pos_in_table: 0,
                    collation,
                    explicit_collation: None,
                    default: None,
                    expr: None,
                }]?,
                unique: true,
                ephemeral: true,
                has_rowid: false,
                where_clause: None,
                prefilter: None,
                index_method: None,
                on_conflict: None,
                constraint_name: None,
                bound: None,
            });
            let eph_cursor = program.alloc_cursor_id(CursorType::BTreeIndex(ephemeral_index));
            program.emit_insn(Insn::OpenEphemeral {
                cursor_id: eph_cursor,
                is_table: false,
            });
            let val_reg = program.alloc_register();
            let record_reg = program.alloc_register();
            let affinity_str = affinity.aff_mask().to_string();
            // Each value takes at least three instructions: the value, MakeRecord
            // and IdxInsert.
            program.reserve_insns(values.len() * 3);
            for value in values.iter() {
                translate_expr_no_constant_opt(
                    program,
                    Some(table_references),
                    value,
                    val_reg,
                    resolver,
                    NoConstantOptReason::InListEphemeral,
                )?;
                if let Some(index) = index {
                    encode_seek_keys_for_custom_types(
                        program,
                        table_references,
                        index,
                        val_reg,
                        [Some(value)],
                        prefix_len,
                        Some(&affinity_str),
                        resolver,
                    )?;
                }
                program.emit_insn(Insn::MakeRecord {
                    start_reg: to_u32(val_reg),
                    count: 1,
                    dest_reg: to_u32(record_reg),
                    index_name: None,
                    affinity_str: index.is_none().then(|| affinity_str.clone()),
                });
                program.emit_insn(Insn::IdxInsert {
                    cursor_id: eph_cursor,
                    record_reg,
                    unpacked_start: Some(val_reg),
                    unpacked_count: Some(1),
                    flags: IdxInsertFlags::new().no_op_duplicate(),
                });
            }
            if let Some(label_once_end) = label_once_end {
                program.preassign_label_to_next_insn(label_once_end);
            }
            Ok(eph_cursor)
        }
        InSeekSource::Subquery { cursor_id } => Ok(*cursor_id),
    }
}

/// Emit the end of the nested loops for an `IN` search.
pub(super) fn emit_in_seek_end(
    program: &mut ProgramBuilder,
    index_cursor_id: Option<CursorID>,
    loop_start: BranchOffset,
    meta: &InSeekMetadata,
) {
    if let Some(index_cursor_id) = index_cursor_id {
        // An index key can identify more than one row. The inner loop reads all
        // matching rows before the outer loop advances to the next `IN` value.
        program.emit_insn(Insn::Next {
            cursor_id: index_cursor_id,
            pc_if_next: loop_start,
            fullscan: false,
            is_index: false,
        });
    }
    for in_loop in meta.loops.iter().rev() {
        program.preassign_label_to_next_insn(in_loop.next_val_label);
        program.emit_insn(Insn::Next {
            cursor_id: in_loop.ephemeral_cursor_id,
            pc_if_next: in_loop.outer_loop_start,
            fullscan: false,
            is_index: false,
        });
    }
}
