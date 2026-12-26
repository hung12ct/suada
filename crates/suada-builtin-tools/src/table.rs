//! Where the cells of a page's tables go.

/// Columns further right are not followed down the rows.
const MAX_COLUMNS: usize = 100;
/// Columns that spans may add to a page, or a small one could grow without
/// end.
const MAX_SPANNED: usize = 10_000;

/// The open tables, the innermost last. Marks each column off from the one
/// before, empty ones too, so that a value stays in its own.
pub(crate) struct Tables {
    /// Never empty: the first is for cells outside any table.
    open: Vec<Table>,
    /// The row began after the last text.
    is_new_row: bool,
    /// What is left of [`MAX_SPANNED`].
    spare: usize,
}

#[derive(Default)]
struct Table {
    in_row: bool,
    /// The column of the cell we are in.
    cell: usize,
    /// The column of the next.
    next: usize,
    /// Up to which column marks are written.
    marked: usize,
    /// For each column, how many more rows a cell above reaches into.
    spans: Vec<usize>,
    /// [`Tables::is_new_row`] of the table around it.
    outer_is_new_row: bool,
}

impl Tables {
    pub(crate) fn new() -> Self {
        Self {
            open: vec![Table::default()],
            is_new_row: false,
            spare: MAX_SPANNED,
        }
    }

    /// Starts a table, perhaps within a cell, which is marked off in `out`
    /// first.
    pub(crate) fn start(&mut self, out: &mut String) {
        self.mark(out);
        self.open.push(Table {
            outer_is_new_row: self.is_new_row,
            ..Table::default()
        });
    }

    pub(crate) fn end(&mut self) {
        let ended = self.open.pop().unwrap_or_default();
        self.is_new_row &= ended.outer_is_new_row;
        if self.open.is_empty() {
            self.open.push(Table::default());
        }
    }

    /// Starts or ends a group of rows, which no cell reaches out of.
    pub(crate) fn split(&mut self) {
        self.end_row();
        if let Some(table) = self.open.last_mut() {
            table.spans.clear();
        }
    }

    pub(crate) fn start_row(&mut self) {
        self.end_row();
        if let Some(table) = self.open.last_mut() {
            table.in_row = true;
            (table.cell, table.next, table.marked) = (0, 0, 0);
            self.is_new_row = true;
        }
    }

    pub(crate) fn end_row(&mut self) {
        let Some(table) = self.open.last_mut() else {
            return;
        };
        if table.in_row {
            for rows in table.spans.iter_mut().skip(table.next) {
                *rows = rows.saturating_sub(1);
            }
        }
        table.in_row = false;
        // Empty cells at the end move nothing.
        table.marked = table.cell;
    }

    pub(crate) fn start_cell(&mut self, columns: usize, rows: usize) {
        if self.open.last().is_some_and(|table| !table.in_row) {
            self.start_row();
        }
        let Some(table) = self.open.last_mut() else {
            return;
        };
        while self.spare > 0
            && let Some(rows) = table.spans.get_mut(table.next)
            && *rows > 0
        {
            *rows -= 1;
            table.next += 1;
            self.spare -= 1;
        }
        table.cell = table.next;
        let more = (columns.clamp(1, MAX_COLUMNS) - 1).min(self.spare);
        self.spare -= more;
        table.next += 1 + more;
        // 0 reaches to the end of the group.
        let below = rows.checked_sub(1).unwrap_or(usize::MAX);
        let end = table.next.min(MAX_COLUMNS);
        if below > 0 && table.cell < end {
            table.spans.resize(table.spans.len().max(end), 0);
            for rows in table.spans.iter_mut().take(end).skip(table.cell) {
                *rows = below;
            }
        }
    }

    /// Writes what parts the cell we are in from the text before it: `false`
    /// when nothing does.
    pub(crate) fn mark(&mut self, out: &mut String) -> bool {
        let Some(table) = self.open.last_mut() else {
            return false;
        };
        let marks = table.cell - table.marked;
        if marks == 0 {
            return false;
        }
        table.marked = table.cell;
        if self.is_new_row && !out.is_empty() && !out.ends_with('\n') {
            out.push('\n');
        }
        self.is_new_row = false;
        for _ in 0..marks {
            let is_first = out.is_empty() || out.ends_with(['\n', ' ']);
            out.push_str(if is_first { "| " } else { " | " });
        }
        true
    }

    /// Notes that text was written.
    pub(crate) const fn text(&mut self) {
        self.is_new_row = false;
    }
}
