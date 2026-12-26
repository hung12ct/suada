//! The text of an HTML page.

use std::borrow::Cow;

use html5gum::emitters::callback::{Callback, CallbackEmitter, CallbackEvent};
use html5gum::{Span, State, Tokenizer, naive_next_state};

use crate::table::Tables;

/// What a reader sees of a page.
#[derive(Debug, Default, PartialEq, Eq)]
pub(crate) struct Page {
    pub title: String,
    pub text: String,
}

/// Reads `html`: a line per block, without scripts, styles and what else is
/// not shown.
///
/// In XHTML (`is_xml`) any element can be closed by its own start tag.
pub(crate) fn read(html: &str, is_xml: bool) -> Page {
    let html = if is_xml {
        without_cdata(html)
    } else {
        html.into()
    };
    let mut page = Page::default();
    let emitter = CallbackEmitter::new(Reader {
        page: &mut page,
        is_xml,
        gap: Gap::None,
        tables: Tables::new(),
        start: Start::default(),
        foreign: Vec::new(),
        hidden: None,
        in_title: false,
        has_title: false,
        pre: 0,
    });
    let mut tokenizer = Tokenizer::new_with_emitter(&*html, emitter);
    // After the start of a script, say, what follows is not read as tags.
    while let Some(Ok(state)) = tokenizer.next() {
        tokenizer.set_state(state);
    }
    drop(tokenizer);
    page.title.truncate(page.title.trim_end().len());
    page.text.truncate(page.text.trim_end().len());
    page
}

/// Writes XML's sections of plain text the way HTML has it.
fn without_cdata(xml: &str) -> Cow<'_, str> {
    let mut parts = xml.split("<![CDATA[");
    let first = parts.next().unwrap_or_default();
    if first.len() == xml.len() {
        return xml.into();
    }
    let mut html = first.to_owned();
    for part in parts {
        let (plain, rest) = part.split_once("]]>").unwrap_or((part, ""));
        html.push_str(&plain.replace('&', "&amp;").replace('<', "&lt;"));
        html.push_str(rest);
    }
    html.into()
}

/// What goes between the last text and the next: the greatest asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Gap {
    None,
    Space,
    Line,
    Item,
}

/// The tags that matter here.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
enum Tag {
    /// Its content is not shown.
    Hidden(&'static str),
    Title,
    Pre,
    Svg,
    Math,
    Table,
    /// A group of rows.
    Rows,
    Row,
    Cell,
    /// A control: its label is a word of its own.
    Apart,
    Item,
    Block,
    #[default]
    Inline,
}

impl Tag {
    fn of(name: &[u8]) -> Self {
        match name {
            b"script" => Self::Hidden("script"),
            b"style" => Self::Hidden("style"),
            b"noscript" => Self::Hidden("noscript"),
            b"template" => Self::Hidden("template"),
            b"iframe" => Self::Hidden("iframe"),
            b"noembed" => Self::Hidden("noembed"),
            b"noframes" => Self::Hidden("noframes"),
            b"title" => Self::Title,
            b"pre" => Self::Pre,
            b"svg" => Self::Svg,
            b"math" => Self::Math,
            b"table" => Self::Table,
            b"thead" | b"tbody" | b"tfoot" => Self::Rows,
            b"tr" => Self::Row,
            b"td" | b"th" => Self::Cell,
            b"button" | b"select" | b"textarea" | b"label" => Self::Apart,
            b"li" => Self::Item,
            b"address" | b"article" | b"aside" | b"blockquote" | b"body" | b"br" | b"caption"
            | b"center" | b"dd" | b"details" | b"dialog" | b"div" | b"dl" | b"dt" | b"fieldset"
            | b"figcaption" | b"figure" | b"footer" | b"form" | b"h1" | b"h2" | b"h3" | b"h4"
            | b"h5" | b"h6" | b"header" | b"hgroup" | b"hr" | b"legend" | b"main" | b"menu"
            | b"nav" | b"ol" | b"optgroup" | b"option" | b"p" | b"search" | b"section"
            | b"summary" | b"ul" => Self::Block,
            _ => Self::Inline,
        }
    }

    const fn gap(self) -> Gap {
        match self {
            Self::Hidden(_) | Self::Title | Self::Svg | Self::Math | Self::Cell | Self::Inline => {
                Gap::None
            }
            Self::Apart => Gap::Space,
            Self::Item => Gap::Item,
            Self::Pre | Self::Table | Self::Rows | Self::Row | Self::Block => Gap::Line,
        }
    }

    /// Whether it is laid out as a block, which no drawing or formula has.
    const fn is_block(self) -> bool {
        matches!(self.gap(), Gap::Line | Gap::Item) || matches!(self, Self::Cell)
    }
}

/// What is written by the rules of XML within HTML, and what in it is HTML
/// again.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Foreign {
    Svg,
    Math,
    /// An element of either that holds HTML.
    Html(&'static str),
}

impl Foreign {
    fn html(name: &[u8]) -> Option<Self> {
        Some(Self::Html(match name {
            b"foreignobject" => "foreignobject",
            b"desc" => "desc",
            b"title" => "title",
            b"mi" => "mi",
            b"mo" => "mo",
            b"mn" => "mn",
            b"ms" => "ms",
            b"mtext" => "mtext",
            _ => return None,
        }))
    }
}

/// Whether the start of the inline element `name` ends a drawing or formula
/// never closed (WHATWG); blocks do too.
fn is_inline_html(name: &[u8]) -> bool {
    matches!(
        name,
        b"b" | b"big"
            | b"code"
            | b"em"
            | b"embed"
            | b"head"
            | b"i"
            | b"img"
            | b"listing"
            | b"meta"
            | b"nobr"
            | b"ruby"
            | b"s"
            | b"small"
            | b"span"
            | b"strike"
            | b"strong"
            | b"sub"
            | b"sup"
            | b"tt"
            | b"u"
            | b"var"
    )
}

/// The start tag being read.
#[derive(Default)]
struct Start {
    tag: Tag,
    /// How its content is to be read, if not as tags and text.
    content: Option<State>,
    /// What it is within a drawing or formula.
    html: Option<Foreign>,
    is_inline_html: bool,
    attribute: Attribute,
    /// How many columns and rows a cell takes up.
    columns: Option<usize>,
    rows: Option<usize>,
}

/// The attributes that matter here.
#[derive(Clone, Copy, Default)]
enum Attribute {
    Columns,
    Rows,
    #[default]
    Other,
}

/// An element whose content is not shown.
struct Hidden {
    name: &'static str,
    /// How many of its name are open.
    depth: usize,
    /// How long [`Reader::foreign`] was at its start.
    foreign: usize,
}

struct Reader<'p> {
    page: &'p mut Page,
    is_xml: bool,
    gap: Gap,
    tables: Tables,
    start: Start,
    /// The drawings and formulas we are in, the innermost last, each with
    /// whether it is in a drawing: those are not shown.
    foreign: Vec<(Foreign, bool)>,
    hidden: Option<Hidden>,
    in_title: bool,
    has_title: bool,
    pre: usize,
}

impl Reader<'_> {
    /// Whether what is read now follows the rules of XML.
    fn is_foreign(&self) -> bool {
        matches!(self.foreign.last(), Some((Foreign::Svg | Foreign::Math, _)))
    }

    fn in_svg(&self) -> bool {
        self.foreign.last().is_some_and(|&(_, in_svg)| in_svg)
    }

    fn enter(&mut self, foreign: Foreign) {
        let in_svg = self.in_svg() || foreign == Foreign::Svg;
        self.foreign.push((foreign, in_svg));
    }

    /// Leaves all but the outer `len` of [`Self::foreign`], and what is
    /// hidden with them.
    fn leave(&mut self, len: usize) {
        self.foreign.truncate(len);
        if self
            .hidden
            .as_ref()
            .is_some_and(|hidden| hidden.foreign > len)
        {
            self.hidden = None;
        }
    }

    /// Goes back to HTML.
    fn break_out(&mut self) {
        let html = |&(foreign, _): &_| matches!(foreign, Foreign::Html(_));
        self.leave(self.foreign.iter().rposition(html).map_or(0, |at| at + 1));
    }

    /// Handles the start tag read, and says how to read what follows it.
    fn open(&mut self, self_closing: bool) -> Option<State> {
        let start = std::mem::take(&mut self.start);
        let tag = start.tag;
        if self.is_foreign() && (tag.is_block() || start.is_inline_html) {
            self.break_out();
        }
        let is_foreign = self.is_foreign();
        let is_closed =
            self_closing && (self.is_xml || is_foreign || matches!(tag, Tag::Svg | Tag::Math));
        let content = start.content.filter(|_| !is_foreign && !is_closed);
        let foreign = match tag {
            Tag::Svg => Some(Foreign::Svg),
            Tag::Math => Some(Foreign::Math),
            _ => start.html.filter(|_| is_foreign),
        };
        if let Some(foreign) = foreign.filter(|_| !is_closed) {
            self.enter(foreign);
        }
        if let Some(hidden) = &mut self.hidden {
            if tag == Tag::Hidden(hidden.name) {
                hidden.depth += usize::from(!is_closed);
            }
            return content;
        }
        if self.in_svg() {
            return content;
        }
        match tag {
            Tag::Hidden(_) | Tag::Title | Tag::Pre if is_closed => {}
            Tag::Hidden(name) => {
                self.hidden = Some(Hidden {
                    name,
                    depth: 1,
                    foreign: self.foreign.len(),
                });
            }
            Tag::Title => self.in_title = !is_foreign,
            Tag::Pre => self.pre += 1,
            Tag::Table => self.tables.start(&mut self.page.text),
            Tag::Rows => self.tables.split(),
            Tag::Row => self.tables.start_row(),
            Tag::Cell => self
                .tables
                .start_cell(start.columns.unwrap_or(1), start.rows.unwrap_or(1)),
            _ => {}
        }
        self.gap = self.gap.max(tag.gap());
        content
    }

    fn close(&mut self, name: &[u8]) {
        /// Further out, an end tag is taken for a stray one: looking through
        /// all of a deep page for each would take forever.
        const NEAR: usize = 64;

        let tag = Tag::of(name);
        if self.is_foreign() && tag.is_block() {
            self.break_out();
        }
        let foreign = match tag {
            Tag::Svg => Some(Foreign::Svg),
            Tag::Math => Some(Foreign::Math),
            _ => Foreign::html(name),
        };
        if let Some(foreign) = foreign {
            let mut near = self.foreign.iter().enumerate().rev().take(NEAR);
            if let Some((at, _)) = near.find(|(_, (open, _))| *open == foreign) {
                self.leave(at);
                return;
            }
        }
        if let Some(hidden) = &mut self.hidden {
            if tag == Tag::Hidden(hidden.name) {
                hidden.depth -= 1;
                if hidden.depth == 0 {
                    let len = hidden.foreign;
                    self.hidden = None;
                    self.leave(len);
                }
            }
            return;
        }
        if self.in_svg() {
            return;
        }
        match tag {
            Tag::Title => {
                self.in_title = false;
                self.has_title |= !self.page.title.is_empty();
            }
            Tag::Pre => self.pre = self.pre.saturating_sub(1),
            Tag::Table => self.tables.end(),
            Tag::Rows => self.tables.split(),
            Tag::Row => self.tables.end_row(),
            _ => {}
        }
        // The next item brings its own mark.
        let gap = match tag.gap() {
            Gap::Item => Gap::Line,
            gap => gap,
        };
        self.gap = self.gap.max(gap);
    }

    fn text(&mut self, text: &str) {
        if self.hidden.is_some() || self.in_svg() {
            return;
        }
        if self.in_title {
            // A second one is not the page's.
            if !self.has_title {
                push_words(&mut self.page.title, text);
            }
            return;
        }
        if self.pre > 0 {
            self.fill_gap();
            self.page.text.push_str(text);
            return;
        }
        if text.starts_with(char::is_whitespace) {
            self.gap = self.gap.max(Gap::Space);
        }
        let mut words = text.split_whitespace();
        let Some(first) = words.next() else { return };
        self.fill_gap();
        self.page.text.push_str(first);
        for word in words {
            self.page.text.push(' ');
            self.page.text.push_str(word);
        }
        if text.ends_with(char::is_whitespace) {
            self.gap = Gap::Space;
        }
    }

    fn fill_gap(&mut self) {
        let gap = std::mem::replace(&mut self.gap, Gap::None);
        let out = &mut self.page.text;
        // It takes the place of whatever ended the cell before.
        if self.tables.mark(out) {
            return;
        }
        self.tables.text();
        let at_line = out.is_empty() || out.ends_with('\n');
        if !at_line && gap >= Gap::Line && out.ends_with(' ') {
            // Of a mark, before a table within the cell.
            out.pop();
        }
        match gap {
            Gap::Space if !at_line => out.push(' '),
            Gap::Line if !at_line => out.push('\n'),
            Gap::Item if at_line => out.push_str("- "),
            Gap::Item => out.push_str("\n- "),
            _ => {}
        }
    }
}

/// The number an attribute starts with, as HTML reads it.
fn number(value: &[u8]) -> Option<usize> {
    let digits = value.trim_ascii_start();
    let end = digits.iter().position(|byte| !byte.is_ascii_digit());
    let digits = digits.get(..end.unwrap_or(digits.len()))?;
    std::str::from_utf8(digits).ok()?.parse().ok()
}

fn push_words(out: &mut String, text: &str) {
    for word in text.split_whitespace() {
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(word);
    }
}

impl Callback<State, ()> for Reader<'_> {
    fn handle_event(&mut self, event: CallbackEvent<'_>, _: Span<()>) -> Option<State> {
        match event {
            CallbackEvent::OpenStartTag { name } => {
                self.start = Start {
                    tag: Tag::of(name),
                    content: naive_next_state(name),
                    html: Foreign::html(name),
                    is_inline_html: is_inline_html(name),
                    ..Start::default()
                };
            }
            CallbackEvent::AttributeName { name } => {
                self.start.attribute = match name {
                    b"colspan" => Attribute::Columns,
                    b"rowspan" => Attribute::Rows,
                    _ => Attribute::Other,
                };
            }
            CallbackEvent::AttributeValue { value } => match self.start.attribute {
                Attribute::Columns => self.start.columns = number(value),
                Attribute::Rows => self.start.rows = number(value),
                Attribute::Other => {}
            },
            CallbackEvent::CloseStartTag { self_closing } => return self.open(self_closing),
            CallbackEvent::EndTag { name } => self.close(name),
            CallbackEvent::String { value } => self.text(&String::from_utf8_lossy(value)),
            _ => {}
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(html: &str) -> String {
        read(html, false).text
    }

    #[test]
    fn a_page_is_its_title_and_what_is_shown() {
        let page = read(
            "<!DOCTYPE html><html><head><title> Tom &amp;\n Jerry </title><style>p{a:b}</style>\
             <script>if (a < b) { document.write('<p>x</p>') }</script></head><body>\
             <h1>Cats</h1>\n<p>One <b>bold</b> cat,\n  two&nbsp;mice &lt;3</p><!-- no -->\
             <noscript><p>Enable JavaScript</p></noscript><p>End</body></html>",
            false,
        );
        assert_eq!(page.title, "Tom & Jerry");
        let twice = read("<title>a</title><title>b</title>c", false);
        assert_eq!((&*twice.title, &*twice.text), ("a", "c"));
        assert_eq!(page.text, "Cats\nOne bold cat, two mice <3\nEnd");
    }

    #[test]
    fn words_are_joined_and_parted_as_on_the_page() {
        assert_eq!(text("<b>bo</b>ld <i>it</i> <u> a</u>"), "bold it a");
        assert_eq!(
            text("a<br>b<br/>c<div><div>d</div></div>e"),
            "a\nb\nc\nd\ne"
        );
        assert_eq!(text("<ul><li>a<li> <p>b</p></ul>c"), "- a\n- b\nc");
        assert_eq!(
            text("<table><tr><th>a</th> <th>b</th></tr><tr><td>1<td>2</table>"),
            "a | b\n1 | 2"
        );
        let empty = "<table><tr><th></th><th>2019</th><th>2020</th></tr>\
             <tr><td>Rev</td><td>1</td><td>2</td></tr><tr><td>Tax</td><td> </td><td>9</td></tr>\
             <tr><td><p>a</p></td><td><p>b</p><p>c</p></td></tr></table>d";
        assert_eq!(
            text(empty),
            "| 2019 | 2020\nRev | 1 | 2\nTax | | 9\na | b\nc\nd"
        );
        assert_eq!(
            text("<center>a</center>b<button>c</button><button>d"),
            "a\nb c d"
        );
        assert_eq!(text("x<pre>  a\n    b\n</pre>c  d"), "x\n  a\n    b\nc d");
    }

    #[test]
    fn hidden_elements_end_where_they_do_in_a_browser() {
        assert_eq!(
            text("a<template>x<template>y</template>z</template>b"),
            "ab"
        );
        assert_eq!(text("a<svg><title>Icon</title><text>x</text></svg>b"), "ab");
        assert_eq!(text("a<svg/>b<svg><path></svg>c"), "abc");
        assert_eq!(text("a<svg><path><p>b</p>"), "a\nb", "never closed");
        assert_eq!(text("a<script>x"), "a");
        assert_eq!(text("a<script>x = '<!--</p>'</script>b"), "ab");
        for icon in ["title", "style", "script"] {
            let html = format!("a<svg><{icon}/><path/></svg><p>rest");
            assert_eq!(text(&html), "a\nrest", "{icon}");
        }
        assert_eq!(text("a<svg><title>x</svg>b"), "ab");
        let math = read("x<math><title/><mi>n</mi></math>y", false);
        assert_eq!((&*math.title, &*math.text), ("", "xny"));
        // In HTML a script's own start tag does not close it; in XHTML it does.
        let script = "<script src='a'/><p>b";
        assert_eq!((&*text(script), &*read(script, true).text), ("", "b"));
        assert_eq!(text("</template></svg></pre>a  b"), "a b", "never opened");
    }

    #[test]
    fn a_drawing_or_formula_ends_where_it_does_in_a_browser() {
        for (html, want) in [
            // Within other hidden elements.
            (
                "<template><svg><style/><path/></svg></template><p>rest",
                "rest",
            ),
            ("<template><svg><title/></svg></template><p>rest", "rest"),
            ("<template><svg><path></template>rest", "rest"),
            // HTML in a drawing is part of it.
            (
                "a<svg><foreignObject><p>A</p><b>B</b></foreignObject><style/><title/>\
                 <text>C</text></svg><p>rest",
                "a\nrest",
            ),
            // Never closed.
            (
                "<math><mi>x</mi><p>a</p><script>s='<script>'</script><p>rest",
                "x\na\nrest",
            ),
            (
                "<svg><path><table><tr><td>a<td>b</table><b>c</b> d",
                "a | b\nc d",
            ),
            ("<p>a <svg><path d=x><span>b</span> c</p>", "a b c"),
            ("<svg></p>rest", "rest"),
            ("<div><svg><path></div>rest", "rest"),
            ("<svg><math><svg></math>x</svg>rest", "rest"),
            ("<math><style>x</math>rest", "rest"),
        ] {
            let page = read(html, false);
            assert_eq!((&*page.title, &*page.text), ("", want), "{html}");
        }
    }

    #[test]
    fn a_value_stays_in_its_column() {
        for (rows, want) in [
            (
                "<tr><td rowspan=2>2024<td>Q1<td>10<tr><td>Q2<td>20<tr><td>2025<td>Q1<td>30",
                "2024 | Q1 | 10\n| Q2 | 20\n2025 | Q1 | 30",
            ),
            (
                "<tr><th colspan='2'>a<th>b<tr><td>1<td>2<td>3",
                "a | | b\n1 | 2 | 3",
            ),
            // Below the last cell of a row, and up to the end of the group.
            (
                "<tr><td>a<td rowspan=2>b<tr><td>c<tr><td>d<td>e",
                "a | b\nc\nd | e",
            ),
            (
                "<tbody><tr><td rowspan=0>a<td>b<tr><td>c<tr><td>d<tbody><tr><td>e",
                "a | b\n| c\n| d\ne",
            ),
            // A table in a cell.
            (
                "<tr><td>a<td><table><tr><td>b<td>c<tr><td>d</table><td>e<tr><td>f<td>g",
                "a |\nb | c\nd | e\nf | g",
            ),
            (
                "<tr><td><table><tr><td>a</table><td>b<tr><td><table></table><td>c",
                "a | b\n| c",
            ),
        ] {
            assert_eq!(text(&format!("<table>{rows}</table>")), want, "{rows}");
        }
        assert_eq!(text("<td>a<td>b"), "a | b");
        let empty = "<table><tr><td>a<table><tr></table><td>b</table>";
        assert_eq!(text(empty), "a | b");
        // Neither time nor space without end.
        let wide = "<tr><td rowspan=65534 colspan=1000>a<td>b".repeat(20_000);
        assert!(text(&wide).len() < 200_000);
    }

    #[test]
    fn xhtml_is_read_as_xml() {
        let xml = |text| read(text, true).text;
        assert_eq!(xml("<p>x<pre/>a   b\n\n c</p>"), "x\na b c");
        assert_eq!(
            xml("<p><![CDATA[a < b > c &amp; ]]> d</p><![CDATA[e"),
            "a < b > c &amp; d\ne"
        );
    }

    #[test]
    fn no_input_is_a_problem() {
        for html in [
            "",
            "<",
            "<>",
            "</",
            "<!",
            "<a href=",
            "<p",
            "&",
            "&#x110000;",
            "\0",
        ] {
            let _ = read(html, false);
        }
        // Slow, were any of them to take more than a pass.
        for deep in [
            "<div><template>",
            "<svg><title></math>",
            "<math><mi></svg>",
            "<table><td>",
        ] {
            let _ = text(&deep.repeat(100_000));
        }
    }
}
