//! Tool results as text the model reads.

use std::borrow::Cow;
use std::fmt::Write as _;

use rmcp::model::{CallToolResult, ContentBlock, ResourceContents};
use serde_json::Value;
use suada_tools::{ToolError, ToolOutput};

/// Stands in for an empty result, which some providers refuse.
const NO_CONTENT: &str = "[no content]";

/// Stands in for a block of a type this version does not know. Though
/// held in a text block, it is not text.
const UNSUPPORTED: &str = "[unsupported content]";

/// Longest server-written label or name repeated in our own values.
pub(crate) const MAX_LABEL_CHARS: usize = 128;

/// Converts a result. Its text is capped at `max_bytes`; one flagged as an
/// error becomes a [`ToolError`] with the same text.
pub(crate) fn output(
    tool: &str,
    mut result: CallToolResult,
    max_bytes: usize,
) -> Result<ToolOutput, ToolError> {
    let failed = result.is_error == Some(true);
    // `null` says no more than leaving it out.
    result.structured_content.take_if(|v| v.is_null());
    // Text alone is moved, not copied.
    if let [ContentBlock::Text(only)] = result.content.as_mut_slice()
        && result.structured_content.is_none()
        && only.text != UNSUPPORTED
    {
        let text = std::mem::take(&mut only.text);
        return finish(tool, text, failed, max_bytes).map(ToolOutput::text);
    }
    let rendered = render(&result.content);
    let mut text = rendered.text;
    if !rendered.has_text
        && let Some(structured) = &result.structured_content
    {
        if !text.is_empty() {
            text.push('\n');
        }
        // Writing to a `String` cannot fail.
        let _ = write!(text, "{structured}");
    }
    let output = ToolOutput::text(finish(tool, text, failed, max_bytes)?);
    Ok(if rendered.rich || result.structured_content.is_some() {
        output.with_structured(result)
    } else {
        output
    })
}

fn finish(tool: &str, text: String, failed: bool, max: usize) -> Result<String, ToolError> {
    let text = if text.is_empty() {
        NO_CONTENT.to_owned()
    } else {
        truncate(text, max)
    };
    if failed {
        return Err(ToolError::other(format!("mcp: {tool}: {text}")));
    }
    Ok(text)
}

struct Rendered {
    text: String,
    /// Some block was text, not only placeholders.
    has_text: bool,
    /// Some block was not a text block.
    rich: bool,
}

/// One block per line, in order.
fn render(content: &[ContentBlock]) -> Rendered {
    let mut out = Rendered {
        text: String::new(),
        has_text: false,
        rich: false,
    };
    for (i, block) in content.iter().enumerate() {
        if i > 0 {
            out.text.push('\n');
        }
        out.rich |= !matches!(block, ContentBlock::Text(t) if t.text != UNSUPPORTED);
        out.has_text |= write_block(&mut out.text, block);
    }
    out
}

/// Writes `block`, or a placeholder for it; says whether there was any text.
fn write_block(out: &mut String, block: &ContentBlock) -> bool {
    // Writing to a `String` cannot fail.
    let _ = match block {
        ContentBlock::Text(t) => {
            out.push_str(&t.text);
            return !t.text.is_empty() && t.text != UNSUPPORTED;
        }
        ContentBlock::Image(i) => write_media(out, "image", &i.mime_type, &i.data),
        ContentBlock::Audio(a) => write_media(out, "audio", &a.mime_type, &a.data),
        ContentBlock::ResourceLink(link) => write!(out, "[resource_link {}]", link.uri),
        ContentBlock::Resource(r) => match &r.resource {
            ResourceContents::TextResourceContents { uri, text, .. } if !text.is_empty() => {
                let _ = write!(out, "[resource {uri}]\n{text}");
                return true;
            }
            ResourceContents::TextResourceContents { uri, mime_type, .. }
            | ResourceContents::BlobResourceContents { uri, mime_type, .. } => match mime_type {
                Some(mime) => write!(out, "[resource {uri} {mime}]"),
                None => write!(out, "[resource {uri}]"),
            },
            _ => write!(out, "[resource]"),
        },
        _ => write!(out, "{UNSUPPORTED}"),
    };
    false
}

fn write_media(out: &mut String, kind: &str, mime: &str, base64: &str) -> std::fmt::Result {
    write!(out, "[{kind} {mime}, ")?;
    write_size(out, decoded_len(base64))?;
    out.push(']');
    Ok(())
}

/// Bytes `base64` decodes to, from its length.
fn decoded_len(base64: &str) -> usize {
    let digits = base64.trim_end_matches('=').len();
    digits / 4 * 3 + (digits % 4).saturating_sub(1)
}

#[expect(
    clippy::cast_precision_loss,
    reason = "one decimal of a size under 2^52 bytes"
)]
fn write_size(out: &mut String, bytes: usize) -> std::fmt::Result {
    match bytes {
        0..0x400 => write!(out, "{bytes} B"),
        0x400..0x10_0000 => write!(out, "{:.1} KB", bytes as f64 / 1024.0),
        _ => write!(out, "{:.1} MB", bytes as f64 / (1024.0 * 1024.0)),
    }
}

/// At most `max` bytes of `text`, then how many are missing. What is kept is
/// copied, so a history does not hold on to the whole of a cut result.
pub(crate) fn truncate<'a>(text: impl Into<Cow<'a, str>>, max: usize) -> String {
    let text = text.into();
    if text.len() <= max {
        return text.into_owned();
    }
    let kept = &text[..text.floor_char_boundary(max)];
    let omitted = text.len() - kept.len();
    format!("{kept}\n[truncated: {omitted} bytes omitted]")
}

/// The first `max` characters of `s`.
pub(crate) fn clip_chars(s: &str, max: usize) -> &str {
    s.char_indices().nth(max).map_or(s, |(i, _)| &s[..i])
}

/// Server-written `s`, cut for a label.
pub(crate) fn clip(s: &str) -> String {
    clip_chars(s, MAX_LABEL_CHARS).to_owned()
}

/// A `tools/call` result `rmcp` could not decode, read block by block: one
/// block of a type it does not know must not cost the rest. `None` when the
/// value is no tool result.
pub(crate) fn read_leniently(value: Value) -> Option<CallToolResult> {
    let Value::Object(mut fields) = value else {
        return None;
    };
    let content = fields.remove("content");
    let structured = fields.remove("structuredContent");
    let is_error = fields.remove("isError").and_then(|v| v.as_bool());
    if content.is_none() && structured.is_none() && is_error.is_none() {
        // `{}`, or metadata alone, is an empty result.
        fields.remove("_meta");
        fields.remove("resultType");
        return fields.is_empty().then(CallToolResult::default);
    }
    let blocks = match content {
        Some(Value::Array(blocks)) => blocks,
        None | Some(Value::Null) => Vec::new(),
        Some(_) => return None,
    };
    let mut result = CallToolResult::default();
    result.content = blocks
        .into_iter()
        .map(|block| {
            serde_json::from_value(block).unwrap_or_else(|_| ContentBlock::text(UNSUPPORTED))
        })
        .collect();
    result.structured_content = structured;
    result.is_error = is_error;
    Some(result)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn result(value: Value) -> CallToolResult {
        serde_json::from_value(value).unwrap()
    }

    #[test]
    fn a_cut_text_ends_on_a_character_and_says_what_is_missing() {
        assert_eq!(truncate("abc", 3), "abc");
        // "é" is 2 bytes: a cut at 2 falls inside the second, so 1 byte of
        // "aé" stays and 2 + 1 go.
        assert_eq!(truncate("aéb", 2), "a\n[truncated: 3 bytes omitted]");
        assert_eq!(truncate("ab", 0), "\n[truncated: 2 bytes omitted]");
        assert!(truncate("a".repeat(1 << 20), 10).capacity() < 100);
    }

    #[test]
    fn sizes_come_from_the_base64_length() {
        for (encoded, len) in [("", 0), ("QQ==", 1), ("QUI=", 2), ("QUJD", 3), ("QQ", 1)] {
            assert_eq!(decoded_len(encoded), len, "{encoded}");
        }
        for (bytes, want) in [(1023, "1023 B"), (1536, "1.5 KB"), (3 << 20, "3.0 MB")] {
            let mut out = String::new();
            write_size(&mut out, bytes).unwrap();
            assert_eq!(out, want);
        }
    }

    #[test]
    fn only_results_with_more_than_text_carry_a_payload() {
        let plain = result(json!({"content": [
            {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}));
        let out = output("t", plain, 100).unwrap();
        assert_eq!(out.text, "a\nb");
        assert!(out.structured::<CallToolResult>().is_none());

        let rich = result(json!({
            "content": [{"type": "text", "text": "a"}],
            "structuredContent": {"n": 1}}));
        let out = output("t", rich, 100).unwrap();
        assert_eq!(out.text, "a", "text wins over the structured copy of it");
        let payload = out.structured::<CallToolResult>().unwrap();
        assert_eq!(payload.structured_content, Some(json!({"n": 1})));
    }

    #[test]
    fn structured_content_is_shown_when_no_block_has_text() {
        for (content, want) in [
            (json!([]), r#"{"n":1}"#),
            (json!([{"type": "text", "text": ""}]), r#"{"n":1}"#),
            (
                json!([{"type": "hologram"}]),
                "[unsupported content]\n{\"n\":1}",
            ),
        ] {
            let reply = json!({"content": content, "structuredContent": {"n": 1}});
            let out = output("t", read_leniently(reply).unwrap(), 100).unwrap();
            assert_eq!(out.text, want);
        }
        let null = read_leniently(json!({"structuredContent": null})).unwrap();
        assert_eq!(output("t", null, 100).unwrap().text, NO_CONTENT);
        let unknown = read_leniently(json!({"content": [{"type": "hologram"}]})).unwrap();
        let out = output("t", unknown, 100).unwrap();
        assert!(out.structured::<CallToolResult>().is_some());
    }

    #[test]
    fn a_block_of_an_unknown_type_does_not_cost_the_rest() {
        let got = read_leniently(json!({"content": [
            {"type": "text", "text": "a"}, {"type": "hologram"}], "isError": true}))
        .unwrap();
        let err = output("t", got, 100).unwrap_err();
        assert_eq!(err.message(), "mcp: t: a\n[unsupported content]");
        assert!(read_leniently(json!({"weather": 1})).is_none());
        assert!(read_leniently(json!({"content": "text"})).is_none());
        let empty = read_leniently(json!({"_meta": {}})).unwrap();
        assert_eq!(output("t", empty, 100).unwrap().text, NO_CONTENT);
    }
}
