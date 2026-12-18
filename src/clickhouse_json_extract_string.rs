use std::fmt::Write as _;

use datafusion_common::arrow::array::{StringArray, StringBuilder};
use datafusion_common::arrow::datatypes::DataType;
use datafusion_common::Result as DataFusionResult;
use datafusion_expr::{ColumnarValue, ScalarFunctionArgs, ScalarUDFImpl, Signature, Volatility};
use jiter::{Jiter, Peek};

use crate::common::{
    get_err, invoke, invoke_array_scalars_direct, jiter_json_find, return_type_check, GetError, JsonPath,
};
use crate::common_macros::make_udf_function;

make_udf_function!(
    ClickhouseJsonExtractString,
    clickhouse_json_extract_string,
    clickhouse_json_extract_string_udf,
    json_data path,
    r#"Get the value at a JSON "path" as text, as `ClickHouse`'s `JSONExtractString` gives it"#
);

/// `clickhouse_json_extract_string(json, path...)`: the value at `path` as `ClickHouse`'s
/// `JSONExtractString` gives it, from one pass over the document up to that value.
///
/// - A string is its unescaped text. `true` and `false` are their text.
/// - A number is `ClickHouse`'s text of it: an integer keeps its digits (`-0` is `0`), and a
///   number with a fraction or an exponent is the shortest text that reads back as the same
///   `f64`, in plain form from `1e-6` up to below `1e21` and in exponent form outside it
///   (`0.0001`, `200000`, `1e-7`, `1.5e300`).
/// - An object or an array is compact text with its numbers written as above and its strings
///   escaped as `ClickHouse` escapes them.
/// - `null`, a missing path, and a value that is not valid JSON give `''`, as does a number in
///   the value that `ClickHouse` cannot read: an integer outside `i64` and `u64`, or a float that
///   is not finite. The document is read only up to the end of the value, as `json_get` reads it,
///   where `ClickHouse` reads it all first: text that is not valid JSON after the value gives the
///   value here and `''` in `ClickHouse`.
/// - A NULL document or a NULL path element gives NULL.
///
/// Path elements are those of `json_get`: a key, or an array index that counts from 0, negative
/// from the end.
#[derive(Debug, PartialEq, Eq, Hash)]
pub(super) struct ClickhouseJsonExtractString {
    signature: Signature,
    aliases: [String; 1],
}

impl Default for ClickhouseJsonExtractString {
    fn default() -> Self {
        Self {
            signature: Signature::variadic_any(Volatility::Immutable),
            aliases: ["clickhouse_json_extract_string".to_string()],
        }
    }
}

impl ScalarUDFImpl for ClickhouseJsonExtractString {
    fn name(&self) -> &str {
        self.aliases[0].as_str()
    }

    fn signature(&self) -> &Signature {
        &self.signature
    }

    fn return_type(&self, arg_types: &[DataType]) -> DataFusionResult<DataType> {
        return_type_check::<StringArray>(arg_types, self.name(), DataType::Utf8)
    }

    fn invoke_with_args(&self, args: ScalarFunctionArgs) -> DataFusionResult<ColumnarValue> {
        let mut buf = String::new();
        let append = |json: Option<&str>, path: &[JsonPath], builder: &mut StringBuilder| {
            if extract_into(json, path, &mut buf) {
                builder.append_value(&buf);
            } else {
                builder.append_null();
            }
        };
        if let Some(result) = invoke_array_scalars_direct::<StringArray>(&args.args, append)? {
            return Ok(result);
        }
        invoke::<StringArray>(&args.args, extract)
    }

    fn aliases(&self) -> &[String] {
        &self.aliases
    }

    fn placement(&self, args: &[datafusion_expr::ExpressionPlacement]) -> datafusion_expr::ExpressionPlacement {
        // If the first argument is a column and the remaining arguments are literals (a path)
        // then we can push this UDF down to the leaf nodes.
        if args.len() >= 2
            && matches!(args[0], datafusion_expr::ExpressionPlacement::Column)
            && args[1..]
                .iter()
                .all(|arg| matches!(arg, datafusion_expr::ExpressionPlacement::Literal))
        {
            datafusion_expr::ExpressionPlacement::MoveTowardsLeafNodes
        } else {
            datafusion_expr::ExpressionPlacement::KeepInPlace
        }
    }
}

fn extract(json: Option<&str>, path: &[JsonPath]) -> Result<String, GetError> {
    let mut buf = String::new();
    if extract_into(json, path, &mut buf) {
        Ok(buf)
    } else {
        get_err!()
    }
}

/// Write the text of the value at `path` into `buf`, `''` when there is none. Returns false for
/// a NULL result: a NULL document or a NULL path element.
fn extract_into(json: Option<&str>, path: &[JsonPath], buf: &mut String) -> bool {
    buf.clear();
    if json.is_none() || path.iter().any(|p| matches!(p, JsonPath::None)) {
        return false;
    }
    if let Some((mut jiter, peek)) = jiter_json_find(json, path) {
        if write_top(&mut jiter, peek, buf).is_err() {
            buf.clear();
        }
    }
    true
}

/// Write the value asked for: a string unescaped, `null` as nothing, anything else as `write_value`.
fn write_top(jiter: &mut Jiter, peek: Peek, out: &mut String) -> Result<(), GetError> {
    match peek {
        Peek::String => out.push_str(jiter.known_str()?),
        Peek::Null => jiter.known_null()?,
        _ => write_value(jiter, peek, out)?,
    }
    Ok(())
}

/// Deepest nesting of objects and arrays in a value `ClickHouse` writes; a deeper value gives `''`.
const MAX_DEPTH: usize = 1000;

/// Write a value inside an object or an array, or a value asked for that is not a string or `null`.
/// Nested objects and arrays are walked with a stack of their own, not by recursion, so deep
/// input cannot overflow the thread's stack.
fn write_value(jiter: &mut Jiter, mut peek: Peek, out: &mut String) -> Result<(), GetError> {
    // One entry per open container: true for an object, false for an array.
    let mut open: Vec<bool> = Vec::new();
    loop {
        // Write the value at `peek`, or open it when it is a non-empty object or array.
        match peek {
            Peek::Object | Peek::Array if open.len() >= MAX_DEPTH => return get_err!(),
            Peek::Object => {
                out.push('{');
                if let Some(key) = jiter.known_object()? {
                    write_escaped(key, out);
                    out.push(':');
                    open.push(true);
                    peek = jiter.peek()?;
                    continue;
                }
                out.push('}');
            }
            Peek::Array => {
                out.push('[');
                if let Some(child) = jiter.known_array()? {
                    open.push(false);
                    peek = child;
                    continue;
                }
                out.push(']');
            }
            Peek::String => {
                let s = jiter.known_str()?;
                write_escaped(s, out);
            }
            Peek::Null => {
                jiter.known_null()?;
                out.push_str("null");
            }
            Peek::True | Peek::False => {
                let b = jiter.known_bool(peek)?;
                out.push_str(if b { "true" } else { "false" });
            }
            _ => {
                let bytes = jiter.known_number_bytes(peek)?;
                if !write_short_decimal(bytes, out) {
                    write_number(check_number(bytes)?, out);
                }
            }
        }
        // A value is complete: move to the next member of the innermost open container,
        // closing each one that has no more.
        loop {
            match open.last() {
                None => return Ok(()),
                Some(true) => {
                    if let Some(key) = jiter.next_key()? {
                        out.push(',');
                        write_escaped(key, out);
                        out.push(':');
                        peek = jiter.peek()?;
                        break;
                    }
                    out.push('}');
                }
                Some(false) => {
                    if let Some(child) = jiter.array_step()? {
                        out.push(',');
                        peek = child;
                        break;
                    }
                    out.push(']');
                }
            }
            open.pop();
        }
    }
}

/// Write an integer of up to 18 characters other than `-0` as it is, and a number with a
/// fraction, no exponent and at most 15 significant digits whose value is 0 or at least `1e-6`
/// as its text without the fraction's trailing zeros. Such a number reads back as the same
/// digits, so this is the text `write_number` gives. Returns false, writing nothing, for any
/// other number.
fn write_short_decimal(bytes: &[u8], out: &mut String) -> bool {
    let Ok(text) = std::str::from_utf8(bytes) else {
        return false;
    };
    let Some((int, frac)) = text.split_once('.') else {
        // An integer of up to 18 digits fits in `i64` and is written as it is, but for `-0`.
        if text.len() <= 18 && text != "-0" && bytes.iter().all(|b| b.is_ascii_digit() || *b == b'-') {
            out.push_str(text);
            return true;
        }
        return false;
    };
    if frac.bytes().any(|b| !b.is_ascii_digit()) {
        return false;
    }
    let frac = frac.trim_end_matches('0');
    let int_digits = int.trim_start_matches('-').trim_start_matches('0');
    let significant = if int_digits.is_empty() {
        let leading = frac.len() - frac.trim_start_matches('0').len();
        if !frac.is_empty() && leading > 5 {
            return false;
        }
        frac.len() - leading
    } else {
        int_digits.len() + frac.len()
    };
    if significant > 15 {
        return false;
    }
    out.push_str(int);
    if !frac.is_empty() {
        out.push('.');
        out.push_str(frac);
    }
    true
}

#[derive(Clone, Copy)]
enum Number {
    Int(i64),
    UInt(u64),
    Float(f64),
}

/// Read the text of a JSON number: an integer that fits in `i64` or `u64`, or a finite float.
fn check_number(bytes: &[u8]) -> Result<Number, GetError> {
    let s = std::str::from_utf8(bytes).map_err(|_| GetError)?;
    if bytes.iter().any(|b| matches!(b, b'.' | b'e' | b'E')) {
        let f: f64 = s.parse().map_err(|_| GetError)?;
        if f.is_finite() {
            Ok(Number::Float(f))
        } else {
            get_err!()
        }
    } else if let Ok(i) = s.parse::<i64>() {
        Ok(Number::Int(i))
    } else {
        s.parse::<u64>().map(Number::UInt).map_err(|_| GetError)
    }
}

fn write_number(n: Number, out: &mut String) {
    match n {
        Number::Int(i) => {
            let _ = write!(out, "{i}");
        }
        Number::UInt(u) => {
            let _ = write!(out, "{u}");
        }
        Number::Float(f) => write_float(f, out),
    }
}

/// The shortest text that reads back as `f`, in plain form when `1e-6 <= |f| < 1e21`, else in
/// exponent form with no `+` (`1e21`, `1e-7`). When two shortest texts are equally close to `f`,
/// the one with the even last digit, as `ClickHouse` writes it (ryu; Rust's `{}` rounds up).
fn write_float(f: f64, out: &mut String) {
    if f == 0.0 {
        out.push_str(if f.is_sign_negative() { "-0" } else { "0" });
        return;
    }
    if f < 0.0 {
        out.push('-');
    }
    // ryu writes `d.ddd`, `0.000ddd` or `d.ddde±N`; take its digits and the power of ten of
    // the first one.
    let mut buf = ryu::Buffer::new();
    let text = buf.format_finite(f.abs());
    let (mantissa, exp) = text.split_once('e').unwrap_or((text, "0"));
    let exp: i32 = exp.parse().unwrap_or_default();
    let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
    let all = format!("{int}{frac}");
    let digits = all.trim_start_matches('0');
    let leading = all.len() - digits.len();
    let digits = digits.trim_end_matches('0');
    let power = i32::try_from(int.len()).unwrap_or_default() - i32::try_from(leading).unwrap_or_default() - 1 + exp;
    if (-6..=20).contains(&power) {
        if power < 0 {
            out.push_str("0.");
            for _ in power..-1 {
                out.push('0');
            }
            out.push_str(digits);
        } else {
            let int_len = usize::try_from(power).unwrap_or_default() + 1;
            if digits.len() <= int_len {
                out.push_str(digits);
                for _ in digits.len()..int_len {
                    out.push('0');
                }
            } else {
                out.push_str(&digits[..int_len]);
                out.push('.');
                out.push_str(&digits[int_len..]);
            }
        }
    } else {
        out.push_str(&digits[..1]);
        if digits.len() > 1 {
            out.push('.');
            out.push_str(&digits[1..]);
        }
        let _ = write!(out, "e{power}");
    }
}

/// A string in quotes, escaped as `ClickHouse` escapes one in JSON text: `"` and `\`, the short
/// escapes `\b \f \n \r \t`, any other control character as `\u00XX` in upper case, and
/// U+2028 and U+2029. Everything else, `/` included, is written as it is.
fn write_escaped(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if c < ' ' => {
                let _ = write!(out, "\\u{:04X}", u32::from(c));
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::test_util::assert_direct_matches_owned;
    use datafusion_common::ScalarValue;

    fn get(json: &str, path: &[JsonPath]) -> Option<String> {
        extract(Some(json), path).ok()
    }

    fn k(key: &str) -> JsonPath<'_> {
        JsonPath::from(key)
    }

    /// Floats where two shortest texts are equally close: `ClickHouse` 26.3 writes the even
    /// last digit.
    #[test]
    fn float_ties_take_the_even_digit() {
        for (value, ch) in [
            ("666231788312989.25", "666231788312989.2"),
            ("1734567890123456.25", "1734567890123456.2"),
            ("132393573092872.62", "132393573092872.62"),
            ("680916710136.2812", "680916710136.2812"),
            ("148656287264405.12", "148656287264405.12"),
            ("-666231788312989.25", "-666231788312989.2"),
        ] {
            assert_eq!(
                get(&format!(r#"{{"k":{value}}}"#), &[k("k")]).as_deref(),
                Some(ch),
                "{value}"
            );
        }
    }

    /// `ClickHouse` 26.3 writes a value nested up to 1000 levels and gives `''` for a deeper one,
    /// however deep the path to it is. Much deeper input must not overflow the stack.
    #[test]
    fn nesting_deeper_than_1000_is_empty() {
        let nested = |n: usize| format!("{}{}", "[".repeat(n), "]".repeat(n));
        let len = |doc: String, path: &[JsonPath]| get(&doc, path).map(|s| s.len());
        assert_eq!(len(format!(r#"{{"k":{}}}"#, nested(1000)), &[k("k")]), Some(2000));
        assert_eq!(len(format!(r#"{{"k":{}}}"#, nested(1001)), &[k("k")]), Some(0));
        assert_eq!(
            len(format!(r#"{{"a":{{"k":{}}}}}"#, nested(1000)), &[k("a"), k("k")]),
            Some(2000)
        );
        assert_eq!(len(nested(1001), &[JsonPath::Index(0)]), Some(2000));
        assert_eq!(len(format!(r#"{{"k":{}}}"#, nested(100_000)), &[k("k")]), Some(0));
    }

    /// Values and `ClickHouse` 26.3's `JSONExtractString('{"k":<value>}', 'k')` of each.
    #[test]
    fn values_match_clickhouse() {
        let cases = [
            (r#""abc""#, "abc"),
            (r#""a\"b\\c\/dé\n\t\u0001""#, "a\"b\\c/d\u{e9}\n\t\u{1}"),
            (r#""""#, ""),
            ("0", "0"),
            ("-0", "0"),
            ("-0.0", "-0"),
            ("-0e0", "-0"),
            ("7", "7"),
            ("-12", "-12"),
            ("1.0", "1"),
            ("200000.0", "200000"),
            ("1E2", "100"),
            ("1.0e+2", "100"),
            ("1E-0", "1"),
            ("0.1e1", "1"),
            ("1.10", "1.1"),
            ("-12.50", "-12.5"),
            ("0.1", "0.1"),
            ("0.000001", "0.000001"),
            ("1.5e-6", "0.0000015"),
            ("0.0000001", "1e-7"),
            ("5e-7", "5e-7"),
            ("9.99e-7", "9.99e-7"),
            ("0.00000099", "9.9e-7"),
            ("-1.25e-7", "-1.25e-7"),
            ("1e-4", "0.0001"),
            ("1e-5", "0.00001"),
            ("1e15", "1000000000000000"),
            ("1e16", "10000000000000000"),
            ("1e20", "100000000000000000000"),
            ("123456789e12", "123456789000000000000"),
            ("1e21", "1e21"),
            ("1.5e300", "1.5e300"),
            ("5e-324", "5e-324"),
            ("1.7976931348623157e308", "1.7976931348623157e308"),
            ("123456789012345678", "123456789012345678"),
            ("9223372036854775807", "9223372036854775807"),
            ("9223372036854775808", "9223372036854775808"),
            ("18446744073709551615", "18446744073709551615"),
            ("-9223372036854775808", "-9223372036854775808"),
            ("3.141592653589793", "3.141592653589793"),
            ("0.30000000000000004", "0.30000000000000004"),
            ("true", "true"),
            ("false", "false"),
            ("null", ""),
            ("{}", "{}"),
            ("[]", "[]"),
            (
                r#"{ "a" : 1.50 , "b" : [ 1E2 , "x y" , null , true ] }"#,
                r#"{"a":1.5,"b":[100,"x y",null,true]}"#,
            ),
            (
                r#"[ "a b" , 1.50, -0, -0.0, {"c":"é\/"} ]"#,
                "[\"a b\",1.5,0,-0,{\"c\":\"\u{e9}/\"}]",
            ),
            (r#"{"a":"\u0001\n\"q\""}"#, r#"{"a":"\u0001\n\"q\""}"#),
            (
                r#"{"a":"\b\f\r\t\u001f\u007f   😀 <>&"}"#,
                "{\"a\":\"\\b\\f\\r\\t\\u001F\u{7f}\\u2028\\u2029 \u{1f600} <>&\"}",
            ),
            (r#"{"a\"b":1,"a\"b":2}"#, r#"{"a\"b":1,"a\"b":2}"#),
            (r#"{"x":1,"x":2}"#, r#"{"x":1,"x":2}"#),
            (r#"{"a":[]}"#, r#"{"a":[]}"#),
            ("[1.0,2.50e1]", "[1,25]"),
            ("0.000", "0"),
            ("-0.000", "-0"),
            ("0.0000010", "0.000001"),
            ("0.00000010", "1e-7"),
            ("123456789012345.0", "123456789012345"),
            ("1234567890123456.0", "1234567890123456"),
            ("12345678901234567.5", "12345678901234568"),
            ("0.1234567890123456", "0.1234567890123456"),
            ("0.123456789012345", "0.123456789012345"),
            ("-5.000", "-5"),
            ("100.100", "100.1"),
            // Out of range for ClickHouse: no value.
            ("18446744073709551616", ""),
            ("-9223372036854775809", ""),
            ("1e400", ""),
            (r#"{"a":1e400}"#, ""),
            (r#"{"a":123456789012345678901234567890}"#, ""),
            (r#""\ud800""#, ""),
        ];
        for (value, expected) in cases {
            let doc = format!(r#"{{"k":{value}}}"#);
            assert_eq!(get(&doc, &[k("k")]).as_deref(), Some(expected), "{value}");
        }
    }

    /// The document is read up to the end of the value. `ClickHouse` 26.3 gives `''` for each of
    /// these, which it reads as a whole first.
    #[test]
    fn the_document_is_read_up_to_the_value() {
        for doc in [
            r#"{"k":"x"} trailing"#,
            r#"{"k":"x",}"#,
            r#"{"k":"x","z":1e400}"#,
            r#"{"z":1e400,"k":"x"}"#,
            r#"{"k":"x","z":}"#,
            r#"{"z":18446744073709551616,"k":"x"}"#,
        ] {
            assert_eq!(get(doc, &[k("k")]).as_deref(), Some("x"), "{doc}");
        }
        for doc in [
            "not json",
            "",
            r#"{"k":[1, 1e400]}"#,
            r#"{"k":{"a":"x""#,
            r#"{"z":"\ud800","k":"x"}"#,
        ] {
            assert_eq!(get(doc, &[k("k")]).as_deref(), Some(""), "{doc}");
        }
    }

    #[test]
    fn paths() {
        let doc = r#"{"k":1,"k":2,"a":[10,{"b":"x"},[1.50]],"o":{"p":{"q":-0.0}}}"#;
        // The first of two equal keys.
        assert_eq!(get(doc, &[k("k")]).as_deref(), Some("1"));
        assert_eq!(get(doc, &[k("a"), JsonPath::Index(0)]).as_deref(), Some("10"));
        assert_eq!(get(doc, &[k("a"), JsonPath::Index(1), k("b")]).as_deref(), Some("x"));
        assert_eq!(get(doc, &[k("a"), JsonPath::Index(-1)]).as_deref(), Some("[1.5]"));
        assert_eq!(get(doc, &[k("a"), k("2")]).as_deref(), Some("[1.5]"));
        assert_eq!(get(doc, &[k("o"), k("p"), k("q")]).as_deref(), Some("-0"));
        assert_eq!(get(doc, &[k("o")]).as_deref(), Some(r#"{"p":{"q":-0}}"#));
        // The whole document.
        assert_eq!(get(r#" "a b" "#, &[]).as_deref(), Some("a b"));
        assert_eq!(get("[ 1.0 ]", &[]).as_deref(), Some("[1]"));
        // Missing, or the wrong type on the way: ''.
        for path in [
            vec![k("missing")],
            vec![k("a"), JsonPath::Index(3)],
            vec![k("a"), JsonPath::Index(-4)],
            vec![k("k"), k("x")],
            vec![k("a"), k("b")],
            vec![k("o"), JsonPath::Index(0)],
        ] {
            assert_eq!(get(doc, &path).as_deref(), Some(""), "{path:?}");
        }
        // NULL in, NULL out.
        assert_eq!(extract(None, &[k("k")]).ok(), None);
        assert_eq!(get(doc, &[JsonPath::None]), None);
    }

    #[test]
    fn direct_builder_matches_owned_results() {
        let rows = [
            Some(r#"{"a":"escaped\nvalue","b":null,"c":["x",{"d":1.50}]}"#),
            Some(r#"{"a":42,"b":"plain","c":[]}"#),
            Some(r#"{"a":"","c":"text"}"#),
            Some("invalid"),
            None,
        ];
        let paths = vec![
            vec![],
            vec![ScalarValue::Utf8(Some("a".to_owned()))],
            vec![ScalarValue::Utf8(Some("b".to_owned()))],
            vec![ScalarValue::Utf8(Some("missing".to_owned()))],
            vec![ScalarValue::Utf8(Some("c".to_owned())), ScalarValue::Int64(Some(1))],
            vec![ScalarValue::Utf8(None)],
        ];
        let mut buf = String::new();
        let append = |json: Option<&str>, path: &[JsonPath], builder: &mut StringBuilder| {
            if extract_into(json, path, &mut buf) {
                builder.append_value(&buf);
            } else {
                builder.append_null();
            }
        };
        assert_direct_matches_owned::<StringArray>(&rows, &paths, append, extract);
    }
}
