//! Tests of the template interpreter. The expected outputs are what Python's
//! jinja2 3.1 gives, set up as Hugging Face does.

use super::*;
use crate::json::Json;

/// The variables of the tests.
const VARIABLES: &str = r#"{"name": "Ada", "empty": "", "none": null, "yes": true, "no": false,
    "n": 7, "f": 2.5, "items": ["b", "A", "c"], "nums": [3, 1, 2, 2],
    "nested": [{"k": "x", "v": 2}, {"k": "y", "v": 1}, {"k": "x", "v": 3}],
    "d": {"one": 1, "two": [1, 2], "three": {"a": null}},
    "text": "  Hello, World \n", "msg": {"role": "user", "content": "hi"},
    "ids": [1234567890123456789, 18446744073709551615, 20.0, 1e-7]}"#;

fn render(source: &str) -> Result<Text> {
    let variables = Json::parse(VARIABLES).unwrap();
    let Json::Object(variables) = &variables else {
        unreachable!("the variables are an object")
    };
    let variables = variables.iter();
    let variables = variables.map(|(name, value)| (name.as_str(), Value::from_json(value)));
    Template::parse(source)?.render(variables.collect())
}

#[test]
fn templates_give_what_jinja_gives() {
    let cases = [
        (
            "{{ name }} {{ missing }} {{ none }} {{ yes }} {{ n }} {{ f }} {{ items }} {{ d }}",
            "Ada  None True 7 2.5 ['b', 'A', 'c'] {'one': 1, 'two': [1, 2], 'three': {'a': None}}",
        ),
        (
            "{{ 'a' ~ 1 ~ none ~ true }}|{{ 1 + 2 * 3 - 4 / 2 }}|{{ 7 // 2 }} {{ -7 // 2 }} {{ -7 % 3 }} {{ 2 ** 10 }} {{ 1.0 }} {{ 1e20 }} {{ 0.00001 }}",
            "a1NoneTrue|5.0|3 -4 2 1024 1.0 1e+20 1e-05",
        ),
        (
            "{{ n if yes else 'x' }}|{{ 'a' if no }}|{{ no or 'dflt' }}|{{ yes and 'both' }}|{{ not yes }}",
            "7||dflt|both|False",
        ),
        (
            "{{ 1 < 2 <= 2 }} {{ 'a' in 'cat' }} {{ 'z' not in items }} {{ 'one' in d }} {{ n == 7.0 }} {{ [1,2] == [1,2] }} {{ missing == none }}",
            "True True True True True True False",
        ),
        (
            "{{ items[0] }}{{ items[-1] }}{{ items[9] }}|{{ d.one }}{{ d['two'][1] }}{{ d.nope }}|{{ name[0] }}{{ name[-1] }}",
            "bc|12|Aa",
        ),
        (
            "{{ items[1:] }}{{ items[::-1] }}{{ name[1:] }}{{ name[:-1] }}{{ name[::2] }}{{ nums[:2] }}{{ nums[-2:] }}",
            "['A', 'c']['c', 'A', 'b']daAdAa[3, 1][2, 2]",
        ),
        (
            "{% if n > 5 %}big{% elif n > 2 %}mid{% else %}small{% endif %}",
            "big",
        ),
        (
            "{% for x in items %}{{ loop.index }}{{ loop.index0 }}{{ loop.first }}{{ loop.last }}{{ loop.revindex }}{{ loop.length }}{{ x }};{% endfor %}",
            "10TrueFalse33b;21FalseFalse23A;32FalseTrue13c;",
        ),
        (
            "{% for x in [] %}x{% else %}none{% endfor %}|{% for k, v in d.items() %}{{ k }}={{ v }},{% endfor %}|{% for x in nums if x > 1 %}{{ x }}{% endfor %}",
            "none|one=1,two=[1, 2],three={'a': None},|322",
        ),
        (
            "{% for x in nums %}{% if x == 1 %}{% continue %}{% endif %}{{ x }}{% if loop.index == 3 %}{% break %}{% endif %}{% endfor %}",
            "32",
        ),
        (
            "{% for x in items %}{{ loop.previtem }}<{{ x }}>{{ loop.nextitem }} {{ loop.cycle('o','e') }} {% endfor %}",
            "<b>A o b<A>c e A<c> o ",
        ),
        (
            "{% set a = 1 %}{% for x in nums %}{% set a = x %}{% endfor %}{{ a }}{% set ns = namespace(v=0) %}{% for x in nums %}{% set ns.v = ns.v + x %}{% endfor %}{{ ns.v }}",
            "18",
        ),
        (
            "{% set a, b = 1, [2] %}{{ a }}{{ b }}{% set t %}block {{ n }}{% endset %}{{ t | upper }}",
            "1[2]BLOCK 7",
        ),
        (
            "{% macro m(x, y='d', z=none) %}[{{ x }}{{ y }}{{ z }}]{% endmacro %}{{ m(1) }}{{ m(1, 2) }}{{ m('q', z=3) }}{{ m(y=1, x=2) }}",
            "[1dNone][12None][qd3][21None]",
        ),
        (
            "{% macro fact(k) %}{% if k <= 1 %}1{% else %}{{ k * (fact(k - 1) | int) }}{% endif %}{% endmacro %}{{ fact(6) }}",
            "720",
        ),
        (
            "{% filter upper %}shout {{ name }}{% endfilter %}{# a comment #}{% raw %}{{ raw }}{% endraw %}",
            "SHOUT ADA{{ raw }}",
        ),
        (
            "{{ text | trim }}|{{ text.strip() }}|{{ text.lstrip() }}|{{ text.rstrip() }}|{{ 'xxaxx'.strip('x') }}|{{ text | upper }}|{{ text | lower }}|{{ 'ab cd' | title }}|{{ 'aB' | capitalize }}",
            "Hello, World|Hello, World|Hello, World \n|  Hello, World|a|  HELLO, WORLD \n|  hello, world \n|Ab Cd|Ab",
        ),
        (
            "{{ items | length }}{{ 'é中' | length }}{{ d | count }}|{{ missing | default('q') }}{{ '' | default('e', true) }}{{ none | default('n') }}{{ none | d('z', boolean=true) }}",
            "323|qeNonez",
        ),
        (
            "{{ items | join(', ') }}|{{ nested | join('-', attribute='k') }}|{{ items | first }}{{ items | last }}|{{ items | sort }}|{{ nums | sort(reverse=true) }}|{{ nested | sort(attribute='v') | map(attribute='v') | list }}",
            "b, A, c|x-y-x|bc|['A', 'b', 'c']|[3, 2, 2, 1]|[1, 2, 3]",
        ),
        (
            "{{ nums | unique | list }}|{{ nums | sum }}|{{ nums | min }}{{ nums | max }}|{{ items | reverse | list }}|{{ 'abc' | reverse }}|{{ 'abc' | list }}",
            "[3, 1, 2]|8|13|['c', 'A', 'b']|cba|['a', 'b', 'c']",
        ),
        (
            "{{ nested | selectattr('k', 'equalto', 'x') | map(attribute='v') | list }}{{ nested | rejectattr('k', 'equalto', 'x') | list | length }}{{ nums | select('odd') | list }}{{ nums | reject('gt', 1) | list }}{{ items | map('lower') | list }}",
            "[2, 3]1[3, 1][1]['b', 'a', 'c']",
        ),
        (
            "{{ d | tojson }}|{{ 'a\"b\\n<é>' | tojson }}|{{ [1, 2.5, true, none] | tojson }}|{{ {} | tojson }}{{ [] | tojson }}",
            "{\"one\": 1, \"two\": [1, 2], \"three\": {\"a\": null}}|\"a\\\"b\\n<é>\"|[1, 2.5, true, null]|{}[]",
        ),
        (
            "{{ d | tojson(indent=2) }}|{{ {'b': 1, 'a': 2} | tojson(sort_keys=true, separators=(',', ':')) }}|{{ 'é' | tojson(ensure_ascii=true) }}",
            "{\n  \"one\": 1,\n  \"two\": [\n    1,\n    2\n  ],\n  \"three\": {\n    \"a\": null\n  }\n}|{\"a\":2,\"b\":1}|\"\\u00e9\"",
        ),
        // Numbers of 64 bits keep their digits, and floats their point.
        (
            "{{ ids }}|{{ ids | tojson }}|{{ ids[0] + 1 }} {{ ids[1] // 2 }} {{ -ids[1] }}|{{ '%d %x' | format(ids[0], ids[1]) }}|{{ '1234567890123456789' | int }} {{ ids[2] | int }} {{ ids[2] | string }}",
            "[1234567890123456789, 18446744073709551615, 20.0, 1e-07]|[1234567890123456789, 18446744073709551615, 20.0, 1e-07]|1234567890123456790 9223372036854775807 -18446744073709551615|1234567890123456789 ffffffffffffffff|1234567890123456789 20 20.0",
        ),
        (
            "{{ 'a\u{7f}~\u{80}' | tojson(ensure_ascii=true) }}{{ 'a\u{7f}' | tojson == '\"a\u{7f}\"' }}",
            "\"a\\u007f~\\u0080\"True",
        ),
        (
            "{{ d | items | list }}|{{ d | dictsort }}|{{ {'b': 1, 'a': 2} | dictsort(by='value') }}|{{ d.keys() | list }}{{ d.values() | list }}{{ d.get('one') }}{{ d.get('q') }}{{ d.get('q', 5) }}",
            "[('one', 1), ('two', [1, 2]), ('three', {'a': None})]|[('one', 1), ('three', {'a': None}), ('two', [1, 2])]|[('b', 1), ('a', 2)]|['one', 'two', 'three'][1, [1, 2], {'a': None}]1None5",
        ),
        (
            "{{ 'a,b,c'.split(',') }}{{ ' a  b '.split() }}{{ 'a,b,c'.split(',', 1) }}{{ 'a,b,c'.rsplit(',', 1) }}{{ 'x\\ny\\n'.splitlines() }}{{ 'abc'.replace('b', 'X') }}{{ 'aaa'.replace('a', 'b', 2) }}{{ 'aaa' | replace('a', 'b') }}",
            "['a', 'b', 'c']['a', 'b']['a', 'b,c']['a,b', 'c']['x', 'y']aXcbbabbb",
        ),
        (
            "{{ 'abc'.startswith('ab') }}{{ 'abc'.endswith(('x', 'c')) }}{{ 'abc'.find('c') }}{{ 'abc'.find('z') }}{{ 'banana'.count('an') }}{{ '-'.join(items) }}{{ 'k=v'.partition('=') }}{{ '12'.isdigit() }}{{ 'ab'.isalpha() }}{{ 'ab'.upper() }}{{ 'hello world'.title() }}{{ '7'.zfill(3) }}",
            "TrueTrue2-12b-A-c('k', '=', 'v')TrueTrueABHello World007",
        ),
        (
            "{{ n is defined }}{{ missing is defined }}{{ missing is undefined }}{{ none is none }}{{ name is string }}{{ d is mapping }}{{ items is sequence }}{{ items is iterable }}{{ n is number }}{{ yes is boolean }}{{ n is odd }}{{ n is even }}{{ n is divisibleby 7 }}{{ n is integer }}{{ f is float }}{{ yes is true }}{{ no is false }}{{ 'a' is in items }}{{ n is eq 7 }}{{ n is gt(3) }}{{ name is not none }}{{ none is sameas none }}",
            "TrueFalseTrueTrueTrueTrueTrueTrueTrueTrueTrueFalseTrueTrueTrueTrueTrueFalseTrueTrueTrueTrue",
        ),
        (
            "{{ '%s-%d-%.2f-%%' % ('a', 5, 1.5) }}|{{ '{}/{}/{x}'.format(1, 'b', x=2) }}|{{ '%05d' | format(42) }}|{{ '{:02d}:{:.1f}'.format(5, 2.25) }}",
            "a-5-1.50-%|1/b/2|00042|05:2.2",
        ),
        (
            "{{ '3' | int }}{{ '3.7' | float }}{{ 'x' | int }}{{ 'x' | int(9) }}{{ 3.9 | int }}{{ -4 | abs }}{{ 2.567 | round(1) }}{{ 2.5 | round }}{{ 2.1 | round(0, 'ceil') }}",
            "33.709342.62.03.0",
        ),
        (
            "{{ 'a\\nb\\n\\nc' | indent(2) }}|{{ 'a\\nb' | indent(2, true) }}|{{ '<a&b>' | escape }}|{{ 'a b c' | wordcount }}|{{ nums | batch(3) | list }}|{{ nums | batch(3, 0) | list }}|{{ nums | slice(3) | list }}",
            "a\n  b\n\n  c|  a\n  b|&lt;a&amp;b&gt;|3|[[3, 1, 2], [2]]|[[3, 1, 2], [2, 0, 0]]|[[3, 1], [2], [2]]",
        ),
        (
            "{{ range(3) | list }}{{ range(1, 4) | list }}{{ range(5, 0, -2) | list }}{{ dict(a=1) }}{{ [1] + [2] }}{{ (1,) }}{{ (1, 2) }}{{ [1] * 3 }}{{ 'ab' * 2 }}",
            "[0, 1, 2][1, 2, 3][5, 3, 1]{'a': 1}[1, 2](1,)(1, 2)[1, 1, 1]abab",
        ),
        (
            "{{ \"it's\" }}{{ [\"it's\", 'say \"hi\"', 'both \\' \"', 'a\\\\b', 'tab\\t'] }}{{ 'con' 'cat' }}{{ \"\\u00e9\\x41\" }}{{ [none, true, {'k': 'v'}] }}",
            "it's[\"it's\", 'say \"hi\"', 'both \\' \"', 'a\\\\b', 'tab\\t']concatéA[None, True, {'k': 'v'}]",
        ),
        (
            "{%- if yes -%}\n   stripped   \n{%- endif %}\n\n  {% if yes %}\n  line\n  {% endif %}\n  after {{- ' joined ' -}}   here\n\t{%+ if yes %}plus{% endif +%}\n\nend",
            "stripped\n  line\n  after joined here\n\tplus\n\nend",
        ),
        (
            "{{ [{'a': {'b': 3}}][0].a.b }}{{ nested | map(attribute='k') | unique | join('+') }}{{ (nested | first).k }}{{ nested | groupby('k') | map(attribute=0) | list }}{{ {'x': [1, {'y': 2}]}['x'][1].y }}",
            "3x+yx['x', 'y']2",
        ),
        (
            "{{ msg['content'] }}{{ msg.role }}{{ msg.get('tool_calls') }}{{ 'tool_calls' in msg }}{{ msg.content is string and msg.content | length > 1 }}{{ msg.x is defined and msg.x.y }}",
            "hiuserNoneFalseTrueFalse",
        ),
        (
            "{{ 'a' if n is gt 3 and name is string else 'b' }}{{ 1 if no else 2 if no else 3 }}{{ -n | abs }}{{ (1 + 2) | string + 'x' }}{{ not no and yes or no }}{{ n not in [1, 2] }}{{ 5 - 2 - 1 }}{{ 2 * 3 % 4 }}{{ 'a' < 'b' }}{{ +n }}",
            "a373xTrueTrue22True7",
        ),
    ];
    for (source, expected) in cases {
        match render(source) {
            Ok(text) => assert_eq!(text.as_str(), expected, "{source}"),
            Err(error) => panic!("{source}: {error}"),
        }
    }
}

#[test]
fn mistakes_are_errors() {
    for (source, message) in [
        ("{{ missing.field }}", "missing is undefined"),
        ("{{ missing() }}", "missing is undefined"),
        ("{{ d.missing.field }}", "d.missing is undefined"),
        ("{{ 1 + 'a' }}", "'int' + 'str'"),
        ("{{ 'a' < 1 }}", "cannot be compared"),
        ("{{ 1 // 0 }}", "division by zero"),
        ("{{ n() }}", "is not a function"),
        ("{{ 'a' | nothing }}", "unknown filter 'nothing'"),
        ("{{ 'a' is nothing }}", "unknown test 'nothing'"),
        ("{{ 'a'.nothing() }}", "no method 'nothing'"),
        ("{{ raise_exception('stop here') }}", "stop here"),
        ("{% for x in n %}{% endfor %}", "a loop over 'int'"),
        ("{% set a, b = [1] %}", "1 values for 2 names"),
        ("{% set d.x = 1 %}", "not a namespace"),
        (
            "{% macro m(a) %}{% endmacro %}{{ m(1, 2) }}",
            "too many arguments",
        ),
        (
            "{% macro m(a) %}{% endmacro %}{{ m(b=2) }}",
            "no argument 'b'",
        ),
        // Templates that do not parse.
        ("{{ 1 +", "a tag has no end"),
        ("{% if yes %}", "missing elif or else or endif"),
        ("{% nothing %}", "unknown statement"),
        ("{% endif %}", "unknown statement"),
        ("{{ 'a }}", "no closing quote"),
        ("{# a", "a comment has no end"),
        ("{% raw %}a", "a raw block has no end"),
        ("{{ a b }}", "unexpected"),
        ("{{ [1, }}", "a tag has no end"),
        ("{{ [1 2] }}", "expected ']'"),
        ("{{ $ }}", "unexpected character"),
        ("a\n{{ ? }}", "line 2"),
    ] {
        let error = render(source).err();
        let error = error.unwrap_or_else(|| panic!("{source} is no error"));
        assert!(error.to_string().contains(message), "{source}: {error}");
    }
}

#[test]
fn templates_cannot_run_away() {
    for source in [
        "{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}".to_string(),
        "{{ range(100000000) }}".to_string(),
        "{{ 'a' * 1000000000 }}".to_string(),
        "{{ [1] * 1000000000 }}".to_string(),
        "{% for a in range(100000) %}{% for b in range(100000) %}{% endfor %}{% endfor %}"
            .to_string(),
        "{% set ns = namespace(x='aa') %}{% for a in range(99) %}{% set ns.x = ns.x + ns.x %}\
         {% endfor %}"
            .to_string(),
        format!("{{{{ {}1{} }}}}", "(".repeat(5000), ")".repeat(5000)),
        format!("{{{{ {}1 }}}}", "-".repeat(5000)),
        format!("{{{{ {}1 }}}}", "not ".repeat(5000)),
        "{% if yes %}".repeat(5000),
        format!("{{{{ a{} }}}}", "[0".repeat(5000)),
    ] {
        let cut: String = source.chars().take(60).collect();
        assert!(render(&source).is_err(), "{cut}");
    }
}

#[test]
fn what_came_from_outside_is_told_apart() {
    let pieces = |source: &str| -> Vec<(String, bool)> {
        let text = render(source).unwrap();
        let pieces = text.pieces().into_iter();
        pieces
            .map(|(text, outside)| (text.to_string(), outside))
            .collect()
    };
    let expect = |source: &str, expected: &[(&str, bool)]| {
        let expected: Vec<(String, bool)> = expected
            .iter()
            .map(|&(text, outside)| (text.to_string(), outside))
            .collect();
        assert_eq!(pieces(source), expected, "{source}");
    };
    expect(
        "<|im|>{{ name }}<|end|>",
        &[("<|im|>", false), ("Ada", true), ("<|end|>", false)],
    );
    expect(
        "{{ '<b>' + name + '</b>' }}",
        &[("<b>", false), ("Ada", true), ("</b>", false)],
    );
    expect(
        "{{ ('[' ~ text ~ ']') | trim }}",
        &[("[", false), ("  Hello, World \n", true), ("]", false)],
    );
    expect("{{ text | trim }}", &[("Hello, World", true)]);
    expect(
        "{{ text.split(',')[1].strip() }}!",
        &[("World", true), ("!", false)],
    );
    expect("{{ name[1:] + name[0] }}", &[("daA", true)]);
    expect("{{ name | upper }}", &[("ADA", true)]);
    expect(
        "{{ name | replace('d', '-') }}",
        &[("A", true), ("-", false), ("a", true)],
    );
    expect(
        "{{ items | join('|') }}",
        &[
            ("b", true),
            ("|", false),
            ("A", true),
            ("|", false),
            ("c", true),
        ],
    );
    expect(
        "{% for c in name %}{{ c }},{% endfor %}",
        &[
            ("A", true),
            (",", false),
            ("d", true),
            (",", false),
            ("a", true),
            (",", false),
        ],
    );
    expect(
        "{{ d | tojson }}",
        &[(r#"{"one": 1, "two": [1, 2], "three": {"a": null}}"#, true)],
    );
    expect(
        "{% set x %}<{{ name }}>{% endset %}{{ x }}",
        &[("<", false), ("Ada", true), (">", false)],
    );
    expect(
        "{% macro m(x) %}({{ x }}){% endmacro %}{{ m(name) }}",
        &[("(", false), ("Ada", true), (")", false)],
    );
    expect("{{ '%s!' % name }}", &[("Ada", true), ("!", false)]);
    expect(
        "{{ 'x{}y'.format(name) }}",
        &[("x", false), ("Ada", true), ("y", false)],
    );
    expect("{{ 'own' }}{{ n }}", &[("own7", false)]);
}

/// Compares with what `tools/reference/jinja.py` wrote to the file that
/// `SMALLM_JINJA_CASES` names:
/// `cargo test --release -p smallm-text compare_with_jinja2 -- --ignored
/// --nocapture`.
#[test]
#[ignore = "needs a file from tools/reference/jinja.py"]
fn compare_with_jinja2() {
    let Some(path) = std::env::var_os("SMALLM_JINJA_CASES") else {
        return;
    };
    let cases = Json::parse(&std::fs::read_to_string(path).unwrap()).unwrap();
    let text = |case: &Json, name: &str| case.get(name).and_then(Json::as_str).map(str::to_string);
    let (mut same, mut refused, mut other) = (0, 0, 0);
    for case in cases.as_array().unwrap() {
        let file = text(case, "file").unwrap();
        let source = std::fs::read_to_string(&file).unwrap();
        let Some(Json::Object(variables)) = case.get("variables") else {
            panic!("{file} has no variables")
        };
        let variables = variables.iter();
        let variables = variables.map(|(name, value)| (name.as_str(), Value::from_json(value)));
        let got =
            Template::parse(&source).and_then(|template| template.render(variables.collect()));
        match (&got, text(case, "output")) {
            (Ok(got), Some(expected)) if got.as_str() == expected => same += 1,
            (Err(_), None) => refused += 1,
            (got, expected) => {
                other += 1;
                let number = case.get("case").unwrap().to_text();
                println!("{file} {number}: {got:?}, expected {expected:?}");
            }
        }
    }
    println!("{same} the same, {refused} refused by both, {other} others");
}
