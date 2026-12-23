//! Tests of grammars, schemas and constraints.

use std::sync::Arc;

use super::*;

/// Whether `grammar` matches all of `text`.
pub(crate) fn matches(grammar: &Grammar, text: &str) -> bool {
    let mut state = grammar.start();
    for byte in text.bytes() {
        state = grammar.advance(&state, byte);
        if state.dead() {
            return false;
        }
    }
    state.complete()
}

fn parse(text: &str) -> Grammar {
    Grammar::parse(text).unwrap_or_else(|error| panic!("{text}: {error}"))
}

fn error_of(text: &str) -> String {
    Grammar::parse(text).err().unwrap().to_string()
}

/// Every text over `alphabet` of up to `length` characters.
fn texts(alphabet: &str, length: usize) -> Vec<String> {
    let mut all = vec![String::new()];
    let mut from = 0;
    for _ in 0..length {
        let to = all.len();
        for index in from..to {
            for c in alphabet.chars() {
                all.push(format!("{}{c}", all[index]));
            }
        }
        from = to;
    }
    all
}

/// A direct, slow reading of a written rule: which suffixes of `text` are
/// left after matching `node` in full. Compares the compiled form with
/// the notation itself.
fn rests<'t>(node: &Node, rules: &Rules, text: &'t str, depth: usize) -> Vec<&'t str> {
    if depth > 60 {
        return Vec::new();
    }
    match node {
        Node::Literal(literal) => text.strip_prefix(literal.as_str()).into_iter().collect(),
        Node::Class(ranges) => {
            let mut chars = text.chars();
            chars
                .next()
                .filter(|&c| {
                    ranges
                        .iter()
                        .any(|&(low, high)| (low..=high).contains(&(c as u32)))
                })
                .map(|_| chars.as_str())
                .into_iter()
                .collect()
        }
        // Text alone holds no tokens.
        Node::Tokens(_) => Vec::new(),
        Node::Rule(name) => {
            let (_, rule) = rules.iter().find(|(known, _)| known == name).unwrap();
            rests(rule, rules, text, depth + 1)
        }
        Node::Sequence(items) => {
            let mut left = vec![text];
            for item in items {
                left = left
                    .into_iter()
                    .flat_map(|rest| rests(item, rules, rest, depth + 1))
                    .collect();
            }
            left
        }
        Node::Choice(items) => items
            .iter()
            .flat_map(|item| rests(item, rules, text, depth + 1))
            .collect(),
        Node::Repeat(item, min, max) => {
            let mut all = Vec::new();
            let mut left = vec![text];
            for count in 0..=max.unwrap_or(text.len() as u32 + 1) {
                if count >= *min {
                    all.extend(left.iter().copied());
                }
                left = left
                    .into_iter()
                    .flat_map(|rest| rests(item, rules, rest, depth + 1))
                    .collect();
                if left.is_empty() {
                    break;
                }
            }
            all
        }
        Node::Members(members) => {
            let mut all = Vec::new();
            if !members.named.iter().any(|member| member.required) {
                all.push(text);
            }
            chosen(members, rules, text, &mut Vec::new(), depth, &mut all);
            all
        }
    }
}

/// The part of `rests` for a member that has to come, after those in `came`.
fn chosen<'t>(
    members: &Members,
    rules: &Rules,
    text: &'t str,
    came: &mut Vec<usize>,
    depth: usize,
    all: &mut Vec<&'t str>,
) {
    let count = members.named.len();
    for (index, member) in members.named.iter().chain(&members.others).enumerate() {
        let missing = |came: &[usize], before: usize| {
            let named = members.named.iter().take(before).enumerate();
            named
                .filter(|(_, member)| member.required)
                .any(|(index, _)| !came.contains(&index))
        };
        if came.contains(&index) && index != count {
            continue;
        }
        if members.ordered && (came.iter().any(|&other| other > index) || missing(came, index)) {
            continue;
        }
        came.push(index);
        let whole = !missing(came, count);
        let node = match &member.early {
            Some(early) if !whole => early,
            _ => &member.node,
        };
        for rest in rests(node, rules, text, depth + 1) {
            if whole {
                all.extend(rests(&members.after, rules, rest, depth + 1));
            }
            for rest in rests(&members.between, rules, rest, depth + 1) {
                chosen(members, rules, rest, came, depth, all);
            }
        }
        came.pop();
    }
}

#[test]
fn members_come_once_and_in_any_order() {
    let candidates = texts("abB,.x", 6);
    // Which have to come, whether others may, and whether they have an order.
    for choice in 0..16 {
        let bit = |at: usize| choice >> at & 1 == 1;
        let literal = |text: &str| Node::Literal(text.to_string());
        let rules = || -> Rules {
            let member = |text: &str, required: bool| Member {
                node: literal(text),
                // One is spelled in another way while something is missing.
                early: (text == "b").then(|| literal("B")),
                required,
            };
            let members = Members {
                named: vec![member("a", bit(0)), member("b", bit(1))],
                others: bit(2).then(|| member("x", false)),
                ordered: bit(3),
                between: literal(","),
                after: literal("."),
            };
            vec![("root".to_string(), Node::Members(Box::new(members)))]
        };
        let grammar = compile(rules()).unwrap();
        let mut taken = 0;
        for candidate in &candidates {
            let slow = rests(&rules()[0].1, &rules(), candidate, 0);
            let slow = slow.iter().any(|rest| rest.is_empty());
            assert_eq!(matches(&grammar, candidate), slow, "{choice}: {candidate}");
            taken += usize::from(slow);
        }
        assert!(taken > 0, "{choice}");
    }
    // More of them than a word of the stack has bits.
    let member = |index: usize| Member {
        node: Node::Literal(format!("<{index}>")),
        early: None,
        required: index % 2 == 0,
    };
    let members = Members {
        named: (0..70).map(member).collect(),
        others: None,
        ordered: false,
        between: Node::Sequence(Vec::new()),
        after: Node::Sequence(Vec::new()),
    };
    let root = Node::Members(Box::new(members));
    let grammar = compile(vec![("root".to_string(), root)]).unwrap();
    let text = |indices: &mut dyn Iterator<Item = usize>| -> String {
        indices.map(|index| format!("<{index}>")).collect()
    };
    let even = || (0..70).rev().filter(|index| index % 2 == 0);
    assert!(matches(&grammar, &text(&mut even())));
    assert!(matches(&grammar, &text(&mut (0..70))));
    assert!(matches(&grammar, &text(&mut even().chain([69, 1, 33]))));
    assert!(!matches(&grammar, &text(&mut even().skip(1))));
    assert!(!matches(&grammar, &text(&mut even().chain([64]))));
    assert!(!matches(&grammar, &text(&mut even().chain([33, 33]))));
}

#[test]
fn ways_that_lead_nowhere_are_left_out() {
    let literal = |text: &str| Node::Literal(text.to_string());
    let rule = |name: &str| Node::Rule(name.to_string());
    let stuck = |text: &str| Node::Sequence(vec![literal(text), rule("deep")]);
    let member = |text: &str, node: Node| Member {
        node: Node::Sequence(vec![literal(text), node]),
        early: None,
        required: false,
    };
    let members = Members {
        named: vec![member("x", rule("deep")), member("y", literal("!"))],
        others: Some(member("z", rule("never"))),
        ordered: false,
        between: literal(","),
        after: literal("."),
    };
    let mut rules = vec![
        ("never".to_string(), Node::Choice(Vec::new())),
        ("deep".to_string(), stuck("a")),
        (
            "root".to_string(),
            Node::Sequence(vec![
                Node::Choice(vec![stuck("a"), literal("ab"), literal("c")]),
                Node::Repeat(Box::new(stuck("d")), 0, None),
                Node::Members(Box::new(members)),
            ]),
        ),
    ];
    rules[1].1 = Node::Sequence(vec![literal("e"), rule("never")]);
    prune::prune(&mut rules);
    let grammar = compile(rules).unwrap();
    for text in texts("abcdexyz!.,", 4) {
        // Every beginning that is let through can be made whole.
        let mut state = grammar.start();
        for byte in text.bytes() {
            state = grammar.advance(&state, byte);
        }
        let whole = ["ab", "c", "aby!.", "cy!."];
        let begins = whole.iter().any(|whole| whole.starts_with(&text));
        assert_eq!(!state.dead(), begins, "{text}");
        assert_eq!(matches(&grammar, &text), whole.contains(&text.as_str()));
    }
}

/// Whether the rule of a text up to `end` should take `text`, read directly:
/// it ends with the marker, and never holds one that says what follows.
fn ends_there(text: &str, end: &str, follows: &[(&str, bool)], spaced: bool) -> bool {
    let squeezed: String = match spaced {
        true => text.chars().filter(|c| *c != ' ').collect(),
        false => text.to_string(),
    };
    if !squeezed.ends_with(end) || (spaced && text.ends_with(' ')) {
        return false;
    }
    if follows.is_empty() || follows.iter().any(|&(text, _)| text == end) {
        return squeezed.find(end) == Some(squeezed.len() - end.len());
    }
    let allowed = |start: &str| {
        follows
            .iter()
            .any(|(text, may)| *may && text.starts_with(start))
    };
    follows.iter().all(|&(marker, may)| {
        // One that may not come may not even begin.
        let shortest = (end.len() + 1..=marker.len())
            .find(|&length| !may && !allowed(&marker[..length]))
            .unwrap_or(marker.len());
        !squeezed.contains(&marker[..shortest])
    })
}

#[test]
fn texts_end_where_something_follows_their_marker() {
    let candidates = texts("abc ", 7);
    for (end, follows) in [
        ("ab", &[][..]),
        ("aa", &[]),
        ("ab", &[("ab", true), ("aba", true)]),
        ("ab", &[("abc", true), ("abba", true)]),
        ("ab", &[("abc", true), ("abba", false)]),
        ("ab", &[("abca", true), ("abcb", false)]),
        ("aba", &[("abac", true), ("ababb", false)]),
        ("a", &[("aaa", true), ("ab", true)]),
        ("a", &[("aba", true), ("acab", false)]),
    ] {
        for spaced in [false, true] {
            let follows_of = |&(text, allowed)| until::Follows { text, allowed };
            let given: Vec<until::Follows<'_>> = follows.iter().map(follows_of).collect();
            let mut rules = Vec::new();
            until::add(&mut rules, "root", end, &given, spaced);
            let grammar = compile(rules).unwrap();
            for text in &candidates {
                let wanted = ends_there(text, end, follows, spaced);
                assert_eq!(
                    matches(&grammar, text),
                    wanted,
                    "{end} {follows:?} {spaced}: {text:?}"
                );
            }
        }
    }
}

#[test]
fn grammars_match_their_notation_on_every_short_text() {
    for text in [
        "root ::= \"a\"",
        "root ::= \"a\" | \"ab\" | \"b\" \"c\"",
        "root ::= [ab] [^c]",
        "root ::= [a-c]*",
        "root ::= [ab]+ \"c\"",
        "root ::= \"a\"? \"b\"? \"c\"?",
        "root ::= (\"a\" | \"b\")* \"c\"",
        "root ::= \"a\"{2} | \"b\"{1,3} \"c\"",
        "root ::= \"a\"{2,} \"b\"{,2}",
        "root ::= x \"c\"\nx ::= \"a\" x | \"b\"",
        "root ::= item (\",\" item)*\nitem ::= [ab] | \"(\" root \")\"",
        "root ::= (\"a\" (\"b\" \"c\")?)+",
        "root ::= .{0,3}",
        "root ::= [^ab]*",
        "root ::= \"a\" . \"c\"",
    ] {
        let rules = gbnf::rules(text).unwrap();
        let grammar = compile(gbnf::rules(text).unwrap()).unwrap();
        for candidate in texts("abc(,", 4) {
            let slow = rests(&rules[0].1, &rules, &candidate, 0)
                .iter()
                .any(|rest| rest.is_empty());
            assert_eq!(
                matches(&grammar, &candidate),
                slow,
                "{text:?} on {candidate:?}"
            );
        }
    }
}

#[test]
fn characters_of_every_length_are_matched_byte_by_byte() {
    let grammar = parse("root ::= [é-ÿ] | [中] | \"😀\" | [\\u0400-\\u04ff]");
    for text in ["é", "ÿ", "中", "😀", "б"] {
        assert!(matches(&grammar, text), "{text}");
    }
    for text in ["", "e", "é中", "丁", "😁", "Ԁ", "ba"] {
        assert!(!matches(&grammar, text), "{text}");
    }
    // Half a character is a state of its own, which only its last bytes
    // complete.
    let mut state = grammar.start();
    for &byte in "中".as_bytes()[..2].iter() {
        state = grammar.advance(&state, byte);
        assert!(!state.dead());
        assert!(!state.complete());
    }
    state = grammar.advance(&state, "中".as_bytes()[2]);
    assert!(state.complete());

    // Everything but two ASCII characters, across all encoded lengths.
    let grammar = parse("root ::= [^\"\\\\]+");
    for text in [
        "plain",
        "né",
        "中文",
        "a😀b",
        "\u{7f}\u{80}\u{7ff}\u{800}\u{ffff}\u{10000}",
    ] {
        assert!(matches(&grammar, text), "{text}");
    }
    assert!(!matches(&grammar, "a\"b"));
    assert!(!matches(&grammar, "\\"));
}

#[test]
fn sequences_of_utf8_cover_their_characters_exactly_once() {
    for (low, high) in [
        (0x00, 0x7f),
        (0x41, 0x7ff),
        (0x7f, 0x10000),
        (0xd000, 0xe100),
        (0x0, 0x10ffff),
        (0x1f600, 0x1f64f),
        (0x7fe, 0x801),
    ] {
        let sequences = utf8_sequences(low, high);
        for c in [
            0, 1, 0x40, 0x41, 0x7e, 0x7f, 0x80, 0x7fe, 0x7ff, 0x800, 0xd000, 0xd7ff, 0xe000,
            0xffff, 0x10000, 0x1f600, 0x1f64f, 0x10ffff, 0x3042, 0x4e2d,
        ] {
            let Some(c) = char::from_u32(c) else { continue };
            let mut bytes = [0; 4];
            let bytes = c.encode_utf8(&mut bytes).as_bytes();
            let hits = sequences
                .iter()
                .filter(|sequence| {
                    sequence.len() == bytes.len()
                        && sequence
                            .iter()
                            .zip(bytes)
                            .all(|(&(low, high), byte)| (low..=high).contains(byte))
                })
                .count();
            let inside = (low..=high).contains(&(c as u32));
            assert_eq!(hits, usize::from(inside), "{low:x}..{high:x} {c:?}");
        }
    }
}

#[test]
fn a_json_grammar_accepts_json() {
    let grammar = parse(JSON_GRAMMAR);
    for text in [
        "{}",
        "{\"a\":1}",
        "{\"a\":[1,2.5,-3e+10,true,false,null],\"b\":{\"c\":\"\\\"\\u00e9 \\n\"}}",
        "[]",
        "\"text\"",
        "-0.5",
    ] {
        let wrapped = matches(&grammar, text);
        assert!(wrapped, "{text}");
    }
    for text in [
        "{",
        "{\"a\":}",
        "{a:1}",
        "[1,]",
        "{\"a\" 1}",
        "01",
        "tru",
        "\"",
        "\"a\nb\"",
    ] {
        assert!(!matches(&grammar, text), "{text}");
    }
    // Text that could still become JSON is not dead.
    let mut state = grammar.start();
    for byte in "{\"key\":[1,{\"deep\":\"val".bytes() {
        state = grammar.advance(&state, byte);
    }
    assert!(!state.dead());
    assert!(!state.complete());
}

/// llama.cpp's `json.gbnf`, without the insignificant white space.
const JSON_GRAMMAR: &str = r#"
root   ::= object | array | string | number | ("true" | "false" | "null")
value  ::= object | array | string | number | ("true" | "false" | "null")

object ::=
  "{" (
        string ":" value
("," string ":" value)*
  )? "}"

array  ::=
  "[" (
        value
("," value)*
  )? "]"

string ::=
  "\"" (
[^"\\\x7F\x00-\x1F] |
"\\" (["\\bfnrt/] | "u" [0-9a-fA-F]{4}) # escapes
  )* "\""

number ::= ("-"? ([0-9] | [1-9] [0-9]{0,15})) ("." [0-9]+)? ([eE] [-+]? [1-9] [0-9]{0,15})?
"#;

#[test]
fn mistakes_are_reported_with_their_line() {
    assert!(error_of("root ::= \"a").contains("closing quote"));
    assert!(error_of("a ::= \"b\"").contains("no rule named root"));
    assert!(error_of("root ::= x").contains("x is not defined"));
    assert!(error_of("root ::= \"a\" )").contains("new line"));
    assert!(error_of("root ::= (\"a\"").contains("expected \")\""));
    assert!(error_of("root ::= [z-a]").contains("backwards"));
    assert!(error_of("root ::= \"a\"{3,2}").contains("repeats"));
    assert!(error_of("root ::= \"a\"{9999}").contains("repeats"));
    assert!(error_of("root ::= \"a\"\n\nroot ::= \"b\"").contains("defined twice"));
    assert!(error_of("root ::= \"\\q\"").contains("unknown escape"));
    assert!(error_of("root ::= x\nx ::= x \"a\" | \"b\"").contains("x is left recursive"));
    assert!(error_of("root ::= (\"a\"?)*").contains("left recursive"));
    assert!(error_of("root ::= <[5>").contains("after the numbers"));
    assert!(error_of("root ::= <[5-3]>").contains("backwards"));
    assert!(error_of("root ::= <[5,]>").contains("the number of a token"));
    assert!(error_of("root ::= <think").contains("no closing \">\""));
    assert!(error_of("root ::= !\"a\"").contains("expected a token"));
    assert!(error_of("root ::= \"a\"\nroot2 = \"b\"").contains("line 2"));
    assert!(error_of("root").contains("::="));
}

/// A vocabulary of the given words. The word `<end>` ends the output.
fn vocabulary(words: &[&str]) -> TokenBytes {
    let ends = (0..words.len() as u32)
        .filter(|&token| words[token as usize] == "<end>")
        .collect();
    TokenBytes::collect(0..words.len() as u32, ends, |token, out| {
        out.extend_from_slice(words[token as usize].as_bytes());
    })
}

/// The tokens of `words` that may come next.
fn allowed(constraint: &mut Constraint, words: &[&str]) -> Vec<String> {
    let mut logits = vec![0.0; words.len()];
    constraint.apply(&mut logits, &[]);
    let mut allowed: Vec<String> = logits
        .iter()
        .zip(words)
        .filter(|(logit, _)| **logit > f32::NEG_INFINITY)
        .map(|(_, word)| word.to_string())
        .collect();
    allowed.sort();
    allowed
}

#[test]
fn masks_name_the_tokens_that_fit() {
    let words = [
        "<end>", "{", "}", "\"", "a", "ab", "b", ":", "1", "12", ",", "\"a\"", "{\"", " {", "é",
        "\u{e9}\"",
    ];
    let grammar = Arc::new(parse(
        "root ::= \"{\" (pair (\",\" pair)*)? \"}\"\npair ::= \"\\\"\" [a-z]+ \"\\\":\" [0-9]+",
    ));
    let mut constraint = Constraint::new(grammar, Arc::new(vocabulary(&words)));
    let expect = |constraint: &mut Constraint, mut tokens: Vec<&str>| {
        tokens.sort();
        assert_eq!(allowed(constraint, &words), tokens);
        for (token, word) in words.iter().enumerate() {
            assert_eq!(
                constraint.allows(token as u32),
                tokens.contains(word),
                "{word}"
            );
        }
    };
    expect(&mut constraint, vec!["{", "{\""]);
    assert!(!constraint.complete());
    constraint.accept(1); // {
    expect(&mut constraint, vec!["}", "\"", "\"a\""]);
    constraint.accept(11); // "a"
    // A colon follows the closing quote.
    expect(&mut constraint, vec![":"]);
    constraint.accept(7);
    expect(&mut constraint, vec!["1", "12"]);
    constraint.accept(9);
    // More digits, a comma or the end of the object.
    expect(&mut constraint, vec!["1", "12", ",", "}"]);
    constraint.accept(2);
    assert!(constraint.complete());
    expect(&mut constraint, vec!["<end>"]);
    constraint.accept(0);
    assert!(constraint.complete());
}

#[test]
fn masks_agree_with_trying_each_token() {
    // Random words over a small alphabet, so that many share a start.
    let mut seed = 11u64;
    let mut next = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };
    let mut words: Vec<String> = vec!["<end>".to_string()];
    while words.len() < 300 {
        let length = 1 + next() as usize % 5;
        let word: String = (0..length)
            .map(|_| ['a', 'b', '{', '}', '"', '1', ',', ':'][next() as usize % 8])
            .collect();
        words.push(word);
    }
    let refs: Vec<&str> = words.iter().map(String::as_str).collect();
    let tokens = Arc::new(vocabulary(&refs));
    let texts = "root ::= \"{\" ((\"\\\"\" [ab]* \"\\\"\" \":\" [0-9]+ | \"{}\") \",\"?)* \"}\"";
    let mixed = "root ::= (<[3-9,40]> \"a\" | !<[2-90]> | [a-b]{2} \",\" | \"{\" root \"}\")*";
    for grammar in [texts, mixed] {
        walk(&Arc::new(parse(grammar)), &tokens, &refs, &mut next);
    }
}

/// Goes through a grammar at random, and compares the mask of every state it
/// comes by with trying each token.
fn walk(
    grammar: &Arc<Grammar>,
    tokens: &Arc<TokenBytes>,
    refs: &[&str],
    next: &mut impl FnMut() -> u64,
) {
    let mut constraint = Constraint::new(Arc::clone(grammar), Arc::clone(tokens));
    for _ in 0..80 {
        let mut mask = vec![0.0; refs.len()];
        constraint.apply(&mut mask, &[]);
        let mut choices = Vec::new();
        for token in 0..refs.len() as u32 {
            let slow = constraint.allows(token);
            let word = refs[token as usize];
            assert_eq!(mask[token as usize] == 0.0, slow, "{word} ({token})");
            if slow {
                choices.push(token);
            }
        }
        // Take a random one, but not the end, so that the walk goes on.
        let usable: Vec<u32> = choices.into_iter().filter(|&t| t != 0).collect();
        let Some(&token) = usable.get(next() as usize % usable.len().max(1)) else {
            constraint = Constraint::new(Arc::clone(grammar), Arc::clone(tokens));
            continue;
        };
        constraint.accept(token);
    }
}

/// llama.cpp's example of a block of reasoning: the tokens around it are met
/// as tokens, and never as the characters that they write.
#[test]
fn tokens_are_asked_for_by_name_and_number() {
    let words = ["<end>", "<think>", "</think>", "<", "think>", "a", "ab", ""];
    let named = "root ::= <think> thinking </think> .*\nthinking ::= !</think>*";
    let numbered = "root ::= <[1]> thinking <[2]> .*\nthinking ::= !<[2]>*";
    let find = |name: &str| words.iter().position(|word| *word == name);
    let mut grammar = parse(named);
    assert!(grammar.needs_tokens());
    grammar
        .find_tokens(|name| find(name).map(|token| token as u32))
        .unwrap();
    assert!(!grammar.needs_tokens());
    for grammar in [grammar, parse(numbered)] {
        let tokens = Arc::new(vocabulary(&words));
        let mut constraint = Constraint::new(Arc::new(grammar), tokens);
        assert_eq!(allowed(&mut constraint, &words), ["<think>"]);
        assert!(!constraint.complete());
        constraint.accept(1);
        // Reasoning may hold any token, one that writes nothing too.
        let inside = ["", "<", "</think>", "<think>", "a", "ab", "think>"];
        for token in [7, 1, 3, 2] {
            assert_eq!(allowed(&mut constraint, &words), inside);
            assert!(!constraint.complete());
            constraint.accept(token);
        }
        let after = ["<", "<end>", "a", "ab", "think>"];
        for token in [6, 3, 0] {
            assert_eq!(allowed(&mut constraint, &words), after);
            assert!(constraint.complete());
            constraint.accept(token);
        }
    }
    let error = parse(named).find_tokens(|_| None).unwrap_err().to_string();
    assert!(error.contains("<think> is not one token"), "{error}");
}

/// A token may fit as a token and by its text at once, unless it is named.
#[test]
fn a_token_and_its_text_are_ways_of_their_own() {
    let words = ["<end>", "a", "b", "c"];
    let grammar = parse("root ::= !<[3]> \"b\" | \"a\" \"c\" | \"c\" \"a\"");
    let tokens = Arc::new(vocabulary(&words));
    let mut constraint = Constraint::new(Arc::new(grammar), tokens);
    // The third is named, so its text fits nowhere.
    assert_eq!(allowed(&mut constraint, &words), ["a", "b"]);
    constraint.accept(1);
    assert_eq!(allowed(&mut constraint, &words), ["b"]);
    // What was not chosen for the grammar may still fit, or not.
    assert!(constraint.accept_as(2, b"b"));
    assert!(constraint.finished());
    assert!(!constraint.accept_as(2, b"b"));
}

/// A control token writes nothing, so no class of characters takes it. It
/// stands where a literal spells its name.
#[test]
fn control_tokens_stand_for_their_names_in_literals() {
    let words = ["<end>", "a", "<|", "x", "|>", "b", "", ""];
    let control = [(7, b"<|y|>".to_vec()), (6, b"<|x|>".to_vec())];
    let tokens = vocabulary(&words).with_control(control.into_iter());
    let grammar = parse("root ::= \"a<|x|>b\" .{1,9}");
    assert!(grammar.spells(b"<|x|>") && !grammar.spells(b"<|y|>"));
    let mut constraint = Constraint::new(Arc::new(grammar), Arc::new(tokens));
    let mut next = |token: u32, fits: &[u32]| {
        constraint.accept(token);
        let mut logits = [0.0; 8];
        constraint.apply(&mut logits, &[]);
        let mask = logits.iter().map(|&logit| logit == 0.0);
        assert!(
            mask.eq((0..8).map(|token| fits.contains(&token))),
            "{logits:?}"
        );
        assert!((0..8).all(|token| constraint.allows(token) == fits.contains(&token)));
    };
    // The end changes nothing, so this is the start.
    next(0, &[1]);
    next(1, &[2, 6]);
    next(6, &[5]);
    next(5, &[1, 2, 3, 4, 5]);
}

#[test]
fn a_dead_end_is_reported() {
    let grammar = Arc::new(parse("root ::= \"ab\""));
    let mut constraint = Constraint::new(grammar, Arc::new(vocabulary(&["<end>", "x", "y"])));
    let mut logits = [1.0, 2.0, 3.0];
    assert!(!constraint.apply(&mut logits, &[]));
    assert_eq!(logits, [1.0, 2.0, 3.0]);
}

// ---------------------------------------------------------------------------
// JSON schemas
// ---------------------------------------------------------------------------

fn schema(text: &str) -> Grammar {
    let json = Json::parse(text).unwrap_or_else(|error| panic!("{text}: {error}"));
    Grammar::from_schema(&json).unwrap_or_else(|error| panic!("{text}: {error}"))
}

/// Checks which documents a schema's grammar takes.
fn check(text: &str, good: &[&str], bad: &[&str]) {
    let grammar = schema(text);
    for document in good {
        assert!(matches(&grammar, document), "{text} refuses {document}");
    }
    for document in bad {
        assert!(!matches(&grammar, document), "{text} takes {document}");
    }
}

#[test]
fn schemas_of_plain_values() {
    check(
        "{}",
        &["{}", "{\"a\": {}}", "{ \"a\": [1, 2] }"],
        &["", "1", "[1]", "{a:1}"],
    );
    check(
        "{\"description\":\"anything\"}",
        &["1", "\"a\"", "[1, 2]", "{\"a\": {}}", "null", "true"],
        &["", "a", "[1,", "{a:1}"],
    );
    check(
        "{\"type\":\"string\"}",
        &["\"\"", "\"a\\\"b\"", "\"é中😀\""],
        &["a", "\"", "1", "\"a\nb\""],
    );
    check(
        "{\"type\":\"integer\"}",
        &["0", "-7", "1234567890"],
        &["01", "1.5", "-", "+1", "1e3"],
    );
    check(
        "{\"type\":\"number\"}",
        &["0", "-7.25", "1e9", "2.5E-10"],
        &["01", ".5", "1.", "e9"],
    );
    check("{\"type\":\"boolean\"}", &["true", "false"], &["True", "0"]);
    check("{\"type\":\"null\"}", &["null"], &["nil"]);
    check(
        "{\"type\":[\"string\",\"null\"]}",
        &["\"a\"", "null"],
        &["1", "true"],
    );
    check(
        "{\"type\":\"integer\",\"nullable\":true}",
        &["3", "null"],
        &["\"3\""],
    );
    check(
        "{\"const\":{\"a\":[1,\"b\"]}}",
        &["{\"a\":[1,\"b\"]}"],
        &["{\"a\":[1]}", "{\"a\": [1,\"b\"]}"],
    );
    check(
        "{\"enum\":[\"red\",\"gr\\\"een\",3,null]}",
        &["\"red\"", "\"gr\\\"een\"", "3", "null"],
        &["\"blue\"", "red", "4"],
    );
    check(
        "{\"anyOf\":[{\"type\":\"integer\"},{\"const\":\"x\"}]}",
        &["5", "\"x\""],
        &["\"y\"", "1.5"],
    );
    check(
        "{\"oneOf\":[{\"type\":\"boolean\"},{\"type\":\"null\"}]}",
        &["true", "null"],
        &["1"],
    );
    check("true", &["1", "[]"], &["x"]);
}

#[test]
fn schemas_of_strings() {
    check(
        "{\"type\":\"string\",\"minLength\":2,\"maxLength\":4}",
        &["\"ab\"", "\"é中😀\"", "\"a\\nbc\""],
        &["\"a\"", "\"abcde\"", "\"\""],
    );
    check(
        "{\"type\":\"string\",\"minLength\":1}",
        &["\"a\"", "\"abcdefgh\""],
        &["\"\""],
    );
    check(
        "{\"type\":\"string\",\"maxLength\":0}",
        &["\"\""],
        &["\"a\""],
    );
    check(
        "{\"type\":\"string\",\"format\":\"date\"}",
        &["\"2026-11-29\"", "\"1999-01-31\""],
        &["\"2026-13-01\"", "\"2026-1-1\"", "\"2026-11-32\"", "\"\""],
    );
    check(
        "{\"format\":\"date-time\"}",
        &[
            "\"2026-11-29T23:59:59Z\"",
            "\"2026-11-29T00:00:00.125+02:00\"",
        ],
        &["\"2026-11-29 23:59:59Z\"", "\"2026-11-29T24:00:00Z\""],
    );
    check(
        "{\"type\":\"string\",\"format\":\"uuid\"}",
        &["\"123e4567-e89b-12d3-a456-426614174000\""],
        &["\"123e4567e89b12d3a456426614174000\""],
    );
    check(
        "{\"type\":\"string\",\"format\":\"unheard-of\"}",
        &["\"anything\""],
        &["1"],
    );

    // Regular expressions.
    let pattern = |pattern: &str, good: &[&str], bad: &[&str]| {
        let schema = Json::object([
            ("type", Json::string("string")),
            ("pattern", Json::string(pattern)),
        ]);
        let spell = |text: &&str| Json::string(*text).to_text();
        let good: Vec<String> = good.iter().map(spell).collect();
        let bad: Vec<String> = bad.iter().map(spell).collect();
        check(
            &schema.to_text(),
            &good.iter().map(String::as_str).collect::<Vec<_>>(),
            &bad.iter().map(String::as_str).collect::<Vec<_>>(),
        );
    };
    pattern("^[a-z]+$", &["a", "abc"], &["", "aB", "a1"]);
    pattern("^\\d{3}-\\d{4}$", &["555-1234"], &["5551234", "555-123"]);
    pattern("^(foo|ba[rz])+?$", &["foo", "barbaz"], &["", "fo", "bax"]);
    pattern("^(?:a|b)(?<name>c)?$", &["a", "bc"], &["c", "abc"]);
    pattern("b+", &["b", "abba"], &["", "aca"]);
    pattern("^a", &["a", "abc"], &["ba"]);
    pattern("a$", &["a", "bca"], &["ab"]);
    pattern("^.\\.[^x]$", &["a.b", "\".\""], &["a.x", "ab"]);
    pattern("^[\"\\\\]\\n$", &["\"\n", "\\\n"], &["a\n", "\""]);
    pattern("^\\$[\\w-]*\\s$", &["$ ", "$a-b_1 "], &["a ", "$!"]);
    pattern("^\\u00e9\\x41$", &["éA"], &["eA"]);
    pattern("^[^\\d]{2,}$", &["ab", "a\tb"], &["a", "a1"]);
    for (text, message) in [
        ("(?=a)b", "looking ahead"),
        ("(a", "closing parenthesis"),
        ("[a", "closing bracket"),
        ("a^b", "anchors"),
        ("*a", "nothing to repeat"),
        ("\\bword", "not supported"),
        ("[z-a]", "backwards"),
    ] {
        let schema = Json::object([("pattern", Json::string(text))]);
        let error = Grammar::from_schema(&schema).err().unwrap().to_string();
        assert!(error.contains(message), "{text}: {error}");
    }
}

#[test]
fn schemas_of_integers_within_limits() {
    for (min, max) in [
        (0, 9),
        (3, 17),
        (95, 1023),
        (-5, 5),
        (-120, -7),
        (-1, 0),
        (0, 0),
        (100, 100),
        (1, 1),
        (-1000, 2000),
        (199, 201),
    ] {
        let grammar = schema(&format!(
            "{{\"type\":\"integer\",\"minimum\":{min},\"maximum\":{max}}}"
        ));
        let mut tested = 0;
        for value in -2100..2100 {
            let inside = (min..=max).contains(&value);
            assert_eq!(
                matches(&grammar, &value.to_string()),
                inside,
                "{min}..{max} {value}"
            );
            tested += usize::from(inside);
        }
        assert_eq!(tested, (max - min + 1) as usize);
        for text in ["-0", "00", "07", "+3", ""] {
            assert!(!matches(&grammar, text), "{min}..{max} {text}");
        }
    }
    check(
        "{\"type\":\"integer\",\"minimum\":18}",
        &["18", "19", "20", "99", "100", "123456"],
        &["17", "9", "-20", "018"],
    );
    check(
        "{\"type\":\"integer\",\"maximum\":-3}",
        &["-3", "-4", "-10", "-999999"],
        &["-2", "0", "3"],
    );
    check(
        "{\"type\":\"integer\",\"maximum\":12}",
        &["-999", "0", "12"],
        &["13", "100"],
    );
    check(
        "{\"type\":\"integer\",\"exclusiveMinimum\":2,\"exclusiveMaximum\":5}",
        &["3", "4"],
        &["2", "5"],
    );
    let error = |text: &str| {
        Grammar::from_schema(&Json::parse(text).unwrap())
            .err()
            .unwrap()
            .to_string()
    };
    assert!(error("{\"type\":\"integer\",\"minimum\":3,\"maximum\":2}").contains("no integer"));
}

#[test]
fn schemas_of_arrays() {
    check(
        "{\"type\":\"array\",\"items\":{\"type\":\"integer\"}}",
        &["[]", "[1]", "[1,2, 3]", "[\n  1,\n  2\n]"],
        &["[1 2]", "[,1]", "[1,]", "[\"a\"]", "[1], [2]"],
    );
    check(
        "{\"type\":\"array\",\"items\":{\"type\":\"integer\"},\"minItems\":2,\"maxItems\":3}",
        &["[1,2]", "[1, 2, 3]"],
        &["[]", "[1]", "[1,2,3,4]"],
    );
    check(
        "{\"type\":\"array\",\"maxItems\":1}",
        &["[]", "[ {} ]", "[null]"],
        &["[1,2]"],
    );
    check("{\"type\":\"array\",\"maxItems\":0}", &["[]"], &["[1]"]);
    check(
        "{\"type\":\"array\",\"minItems\":1}",
        &["[1]", "[[],[]]"],
        &["[]"],
    );
    check(
        "{\"prefixItems\":[{\"type\":\"integer\"},{\"type\":\"string\"}]}",
        &["[1,\"a\"]", "[1, \"a\" ]"],
        &["[1]", "[\"a\",1]", "[1,\"a\",2]"],
    );
    check(
        "{\"items\":[{\"const\":1},{\"const\":2}]}",
        &["[1,2]"],
        &["[1]", "[2,1]"],
    );
}

#[test]
fn schemas_of_objects() {
    let person = "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\"},\"age\":{\"type\":\"integer\"},\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}},\"required\":[\"name\",\"tags\"]}";
    check(
        person,
        &[
            "{\"name\":\"A\",\"tags\":[]}",
            "{\"name\":\"A\",\"age\":3,\"tags\":[\"x\"]}",
            "{ \"name\": \"A\", \"age\": 3, \"tags\": [\"x\", \"y\"] }",
            "{\n  \"name\": \"A\",\n  \"tags\": [\n    \"x\"\n  ]\n}",
        ],
        &[
            "{}",
            "{\"name\":\"A\"}",
            "{\"tags\":[],\"name\":\"A\"}",
            "{\"name\":\"A\",\"tags\":[],\"more\":1}",
            "{\"name\":\"A\",,\"tags\":[]}",
            "{\"name\":\"A\",\"tags\":[],}",
            "{,\"name\":\"A\",\"tags\":[]}",
        ],
    );
    // All optional.
    check(
        "{\"properties\":{\"a\":{\"const\":1},\"b\":{\"const\":2},\"c\":{\"const\":3}}}",
        &[
            "{}",
            "{\"a\":1}",
            "{\"b\":2}",
            "{\"c\":3}",
            "{\"a\":1,\"c\":3}",
            "{\"b\":2, \"c\":3}",
            "{\"a\":1,\"b\":2,\"c\":3}",
            "{ }",
        ],
        &[
            "{\"b\":2,\"a\":1}",
            "{\"a\":1 \"b\":2}",
            "{\"a\":1,}",
            "{\"a\":1,\"a\":1}",
        ],
    );
    // Optional in front of required.
    check(
        "{\"properties\":{\"a\":{\"const\":1},\"b\":{\"const\":2}},\"required\":[\"b\"]}",
        &["{\"b\":2}", "{\"a\":1,\"b\":2}"],
        &["{\"a\":1}", "{}", "{,\"b\":2}"],
    );
    // Other members.
    check(
        "{\"properties\":{\"id\":{\"const\":1},\"idx\":{\"const\":2}},\"required\":[\"id\"],\"additionalProperties\":{\"type\":\"boolean\"}}",
        &[
            "{\"id\":1}",
            "{\"id\":1,\"idx\":2}",
            "{\"id\":1,\"i\":true}",
            "{\"id\":1,\"idy\":true,\"ids\":false}",
            "{\"id\":1,\"idx\":2,\"other\":true}",
            "{\"id\":1,\"\":true}",
            "{\"id\":1,\"idxx\":true}",
        ],
        &[
            "{\"id\":1,\"id\":true}",
            "{\"id\":1,\"idx\":true}",
            "{\"id\":1,\"x\":1}",
            "{\"x\":true}",
        ],
    );
    check(
        "{\"type\":\"object\",\"additionalProperties\":{\"type\":\"integer\"}}",
        &["{}", "{\"a\":1}", "{\"a\":1, \"b\":2}"],
        &["{\"a\":\"b\"}", "{\"a\":1,}"],
    );
    check(
        "{\"type\":\"object\",\"additionalProperties\":false}",
        &["{}"],
        &["{\"a\":1}"],
    );
    check(
        "{\"type\":\"object\"}",
        &["{}", "{\"a\":[{}]}"],
        &["[]", "1"],
    );
    // A name with characters that JSON escapes.
    check(
        "{\"properties\":{\"a\\\"b\":{\"const\":1}},\"required\":[\"a\\\"b\"]}",
        &["{\"a\\\"b\":1}"],
        &["{\"a\"b\":1}"],
    );
    // Types next to null, and choices that only say what is required.
    check(
        "{\"type\":[\"object\",\"null\"],\"properties\":{\"a\":{\"const\":1}},\"required\":[\"a\"]}",
        &["null", "{\"a\":1}"],
        &["{}"],
    );
    check(
        "{\"properties\":{\"a\":{\"const\":1},\"b\":{\"const\":2}},\"anyOf\":[{\"required\":[\"a\"]},{\"required\":[\"b\"]}]}",
        &["{\"a\":1}", "{\"b\":2}"],
        &["1"],
    );
}

#[test]
fn schemas_with_references() {
    check(
        "{\"$ref\":\"#/$defs/node\",\"$defs\":{\"node\":{\"type\":\"object\",\"properties\":{\"value\":{\"type\":\"integer\"},\"next\":{\"anyOf\":[{\"$ref\":\"#/$defs/node\"},{\"type\":\"null\"}]}},\"required\":[\"value\",\"next\"]}}}",
        &[
            "{\"value\":1,\"next\":null}",
            "{\"value\":1,\"next\":{\"value\":2,\"next\":null}}",
        ],
        &["{\"value\":1}", "{\"value\":1,\"next\":{}}"],
    );
    check(
        "{\"type\":\"array\",\"items\":{\"$ref\":\"#/definitions/a~1b\"},\"definitions\":{\"a/b\":{\"enum\":[1,2]}}}",
        &["[1,2,1]"],
        &["[3]"],
    );
    check(
        "{\"properties\":{\"color\":{\"allOf\":[{\"$ref\":\"#/$defs/Color\"}],\"default\":\"red\"}},\"required\":[\"color\"],\"$defs\":{\"Color\":{\"enum\":[\"red\",\"blue\"]}}}",
        &["{\"color\":\"red\"}"],
        &["{\"color\":\"green\"}"],
    );
    check(
        "{\"allOf\":[{\"$ref\":\"#/$defs/base\"},{\"properties\":{\"b\":{\"const\":2}},\"required\":[\"b\"]}],\"$defs\":{\"base\":{\"properties\":{\"a\":{\"const\":1}},\"required\":[\"a\"]}}}",
        &["{\"a\":1,\"b\":2}"],
        &["{\"a\":1}", "{\"b\":2}"],
    );
    let error = |text: &str| {
        Grammar::from_schema(&Json::parse(text).unwrap())
            .err()
            .unwrap()
            .to_string()
    };
    assert!(error("{\"$ref\":\"#/$defs/x\"}").contains("points to nothing"));
    assert!(error("{\"$ref\":\"other.json\"}").contains("points to nothing"));
    assert!(error("{\"$ref\":\"#\"}").contains("left recursive"));
    assert!(
        error("{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"file\"}}}")
            .contains("unknown")
    );
    assert!(error("[]").contains("object or true"));
    assert!(error("{\"enum\":[]}").contains("no values"));
}

/// Numbers that look random, the same each time.
pub(crate) fn numbers(mut seed: u64) -> impl FnMut() -> u64 {
    move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    }
}

/// What follows `begun` in a text of `grammar`, taken at random, or nothing if
/// it got too long.
pub(crate) fn random_text(
    grammar: &Grammar,
    begun: &str,
    next: &mut impl FnMut() -> u64,
) -> Option<Vec<u8>> {
    let mut state = grammar.start();
    for byte in begun.bytes() {
        state = grammar.advance(&state, byte);
        assert!(!state.dead(), "{begun:?} does not fit");
    }
    let mut text = Vec::new();
    loop {
        // Ending is one of the choices where it is possible. Characters that
        // are the only one of their kind are preferred, since markers are made
        // of them, and texts would hardly ever end without.
        let exact = |stack: &&Vec<u32>| match stack.last() {
            Some(&top) => {
                let element = grammar.elements[top as usize];
                matches!(element, Element::Byte(low, high) if low == high && low < 0x80)
            }
            None => true,
        };
        let few: Vec<&Vec<u32>> = state.stacks.iter().filter(exact).collect();
        let some = match next() % 4 != 0 && !few.is_empty() {
            true => few,
            false => state.stacks.iter().collect(),
        };
        let Some(&top) = some[next() as usize % some.len()].last() else {
            return Some(text);
        };
        let Element::Byte(low, high) = grammar.elements[top as usize] else {
            panic!("a stack without a byte on top");
        };
        let byte = low + (next() % (u64::from(high - low) + 1)) as u8;
        text.push(byte);
        state = grammar.advance(&state, byte);
        assert!(!state.dead(), "a byte on offer does not fit");
        if text.len() > 2000 {
            return None;
        }
    }
}

/// Whether `value` is what `schema` describes, read directly from the
/// schema. Only what the tests use.
pub(crate) fn describes(schema: &Json, value: &Json) -> bool {
    if schema.get("nullable").is_some() && *value == Json::Null {
        return true;
    }
    if let Some(choices) = schema.get("anyOf").and_then(Json::as_array) {
        return choices.iter().any(|choice| describes(choice, value));
    }
    if let Some(values) = schema.get("enum").and_then(Json::as_array) {
        return values.contains(value);
    }
    let limit = |key: &str| schema.get(key).and_then(Json::as_f64);
    let within = |count: usize, min: &str, max: &str| {
        limit(min).is_none_or(|min| count as f64 >= min)
            && limit(max).is_none_or(|max| count as f64 <= max)
    };
    match schema.get("type").and_then(Json::as_str) {
        None => true,
        Some("object") => {
            let Json::Object(members) = value else {
                return false;
            };
            let properties = schema.get("properties");
            let required = schema
                .get("required")
                .and_then(Json::as_array)
                .unwrap_or(&[]);
            let distinct: HashSet<&String> = members.iter().map(|(name, _)| name).collect();
            let named = |name: &str| properties.and_then(|properties| properties.get(name));
            // Only the named members must be apart.
            members
                .iter()
                .filter(|(name, _)| named(name).is_some())
                .count()
                == distinct.iter().filter(|name| named(name).is_some()).count()
                && required
                    .iter()
                    .all(|name| value.get(name.as_str().unwrap()).is_some())
                && members.iter().all(|(name, value)| match named(name) {
                    Some(schema) => describes(schema, value),
                    None => match schema.get("additionalProperties") {
                        Some(schema) => describes(schema, value),
                        None => properties.is_none(),
                    },
                })
        }
        Some("array") => {
            let Json::Array(items) = value else {
                return false;
            };
            within(items.len(), "minItems", "maxItems")
                && schema
                    .get("items")
                    .is_none_or(|schema| items.iter().all(|item| describes(schema, item)))
        }
        Some("string") => match value {
            Json::String(text) => within(text.chars().count(), "minLength", "maxLength"),
            _ => false,
        },
        Some("integer") => match value {
            Json::Number(number) => {
                number.fract() == 0.0
                    && limit("minimum").is_none_or(|min| *number >= min)
                    && limit("maximum").is_none_or(|max| *number <= max)
            }
            _ => false,
        },
        Some("number") => matches!(value, Json::Number(_)),
        Some("boolean") => matches!(value, Json::Bool(_)),
        Some("null") => *value == Json::Null,
        Some(other) => panic!("{other}"),
    }
}

#[test]
fn what_a_schemas_grammar_writes_is_what_the_schema_describes() {
    let mut next = numbers(99);
    let mut written = 0;
    for text in [
        "{\"type\":\"object\",\"properties\":{\"name\":{\"type\":\"string\",\"maxLength\":5},\"age\":{\"type\":\"integer\",\"minimum\":-40,\"maximum\":130},\"ok\":{\"type\":\"boolean\"}},\"required\":[\"age\"]}",
        "{\"type\":\"array\",\"items\":{\"type\":\"number\"},\"minItems\":1,\"maxItems\":6}",
        "{\"type\":\"object\",\"properties\":{\"kind\":{\"enum\":[\"a\",\"b\",3]},\"list\":{\"type\":\"array\",\"items\":{\"type\":\"object\",\"properties\":{\"x\":{\"type\":\"number\"},\"y\":{\"type\":\"number\",\"nullable\":true}},\"required\":[\"x\"]},\"maxItems\":3}},\"required\":[\"list\"],\"additionalProperties\":{\"type\":\"integer\"}}",
        "{\"anyOf\":[{\"type\":\"string\",\"minLength\":2,\"maxLength\":9},{\"type\":\"null\"},{\"type\":\"array\",\"items\":{\"type\":\"boolean\"}}]}",
        "{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"object\",\"properties\":{\"b\":{\"type\":\"object\",\"properties\":{\"c\":{\"type\":\"null\"}}}}}}}",
        "{}",
    ] {
        let json = Json::parse(text).unwrap();
        let grammar = Grammar::from_schema(&json).unwrap();
        for _ in 0..300 {
            let Some(bytes) = random_text(&grammar, "", &mut next) else {
                continue;
            };
            let document = String::from_utf8(bytes).unwrap();
            // An escape can spell half a character, which is no document.
            if document.contains("\\u") {
                continue;
            }
            let value = Json::parse(&document)
                .unwrap_or_else(|error| panic!("{text} wrote {document}: {error}"));
            assert!(describes(&json, &value), "{text} wrote {document}");
            written += 1;
        }
    }
    assert!(written > 600, "{written}");
}
