//! Speakers: how someone said some words, which the prompt shows the model
//! so that it speaks the same way.
//!
//! A speaker is a list of words, each with how long it took and the codes of
//! its sound. OuteTTS's Python library makes such a list of a recording, as
//! a JSON file:
//!
//! ```text
//! {"words": [{"word": "the", "duration": 0.08, "codes": [257, 740, ...]}, ...]}
//! ```
//!
//! Without one, the speaker is OuteTTS's `en_male_1`, as llama.cpp's `tts`
//! tool had it.

use crate::error::{Error, Result};
use crate::json::Json;

use super::Version;

/// OuteTTS's `en_male_1`: each word, its length in seconds and its codes.
const EN_MALE_1: &str = "
the 0.08 257 740 636 913 788 1703
overall 0.36 127 201 191 774 700 532 1056 557 798 298 1741 747 1662 1617 1702 1527 368 1588
    1049 1008 1625 747 1576 728 1019 1696 1765
package 0.56 935 584 1319 627 1016 1491 1344 1117 1526 1040 239 1435 951 498 723 1180 535
    789 1649 1637 78 465 1668 901 595 1675 117 1009 1667 320 840 79 507 1762 1508 1228 1768
    802 1450 1457 232 639
from 0.19 604 782 1682 872 1532 1600 1036 1761 647 1554 1371 653 1595 950
just 0.25 1782 1670 317 786 1748 631 599 1155 1364 1524 36 1591 889 1535 541 440 1532 50 870
two 0.24 1681 1510 673 799 805 1342 330 519 62 640 1138 565 1552 1497 1552 572 1715 1732
people 0.39 593 274 136 740 691 633 1484 1061 1138 1485 344 428 397 1562 645 917 1035 1449
    1669 487 442 1484 1329 1832 1704 600 761 653 269
is 0.16 566 583 1755 646 1337 709 802 1008 485 1583 652 10
pretty 0.32 1818 1747 692 733 1010 534 406 1697 1053 1521 1355 1274 816 1398 211 1218 817
    1472 1703 686 13 822 445 1068
remarkable 0.68 230 1048 1705 355 706 1149 1535 1787 1356 1396 835 1583 486 1249 286 937
    1076 1150 614 42 1058 705 681 798 934 490 514 1399 572 1446 1703 1346 1040 1426 1304 664
    171 1530 625 64 1708 1830 1030 443 1509 1063 1605 1785 721 1440 923
sure 0.36 792 1780 923 1640 265 261 1525 567 1491 1250 1730 362 919 1766 543 1 333 113 970
    252 1606 133 302 1810 1046 1190 1675
i 0.08 123 439 1074 705 1799 637
have 0.16 1509 599 518 1170 552 1029 1267 864 419 143 1061 0
some 0.16 619 400 1270 62 1370 1832 917 1661 167 269 1366 1508
critiques 0.60 559 584 1163 1129 1313 1728 721 1146 1093 577 928 27 630 1080 1346 1337 320
    1382 1175 1682 1556 990 1683 860 1721 110 786 376 1085 756 1523 234 1334 1506 1578 659
    612 1108 1466 1647 308 1470 746 556 1061
about 0.29 26 1649 545 1367 1263 1728 450 859 1434 497 1220 1285 179 755 1154 779 179 1229
    1213 922 1774 1408
some 0.23 986 28 1649 778 858 1519 1 18 26 1042 1174 1309 1499 1712 1692 1516 1574
of 0.07 197 716 1039 1662 64
the 0.08 1811 1568 569 886 1025 1374
gameplay 0.48 1269 1092 933 1362 1762 1700 1675 215 781 1086 461 838 1022 759 649 1416 1004
    551 909 787 343 830 1391 1040 1622 1779 1360 1231 1187 1317 76 997 989 978 737 189
aspects 0.56 1423 797 1316 1222 147 719 1347 386 1390 1558 154 440 634 592 1097 1718 712 763
    1118 1721 1311 868 580 362 1435 868 247 221 886 1145 1274 1284 457 1043 1459 1818 62 599
    1035 62 1649 778
but 0.20 780 1825 1681 1007 861 710 702 939 1669 1491 613 1739 823 1469 648
its 0.09 92 688 1623 962 1670 527 599
still 0.27 636 10 1217 344 713 957 823 154 1649 1286 508 214 1760 1250 456 1352 1368 921 615
    5
really 0.36 55 420 1008 1659 27 644 1266 617 761 1712 109 1465 1587 503 1541 619 197 1019
    817 269 377 362 1381 507 1488 4 1695
enjoyable 0.49 678 501 864 319 288 1472 1341 686 562 1463 619 1563 471 911 730 1811 1006 520
    861 1274 125 1431 638 621 153 876 1770 437 987 1653 1109 898 1285 80 593 1709 843
and 0.15 1285 987 303 1037 730 1164 502 120 1737 1655 1318
it 0.09 848 1366 395 1601 1513 593 1302
looks 0.27 1281 1266 1755 572 248 1751 1257 695 1380 457 659 585 1315 1105 1776 736 24 736
    654 1027
lovely 0.56 634 596 1766 1556 1306 1285 1481 1721 1123 438 1246 1251 795 659 1381 1658 217
    1772 562 952 107 1129 1112 467 550 1079 840 1615 1469 1380 168 917 836 1827 437 583 67
    595 1087 1646 1493 1677
";

/// How someone said some words.
#[derive(Clone, Debug, PartialEq)]
pub struct Speaker {
    words: Vec<Word>,
}

/// One word of a speaker.
#[derive(Clone, Debug, PartialEq)]
struct Word {
    text: String,
    /// The length in seconds, with two decimals, as the prompt writes it.
    duration: String,
    codes: Vec<u32>,
}

impl Default for Speaker {
    /// OuteTTS's `en_male_1`. A word, then its length, then its codes.
    fn default() -> Speaker {
        let mut words: Vec<Word> = Vec::new();
        let mut items = EN_MALE_1.split_whitespace();
        while let Some(item) = items.next() {
            match (item.parse(), words.last_mut()) {
                (Ok(code), Some(word)) => word.codes.push(code),
                _ => words.push(Word {
                    text: item.to_string(),
                    duration: items.next().unwrap_or_default().to_string(),
                    codes: Vec::new(),
                }),
            }
        }
        Speaker { words }
    }
}

impl Speaker {
    /// Reads a speaker file of OuteTTS's. Words are lowercase letters, as
    /// the text that is spoken becomes.
    pub fn from_json(text: &str) -> Result<Speaker> {
        let bad = |what: &str| Error::invalid(format!("not a speaker file: {what}"));
        let json = Json::parse(text).map_err(|error| bad(&error))?;
        let list = json.get("words").and_then(Json::as_array);
        let list = list.ok_or_else(|| bad("it has no list of words"))?;
        let mut words = Vec::with_capacity(list.len());
        for word in list {
            let text = word.get("word").and_then(Json::as_str);
            let duration = word.get("duration").and_then(Json::as_f64);
            let codes = word.get("codes").and_then(Json::as_array);
            let (Some(text), Some(duration), Some(codes)) = (text, duration, codes) else {
                return Err(bad("a word without its text, duration or codes"));
            };
            if text.is_empty() || !text.bytes().all(|byte| byte.is_ascii_lowercase()) {
                return Err(bad(&format!("'{text}' is not a word of lowercase letters")));
            }
            let code = |code: &Json| {
                let code = code.as_usize().and_then(|code| u32::try_from(code).ok());
                code.ok_or_else(|| bad("a code that is not a whole number"))
            };
            words.push(Word {
                text: text.to_string(),
                duration: format!("{duration:.2}"),
                codes: codes.iter().map(code).collect::<Result<_>>()?,
            });
        }
        if words.is_empty() {
            return Err(bad("it has no words"));
        }
        Ok(Speaker { words })
    }

    /// The speaker's words, each followed by the separator: the start of
    /// the prompt's text, which the words to speak follow.
    pub(super) fn text(&self, version: Version) -> String {
        let separator = version.separator();
        let mut out = String::from("<|text_start|>");
        for word in &self.words {
            out.push_str(&word.text);
            out.push_str(separator);
        }
        out
    }

    /// How the speaker said them: a line for each word, with its length and
    /// codes. The last line has no line end, which the model writes first.
    pub(super) fn sound(&self, version: Version) -> String {
        let (start, end) = match version {
            Version::V02 => ("<|code_start|>", "<|code_end|>"),
            Version::V03 => ("", "<|space|>"),
        };
        let mut lines = Vec::with_capacity(self.words.len());
        for word in &self.words {
            let mut line = format!("{}<|t_{}|>{start}", word.text, word.duration);
            for code in &word.codes {
                line.push_str(&format!("<|{code}|>"));
            }
            line.push_str(end);
            lines.push(line);
        }
        format!("<|audio_start|>\n{}", lines.join("\n"))
    }

    /// The largest code, which the model has to know.
    pub(super) fn largest_code(&self) -> Option<u32> {
        self.words
            .iter()
            .flat_map(|word| &word.codes)
            .max()
            .copied()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_default_speaker_is_llama_cpps() {
        let speaker = Speaker::default();
        assert_eq!(speaker.words.len(), 30);
        let text = speaker.text(Version::V02);
        assert!(text.starts_with("<|text_start|>the<|text_sep|>overall<|text_sep|>"));
        assert!(text.ends_with("<|text_sep|>looks<|text_sep|>lovely<|text_sep|>"));
        let sound = speaker.sound(Version::V02);
        assert!(sound.starts_with(
            "<|audio_start|>\nthe<|t_0.08|><|code_start|><|257|><|740|><|636|><|913|><|788|>\
             <|1703|><|code_end|>\noverall<|t_0.36|><|code_start|><|127|>"
        ));
        assert!(sound.contains("\ncritiques<|t_0.60|><|code_start|><|559|>"));
        assert!(sound.ends_with("<|1646|><|1493|><|1677|><|code_end|>"));
        assert_eq!(sound.lines().count(), 31);
        let codes: usize = speaker.words.iter().map(|word| word.codes.len()).sum();
        assert_eq!(codes, 658);
        let sound = speaker.sound(Version::V03);
        assert!(sound.starts_with("<|audio_start|>\nthe<|t_0.08|><|257|><|740|>"));
        assert!(sound.ends_with("<|1677|><|space|>"));
        assert!(speaker.text(Version::V03).ends_with("lovely<|space|>"));
        assert_eq!(speaker.largest_code(), Some(1832));
    }

    #[test]
    fn speaker_files_are_read() {
        let file = r#"{"text": "hi there", "words": [
            {"word": "hi", "duration": 0.125, "codes": [1, 2]},
            {"word": "there", "duration": 0.3, "codes": [4095]}]}"#;
        let speaker = Speaker::from_json(file).unwrap();
        assert_eq!(
            speaker.sound(Version::V02),
            "<|audio_start|>\nhi<|t_0.12|><|code_start|><|1|><|2|><|code_end|>\n\
             there<|t_0.30|><|code_start|><|4095|><|code_end|>"
        );
        for bad in [
            "",
            "{}",
            r#"{"words": []}"#,
            r#"{"words": [{"word": "hi", "codes": [1]}]}"#,
            r#"{"words": [{"word": "Hi", "duration": 1, "codes": [1]}]}"#,
            r#"{"words": [{"word": "hi", "duration": 1, "codes": [-1]}]}"#,
            r#"{"words": [{"word": "hi", "duration": 1, "codes": ["1"]}]}"#,
        ] {
            assert!(Speaker::from_json(bad).is_err(), "{bad}");
        }
    }
}
