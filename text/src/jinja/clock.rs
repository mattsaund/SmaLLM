//! The date and time, for templates that state them.

use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

/// The time that templates are told, if it is not the clock's.
static FIXED: OnceLock<i64> = OnceLock::new();

/// Has every template from now on be told this time, in seconds since 1970,
/// whenever it runs. Only the first call counts.
///
/// A prompt that states the date is another one tomorrow. A long job whose
/// answers must not depend on when they are written needs one date for all.
pub fn stop_at(seconds: i64) {
    let _ = FIXED.set(seconds);
}

/// The time now in a format, in the machine's time zone.
pub fn now(format: &str) -> String {
    let clock = || {
        let now = SystemTime::now().duration_since(UNIX_EPOCH);
        now.map_or(0, |now| now.as_secs() as i64)
    };
    let seconds = FIXED.get().copied().unwrap_or_else(clock);
    let offset = offset_at(seconds).unwrap_or(0);
    strftime(format, seconds + offset, offset)
}

/// How many seconds the machine's time zone is ahead of UTC, as its zone
/// file says. `None` where there is no such file, as on Windows.
fn offset_at(seconds: i64) -> Option<i64> {
    let zone = std::env::var("TZ").unwrap_or_default();
    let path = match zone.trim_start_matches(':') {
        "" => "/etc/localtime".to_string(),
        path if path.starts_with('/') => path.to_string(),
        name if name.contains("..") => return None,
        name => format!("/usr/share/zoneinfo/{name}"),
    };
    zone_offset(&std::fs::read(path).ok()?, seconds)
}

/// The offset that a zone file (TZif) gives for a time. The file holds the
/// times at which the offset changes. Its second part, where there is one,
/// has them in 64 bits.
fn zone_offset(file: &[u8], seconds: i64) -> Option<i64> {
    let number = |at: usize| -> Option<usize> {
        let bytes = file.get(at..at + 4)?;
        Some(u32::from_be_bytes(bytes.try_into().ok()?) as usize)
    };
    /// The counts in a header, and where its data starts.
    struct Part {
        start: usize,
        /// Bytes of a time, and how many times and kinds of offset there are.
        size: usize,
        times: usize,
        kinds: usize,
        end: usize,
    }
    let part = |at: usize, size: usize| -> Option<Part> {
        if file.get(at..at + 4)? != b"TZif" {
            return None;
        }
        let [utc, standard, leaps, times, kinds, names] =
            [20, 24, 28, 32, 36, 40].map(|field| number(at + field));
        let (times, kinds) = (times?, kinds?);
        let data = times * (size + 1) + kinds * 6 + names? + leaps? * (size + 4);
        Some(Part {
            start: at + 44,
            size,
            times,
            kinds,
            end: at + 44 + data + standard? + utc?,
        })
    };
    let mut part_read = part(0, 4)?;
    if *file.get(4)? >= b'2' {
        part_read = part(part_read.end, 8)?;
    }
    let Part {
        start,
        size,
        times,
        kinds,
        ..
    } = part_read;
    let time = |index: usize| -> Option<i64> {
        let bytes = file.get(start + index * size..start + (index + 1) * size)?;
        Some(match size {
            4 => i64::from(i32::from_be_bytes(bytes.try_into().ok()?)),
            _ => i64::from_be_bytes(bytes.try_into().ok()?),
        })
    };
    // The last change before the time. Before the first, the first kind.
    let mut kind = 0;
    for index in 0..times {
        if time(index)? > seconds {
            break;
        }
        kind = usize::from(*file.get(start + times * size + index)?);
    }
    if kind >= kinds {
        return None;
    }
    let at = start + times * (size + 1) + kind * 6;
    let offset = i32::from_be_bytes(file.get(at..at + 4)?.try_into().ok()?);
    Some(i64::from(offset))
}

/// The time `seconds` after the start of 1970 in a format. `offset` is how
/// far that is ahead of UTC, for the formats that say.
pub fn strftime(format: &str, seconds: i64, offset: i64) -> String {
    const MONTHS: [&str; 12] = [
        "January",
        "February",
        "March",
        "April",
        "May",
        "June",
        "July",
        "August",
        "September",
        "October",
        "November",
        "December",
    ];
    const DAYS: [&str; 7] = [
        "Sunday",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
    ];
    let (days, time) = (seconds.div_euclid(86_400), seconds.rem_euclid(86_400));
    let (hour, minute, second) = (time / 3600, time / 60 % 60, time % 60);
    // Counted in eras of 400 years that start in March, so that the leap day
    // is the last day of a year.
    let shifted = days + 719_468;
    let era = shifted.div_euclid(146_097);
    let day_of_era = shifted.rem_euclid(146_097);
    let year_of_era =
        (day_of_era - day_of_era / 1460 + day_of_era / 36_524 - day_of_era / 146_096) / 365;
    let day_of_year = day_of_era - (365 * year_of_era + year_of_era / 4 - year_of_era / 100);
    let month_from_march = (5 * day_of_year + 2) / 153;
    let day = day_of_year - (153 * month_from_march + 2) / 5 + 1;
    let month = if month_from_march < 10 {
        month_from_march + 3
    } else {
        month_from_march - 9
    };
    let year = year_of_era + era * 400 + i64::from(month <= 2);
    let leap = (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
    let before = [0, 31, 59, 90, 120, 151, 181, 212, 243, 273, 304, 334];
    let year_day = before[month as usize - 1] + day + i64::from(leap && month > 2);
    let month_name = MONTHS[month as usize - 1];
    let week_day = (days + 4).rem_euclid(7) as usize;
    let half_day = if hour % 12 == 0 { 12 } else { hour % 12 };

    let mut out = String::new();
    let mut chars = format.chars();
    while let Some(c) = chars.next() {
        if c != '%' {
            out.push(c);
            continue;
        }
        let mut code = chars.next();
        // `%-d` writes the number without zeros in front.
        let bare = code == Some('-');
        if bare {
            code = chars.next();
        }
        let two = |number: i64| match bare {
            true => format!("{number}"),
            false => format!("{number:02}"),
        };
        match code {
            Some('Y') => out.push_str(&year.to_string()),
            Some('y') => out.push_str(&two(year % 100)),
            Some('m') => out.push_str(&two(month)),
            Some('d') => out.push_str(&two(day)),
            Some('e') => out.push_str(&format!("{day:2}")),
            Some('B') => out.push_str(month_name),
            Some('b' | 'h') => out.push_str(&month_name[..3]),
            Some('A') => out.push_str(DAYS[week_day]),
            Some('a') => out.push_str(&DAYS[week_day][..3]),
            Some('j') => out.push_str(&format!("{year_day:03}")),
            Some('w') => out.push_str(&week_day.to_string()),
            Some('H') => out.push_str(&two(hour)),
            Some('I') => out.push_str(&two(half_day)),
            Some('M') => out.push_str(&two(minute)),
            Some('S') => out.push_str(&two(second)),
            Some('p') => out.push_str(if hour < 12 { "AM" } else { "PM" }),
            Some('F') => out.push_str(&format!("{year}-{month:02}-{day:02}")),
            Some('T') => out.push_str(&format!("{hour:02}:{minute:02}:{second:02}")),
            Some('Z') if offset == 0 => out.push_str("UTC"),
            Some('z' | 'Z') => {
                let minutes = offset.abs() / 60;
                let sign = if offset < 0 { '-' } else { '+' };
                out.push_str(&format!("{sign}{:02}{:02}", minutes / 60, minutes % 60));
            }
            Some('%') => out.push('%'),
            Some(other) => out.extend(['%', other]),
            None => out.push('%'),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zone_files_give_the_offset_at_a_time() {
        // A file of the second version. Its first part is empty, and its
        // second has two changes, to two hours and back to one.
        let mut file = Vec::new();
        for (size, times) in [(4, &[][..]), (8, &[1_000i64, 2_000][..])] {
            file.extend(b"TZif2");
            file.extend([0; 15]);
            for count in [0, 0, 0, times.len() as u32, 2, 8] {
                file.extend(count.to_be_bytes());
            }
            for time in times {
                file.extend(&time.to_be_bytes()[8 - size..]);
            }
            file.extend([1, 0].iter().take(times.len()));
            for (offset, name) in [(3_600i32, 0), (7_200, 4)] {
                file.extend(offset.to_be_bytes());
                file.extend([0, name]);
            }
            file.extend(b"CET\0CES\0");
        }
        for (time, offset) in [(0, 3_600), (999, 3_600), (1_000, 7_200), (2_000, 3_600)] {
            assert_eq!(zone_offset(&file, time), Some(offset), "{time}");
        }
        // A file that ends early says nothing, or what it still holds.
        for length in 0..file.len() {
            let _ = zone_offset(&file[..length], 1_500);
        }
        assert_eq!(zone_offset(b"not a zone file", 0), None);
    }

    #[test]
    fn dates_are_formatted() {
        let format = "%Y-%m-%d %H:%M:%S %j %a %A %b %B %d %-d %I %p %y %w %F %T %z %Z %%";
        for (seconds, offset, expected) in [
            (
                0,
                0,
                "1970-01-01 00:00:00 001 Thu Thursday Jan January 01 1 12 AM 70 4 1970-01-01 00:00:00 +0000 UTC %",
            ),
            (
                951_827_696,
                3_600,
                "2000-02-29 12:34:56 060 Tue Tuesday Feb February 29 29 12 PM 00 2 2000-02-29 12:34:56 +0100 +0100 %",
            ),
            (
                1_764_444_000,
                -19_800,
                "2025-11-29 19:20:00 333 Sat Saturday Nov November 29 29 07 PM 25 6 2025-11-29 19:20:00 -0530 -0530 %",
            ),
            (
                4_102_444_799,
                0,
                "2099-12-31 23:59:59 365 Thu Thursday Dec December 31 31 11 PM 99 4 2099-12-31 23:59:59 +0000 UTC %",
            ),
        ] {
            assert_eq!(strftime(format, seconds, offset), expected);
        }
    }
}
