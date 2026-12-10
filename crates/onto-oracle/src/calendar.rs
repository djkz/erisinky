//! Exact proleptic Gregorian calendar arithmetic (zero dependencies, exact leap years & weekdays).

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Date {
    pub y: i32,
    pub m: u32,
    pub d: u32,
}

impl Date {
    pub fn parse(s: &str) -> Option<Self> {
        // Find first YYYY-MM-DD or YYYY/MM/DD in `s`
        let b = s.as_bytes();
        if b.len() < 10 {
            return None;
        }
        for i in 0..=b.len() - 10 {
            if b[i].is_ascii_digit()
                && b[i + 1].is_ascii_digit()
                && b[i + 2].is_ascii_digit()
                && b[i + 3].is_ascii_digit()
                && (b[i + 4] == b'-' || b[i + 4] == b'/')
                && b[i + 5].is_ascii_digit()
                && b[i + 6].is_ascii_digit()
                && b[i + 7] == b[i + 4]
                && b[i + 8].is_ascii_digit()
                && b[i + 9].is_ascii_digit()
            {
                let y: i32 = s[i..i + 4].parse().ok()?;
                let m: u32 = s[i + 5..i + 7].parse().ok()?;
                let d: u32 = s[i + 8..i + 10].parse().ok()?;
                if (1..=12).contains(&m) && (1..=days_in_month(y, m)).contains(&d) {
                    return Some(Self { y, m, d });
                }
            }
        }
        None
    }

    /// Howard Hinnant's civil-to-days algorithm (days since 1970-01-01).
    pub fn to_days(self) -> i64 {
        let y = self.y as i64 - if self.m <= 2 { 1 } else { 0 };
        let era = if y >= 0 { y } else { y - 399 } / 400;
        let yoe = (y - era * 400) as u64;
        let m = self.m as u64;
        let doy = (153 * (if m > 2 { m - 3 } else { m + 9 }) + 2) / 5 + self.d as u64 - 1;
        let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
        era * 146097 + doe as i64 - 719468
    }

    pub fn from_days(z: i64) -> Self {
        let z = z as i128 + 719468;
        let era = z.div_euclid(146097);
        let doe = z.rem_euclid(146097) as u64;
        let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
        let y = yoe as i128 + era * 400;
        let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
        let mp = (5 * doy + 2) / 153;
        let d = doy - (153 * mp + 2) / 5 + 1;
        let m = if mp < 10 { mp + 3 } else { mp - 9 };
        let y = y + if m <= 2 { 1 } else { 0 };
        if y > i32::MAX as i128 {
            return Self { y: i32::MAX, m: 12, d: 31 };
        }
        if y < i32::MIN as i128 {
            return Self { y: i32::MIN, m: 1, d: 1 };
        }
        Self { y: y as i32, m: m as u32, d: d as u32 }
    }

    pub fn add_days(self, delta: i64) -> Self {
        Self::from_days(self.to_days().saturating_add(delta))
    }

    pub fn add_months(self, delta_m: i32) -> Self {
        let tot = (self.y as i64) * 12 + (self.m as i64 - 1) + (delta_m as i64);
        let y64 = tot.div_euclid(12);
        if y64 > i32::MAX as i64 {
            return Self { y: i32::MAX, m: 12, d: 31 };
        }
        if y64 < i32::MIN as i64 {
            return Self { y: i32::MIN, m: 1, d: 1 };
        }
        let y = y64 as i32;
        let m = (tot.rem_euclid(12) + 1) as u32;
        let d = self.d.min(days_in_month(y, m));
        Self { y, m, d }
    }

    /// 0=Sun, 1=Mon, ..., 6=Sat (1970-01-01 was Thu = 4).
    pub fn weekday(self) -> u32 {
        (self.to_days() + 4).rem_euclid(7) as u32
    }

    pub fn weekday_name(self) -> &'static str {
        ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][self.weekday() as usize]
    }

    pub fn fmt_iso(self) -> String {
        format!("{:04}-{:02}-{:02}", self.y, self.m, self.d)
    }
}

pub fn is_leap(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0)
}

pub fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        2 => if is_leap(y) { 29 } else { 28 },
        _ => 30,
    }
}

fn parse_weekday(s: &str) -> Option<u32> {
    let l = s.to_lowercase();
    if l.starts_with("sun") { Some(0) }
    else if l.starts_with("mon") { Some(1) }
    else if l.starts_with("tue") { Some(2) }
    else if l.starts_with("wed") { Some(3) }
    else if l.starts_with("thu") { Some(4) }
    else if l.starts_with("fri") { Some(5) }
    else if l.starts_with("sat") { Some(6) }
    else { None }
}

fn parse_month(s: &str) -> Option<u32> {
    let l = s.to_lowercase();
    let names = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"];
    for (i, n) in names.iter().enumerate() {
        if l.starts_with(n) {
            return Some((i + 1) as u32);
        }
    }
    None
}

fn parse_small_num(s: &str) -> Option<i64> {
    if let Ok(v) = s.parse::<i64>() {
        return Some(v);
    }
    match s.to_lowercase().as_str() {
        "a" | "an" | "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        _ => None,
    }
}

/// Resolve common relative temporal expressions against an anchor date:
///   - "yesterday" / "tomorrow" / "today"
///   - "last Thursday" / "next Monday" / "previous Saturday"
///   - "3 weeks ago" / "2 days before" / "5 days after" / "two months ago"
///   - "May 15" / "January 10th" (closest year to anchor)
pub fn resolve_relative(anchor: Date, expr: &str) -> Option<(Date, String)> {
    let clean = expr.trim().to_lowercase();
    if clean == "today" {
        return Some((anchor, "same day".into()));
    }
    if clean == "yesterday" {
        return Some((anchor.add_days(-1), "-1 day".into()));
    }
    if clean == "tomorrow" {
        return Some((anchor.add_days(1), "+1 day".into()));
    }
    if let Some(d) = Date::parse(&clean) {
        return Some((d, "explicit ISO date".into()));
    }
    let toks: Vec<&str> = clean.split_whitespace().collect();
    if toks.len() >= 2 && (toks[0] == "last" || toks[0] == "previous" || toks[0] == "past") {
        if let Some(wd) = parse_weekday(toks[1]) {
            let cur = anchor.weekday() as i64;
            let mut back = (cur - wd as i64).rem_euclid(7);
            if back == 0 { back = 7; }
            let d = anchor.add_days(-back);
            return Some((d, format!("last {} (-{}d from {} {})", d.weekday_name(), back, anchor.fmt_iso(), anchor.weekday_name())));
        }
        if toks[1].starts_with("week") {
            return Some((anchor.add_days(-7), "-7 days (last week)".into()));
        }
        if toks[1].starts_with("month") {
            return Some((anchor.add_months(-1), "-1 month (last month)".into()));
        }
    }
    if toks.len() >= 2 && toks[0] == "next" {
        if let Some(wd) = parse_weekday(toks[1]) {
            let cur = anchor.weekday() as i64;
            let mut fwd = (wd as i64 - cur).rem_euclid(7);
            if fwd == 0 { fwd = 7; }
            let d = anchor.add_days(fwd);
            return Some((d, format!("next {} (+{}d)", d.weekday_name(), fwd)));
        }
    }
    if toks.len() >= 3 {
        if let Some(n) = parse_small_num(toks[0]) {
            let unit = toks[1];
            let dir = toks[2];
            let sign = if matches!(dir, "ago" | "before" | "earlier" | "prior") {
                -1
            } else if matches!(dir, "later" | "after" | "from" | "ahead") {
                1
            } else {
                0
            };
            if sign != 0 {
                if unit.starts_with("day") {
                    return Some((anchor.add_days(sign * n), format!("{:+} days", sign * n)));
                }
                if unit.starts_with("week") {
                    return Some((anchor.add_days(sign * n * 7), format!("{:+} weeks ({:+} days)", sign * n, sign * n * 7)));
                }
                if unit.starts_with("month") {
                    return Some((anchor.add_months((sign * n) as i32), format!("{:+} months", sign * n)));
                }
            }
        }
    }
    // "May 15" / "January 10th"
    if toks.len() >= 2 {
        if let Some(m) = parse_month(toks[0]) {
            let dstr = toks[1].trim_end_matches(|c: char| !c.is_ascii_digit());
            if let Ok(d) = dstr.parse::<u32>() {
                if (1..=31).contains(&d) {
                    let y = if toks.len() >= 3 {
                        toks[2].parse::<i32>().unwrap_or(anchor.y)
                    } else {
                        anchor.y
                    };
                    let dt = Date { y, m, d: d.min(days_in_month(y, m)) };
                    return Some((dt, format!("month-day in year {y}")));
                }
            }
        }
    }
    None
}
