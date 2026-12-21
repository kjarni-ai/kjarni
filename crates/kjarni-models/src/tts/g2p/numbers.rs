//! Numbers as English words, as num2words writes them, which is what
//! misaki reads aloud: cardinals, ordinals, years and decimals.

const LOW: [&str; 20] = [
    "zero",
    "one",
    "two",
    "three",
    "four",
    "five",
    "six",
    "seven",
    "eight",
    "nine",
    "ten",
    "eleven",
    "twelve",
    "thirteen",
    "fourteen",
    "fifteen",
    "sixteen",
    "seventeen",
    "eighteen",
    "nineteen",
];
const TENS: [&str; 10] = [
    "", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety",
];
/// Powers of a thousand from a million up, the short scale.
const SCALES: [&str; 9] = [
    "thousand",
    "million",
    "billion",
    "trillion",
    "quadrillion",
    "quintillion",
    "sextillion",
    "septillion",
    "octillion",
];

/// Below a thousand: `twenty-one`, `three hundred and five`.
fn below_thousand(n: u64) -> String {
    debug_assert!(n < 1000);
    if n < 20 {
        LOW[n as usize].to_string()
    } else if n < 100 {
        let (t, u) = (n / 10, n % 10);
        if u == 0 {
            TENS[t as usize].to_string()
        } else {
            format!("{}-{}", TENS[t as usize], LOW[u as usize])
        }
    } else {
        let (h, rest) = (n / 100, n % 100);
        if rest == 0 {
            format!("{} hundred", LOW[h as usize])
        } else {
            format!("{} hundred and {}", LOW[h as usize], below_thousand(rest))
        }
    }
}

/// `num2words(n)`: `one thousand, two hundred and thirty-four`.
pub fn cardinal(n: i128) -> String {
    if n < 0 {
        return format!("minus {}", cardinal(-n));
    }
    let n = n as u128;
    if n < 1000 {
        return below_thousand(n as u64);
    }
    // Groups of three digits, most significant first.
    let mut groups = Vec::new();
    let mut rest = n;
    while rest > 0 {
        groups.push((rest % 1000) as u64);
        rest /= 1000;
    }
    let mut parts: Vec<String> = Vec::new();
    for (i, &g) in groups.iter().enumerate().rev() {
        if g == 0 {
            continue;
        }
        if i == 0 {
            // A last group below a hundred joins with "and" after a scale.
            if g < 100 {
                let words = below_thousand(g);
                return if parts.is_empty() {
                    words
                } else {
                    format!("{} and {words}", parts.join(", "))
                };
            }
            parts.push(below_thousand(g));
        } else {
            let scale = SCALES.get(i - 1).copied().unwrap_or("illion");
            parts.push(format!("{} {scale}", below_thousand(g)));
        }
    }
    parts.join(", ")
}

/// `num2words(n, to="ordinal")`: `twenty-first`, `one hundredth`.
pub fn ordinal(n: u64) -> String {
    let words = cardinal(n as i128);
    let (head, last) = match words.rfind([' ', '-']) {
        Some(i) => (&words[..=i], &words[i + 1..]),
        None => ("", words.as_str()),
    };
    let last = match last {
        "one" => "first".to_string(),
        "two" => "second".to_string(),
        "three" => "third".to_string(),
        "four" => "fourth".to_string(),
        "five" => "fifth".to_string(),
        "six" => "sixth".to_string(),
        "seven" => "seventh".to_string(),
        "eight" => "eighth".to_string(),
        "nine" => "ninth".to_string(),
        "ten" => "tenth".to_string(),
        "eleven" => "eleventh".to_string(),
        "twelve" => "twelfth".to_string(),
        w if w.ends_with('y') => format!("{}ieth", &w[..w.len() - 1]),
        w => format!("{w}th"),
    };
    format!("{head}{last}")
}

/// `num2words(n, to="year")`: `nineteen eighty-seven`, `two thousand and
/// eight`, `nineteen oh-five`.
pub fn year(n: u64) -> String {
    let (high, low) = (n / 100, n % 100);
    if high == 0 || (high % 10 == 0 && low < 10) || high >= 100 {
        cardinal(n as i128)
    } else if low == 0 {
        format!("{} hundred", cardinal(high as i128))
    } else if low < 10 {
        format!("{} oh-{}", cardinal(high as i128), cardinal(low as i128))
    } else {
        format!("{} {}", cardinal(high as i128), cardinal(low as i128))
    }
}

/// `num2words(float(text))` for digits with one decimal point: the whole
/// part, `point`, then each digit after the point, without trailing zeros,
/// as Python's float keeps them.
pub fn decimal(text: &str) -> Option<String> {
    let value: f64 = text.parse().ok()?;
    if value.fract() == 0.0 && value.abs() < 1e18 {
        return Some(cardinal(value as i128));
    }
    // Python's repr of the float: the shortest digits that read back.
    let repr = format!("{value:?}");
    let (whole, fraction) = repr.split_once('.')?;
    if repr.contains('e') {
        return None;
    }
    let whole: i128 = whole.parse().ok()?;
    let mut out = vec![if whole == 0 && value < 0.0 {
        "minus zero".to_string()
    } else {
        cardinal(whole)
    }];
    out.push("point".to_string());
    for d in fraction.chars() {
        out.push(LOW[d.to_digit(10)? as usize].to_string());
    }
    Some(out.join(" "))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What num2words 0.5 writes.
    #[test]
    fn writes_what_num2words_writes() {
        assert_eq!(cardinal(0), "zero");
        assert_eq!(cardinal(21), "twenty-one");
        assert_eq!(cardinal(100), "one hundred");
        assert_eq!(cardinal(305), "three hundred and five");
        assert_eq!(cardinal(1000), "one thousand");
        assert_eq!(cardinal(1066), "one thousand and sixty-six");
        assert_eq!(cardinal(1234), "one thousand, two hundred and thirty-four");
        assert_eq!(cardinal(8_400_000), "eight million, four hundred thousand");
        assert_eq!(cardinal(2_500_000), "two million, five hundred thousand");
        assert_eq!(cardinal(1_000_001), "one million and one");
        assert_eq!(cardinal(-5), "minus five");
        assert_eq!(ordinal(1), "first");
        assert_eq!(ordinal(22), "twenty-second");
        assert_eq!(ordinal(100), "one hundredth");
        assert_eq!(ordinal(40), "fortieth");
        assert_eq!(year(1987), "nineteen eighty-seven");
        assert_eq!(year(2000), "two thousand");
        assert_eq!(year(2008), "two thousand and eight");
        assert_eq!(year(1905), "nineteen oh-five");
        assert_eq!(year(1900), "nineteen hundred");
        assert_eq!(year(2019), "twenty nineteen");
        assert_eq!(decimal("3.5").unwrap(), "three point five");
        assert_eq!(
            decimal("3.14159").unwrap(),
            "three point one four one five nine"
        );
        assert_eq!(decimal("0.25").unwrap(), "zero point two five");
        assert_eq!(decimal("26.20").unwrap(), "twenty-six point two");
    }
}
