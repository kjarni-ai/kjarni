//! Text misaki would hand to espeak-ng, written out first: times, numeric
//! dates, units after numbers, and abbreviations its dictionaries lack.
//! Everything else, numbers, currency and symbols among it, misaki reads
//! itself.

use super::lexicon::{capitalize, is_digits};
use super::numbers;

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

/// Abbreviations and what they stand for. "St." is Saint before a name and
/// Street otherwise.
const ABBREVIATIONS: &[(&str, &str)] = &[
    ("Mr.", "Mister"),
    ("Mrs.", "Missus"),
    ("Ms.", "Miz"),
    ("Dr.", "Doctor"),
    ("Prof.", "Professor"),
    ("Capt.", "Captain"),
    ("Lt.", "Lieutenant"),
    ("Col.", "Colonel"),
    ("Gen.", "General"),
    ("Sgt.", "Sergeant"),
    ("Rev.", "Reverend"),
    ("Hon.", "Honourable"),
    ("Jr.", "Junior"),
    ("Sr.", "Senior"),
    ("Mt.", "Mount"),
    ("Ave.", "Avenue"),
    ("Rd.", "Road"),
    ("Blvd.", "Boulevard"),
    ("approx.", "approximately"),
    ("dept.", "department"),
    ("est.", "established"),
    ("etc.", "et cetera"),
    ("vol.", "volume"),
    ("no.", "number"),
    ("Jan.", "January"),
    ("Feb.", "February"),
    ("Mar.", "March"),
    ("Apr.", "April"),
    ("Jun.", "June"),
    ("Jul.", "July"),
    ("Aug.", "August"),
    ("Sep.", "September"),
    ("Sept.", "September"),
    ("Oct.", "October"),
    ("Nov.", "November"),
    ("Dec.", "December"),
];

/// Units after a number: singular and plural.
const UNITS: &[(&str, &str, &str)] = &[
    ("kg", "kilogram", "kilograms"),
    ("g", "gram", "grams"),
    ("mg", "milligram", "milligrams"),
    ("lb", "pound", "pounds"),
    ("lbs", "pound", "pounds"),
    ("oz", "ounce", "ounces"),
    ("km", "kilometre", "kilometres"),
    ("m", "metre", "metres"),
    ("cm", "centimetre", "centimetres"),
    ("mm", "millimetre", "millimetres"),
    ("mi", "mile", "miles"),
    ("ft", "foot", "feet"),
    ("L", "litre", "litres"),
    ("ml", "millilitre", "millilitres"),
    ("km/h", "kilometre per hour", "kilometres per hour"),
    ("mph", "mile per hour", "miles per hour"),
    ("kWh", "kilowatt hour", "kilowatt hours"),
    ("kW", "kilowatt", "kilowatts"),
    ("W", "watt", "watts"),
    ("V", "volt", "volts"),
    ("Hz", "hertz", "hertz"),
    ("kHz", "kilohertz", "kilohertz"),
    ("MHz", "megahertz", "megahertz"),
    ("GHz", "gigahertz", "gigahertz"),
    ("KB", "kilobyte", "kilobytes"),
    ("MB", "megabyte", "megabytes"),
    ("GB", "gigabyte", "gigabytes"),
    ("TB", "terabyte", "terabytes"),
    ("ms", "millisecond", "milliseconds"),
    ("°C", "degree Celsius", "degrees Celsius"),
    ("°F", "degree Fahrenheit", "degrees Fahrenheit"),
    ("°", "degree", "degrees"),
];

/// American spellings of the units' British ones.
fn american(unit: &str) -> String {
    unit.replace("metre", "meter").replace("litre", "liter")
}

/// Splits a chunk into leading punctuation, its body and trailing
/// punctuation; a full stop stays on the body.
fn peel(chunk: &str) -> (&str, &str, &str) {
    let lead_end = chunk
        .find(|c: char| !"\"“‘'([{".contains(c))
        .unwrap_or(chunk.len());
    let body = &chunk[lead_end..];
    let trail_start = body
        .rfind(|c: char| !"\"”’')]},;:!?".contains(c))
        .map(|i| i + body[i..].chars().next().map_or(1, char::len_utf8))
        .unwrap_or(0);
    (
        &chunk[..lead_end],
        &body[..trail_start],
        &body[trail_start..],
    )
}

fn is_number(s: &str) -> bool {
    let s = s.strip_prefix('-').unwrap_or(s);
    !s.is_empty()
        && s.starts_with(|c: char| c.is_ascii_digit())
        && s.chars()
            .all(|c| c.is_ascii_digit() || c == '.' || c == ',')
}

/// `10:30` as "ten thirty", `8:00` as "eight o'clock", `6:05` as "six oh
/// five".
fn time(body: &str) -> Option<String> {
    let (h, m) = body.split_once(':')?;
    if !(1..=2).contains(&h.len()) || m.len() != 2 || !is_digits(h) || !is_digits(m) {
        return None;
    }
    let (h, m): (u64, u64) = (h.parse().ok()?, m.parse().ok()?);
    if h > 24 || m > 59 {
        return None;
    }
    let hour = numbers::cardinal(h as i128);
    Some(match m {
        0 => format!("{hour} o'clock"),
        1..=9 => format!("{hour} oh {}", numbers::cardinal(m as i128)),
        _ => format!("{hour} {}", numbers::cardinal(m as i128)),
    })
}

/// `12/31/2025` (American, month first) or `31/12/2025` (British, day
/// first), and `2025-12-31`, as "December thirty-first, twenty
/// twenty-five" or "the thirty-first of December twenty twenty-five".
fn date(body: &str, british: bool) -> Option<String> {
    let (year, month, day) = if let [y, m, d] = body.split('-').collect::<Vec<_>>()[..] {
        if y.len() != 4 || !is_digits(y) || !is_digits(m) || !is_digits(d) {
            return None;
        }
        (y, m, d)
    } else if let [a, b, y] = body.split('/').collect::<Vec<_>>()[..] {
        if !(is_digits(a) && is_digits(b) && is_digits(y)) || !(y.len() == 4 || y.len() == 2) {
            return None;
        }
        if british { (y, b, a) } else { (y, a, b) }
    } else {
        return None;
    };
    let (m, d): (usize, u64) = (month.parse().ok()?, day.parse().ok()?);
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let year = if year.len() == 4 {
        numbers::year(year.parse().ok()?)
    } else {
        format!("oh {}", numbers::cardinal(year.parse().ok()?))
    };
    let month = MONTHS[m - 1];
    let day = numbers::ordinal(d);
    Some(if british {
        format!("the {day} of {month} {year}")
    } else {
        format!("{month} {day}, {year}")
    })
}

fn unit(body: &str, number: &str, british: bool) -> Option<String> {
    let (_, one, many) = UNITS.iter().find(|(u, _, _)| *u == body)?;
    let word = if number.trim_start_matches('-') == "1" {
        one
    } else {
        many
    };
    Some(if british {
        word.to_string()
    } else {
        american(word)
    })
}

/// The text with what misaki cannot read written out. `known` says whether
/// the dictionary has a word as it is spelled, full stop included.
pub fn normalize(text: &str, british: bool, known: &dyn Fn(&str) -> bool) -> String {
    let chunks: Vec<&str> = text.split_whitespace().collect();
    let mut out: Vec<String> = Vec::with_capacity(chunks.len());
    for (i, chunk) in chunks.iter().enumerate() {
        let (lead, body, trail) = peel(chunk);
        // A sentence's last stop is punctuation, not part of a time or a
        // unit; an abbreviation keeps it.
        let (core, stop) = match body.strip_suffix('.') {
            Some(c) if !c.contains('.') => (c, "."),
            _ => (body, ""),
        };
        let previous = i.checked_sub(1).map(|p| peel(chunks[p]).1);
        let next_is_name = chunks
            .get(i + 1)
            .is_some_and(|n| peel(n).1.starts_with(char::is_uppercase));
        let written = if let Some(t) = time(core) {
            Some(format!("{t}{stop}"))
        } else if let Some(d) = date(core, british) {
            Some(format!("{d}{stop}"))
        } else if let Some(u) = previous
            .filter(|p| is_number(p))
            .and_then(|p| unit(core, p, british))
        {
            Some(format!("{u}{stop}"))
        } else if let Some(split) = core.find(|c: char| !c.is_ascii_digit() && c != '.' && c != ',')
            && split > 0
            && is_number(&core[..split])
            && let Some(u) = unit(&core[split..], &core[..split], british)
        {
            Some(format!("{} {u}{stop}", &core[..split]))
        } else if !stop.is_empty() && !known(body) {
            if body == "St." {
                Some(if next_is_name { "Saint" } else { "Street." }.to_string())
            } else {
                ABBREVIATIONS
                    .iter()
                    .find(|(a, _)| *a == body || capitalize(a) == body)
                    .map(|(a, full)| {
                        let full = if *a != body {
                            capitalize(full)
                        } else {
                            full.to_string()
                        };
                        // A title before a name ends no sentence.
                        if next_is_name && full.starts_with(char::is_uppercase) {
                            full
                        } else if i + 1 == chunks.len() {
                            format!("{full}.")
                        } else {
                            full
                        }
                    })
            }
        } else {
            None
        };
        match written {
            Some(w) => out.push(format!("{lead}{w}{trail}")),
            None => out.push(chunk.to_string()),
        }
    }
    out.join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn us(text: &str) -> String {
        normalize(text, false, &|w| w == "Mr.")
    }

    #[test]
    fn times_dates_and_units_are_written_out() {
        assert_eq!(us("It weighs 3.5 kg."), "It weighs 3.5 kilograms.");
        assert_eq!(us("Run 5km today."), "Run 5 kilometers today.");
        assert_eq!(us("It is 1 m long."), "It is 1 meter long.");
        assert_eq!(
            normalize("It is 2 m long.", true, &|_| false),
            "It is 2 metres long."
        );
        assert_eq!(
            us("The meeting starts at 10:30."),
            "The meeting starts at ten thirty."
        );
        assert_eq!(us("At 8:00 p.m."), "At eight o'clock p.m.");
        assert_eq!(us("Wake at 6:05!"), "Wake at six oh five!");
        assert_eq!(
            us("Due 12/31/2025."),
            "Due December thirty-first, twenty twenty-five."
        );
        assert_eq!(
            normalize("Due 31/12/2025.", true, &|_| false),
            "Due the thirty-first of December twenty twenty-five."
        );
        assert_eq!(
            us("On 2019-03-03 it rained."),
            "On March third, twenty nineteen it rained."
        );
        assert_eq!(
            us("It was 20°C outside."),
            "It was 20 degrees Celsius outside."
        );
    }

    #[test]
    fn abbreviations_the_dictionary_lacks_are_expanded() {
        assert_eq!(
            us("Mr. Smith met Capt. Miller."),
            "Mr. Smith met Captain Miller."
        );
        assert_eq!(
            us("St. Paul lived on Baker St."),
            "Saint Paul lived on Baker Street."
        );
        assert_eq!(
            us("Jan. and Feb. are cold."),
            "January and February are cold."
        );
        assert_eq!(
            us("Bring snacks, drinks, etc. to it."),
            "Bring snacks, drinks, et cetera to it."
        );
    }
}
