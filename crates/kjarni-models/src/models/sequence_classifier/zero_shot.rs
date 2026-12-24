//! Zero-shot classification with a natural-language-inference model.
//!
//! Each candidate label becomes a hypothesis ("This example is sizing.") and
//! the model scores whether the text entails it. The scoring is
//! transformers' `pipeline("zero-shot-classification")`: with one label
//! chosen per text, a softmax of the entailment logits across the labels;
//! with labels judged independently, a softmax of entailment against
//! contradiction for each label.

use anyhow::{Result, bail};

use super::SequenceClassifier;

/// The hypothesis transformers uses when given none.
pub const DEFAULT_HYPOTHESIS_TEMPLATE: &str = "This example is {}.";

/// Where the entailment and contradiction logits sit in the model's output.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NliLabels {
    pub entailment: usize,
    pub contradiction: usize,
}

impl NliLabels {
    /// Finds the label that starts with "entail", as transformers does. The
    /// contradiction logit is the first one, or the last when entailment is
    /// first: `not_entailment` in two-label models.
    pub fn of(labels: &[String]) -> Result<Self> {
        let Some(entailment) = labels
            .iter()
            .position(|l| l.to_lowercase().starts_with("entail"))
        else {
            bail!(
                "zero-shot classification needs a natural-language-inference model with an \
                 entailment label; this model's labels are {labels:?}"
            );
        };
        let contradiction = if entailment == 0 { labels.len() - 1 } else { 0 };
        Ok(Self {
            entailment,
            contradiction,
        })
    }
}

/// The hypothesis for each label.
pub fn hypotheses(template: &str, labels: &[&str]) -> Result<Vec<String>> {
    if labels.is_empty() {
        bail!("zero-shot classification needs at least one candidate label");
    }
    if !template.contains("{}") {
        bail!("the hypothesis template {template:?} has no {{}} for the label");
    }
    Ok(labels
        .iter()
        .map(|l| template.replacen("{}", l, 1))
        .collect())
}

/// Each label's score for one text, in the order the labels were given, from
/// the logits of its (text, hypothesis) pairs, one row per label.
pub fn scores(rows: &[Vec<f32>], nli: NliLabels, multi_label: bool) -> Vec<f32> {
    if multi_label || rows.len() == 1 {
        return rows
            .iter()
            .map(|r| {
                let (c, e) = (r[nli.contradiction], r[nli.entailment]);
                let m = c.max(e);
                let (c, e) = ((c - m).exp(), (e - m).exp());
                e / (c + e)
            })
            .collect();
    }
    let entail: Vec<f32> = rows.iter().map(|r| r[nli.entailment]).collect();
    let m = entail.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exp: Vec<f32> = entail.iter().map(|x| (x - m).exp()).collect();
    let sum: f32 = exp.iter().sum();
    exp.into_iter().map(|x| x / sum).collect()
}

impl SequenceClassifier {
    /// Zero-shot scores of several texts against the same labels: for each
    /// text, each label's score in the order given. `template` holds `{}`
    /// where the label goes. Every (text, hypothesis) pair goes through the
    /// model in one call.
    pub async fn zero_shot_scores(
        &self,
        texts: &[&str],
        labels: &[&str],
        template: &str,
        multi_label: bool,
    ) -> Result<Vec<Vec<f32>>> {
        let hypotheses = hypotheses(template, labels)?;
        let Some(model_labels) = self.labels() else {
            bail!("this model has no labels, so it has no entailment label for zero-shot");
        };
        let nli = NliLabels::of(model_labels)?;
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let pairs: Vec<(&str, &str)> = texts
            .iter()
            .flat_map(|t| hypotheses.iter().map(move |h| (*t, h.as_str())))
            .collect();
        let logits = self.predict_logits_pairs(&pairs).await?;
        if logits.len() != pairs.len() {
            bail!(
                "model returned {} results for {} pairs",
                logits.len(),
                pairs.len()
            );
        }
        Ok(logits
            .chunks(labels.len())
            .map(|rows| scores(rows, nli, multi_label))
            .collect())
    }
}
