//! Zero-shot classification with a natural-language-inference model.
//!
//! Each candidate label becomes a hypothesis ("This example is sizing.") and
//! the model scores whether the text entails it. The scoring is
//! transformers' `pipeline("zero-shot-classification")`: with one label
//! chosen per text, a softmax of the entailment logits across the labels;
//! with labels judged independently, a softmax of entailment against
//! contradiction for each label.

use kjarni_models::models::sequence_classifier::zero_shot as shared;

use super::types::{ClassificationResult, ClassifierError, ClassifierResult};

pub use shared::DEFAULT_HYPOTHESIS_TEMPLATE;
pub(crate) use shared::NliLabels;

/// Options for [`Classifier::zero_shot_with`](super::Classifier::zero_shot_with).
#[derive(Debug, Clone)]
pub struct ZeroShotOptions {
    /// The hypothesis each label is put into, with `{}` where the label goes.
    pub hypothesis_template: String,
    /// Judge each label on its own, so several can score high, instead of
    /// sharing one probability across all labels.
    pub multi_label: bool,
}

impl Default for ZeroShotOptions {
    fn default() -> Self {
        Self {
            hypothesis_template: DEFAULT_HYPOTHESIS_TEMPLATE.to_string(),
            multi_label: false,
        }
    }
}

impl ZeroShotOptions {
    pub fn hypothesis_template(mut self, template: impl Into<String>) -> Self {
        self.hypothesis_template = template.into();
        self
    }

    pub fn multi_label(mut self, multi_label: bool) -> Self {
        self.multi_label = multi_label;
        self
    }
}

/// The hypothesis for each label.
pub(crate) fn hypotheses(template: &str, labels: &[&str]) -> ClassifierResult<Vec<String>> {
    shared::hypotheses(template, labels).map_err(|e| ClassifierError::InvalidConfig(e.to_string()))
}

/// One text's result from the logits of its (text, hypothesis) pairs, one
/// row per label in the order given.
pub(crate) fn result(
    rows: &[Vec<f32>],
    labels: &[&str],
    nli: NliLabels,
    multi_label: bool,
) -> ClassificationResult {
    let scores = shared::scores(rows, nli, multi_label);

    let (label_index, &score) = scores
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("at least one label");
    let mut all_scores: Vec<(String, f32)> = labels
        .iter()
        .map(|l| l.to_string())
        .zip(scores.iter().copied())
        .collect();
    all_scores.sort_by(|a, b| b.1.total_cmp(&a.1));
    ClassificationResult {
        label: labels[label_index].to_string(),
        score,
        all_scores,
        label_index,
    }
}
