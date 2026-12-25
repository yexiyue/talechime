//! Backend-declared style instruction contracts.
//!
//! Capabilities carry an optional [`StyleSpec`] describing what `style` values
//! the model accepts. Validation rules live with the contract so hosts and UIs
//! stay data-driven without hardcoding backend vocabularies or limits.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

/// One selectable style option in a constrained vocabulary or preset list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StyleOption {
    /// Canonical value submitted as `style` (or joined into a tag list).
    pub value: String,
    /// Human-readable Chinese label.
    pub label_zh: String,
    /// Human-readable English label.
    pub label_en: String,
    /// Additional accepted aliases when validating raw text (ASCII case-insensitive).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub aliases: Vec<String>,
}

impl StyleOption {
    pub fn new(
        value: impl Into<String>,
        label_zh: impl Into<String>,
        label_en: impl Into<String>,
    ) -> Self {
        Self {
            value: value.into(),
            label_zh: label_zh.into(),
            label_en: label_en.into(),
            aliases: Vec::new(),
        }
    }

    pub fn with_alias(mut self, alias: impl Into<String>) -> Self {
        self.aliases.push(alias.into());
        self
    }

    pub fn matches(&self, candidate: &str) -> bool {
        candidate.eq_ignore_ascii_case(&self.value)
            || self
                .aliases
                .iter()
                .any(|alias| candidate.eq_ignore_ascii_case(alias))
    }
}

/// One mutually-exclusive category in a tag-combination style contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct StyleTagGroup {
    /// Stable group identifier (e.g. `gender`, `age`, `pitch`, `style`, `dialect`, `accent`).
    pub id: String,
    pub label_zh: String,
    pub label_en: String,
    /// Other group IDs that cannot be combined with this group.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclusive_with: Vec<String>,
    pub options: Vec<StyleOption>,
}

/// Model-declared style instruction contract.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum StyleSpec {
    /// Model accepts exactly one option from a closed vocabulary (e.g. IndexTTS).
    SingleChoice { options: Vec<StyleOption> },
    /// Model accepts delimiter-separated tags from mutually-exclusive groups (e.g. OmniVoice).
    TagGroups {
        separator: String,
        groups: Vec<StyleTagGroup>,
    },
    /// Model accepts natural-language style instructions within constraints.
    FreeText {
        max_chars: usize,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        forbidden_substrings: Vec<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        recommended_max_chars: Option<usize>,
        placeholder_zh: String,
        placeholder_en: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        presets: Vec<StyleOption>,
    },
}

impl StyleSpec {
    /// Validate a non-empty style instruction against this contract.
    pub fn validate(&self, style: &str) -> Result<(), String> {
        let trimmed = style.trim();
        if trimmed.is_empty() {
            return Err("style must not be blank".into());
        }
        match self {
            Self::SingleChoice { options } => {
                if options.iter().any(|option| option.matches(trimmed)) {
                    Ok(())
                } else {
                    let allowed: Vec<&str> = options.iter().map(|o| o.value.as_str()).collect();
                    Err(format!(
                        "unsupported style '{trimmed}'; expected one of: {}",
                        allowed.join(", ")
                    ))
                }
            }
            Self::TagGroups { groups, .. } => validate_tag_groups(groups, trimmed),
            Self::FreeText {
                max_chars,
                forbidden_substrings,
                ..
            } => {
                if trimmed.chars().count() > *max_chars {
                    return Err(format!("style exceeds {max_chars} characters"));
                }
                for forbidden in forbidden_substrings {
                    if !forbidden.is_empty() && trimmed.contains(forbidden.as_str()) {
                        return Err(format!("style must not contain '{forbidden}'"));
                    }
                }
                Ok(())
            }
        }
    }
}

fn validate_tag_groups(groups: &[StyleTagGroup], trimmed: &str) -> Result<(), String> {
    let items: Vec<&str> = trimmed
        .split(&[',', '，'][..])
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .collect();
    if items.is_empty() {
        return Err("style must not be blank".into());
    }

    let mut seen_groups: HashMap<&str, &str> = HashMap::new();
    let mut selected_group_ids: HashSet<&str> = HashSet::new();

    for item in items {
        let matched = groups
            .iter()
            .find(|group| group.options.iter().any(|opt| opt.matches(item)));
        let Some(group) = matched else {
            return Err(format!("unsupported style tag '{item}'"));
        };
        if let Some(previous) = seen_groups.insert(group.id.as_str(), item) {
            return Err(format!(
                "conflicting style tags in category '{}': '{previous}' vs '{item}'",
                group.id
            ));
        }
        selected_group_ids.insert(group.id.as_str());
    }

    for group in groups {
        if !selected_group_ids.contains(group.id.as_str()) {
            continue;
        }
        for excluded in &group.exclusive_with {
            if selected_group_ids.contains(excluded.as_str()) {
                return Err(format!(
                    "style categories '{}' and '{}' cannot be combined",
                    group.id, excluded
                ));
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_choice_accepts_value_and_alias_case_insensitively() {
        let spec = StyleSpec::SingleChoice {
            options: vec![StyleOption::new("happy", "高兴", "Happy").with_alias("高兴")],
        };
        assert!(spec.validate("happy").is_ok());
        assert!(spec.validate("HAPPY").is_ok());
        assert!(spec.validate("高兴").is_ok());
        assert!(spec.validate("angry").is_err());
        assert!(spec.validate("   ").is_err());
    }

    #[test]
    fn tag_groups_reject_unknown_duplicate_and_exclusive_groups() {
        let spec = StyleSpec::TagGroups {
            separator: ", ".into(),
            groups: vec![
                StyleTagGroup {
                    id: "gender".into(),
                    label_zh: "性别".into(),
                    label_en: "Gender".into(),
                    exclusive_with: vec![],
                    options: vec![
                        StyleOption::new("male", "男", "Male").with_alias("男"),
                        StyleOption::new("female", "女", "Female").with_alias("女"),
                    ],
                },
                StyleTagGroup {
                    id: "dialect".into(),
                    label_zh: "方言".into(),
                    label_en: "Dialect".into(),
                    exclusive_with: vec!["accent".into()],
                    options: vec![StyleOption::new("四川话", "四川话", "Sichuan")],
                },
                StyleTagGroup {
                    id: "accent".into(),
                    label_zh: "口音".into(),
                    label_en: "Accent".into(),
                    exclusive_with: vec!["dialect".into()],
                    options: vec![StyleOption::new(
                        "british accent",
                        "英式口音",
                        "British accent",
                    )],
                },
            ],
        };
        assert!(spec.validate("男，四川话").is_ok());
        assert!(spec.validate("male, british accent").is_ok());
        assert!(spec.validate("male, female").is_err());
        assert!(spec.validate("四川话, british accent").is_err());
        assert!(spec.validate("unknown").is_err());
    }

    #[test]
    fn free_text_enforces_max_chars_and_forbidden_substrings() {
        let spec = StyleSpec::FreeText {
            max_chars: 10,
            forbidden_substrings: vec!["(".into(), ")".into()],
            recommended_max_chars: Some(6),
            placeholder_zh: String::new(),
            placeholder_en: String::new(),
            presets: vec![],
        };
        assert!(spec.validate("语气轻快愉悦").is_ok());
        assert!(spec.validate("语气(轻快)").is_err());
        assert!(spec.validate(&"字".repeat(11)).is_err());
    }
}
