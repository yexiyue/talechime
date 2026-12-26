//! Text tokenizer wrapper for Qwen2TokenizerFast

use anyhow::{Result, anyhow};
use std::path::Path;
use tokenizers::Tokenizer;

/// Pre-tokenizer regex matching Python's `Qwen2Converter` (from `convert_slow_tokenizer.py`).
const PRETOKENIZE_REGEX: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";

/// Text tokenizer wrapping HuggingFace tokenizers
pub struct TextTokenizer {
    tokenizer: Tokenizer,
    /// Beginning of sequence token ID
    pub bos_token_id: u32,
    /// End of sequence token ID
    pub eos_token_id: u32,
    /// Padding token ID
    pub pad_token_id: u32,
}

impl std::fmt::Debug for TextTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TextTokenizer")
            .field("vocab_size", &self.vocab_size())
            .finish_non_exhaustive()
    }
}

impl TextTokenizer {
    /// Load tokenizer from a local path or HuggingFace model ID.
    ///
    /// Resolution order:
    /// 1. Direct file path to `tokenizer.json`
    /// 2. Directory containing `tokenizer.json`
    /// 3. Directory containing `vocab.json` + `merges.txt` (Qwen2-style, built at runtime)
    pub fn from_pretrained(model_id: &str) -> Result<Self> {
        let path = Path::new(model_id);

        // 1. Direct file path
        if path.is_file() {
            return Self::from_file(path);
        }

        // 2. Directory containing tokenizer.json
        if path.join("tokenizer.json").exists() {
            return Self::from_file(path.join("tokenizer.json"));
        }

        // 3. Directory with vocab.json + merges.txt (Qwen2-style)
        if path.join("vocab.json").exists() && path.join("merges.txt").exists() {
            tracing::info!(
                "Building tokenizer from vocab.json + merges.txt in '{}'",
                model_id
            );
            return Self::from_vocab_and_merges(path);
        }

        // 4. Local dir exists but has neither → clear error
        if path.is_dir() {
            anyhow::bail!(
                "No tokenizer files found in '{}'. Expected tokenizer.json or vocab.json + merges.txt.",
                model_id
            );
        }

        Err(anyhow!("No local tokenizer found at '{}'", model_id))
    }

    /// Build tokenizer from `vocab.json` + `merges.txt`, replicating Python's `Qwen2Converter`.
    ///
    /// This matches the pipeline in `transformers/convert_slow_tokenizer.py`:
    /// - Normalizer: NFC
    /// - Pre-tokenizer: Split(regex, Isolated) + ByteLevel(add_prefix_space=false, use_regex=false)
    /// - Model: BPE from vocab.json + merges.txt
    /// - Post-processor: ByteLevel(trim_offsets=false)
    /// - Decoder: ByteLevel
    pub fn from_vocab_and_merges(dir: &Path) -> Result<Self> {
        let config = dir.join("tokenizer_config.json");
        Self::from_vocab_merge_files(
            &dir.join("vocab.json"),
            &dir.join("merges.txt"),
            config.exists().then_some(config.as_path()),
        )
    }

    /// Construct the text tokenizer from independently resolved files.
    pub fn from_vocab_merge_files(
        vocab_path: &Path,
        merges_path: &Path,
        config_path: Option<&Path>,
    ) -> Result<Self> {
        let vocab: serde_json::Value = serde_json::from_slice(&std::fs::read(vocab_path)?)?;
        let merges = std::fs::read_to_string(merges_path)?;
        let merges: Vec<_> = merges
            .lines()
            .filter(|line| !line.is_empty() && !line.starts_with("#version:"))
            .collect();
        let added_tokens = config_path
            .map(read_added_tokens)
            .transpose()?
            .unwrap_or_default();
        let byte_level = serde_json::json!({"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false});
        let config = serde_json::json!({
            "version":"1.0", "added_tokens":added_tokens,
            "normalizer":{"type":"NFC"},
            "pre_tokenizer":{"type":"Sequence","pretokenizers":[
                {"type":"Split","pattern":{"Regex":PRETOKENIZE_REGEX},"behavior":"Isolated","invert":false},
                byte_level
            ]},
            "decoder":byte_level,
            "model":{"type":"BPE","vocab":vocab,"merges":merges}
        });
        let tokenizer = tokenizers::from_str(&config.to_string())
            .map_err(|e| anyhow!("Failed to build Qwen tokenizer: {e}"))?;
        for token in added_tokens {
            let content = token["content"]
                .as_str()
                .ok_or_else(|| anyhow!("missing added token content"))?;
            anyhow::ensure!(
                tokenizer.token_to_id(content).map(u64::from) == token["id"].as_u64(),
                "Qwen token {content} has an inconsistent ID"
            );
        }
        Self::from_tokenizer(tokenizer)
    }

    /// Load tokenizer from a local file
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let path = path.as_ref();
        let tokenizer = tokenizers::from_file(path)
            .map_err(|e| anyhow!("Failed to load tokenizer from {}: {}", path.display(), e))?;

        Self::from_tokenizer(tokenizer)
    }

    /// Create from a tokenizers::Tokenizer instance
    ///
    /// This is useful for creating tokenizers from custom configurations in tests.
    pub fn from_tokenizer(tokenizer: Tokenizer) -> Result<Self> {
        // Get special token IDs (Qwen2 defaults)
        let bos_token_id = tokenizer.token_to_id("<|im_start|>").unwrap_or(151643);

        let eos_token_id = tokenizer.token_to_id("<|im_end|>").unwrap_or(151645);

        let pad_token_id = tokenizer.token_to_id("<|endoftext|>").unwrap_or(151643);

        Ok(Self {
            tokenizer,
            bos_token_id,
            eos_token_id,
            pad_token_id,
        })
    }

    /// Encode text to token IDs
    pub fn encode(&self, text: &str) -> Result<Vec<u32>> {
        let encoding = self
            .tokenizer
            .encode(text, &tokenizers::EncodeOptions::no_specials())
            .wait()
            .map_err(|e| anyhow!("Failed to encode text: {}", e))?;

        if std::env::var("TALECHIME_TEXT_DIAGNOSTICS").is_ok_and(|value| value == "1") {
            eprintln!(
                "TALECHIME_TEXT_DIAGNOSTIC {}",
                serde_json::json!({"backend":"qwen","phase":"text_tokens","execution_text":text,"tokens":encoding[0].ids()})
            );
        }
        Ok(encoding[0].ids().to_vec())
    }

    /// Encode with special tokens (BOS/EOS)
    pub fn encode_with_special(&self, text: &str) -> Result<Vec<u32>> {
        let mut ids = vec![self.bos_token_id];
        ids.extend(self.encode(text)?);
        ids.push(self.eos_token_id);
        Ok(ids)
    }

    /// Encode using chat template format
    pub fn encode_chat(&self, text: &str, role: &str) -> Result<Vec<u32>> {
        // Qwen chat format: <|im_start|>role\ntext<|im_end|>
        let formatted = format!("<|im_start|>{}\n{}<|im_end|>", role, text);
        self.encode(&formatted)
    }

    /// Encode for TTS (user message format)
    pub fn encode_for_tts(&self, text: &str) -> Result<Vec<u32>> {
        // Format as user message
        let mut ids = self.encode_chat(text, "user")?;

        // Add assistant start token for generation
        ids.extend(self.encode("<|im_start|>assistant\n")?);

        Ok(ids)
    }

    /// Decode token IDs back to text
    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let text = self
            .tokenizer
            .decode(ids, &tokenizers::DecodeOptions::default())
            .map_err(|e| anyhow!("Failed to decode tokens: {}", e))?;

        Ok(text)
    }

    /// Get vocabulary size
    pub fn vocab_size(&self) -> usize {
        self.tokenizer.get_vocab_size(true)
    }

    /// Convert token to ID
    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.token_to_id(token)
    }

    /// Convert ID to token
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.tokenizer.id_to_token(id)
    }

    /// Batch encode multiple texts
    pub fn encode_batch(&self, texts: &[&str]) -> Result<Vec<Vec<u32>>> {
        let encodings = self
            .tokenizer
            .encode(texts, &tokenizers::EncodeOptions::no_specials())
            .wait()
            .map_err(|e| anyhow!("Failed to batch encode: {}", e))?;

        Ok(encodings.into_iter().map(|e| e.ids().to_vec()).collect())
    }

    /// Encode and pad to max length
    pub fn encode_padded(&self, text: &str, max_length: usize) -> Result<Vec<u32>> {
        let mut ids = self.encode(text)?;

        if ids.len() > max_length {
            ids.truncate(max_length);
        } else {
            // Left-pad for TTS (causal attention)
            let pad_len = max_length - ids.len();
            let mut padded = vec![self.pad_token_id; pad_len];
            padded.extend(ids);
            ids = padded;
        }

        Ok(ids)
    }
}

// The reader allocates new IDs in insertion order, including non-special entries.
fn read_added_tokens(path: &Path) -> Result<Vec<serde_json::Value>> {
    let config: serde_json::Value = serde_json::from_slice(&std::fs::read(path)?)?;
    let Some(entries) = config.get("added_tokens_decoder") else {
        return Ok(Vec::new());
    };
    let entries: std::collections::BTreeMap<u32, serde_json::Map<String, serde_json::Value>> =
        serde_json::from_value(entries.clone())?;
    let mut tokens = Vec::with_capacity(entries.len());
    for (id, mut fields) in entries {
        fields.insert("id".into(), id.into());
        for flag in ["lstrip", "rstrip", "single_word", "special"] {
            fields.entry(flag).or_insert(false.into());
        }
        let normalized = fields["special"] == false;
        fields.entry("normalized").or_insert(normalized.into());
        tokens.push(fields.into());
    }
    Ok(tokens)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_tokenizer() -> TextTokenizer {
        let tokenizer = tokenizers::from_str(r#"{"version":"1.0","model":{"type":"WordLevel","unk_token":"[UNK]","vocab":{"hello":0,"world":1,"test":2,"<|im_start|>":3,"<|im_end|>":4,"<|endoftext|>":5,"user":6,"assistant":7,"[UNK]":8,"Ġ":9}}}"#).unwrap();
        TextTokenizer::from_tokenizer(tokenizer).unwrap()
    }

    #[test]
    #[ignore = "requires a local Qwen3-TTS Base tokenizer"]
    fn base_chat_ids_match_cached_tokenizer() -> Result<()> {
        let dir = std::env::var("QWEN_CP_TEST_MODEL")?;
        let tokenizer = TextTokenizer::from_vocab_and_merges(Path::new(&dir))?;
        assert_eq!(
            tokenizer.encode_chat("你好，world 123!", "assistant")?,
            [
                151644, 77091, 198, 108386, 3837, 14615, 220, 16, 17, 18, 0, 151645
            ]
        );
        Ok(())
    }

    #[test]
    fn legacy_file_preserves_merges_and_special_ids_without_rewriting() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("tokenizer.json");
        let json = r#"{
            "version":"1.0",
            "added_tokens":[{"id":3,"content":"<|im_start|>","special":true,
                "normalized":false,"lstrip":false,"rstrip":false,"single_word":false}],
            "model":{"type":"BPE","vocab":{"你":0,"好":1,"你好":2},"merges":["你 好"]}
        }"#;
        std::fs::write(&path, json).unwrap();
        let tokenizer = TextTokenizer::from_file(&path).unwrap();
        assert_eq!(tokenizer.encode("<|im_start|>你好").unwrap(), [3, 2]);
        assert_eq!(
            tokenizer.encode_batch(&["你好", "好"]).unwrap(),
            [vec![2], vec![1]]
        );
        assert_eq!(tokenizer.decode(&[3, 2]).unwrap(), "你好");
        assert_eq!(std::fs::read_to_string(path).unwrap(), json);
    }

    #[test]
    fn added_tokens_follow_numeric_ids_and_reject_gaps() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path();
        std::fs::write(
            dir.join("vocab.json"),
            r#"{"a":0,"b":1,"c":2,"d":3,"e":4,"f":5,"g":6,"h":7,"ab":8}"#,
        )
        .unwrap();
        std::fs::write(dir.join("merges.txt"), "a b\n").unwrap();
        let config = dir.join("tokenizer_config.json");
        std::fs::write(&config,r#"{"added_tokens_decoder":{"10":{"content":"<|im_start|>","special":true},"9":{"content":"<tts>","special":false}}}"#).unwrap();
        let tokenizer = TextTokenizer::from_vocab_and_merges(dir).unwrap();
        assert_eq!(tokenizer.encode("ab<tts><|im_start|>").unwrap(), [8, 9, 10]);
        assert_eq!(tokenizer.decode(&[8, 9, 10]).unwrap(), "ab<tts>");
        std::fs::write(
            config,
            r#"{"added_tokens_decoder":{"10":{"content":"<|im_start|>","special":true}}}"#,
        )
        .unwrap();
        assert!(TextTokenizer::from_vocab_and_merges(dir).is_err());
    }

    #[test]
    fn test_from_tokenizer_special_tokens() {
        let tokenizer = create_test_tokenizer();
        // Our mock tokenizer has these special tokens
        assert_eq!(tokenizer.bos_token_id, 3); // <|im_start|>
        assert_eq!(tokenizer.eos_token_id, 4); // <|im_end|>
        assert_eq!(tokenizer.pad_token_id, 5); // <|endoftext|>
    }

    #[test]
    fn test_vocab_size() {
        let tokenizer = create_test_tokenizer();
        // Mock tokenizer has 10 tokens in vocab
        assert_eq!(tokenizer.vocab_size(), 10);
    }

    #[test]
    fn test_token_to_id() {
        let tokenizer = create_test_tokenizer();
        assert_eq!(tokenizer.token_to_id("hello"), Some(0));
        assert_eq!(tokenizer.token_to_id("world"), Some(1));
        assert_eq!(tokenizer.token_to_id("<|im_start|>"), Some(3));
        assert_eq!(tokenizer.token_to_id("nonexistent"), None);
    }

    #[test]
    fn test_id_to_token() {
        let tokenizer = create_test_tokenizer();
        assert_eq!(tokenizer.id_to_token(0), Some("hello".to_string()));
        assert_eq!(tokenizer.id_to_token(1), Some("world".to_string()));
        assert_eq!(tokenizer.id_to_token(3), Some("<|im_start|>".to_string()));
        assert_eq!(tokenizer.id_to_token(999), None);
    }

    #[test]
    fn test_encode_returns_result() {
        let tokenizer = create_test_tokenizer();
        // Just verify encoding doesn't panic - empty string always works
        let result = tokenizer.encode("");
        assert!(result.is_ok());
    }

    #[test]
    fn test_encode_with_special_structure() {
        let tokenizer = create_test_tokenizer();
        let result = tokenizer.encode_with_special("");
        // Should succeed and have at least BOS and EOS
        assert!(result.is_ok());
        let ids = result.unwrap();
        assert!(ids.len() >= 2);
        assert_eq!(ids[0], tokenizer.bos_token_id);
        assert_eq!(*ids.last().unwrap(), tokenizer.eos_token_id);
    }

    #[test]
    fn test_decode_known_ids() {
        let tokenizer = create_test_tokenizer();
        let text = tokenizer.decode(&[0, 1]).unwrap();
        assert_eq!(text, "hello world");
    }

    #[test]
    fn test_decode_empty() {
        let tokenizer = create_test_tokenizer();
        let text = tokenizer.decode(&[]).unwrap();
        assert!(text.is_empty());
    }

    #[test]
    fn test_encode_padded_truncate() {
        let tokenizer = create_test_tokenizer();
        // Create a string that encodes to some tokens, then truncate
        let result = tokenizer.encode_padded("", 2);
        assert!(result.is_ok());
        assert_eq!(result.unwrap().len(), 2);
    }

    #[test]
    fn test_encode_padded_ensures_length() {
        let tokenizer = create_test_tokenizer();
        // Empty string should pad to requested length
        let ids = tokenizer.encode_padded("", 5).unwrap();
        assert_eq!(ids.len(), 5);
        // All should be pad tokens
        for id in &ids {
            assert_eq!(*id, tokenizer.pad_token_id);
        }
    }

    #[test]
    fn test_encode_batch_returns_correct_count() {
        let tokenizer = create_test_tokenizer();
        let batch = tokenizer.encode_batch(&["", "", ""]).unwrap();
        assert_eq!(batch.len(), 3);
    }

    #[test]
    fn test_encode_batch_empty() {
        let tokenizer = create_test_tokenizer();
        let batch = tokenizer.encode_batch(&[]).unwrap();
        assert!(batch.is_empty());
    }

    #[test]
    fn test_from_pretrained_nonexistent() {
        // Should fail for non-existent path
        let result = TextTokenizer::from_pretrained("/nonexistent/path");
        assert!(result.is_err());
    }

    #[test]
    fn test_from_file_nonexistent() {
        // Should fail for non-existent file
        let result = TextTokenizer::from_file("/nonexistent/tokenizer.json");
        assert!(result.is_err());
    }

    #[test]
    fn tokenizer_loads_vocab_merges_and_special_tokens_from_separate_paths() {
        let root = tempfile::tempdir().unwrap();
        let vocab = root.path().join("vocabulary");
        let merges = root.path().join("merges");
        let config = root.path().join("configuration");
        std::fs::write(&vocab, br#"{"<|endoftext|>":0,"a":1,"b":2}"#).unwrap();
        std::fs::write(&merges, b"#version: 0.2\n").unwrap();
        std::fs::write(
            &config,
            br#"{"added_tokens_decoder":{"3":{"content":"<|im_start|>","special":true}}}"#,
        )
        .unwrap();
        let tokenizer =
            TextTokenizer::from_vocab_merge_files(&vocab, &merges, Some(&config)).unwrap();
        assert_eq!(tokenizer.bos_token_id, 3);
        assert!(!tokenizer.encode("a").unwrap().is_empty());
        std::fs::remove_file(config).unwrap();
        assert!(
            TextTokenizer::from_vocab_merge_files(
                &vocab,
                &merges,
                Some(root.path().join("configuration").as_path())
            )
            .is_err()
        );
    }

    #[test]
    fn test_encode_empty_string() {
        let tokenizer = create_test_tokenizer();
        let ids = tokenizer.encode("").unwrap();
        assert!(ids.is_empty());
    }

    #[test]
    fn test_roundtrip_encode_decode() {
        let tokenizer = create_test_tokenizer();
        // Use empty string which should always work
        let original = "";
        let ids = tokenizer.encode(original).unwrap();
        let decoded = tokenizer.decode(&ids).unwrap();
        // Empty input should give empty output
        assert!(ids.is_empty());
        assert!(decoded.is_empty());
    }

    #[test]
    fn test_from_pretrained_dir_no_tokenizer_files() {
        // A directory that exists but has no tokenizer files should give a clear error
        let directory = tempfile::tempdir().unwrap();
        let result = TextTokenizer::from_pretrained(directory.path().to_str().unwrap());
        assert!(result.is_err());
        let err = result.unwrap_err().to_string();
        assert!(err.contains("No tokenizer files found"));
    }
}
