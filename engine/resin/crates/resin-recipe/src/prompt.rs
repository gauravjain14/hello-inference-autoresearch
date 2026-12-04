use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use std::sync::{Arc, Mutex};

use crate::{Error, Tokenizer};

/// Ordinary text and explicitly inserted model control tokens.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum PromptSpan {
    Text(String),
    Special(String),
}

/// A prompt before tokenization. Text coalesces across formatting operations so
/// BPE sees the same neighboring bytes as the reference encoder.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct Prompt {
    pub spans: Vec<PromptSpan>,
}

impl Prompt {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn text(&mut self, text: impl AsRef<str>) -> &mut Self {
        let text = text.as_ref();
        if !text.is_empty() {
            if let Some(PromptSpan::Text(previous)) = self.spans.last_mut() {
                previous.push_str(text);
            } else {
                self.spans.push(PromptSpan::Text(text.to_owned()));
            }
        }
        self
    }

    pub fn special(&mut self, token: impl Into<String>) -> &mut Self {
        self.spans.push(PromptSpan::Special(token.into()));
        self
    }

    /// Recognize control markers in trusted template constants, never caller text.
    pub(crate) fn template(&mut self, mut text: &'static str, markers: &[&str]) -> &mut Self {
        while let Some((offset, marker)) = markers
            .iter()
            .filter_map(|marker| text.find(marker).map(|offset| (offset, *marker)))
            .min_by_key(|(offset, _)| *offset)
        {
            self.text(&text[..offset]).special(marker);
            text = &text[offset + marker.len()..];
        }
        self.text(text)
    }

    pub fn append(&mut self, prompt: Self) -> &mut Self {
        for span in prompt.spans {
            match span {
                PromptSpan::Text(text) => {
                    self.text(text);
                }
                PromptSpan::Special(token) => {
                    self.special(token);
                }
            }
        }
        self
    }

    pub fn separated<T>(
        &mut self,
        values: impl IntoIterator<Item = T>,
        separator: &str,
        mut write: impl FnMut(&mut Self, T),
    ) -> &mut Self {
        for (index, value) in values.into_iter().enumerate() {
            if index > 0 {
                self.text(separator);
            }
            write(self, value);
        }
        self
    }

    /// Trim template whitespace while preserving control-token provenance.
    pub fn trim(mut self) -> Self {
        if let Some(PromptSpan::Text(first)) = self.spans.first_mut() {
            *first = first
                .trim_start_matches(crate::render::whitespace)
                .to_owned();
        }
        if let Some(PromptSpan::Text(last)) = self.spans.last_mut() {
            *last = last.trim_end_matches(crate::render::whitespace).to_owned();
        }
        self
    }

    /// Slice rendered byte positions, retaining whole control-token spans.
    pub fn slice(&self, range: std::ops::Range<usize>) -> Self {
        let mut result = Self::new();
        let mut offset = 0;
        for span in &self.spans {
            let (PromptSpan::Text(spelling) | PromptSpan::Special(spelling)) = span;
            let next = offset + spelling.len();
            let first = range.start.max(offset);
            let last = range.end.min(next);
            if first < last {
                if matches!(span, PromptSpan::Special(_)) && first == offset && last == next {
                    result.special(spelling);
                } else {
                    result.text(&spelling[first - offset..last - offset]);
                }
            }
            offset = next;
        }
        result
    }

    pub fn rendered_text(&self) -> String {
        self.spans
            .iter()
            .map(|span| match span {
                PromptSpan::Text(text) | PromptSpan::Special(text) => text.as_str(),
            })
            .collect()
    }

    pub fn encode(&self, encoder: &dyn Encoder) -> Result<Vec<u32>, Error> {
        let mut ids = Vec::new();
        for span in &self.spans {
            match span {
                PromptSpan::Text(text) => ids.extend(encoder.encode_text(text)?),
                PromptSpan::Special(token) => ids.push(encoder.special_id(token)?),
            }
        }
        Ok(ids)
    }
}

/// Tokenization is injected independently of a model's serialization grammar.
pub trait Encoder: Send + Sync {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, Error>;
    fn special_id(&self, spelling: &str) -> Result<u32, Error>;
}

/// A shared HF tokenizer plus a variant that treats special spellings literally.
pub struct TokenizerEncoder {
    tokenizer: Arc<Tokenizer>,
    ordinary: Tokenizer,
    memo: Option<EncodedTexts>,
}

/// Token ids of texts already encoded, so a conversation's earlier messages are
/// not tokenized again on every turn. Encoding a text is a pure function of the
/// text. Keys are the text's length and two SipHash values with random keys; the
/// map is emptied when it holds more than `MEMO_TOKENS` ids.
struct EncodedTexts {
    states: (RandomState, RandomState),
    entries: Mutex<(usize, HashMap<(usize, u64, u64), Arc<[u32]>>)>,
}

const MEMO_MIN_BYTES: usize = 512;
const MEMO_TOKENS: usize = 32 << 20;

impl EncodedTexts {
    fn new() -> Self {
        Self {
            states: (RandomState::new(), RandomState::new()),
            entries: Mutex::new((0, HashMap::new())),
        }
    }

    fn get_or_encode(
        &self,
        text: &str,
        encode: impl FnOnce() -> Result<Vec<u32>, Error>,
    ) -> Result<Vec<u32>, Error> {
        if text.len() < MEMO_MIN_BYTES {
            return encode();
        }
        let key = (
            text.len(),
            self.states.0.hash_one(text),
            self.states.1.hash_one(text),
        );
        let found = self.entries.lock().unwrap().1.get(&key).cloned();
        if let Some(ids) = found {
            return Ok(ids.to_vec());
        }
        // Encode without the lock: another thread's long text must not wait.
        let ids = encode()?;
        let mut entries = self.entries.lock().unwrap();
        if entries.0 + ids.len() > MEMO_TOKENS {
            entries.1.clear();
            entries.0 = 0;
        }
        if entries.1.insert(key, ids.as_slice().into()).is_none() {
            entries.0 += ids.len();
        }
        Ok(ids)
    }
}

impl TokenizerEncoder {
    pub fn new(tokenizer: Arc<Tokenizer>) -> Result<Self, Error> {
        let mut ordinary = (*tokenizer).clone();
        // Some checkpoints mark format delimiters (e.g. LFM's <think>) as
        // ordinary added tokens. They still require the same provenance rule.
        let controls: Vec<_> = ordinary
            .get_added_tokens_decoder()
            .into_values()
            .filter(|token| token.content.starts_with('<') || token.content.starts_with('｜'))
            .map(|token| token.special(true))
            .collect();
        ordinary
            .add_special_tokens(controls)
            .map_err(|error| Error::new(error.to_string()))?;
        ordinary.set_encode_special_tokens(true);
        // RESIN_STACK_TOKEN_MEMO=1: remember the ids of texts already encoded.
        let memo = std::env::var("RESIN_STACK_TOKEN_MEMO").is_ok_and(|value| value == "1");
        Ok(Self {
            tokenizer,
            ordinary,
            memo: memo.then(EncodedTexts::new),
        })
    }
}

impl Encoder for TokenizerEncoder {
    fn encode_text(&self, text: &str) -> Result<Vec<u32>, Error> {
        let encode = || {
            self.ordinary
                .encode_fast(text, false)
                .map(|encoding| encoding.get_ids().to_vec())
                .map_err(|error| Error::new(error.to_string()))
        };
        match &self.memo {
            Some(memo) => memo.get_or_encode(text, encode),
            None => encode(),
        }
    }

    fn special_id(&self, spelling: &str) -> Result<u32, Error> {
        self.tokenizer
            .token_to_id(spelling)
            .or_else(|| {
                let alias = match spelling {
                    "<|start|>" => "<|im_start|>",
                    "<|end|>" => "<|im_end|>",
                    "<|return|>" => "<|fim_suffix|>",
                    "<|call|>" => "<|ghissue|>",
                    "<|channel|>" => "<|meta_sep|>",
                    "<|message|>" => "<|im_sep|>",
                    "<|constrain|>" => "<|meta_start|>",
                    _ => return None,
                };
                self.tokenizer.token_to_id(alias)
            })
            .ok_or_else(|| Error::new(format!("missing model control token {spelling:?}")))
    }
}

#[cfg(test)]
mod memo_tests {
    use super::*;

    #[test]
    fn remembered_texts_are_encoded_once_and_never_mixed_up() {
        let memo = EncodedTexts::new();
        let long = |byte: char| byte.to_string().repeat(MEMO_MIN_BYTES);
        let calls = std::cell::Cell::new(0u32);
        let encode = |text: &str| {
            let text = text.to_owned();
            memo.get_or_encode(&text.clone(), || {
                calls.set(calls.get() + 1);
                Ok(text.bytes().map(u32::from).collect())
            })
            .unwrap()
        };
        let (a, b) = (long('a'), long('b'));
        let first = encode(&a);
        assert_eq!(encode(&a), first);
        assert_eq!(calls.get(), 1);
        assert_ne!(encode(&b), first);
        assert_eq!(encode(&a), first);
        assert_eq!(calls.get(), 2);
        // Short texts are encoded every time.
        encode("short");
        encode("short");
        assert_eq!(calls.get(), 4);
    }

    #[test]
    fn the_map_is_emptied_before_it_outgrows_its_bound() {
        let memo = EncodedTexts::new();
        let text = |i: usize| format!("{i:0>width$}", width = MEMO_MIN_BYTES);
        let huge = MEMO_TOKENS / 2 + 1;
        for i in 0..3 {
            memo.get_or_encode(&text(i), || Ok(vec![0; huge])).unwrap();
            let entries = memo.entries.lock().unwrap();
            assert!(entries.0 <= MEMO_TOKENS && entries.1.len() == 1);
        }
    }

    #[test]
    fn an_encoding_error_is_not_remembered() {
        let memo = EncodedTexts::new();
        let text = "x".repeat(MEMO_MIN_BYTES);
        assert!(memo.get_or_encode(&text, || Err(Error::new("no".to_owned()))).is_err());
        assert_eq!(memo.get_or_encode(&text, || Ok(vec![7])).unwrap(), vec![7]);
    }
}
