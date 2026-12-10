use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// A canonical chat request. Every consumer dialect maps *into* this; every provider extension maps
/// *out of* it. Fields are the common denominator across modern chat APIs; anything dialect- or
/// provider-specific that we don't model rides verbatim in [`ChatRequest::extra`] (principle 7:
/// transparent — we never silently drop what we don't understand).
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ChatRequest {
    /// The logical model the consumer asked for. The router resolves this to provider targets;
    /// a provider extension may rewrite it to its own upstream model id.
    pub model: String,

    pub messages: Vec<Message>,

    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,

    /// Whether the *consumer* asked to stream. The internal representation is a stream regardless
    /// (principle 4); this records the consumer's wire preference for the output edge mapping.
    #[serde(default)]
    pub stream: bool,

    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,

    /// Optional reasoning ("thinking") effort — a coarse, canonical ladder each dialect maps into its
    /// own vocabulary at the edge (an effort string for some, a thinking token budget for others). Leave
    /// `None` for the upstream default — or to drive thinking yourself with the dialect's own field
    /// carried verbatim in [`ChatRequest::extra`] (principle 7).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub thinking: Option<Thinking>,

    /// Continue from a response this gateway returned earlier (its id). A dialect edge maps its own
    /// continuation field here; a provider extension that cannot honor it refuses the request as
    /// [`crate::ModelError::Unsupported`] rather than answering without the stored context.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_response: Option<String>,

    /// Dialect-/provider-specific fields preserved verbatim through the core.
    #[serde(default, skip_serializing_if = "Map::is_empty")]
    pub extra: Map<String, Value>,
}

impl ChatRequest {
    /// Whether this request contains audio embedded in a chat turn. Provider extensions use this
    /// cheap scan to return [`crate::ModelError::Unsupported`] before contacting an upstream whose
    /// wire has no audio-input representation, allowing the router to fall through without marking
    /// that provider unhealthy.
    pub fn has_input_audio(&self) -> bool {
        self.messages.iter().any(|message| {
            message
                .content
                .iter()
                .any(|part| matches!(part, ContentPart::InputAudio { .. }))
        })
    }

    /// Whether this request contains a compaction block that must survive replay.
    pub fn has_compaction(&self) -> bool {
        self.messages.iter().any(|message| {
            message
                .content
                .iter()
                .any(|part| matches!(part, ContentPart::Compaction { .. }))
        })
    }
}

/// Reasoning ("thinking") effort — an optional, deliberately coarse, canonical ladder.
///
/// Five rungs the core understands; the mapping into each dialect's own wire shape (an effort string,
/// a token budget, …) lives at the edge, never here (principle 2). The mapping is lossy by design — a
/// dialect with only three effort tiers collapses the upper rungs. For exact, dialect-native control,
/// leave [`ChatRequest::thinking`] `None` and pass the upstream's own field through
/// [`ChatRequest::extra`] verbatim (principle 7: transparent).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Thinking {
    Low,
    Med,
    High,
    /// A rung above `High` for dialects whose vocabulary can express it; collapses to the top tier
    /// where it cannot.
    Highx,
    Max,
}

/// The user-facing modality of a model, as surfaced by the model-catalog surface (`GET /v1/models`)
/// and the `?type=` filter on it.
///
/// This is *catalog* vocabulary — the coarse "what does this model do" a client picks from. It is
/// deliberately distinct from the engine's internal dispatch taxonomy (chat/embed/speech/transcribe):
/// this names the capability a consumer browses, not the code path a request takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Modality {
    /// A text-in, text-out language model (chat/completion).
    Llm,
    /// Text-to-speech (text in, audio out).
    Tts,
    /// Speech-to-text / transcription (audio in, text out).
    Stt,
    /// An embedding model (text in, vector out).
    Embedding,
    /// A rerank / relevance-scoring model (query + documents in, ordered scores out).
    Rerank,
    /// A structured decision model (state + questions in, answers out).
    Decisions,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(default)]
    pub content: Vec<ContentPart>,
    /// Tool calls emitted by an assistant turn.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    /// For `role = tool`: which call this message answers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    /// Optional author name (e.g. a named function/tool).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl Message {
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Message {
            role,
            content: vec![ContentPart::Text { text: text.into() }],
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    /// Concatenate all text parts — convenience for providers/surfaces that want a flat string.
    pub fn text_content(&self) -> String {
        let mut out = String::new();
        for part in &self.content {
            if let ContentPart::Text { text } = part {
                out.push_str(text);
            }
        }
        out
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentPart {
    Text {
        text: String,
    },
    ImageUrl {
        url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    /// Base64-encoded audio supplied as part of a user chat turn. `format` is the container/codec
    /// token used by the OpenAI/OpenRouter chat dialect (`wav`, `mp3`, …); provider extensions map it
    /// to their own MIME vocabulary at the edge. The core keeps the base64 string opaque and never
    /// decodes, transcodes, or fetches media on the hot path.
    InputAudio {
        data: String,
        format: String,
    },
    /// An extended-thinking (reasoning) block emitted by an assistant turn. `signature` is the
    /// upstream's cryptographic signature over the reasoning: it is opaque to the core and **must be
    /// replayed verbatim** on the next turn, or the upstream rejects the turn (Anthropic refuses a
    /// `tool_use` turn whose preceding thinking block is missing or altered). Modeled here so multi-turn
    /// replay — the stateful Realtime bridge, or a stateless client echoing the prior turn back —
    /// preserves it rather than silently dropping it (principle 7). A thinking block ordered before the
    /// `tool_use` it justifies is the on-tool-call case.
    Thinking {
        thinking: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    /// A redacted (encrypted) thinking block — opaque `data` the upstream emitted in place of reasoning
    /// it chose not to surface. Same replay contract as [`ContentPart::Thinking`]: carried through and
    /// replayed verbatim.
    RedactedThinking {
        data: String,
    },
    /// An upstream compaction summary. Keep opaque fields intact when replaying a conversation.
    /// Claude uses `content` and, for on-demand compaction, `signature`; OpenAI Responses uses
    /// `id` and `encrypted_content`.
    Compaction {
        /// Position among output items, retained when compaction occurs partway through a turn.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_index: Option<u32>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        content: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        encrypted_content: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    /// Arguments as a raw JSON string, exactly as the model emitted them.
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolDef {
    pub name: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema for the tool's parameters.
    #[serde(default)]
    pub parameters: Value,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    /// Force a specific named tool.
    Named(String),
}
