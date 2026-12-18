//! The model an agent thinks with.

use std::pin::Pin;

use async_trait::async_trait;
use futures::{Stream, StreamExt};
use kjarni_transformers::{Conversation, RequiredCall, ToolSpec, tool_call_constraint};

use crate::chat::Chat;
use crate::generation::GenerationOverrides;

/// Text as the model generates it, piece by piece.
pub type TextStream = Pin<Box<dyn Stream<Item = anyhow::Result<String>> + Send>>;

/// What the agent needs from a model: a prompt for a conversation with tools,
/// and a reply to a prompt.
#[async_trait]
pub trait AgentModel: Send + Sync {
    /// The prompt for `conversation`, tools included.
    fn render(&self, conversation: &Conversation) -> anyhow::Result<String>;

    /// The reply to `prompt`, as it is generated.
    async fn stream(&self, prompt: String) -> anyhow::Result<TextStream>;

    /// A reply to `prompt` that can only be calls to `tools`, with arguments
    /// valid under their schemas, or `None` when the model has no way to hold
    /// its output to that. The agent asks for it when a call it was given
    /// could not be read. With `thinking`, the reply continues an open
    /// `<think>` block and may close it first.
    async fn stream_tool_call(
        &self,
        _prompt: String,
        _tools: &[ToolSpec],
        _thinking: bool,
    ) -> anyhow::Result<Option<TextStream>> {
        Ok(None)
    }

    /// The number of tokens `text` encodes to.
    fn count_tokens(&self, text: &str) -> anyhow::Result<usize>;

    /// The tokens of conversation the model works within: for a [`Chat`],
    /// its [context](Chat::context), which is at most the most it can attend
    /// to.
    fn context_size(&self) -> usize;

    /// The model's name, for display.
    fn name(&self) -> String;
}

#[async_trait]
impl AgentModel for Chat {
    fn render(&self, conversation: &Conversation) -> anyhow::Result<String> {
        Ok(self.render_conversation(conversation)?)
    }

    async fn stream(&self, prompt: String) -> anyhow::Result<TextStream> {
        let stream = self.generate_stream(prompt, Default::default()).await?;
        Ok(Box::pin(stream.map(|r| r.map_err(anyhow::Error::from))))
    }

    async fn stream_tool_call(
        &self,
        prompt: String,
        tools: &[ToolSpec],
        thinking: bool,
    ) -> anyhow::Result<Option<TextStream>> {
        let constraint =
            tool_call_constraint(tools, &RequiredCall::Any, self.tool_call_format(), thinking)
                .map_err(anyhow::Error::msg)?;
        let overrides = GenerationOverrides {
            constraint: Some(constraint),
            ..Default::default()
        };
        let stream = self.generate_stream(prompt, overrides).await?;
        Ok(Some(Box::pin(
            stream.map(|r| r.map_err(anyhow::Error::from)),
        )))
    }

    fn count_tokens(&self, text: &str) -> anyhow::Result<usize> {
        Ok(Chat::count_tokens(self, text)?)
    }

    fn context_size(&self) -> usize {
        self.context().tokens
    }

    fn name(&self) -> String {
        self.model_name().to_string()
    }
}
