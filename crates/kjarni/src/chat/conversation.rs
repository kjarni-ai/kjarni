//! Stateful conversation management.

use super::model::Chat;
use super::types::{ChatResult, History, Message, Role};
use crate::generation::GenerationOverrides;
use futures::Stream;

/// A stateful conversation that maintains history automatically.
///
/// # Example
///
/// ```ignore
/// let chat = Chat::new("llama3.2-1b-instruct").await?;
/// let mut convo = chat.conversation();
///
/// // Blocking send (adds to history automatically)
/// let response = convo.send("What is Rust?").await?;
///
/// // Streaming (must manually add response to history)
/// convo.push_user("Tell me more.");
/// let mut stream = convo.stream_next().await?;
/// let mut response = String::new();
/// while let Some(token) = stream.next().await {
///     let text = token?;
///     print!("{}", text);
///     response.push_str(&text);
/// }
/// convo.push_assistant(&response);
/// ```
pub struct ChatConversation<'a> {
    chat: &'a Chat,
    history: History,
}

impl<'a> ChatConversation<'a> {
    /// Create a new conversation.
    pub(crate) fn new(chat: &'a Chat) -> Self {
        let history = if let Some(system) = chat.system_prompt() {
            History::with_system(system)
        } else {
            History::new()
        };

        Self { chat, history }
    }

    /// Create a conversation with a custom system prompt.
    pub(crate) fn with_system(chat: &'a Chat, system: String) -> Self {
        Self {
            chat,
            history: History::with_system(system),
        }
    }
    /// Send a message and get a response.
    ///
    /// Both the user message and assistant response are added to history.
    pub async fn send(&mut self, message: &str) -> ChatResult<String> {
        // Add user message to history
        self.history.push_user(message);

        let prompt = self.prompt()?;

        let response = self
            .chat
            .generate(&prompt, &GenerationOverrides::default())
            .await?;

        // Add assistant response
        self.history.push_assistant(&response);

        Ok(response)
    }

    /// Send with custom generation overrides.
    pub async fn send_with_config(
        &mut self,
        message: &str,
        overrides: &GenerationOverrides,
    ) -> ChatResult<String> {
        self.history.push_user(message);

        let prompt = self.prompt()?;
        let response = self.chat.generate(&prompt, overrides).await?;

        self.history.push_assistant(&response);

        Ok(response)
    }

    /// Add a user message to history (for streaming workflow).
    pub fn push_user(&mut self, message: &str) {
        self.history.push_user(message);
    }

    /// Add an assistant response to history (for streaming workflow).
    pub fn push_assistant(&mut self, response: &str) {
        self.history.push_assistant(response);
    }

    /// Stream the next response based on current history.
    ///
    /// **Important:** You must call `push_user()` before this, and
    /// `push_assistant()` after collecting the full response.
    ///
    /// # Example
    ///
    /// ```ignore
    /// convo.push_user("Hello!");
    /// let mut stream = convo.stream_next().await?;
    /// let mut response = String::new();
    /// while let Some(token) = stream.next().await {
    ///     response.push_str(&token?);
    /// }
    /// convo.push_assistant(&response);
    /// ```
    pub async fn stream_next(
        &self,
    ) -> ChatResult<std::pin::Pin<Box<dyn Stream<Item = ChatResult<String>> + Send>>> {
        let prompt = self.prompt()?;

        // Get stream from chat (internal method)
        self.chat
            .generate_stream(prompt, GenerationOverrides::default())
            .await
    }

    /// Convenience: Push user message and stream response.
    ///
    /// Returns the stream. You must still call `push_assistant()` after.
    pub async fn stream(
        &mut self,
        message: &str,
    ) -> ChatResult<std::pin::Pin<Box<dyn Stream<Item = ChatResult<String>> + Send>>> {
        self.push_user(message);
        self.stream_next().await
    }

    /// The prompt for the history. When all of it and the longest reply
    /// would not fit in the chat's [context](Chat::context), the oldest turns
    /// are left out of the prompt (the history keeps them); the system prompt
    /// and the latest message always stay.
    fn prompt(&self) -> ChatResult<String> {
        let messages = self.history.messages();
        let reply = self
            .chat
            .generator()
            .max_new_tokens(&GenerationOverrides::default())
            .unwrap_or(0);
        let budget = self.chat.context().tokens.saturating_sub(reply);
        let render = |from: usize| -> ChatResult<String> {
            let kept = History::from_messages(kept_messages(messages, from));
            self.chat
                .render_prompt(&self.chat.history_to_conversation(&kept))
        };
        let mut error = None;
        let from = first_kept(messages, |from| {
            match render(from).and_then(|p| self.chat.count_tokens(&p)) {
                Ok(tokens) => tokens <= budget,
                Err(e) => {
                    error = Some(e);
                    true
                }
            }
        });
        if let Some(e) = error {
            return Err(e);
        }
        render(from)
    }

    /// Get the conversation history.
    pub fn history(&self) -> &History {
        &self.history
    }

    /// Get mutable access to history.
    pub fn history_mut(&mut self) -> &mut History {
        &mut self.history
    }

    /// Clear the conversation history.
    ///
    /// If `keep_system` is true, the system prompt is preserved.
    pub fn clear(&mut self, keep_system: bool) {
        self.history.clear(keep_system);
    }

    /// Get the number of messages in history.
    pub fn len(&self) -> usize {
        self.history.len()
    }

    /// Check if history is empty.
    pub fn is_empty(&self) -> bool {
        self.history.is_empty()
    }
}

/// The system messages, then the messages from `from` on.
fn kept_messages(messages: &[Message], from: usize) -> Vec<Message> {
    messages
        .iter()
        .enumerate()
        .filter(|(i, m)| *i >= from || matches!(m.role, Role::System))
        .map(|(_, m)| m.clone())
        .collect()
}

/// The index of the first message to keep: the earliest turn (starting at a
/// user message) for which `fits` holds, or the last message when none does.
/// `fits(from)` says whether the system messages and the messages from `from`
/// on fit.
fn first_kept(messages: &[Message], mut fits: impl FnMut(usize) -> bool) -> usize {
    let last = messages.len().saturating_sub(1);
    let Some(first) = messages
        .iter()
        .position(|m| !matches!(m.role, Role::System))
    else {
        return 0;
    };
    let mut from = first;
    while from < last && !fits(from) {
        from += 1;
        while from < last && !matches!(messages[from].role, Role::User) {
            from += 1;
        }
    }
    from
}

#[cfg(test)]
mod tests {
    use super::*;

    fn history() -> Vec<Message> {
        vec![
            Message::system("Be brief."),
            Message::user("one"),
            Message::assistant("first reply"),
            Message::user("two"),
            Message::assistant("second reply"),
            Message::user("three"),
        ]
    }

    /// One "token" per message kept, the system message included.
    fn kept_count(messages: &[Message], from: usize) -> usize {
        kept_messages(messages, from).len()
    }

    #[test]
    fn everything_is_kept_when_it_fits() {
        let m = history();
        assert_eq!(first_kept(&m, |from| kept_count(&m, from) <= 6), 1);
    }

    #[test]
    fn the_oldest_turns_go_first_and_a_turn_starts_at_a_user_message() {
        let m = history();
        // Five messages fit: dropping "one" alone would leave a reply first,
        // so the whole first turn goes.
        assert_eq!(first_kept(&m, |from| kept_count(&m, from) <= 5), 3);
        let kept = kept_messages(&m, 3);
        let texts: Vec<&str> = kept.iter().map(|m| m.content.as_str()).collect();
        assert_eq!(texts, ["Be brief.", "two", "second reply", "three"]);
        assert_eq!(first_kept(&m, |from| kept_count(&m, from) <= 3), 5);
    }

    #[test]
    fn the_latest_message_stays_even_when_nothing_fits() {
        let m = history();
        assert_eq!(first_kept(&m, |_| false), 5);
        assert_eq!(first_kept(&[Message::system("s")], |_| false), 0);
        assert_eq!(first_kept(&[], |_| false), 0);
    }
}
