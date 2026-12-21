//! Interactive chat command using the high-level Chat API.

use super::util::MTP_DRAFT;
use anyhow::{Result, anyhow};
use futures::StreamExt;
use std::io::{self, BufRead, Write};

use colored::Colorize;
use kjarni::chat::Chat;

use crate::commands::reasoning::{ReasoningSplit, Split};

/// Slash commands available in chat mode
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatCommand {
    Quit,
    Clear,
    ClearAll,
    ShowSystem,
    ShowHistory,
    Help,
    Unknown(String),
}

/// Result of processing a slash command
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CommandResult {
    /// Exit the chat loop
    Exit,
    #[allow(
        dead_code,
        reason = "not referenced yet; kept until the path that needs it lands"
    )]
    /// Continue with normal message processing
    Continue,
    /// Command was handled, prompt for next input
    Handled,
}

pub async fn run(
    model: &str,
    model_path: Option<&str>,
    system_prompt: Option<&str>,
    temperature: f32,
    max_tokens: usize,
    gpu: bool,
    quiet: bool,
    gguf: bool,
    draft: Option<&str>,
    draft_tokens: usize,
    think: bool,
    context: Option<usize>,
    placement: kjarni_cli::Placement,
) -> Result<()> {
    // Fail on an unknown model here, with suggestions, rather than letting the
    // builder report it without context. A folder is checked by loading it.
    if model_path.is_none() {
        let _ = crate::commands::util::resolve_model(model, Some("decoder"))?;
    }

    // Initialize the Chat instance using the Builder
    let mut builder = Chat::builder(model)
        .temperature(temperature)
        .max_tokens(max_tokens)
        .thinking(think);
    if let Some(path) = model_path {
        builder = builder.model_path(path);
    }

    if quiet {
        builder = builder.quiet();
    }

    if gpu {
        // Refuse before the loader starts uploading; an out-of-VRAM upload loses
        // the device and takes the terminal with it.
        if model_path.is_none()
            && let Ok((mt, build)) = kjarni::registry::resolve_model_build(model, gguf)
        {
            super::util::check_gpu_capacity(mt, build == kjarni::WeightsBuild::Gguf, placement)?;
        }
        if let Some(free) = super::util::free_vram_bytes() {
            builder = builder.free_memory(free);
        }
        builder = builder.gpu();
    } else {
        builder = builder.cpu();
    }

    // Quantized weights, when the model publishes them. Measurably faster to
    // decode and much smaller in memory; falls back to safetensors otherwise.
    if gguf || placement != kjarni_cli::Placement::default() {
        builder = builder.with_load_config(|c| placement.load(c.prefer_gguf(gguf)));
    }

    if draft == Some(MTP_DRAFT) {
        builder = builder.multi_token_prediction(draft_tokens);
    } else if let Some(draft_name) = draft {
        // Fail here with suggestions rather than inside the builder.
        let _ = crate::commands::util::resolve_model(draft_name, Some("decoder"))?;
        builder = builder.draft(draft_name, draft_tokens);
    }

    if let Some(system) = system_prompt {
        builder = builder.system(system);
    }
    if let Some(tokens) = context {
        builder = builder.context_tokens(tokens);
    }

    let chat = builder
        .build()
        .await
        .map_err(|e| anyhow!("Failed to initialize chat: {}", e))?;

    super::util::report_context(chat.context(), context, quiet);

    // Setup stateful conversation
    let mut convo = chat.conversation();

    // Welcome message
    if !quiet {
        println!(
            "{}",
            format_welcome_message(&chat.weights().describe(), &format!("{:?}", chat.device()))
        );
    }

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let interactive = io::IsTerminal::is_terminal(&stdin);

    loop {
        print!("{}", input_prompt(interactive));
        stdout.flush()?;

        let mut input = String::new();
        if stdin.lock().read_line(&mut input)? == 0 {
            break; // EOF
        }

        let input = input.trim();
        if input.is_empty() {
            continue;
        }

        // Handle Slash Commands
        if input.starts_with('/') {
            let command = parse_command(input);

            match handle_command(&command, &mut convo, &chat, quiet) {
                CommandResult::Exit => break,
                CommandResult::Handled => continue,
                CommandResult::Continue => {}
            }
        }

        convo.push_user(input);

        // Get the stream
        let mut speed = super::util::ReplySpeed::start();
        let stream_result = convo.stream_next().await;

        let mut stream = match stream_result {
            Ok(s) => s,
            Err(e) => {
                eprintln!("[Error starting stream: {}]", e);
                continue;
            }
        };

        let mut full_response = String::new();
        let mut printer = ReplyPrinter::new(think, max_tokens);

        while let Some(token_result) = stream.next().await {
            match token_result {
                Ok(text) => {
                    speed.token();
                    let out = printer.push(&text);
                    print!("{}{}", out.reasoning.dimmed(), out.answer);
                    stdout.flush()?;
                    full_response.push_str(&text);
                }
                Err(e) => {
                    eprintln!("\n[Error during generation: {}]", e);
                    break;
                }
            }
        }
        let out = printer.finish();
        print!("{}{}", out.reasoning.dimmed(), out.answer);
        if let Some(notice) = printer.cut_off() {
            eprint!("\n{}", notice.dimmed());
        }

        // Add the assistant response to history
        if !full_response.is_empty() {
            convo.push_assistant(full_response.trim());
        }

        // The speed goes to stderr between the reply and the next prompt.
        let after = after_reply(interactive);
        print!("{}", &after[..1]);
        stdout.flush()?;
        speed.report(quiet);
        print!("{}", &after[1..]);
    }

    if !quiet {
        println!("Goodbye!");
    }

    Ok(())
}

/// One reply as the chat prints it. With `--think` the reasoning comes first,
/// to be dimmed, and a blank line separates it from the answer.
struct ReplyPrinter {
    split: Option<ReasoningSplit>,
    reasoned: bool,
    answered: bool,
    /// Pieces of the reply so far; the stream yields one per generated token.
    pieces: usize,
    max_tokens: usize,
}

impl ReplyPrinter {
    fn new(think: bool, max_tokens: usize) -> Self {
        Self {
            split: think.then(ReasoningSplit::default),
            reasoned: false,
            answered: false,
            pieces: 0,
            max_tokens,
        }
    }

    fn push(&mut self, text: &str) -> Split {
        self.pieces += 1;
        let out = match &mut self.split {
            Some(split) => split.push(text),
            None => Split {
                reasoning: String::new(),
                answer: text.to_string(),
            },
        };
        self.shape(out)
    }

    /// What the splitter still held when the reply ended.
    fn finish(&mut self) -> Split {
        let out = self
            .split
            .as_mut()
            .map(ReasoningSplit::finish)
            .unwrap_or_default();
        self.shape(out)
    }

    /// The notice for a reply that reached the token limit.
    fn cut_off(&self) -> Option<String> {
        (self.pieces >= self.max_tokens).then(|| {
            format!(
                "[reply cut off at {} tokens; raise --max-tokens]",
                self.max_tokens
            )
        })
    }

    fn shape(&mut self, mut out: Split) -> Split {
        self.reasoned |= !out.reasoning.is_empty();
        if !out.answer.is_empty() && !self.answered {
            self.answered = true;
            if self.reasoned {
                out.answer.insert_str(0, "\n\n");
            }
        }
        out
    }
}

/// The prompt before each message: `> ` when someone is typing, nothing when
/// the messages are piped in, so piped output holds only the replies.
fn input_prompt(interactive: bool) -> &'static str {
    if interactive { "> " } else { "" }
}

/// What follows a reply: a blank line before the next prompt when someone is
/// typing, a single line end when the messages are piped in.
fn after_reply(interactive: bool) -> &'static str {
    if interactive { "\n\n" } else { "\n" }
}

/// Parse a slash command from user input
fn parse_command(input: &str) -> ChatCommand {
    match input.to_lowercase().as_str() {
        "/quit" | "/exit" | "/q" => ChatCommand::Quit,
        "/clear" | "/reset" => ChatCommand::Clear,
        "/clearall" => ChatCommand::ClearAll,
        "/system" => ChatCommand::ShowSystem,
        "/history" => ChatCommand::ShowHistory,
        "/help" => ChatCommand::Help,
        _ => ChatCommand::Unknown(input.to_string()),
    }
}

fn handle_command<C>(
    command: &ChatCommand,
    convo: &mut C,
    chat: &Chat,
    quiet: bool,
) -> CommandResult
where
    C: ConversationLike,
{
    match command {
        ChatCommand::Quit => CommandResult::Exit,

        ChatCommand::Clear => {
            convo.clear_history(true);
            if !quiet {
                println!("Conversation history cleared.");
            }
            CommandResult::Handled
        }

        ChatCommand::ClearAll => {
            convo.clear_history(false);
            if !quiet {
                println!("Conversation history cleared (including system prompt).");
            }
            CommandResult::Handled
        }

        ChatCommand::ShowSystem => {
            if let Some(s) = chat.system_prompt() {
                println!("System Prompt: {}", s);
            } else {
                println!("No system prompt set.");
            }
            CommandResult::Handled
        }

        ChatCommand::ShowHistory => {
            let (len, messages) = convo.get_history_info();
            println!("\n--- History ({} messages) ---", len);
            for (role, content) in messages {
                println!("[{}]: {}", role, content);
            }
            println!("--- End ---\n");
            CommandResult::Handled
        }

        ChatCommand::Help => {
            println!("{}", format_help_text());
            CommandResult::Handled
        }

        ChatCommand::Unknown(cmd) => {
            println!(
                "Unknown command: {}. Type /help for available commands.",
                cmd
            );
            CommandResult::Handled
        }
    }
}

pub trait ConversationLike {
    fn clear_history(&mut self, keep_system: bool);
    fn get_history_info(&self) -> (usize, Vec<(String, String)>);
}

impl ConversationLike for kjarni::chat::conversation::ChatConversation<'_> {
    fn clear_history(&mut self, keep_system: bool) {
        self.clear(keep_system);
    }

    fn get_history_info(&self) -> (usize, Vec<(String, String)>) {
        let history = self.history();
        let messages: Vec<(String, String)> = history
            .messages()
            .iter()
            .map(|msg| (msg.role.to_string(), msg.content.clone()))
            .collect();
        (self.len(), messages)
    }
}

fn format_welcome_message(model_name: &str, device: &str) -> String {
    format!(
        "\nKjarni Chat: {}\nDevice: {}\nType '/help' for commands, '/quit' to exit.\n",
        model_name, device
    )
}

fn format_help_text() -> String {
    r#"
Commands:
  /quit, /exit, /q  - Exit chat
  /clear, /reset    - Reset history (keep system prompt)
  /clearall         - Reset history (remove system prompt too)
  /system           - Show system prompt
  /history          - Show conversation history
  /help             - Show this help
"#
    .to_string()
}

#[cfg(test)]
mod tests {
    use super::ReplyPrinter;

    fn print_all(printer: &mut ReplyPrinter, pieces: &[&str]) -> (String, String) {
        let (mut reasoning, mut answer) = (String::new(), String::new());
        for piece in pieces {
            let out = printer.push(piece);
            reasoning.push_str(&out.reasoning);
            answer.push_str(&out.answer);
        }
        let out = printer.finish();
        reasoning.push_str(&out.reasoning);
        answer.push_str(&out.answer);
        (reasoning, answer)
    }

    #[test]
    fn a_blank_line_separates_the_reasoning_from_the_answer() {
        let mut printer = ReplyPrinter::new(true, 100);
        let (reasoning, answer) = print_all(
            &mut printer,
            &[
                "<think>\n",
                "Two",
                " plus two.",
                "\n</think>\n\n",
                "Four",
                ".",
            ],
        );
        assert_eq!(reasoning, "Two plus two.");
        assert_eq!(answer, "\n\nFour.");
    }

    #[test]
    fn an_answer_without_reasoning_starts_at_once() {
        let mut printer = ReplyPrinter::new(true, 100);
        assert_eq!(print_all(&mut printer, &["Four", "."]).1, "Four.");
        let mut printer = ReplyPrinter::new(false, 100);
        assert_eq!(
            print_all(&mut printer, &["<think>", "x", "</think>", "Four"]).1,
            "<think>x</think>Four"
        );
    }

    #[test]
    fn reasoning_cut_off_before_its_end_is_still_printed() {
        let mut printer = ReplyPrinter::new(true, 3);
        let (reasoning, answer) = print_all(&mut printer, &["<think>", "Let me", " see\n"]);
        assert_eq!(reasoning, "Let me see\n");
        assert_eq!(answer, "");
        assert_eq!(
            printer.cut_off().as_deref(),
            Some("[reply cut off at 3 tokens; raise --max-tokens]")
        );
    }

    #[test]
    fn a_reply_under_the_limit_has_no_notice() {
        let mut printer = ReplyPrinter::new(false, 3);
        print_all(&mut printer, &["Four", "."]);
        assert_eq!(printer.cut_off(), None);
        printer.push("!");
        assert!(printer.cut_off().is_some());
    }

    use super::*;

    #[test]
    fn piped_input_gets_no_prompt_and_one_line_end() {
        assert_eq!(input_prompt(false), "");
        assert_eq!(after_reply(false), "\n");
    }

    #[test]
    fn typed_input_gets_the_prompt_and_a_blank_line() {
        assert_eq!(input_prompt(true), "> ");
        assert_eq!(after_reply(true), "\n\n");
    }
    struct MockConversation {
        messages: Vec<(String, String)>,
        clear_calls: Vec<bool>,
    }

    impl MockConversation {
        fn new() -> Self {
            Self {
                messages: vec![],
                clear_calls: vec![],
            }
        }

        fn with_messages(messages: Vec<(&str, &str)>) -> Self {
            Self {
                messages: messages
                    .into_iter()
                    .map(|(r, c)| (r.to_string(), c.to_string()))
                    .collect(),
                clear_calls: vec![],
            }
        }
    }

    impl ConversationLike for MockConversation {
        fn clear_history(&mut self, keep_system: bool) {
            self.clear_calls.push(keep_system);
            if keep_system {
                // Keep only system messages
                self.messages.retain(|(role, _)| role == "system");
            } else {
                self.messages.clear();
            }
        }

        fn get_history_info(&self) -> (usize, Vec<(String, String)>) {
            (self.messages.len(), self.messages.clone())
        }
    }

    #[test]
    fn test_parse_command_quit() {
        assert_eq!(parse_command("/quit"), ChatCommand::Quit);
        assert_eq!(parse_command("/exit"), ChatCommand::Quit);
        assert_eq!(parse_command("/q"), ChatCommand::Quit);
    }

    #[test]
    fn test_parse_command_quit_case_insensitive() {
        assert_eq!(parse_command("/QUIT"), ChatCommand::Quit);
        assert_eq!(parse_command("/Quit"), ChatCommand::Quit);
        assert_eq!(parse_command("/EXIT"), ChatCommand::Quit);
        assert_eq!(parse_command("/Q"), ChatCommand::Quit);
    }

    #[test]
    fn test_parse_command_clear() {
        assert_eq!(parse_command("/clear"), ChatCommand::Clear);
        assert_eq!(parse_command("/reset"), ChatCommand::Clear);
    }

    #[test]
    fn test_parse_command_clear_case_insensitive() {
        assert_eq!(parse_command("/CLEAR"), ChatCommand::Clear);
        assert_eq!(parse_command("/Clear"), ChatCommand::Clear);
        assert_eq!(parse_command("/RESET"), ChatCommand::Clear);
    }

    #[test]
    fn test_parse_command_clearall() {
        assert_eq!(parse_command("/clearall"), ChatCommand::ClearAll);
        assert_eq!(parse_command("/CLEARALL"), ChatCommand::ClearAll);
        assert_eq!(parse_command("/ClearAll"), ChatCommand::ClearAll);
    }

    #[test]
    fn test_parse_command_system() {
        assert_eq!(parse_command("/system"), ChatCommand::ShowSystem);
        assert_eq!(parse_command("/SYSTEM"), ChatCommand::ShowSystem);
    }

    #[test]
    fn test_parse_command_history() {
        assert_eq!(parse_command("/history"), ChatCommand::ShowHistory);
        assert_eq!(parse_command("/HISTORY"), ChatCommand::ShowHistory);
    }

    #[test]
    fn test_parse_command_help() {
        assert_eq!(parse_command("/help"), ChatCommand::Help);
        assert_eq!(parse_command("/HELP"), ChatCommand::Help);
    }

    #[test]
    fn test_parse_command_unknown() {
        assert_eq!(
            parse_command("/foo"),
            ChatCommand::Unknown("/foo".to_string())
        );
        assert_eq!(
            parse_command("/unknown"),
            ChatCommand::Unknown("/unknown".to_string())
        );
    }

    #[test]
    fn test_parse_command_unknown_preserves_case() {
        // Unknown commands should preserve the original case in the error
        match parse_command("/FooBar") {
            ChatCommand::Unknown(cmd) => assert_eq!(cmd, "/FooBar"),
            _ => panic!("Expected Unknown variant"),
        }
    }

    #[test]
    fn test_parse_command_with_extra_text() {
        // Commands with extra text are treated as unknown
        assert!(matches!(
            parse_command("/quit now"),
            ChatCommand::Unknown(_)
        ));
        assert!(matches!(parse_command("/help me"), ChatCommand::Unknown(_)));
    }

    #[test]
    fn test_format_welcome_message() {
        let msg = format_welcome_message("llama-3.2-1b", "Cpu");

        assert!(msg.contains("Kjarni Chat"));
        assert!(msg.contains("llama-3.2-1b"));
        assert!(msg.contains("Cpu"));
        assert!(msg.contains("/help"));
        assert!(msg.contains("/quit"));
    }

    #[test]
    fn test_format_welcome_message_different_model() {
        let msg = format_welcome_message("phi3.5-mini", "Wgpu");

        assert!(msg.contains("phi3.5-mini"));
        assert!(msg.contains("Wgpu"));
    }

    #[test]
    fn test_format_help_text_contains_all_commands() {
        let help = format_help_text();

        assert!(help.contains("/quit"));
        assert!(help.contains("/exit"));
        assert!(help.contains("/q"));
        assert!(help.contains("/clear"));
        assert!(help.contains("/reset"));
        assert!(help.contains("/clearall"));
        assert!(help.contains("/system"));
        assert!(help.contains("/history"));
        assert!(help.contains("/help"));
    }

    #[test]
    fn test_format_help_text_contains_descriptions() {
        let help = format_help_text();

        assert!(help.contains("Exit chat"));
        assert!(help.contains("Reset history"));
        assert!(help.contains("system prompt"));
        assert!(help.contains("conversation history"));
    }

    #[test]
    fn test_chat_command_debug() {
        // Ensure Debug is implemented
        let cmd = ChatCommand::Quit;
        let debug_str = format!("{:?}", cmd);
        assert!(debug_str.contains("Quit"));
    }

    #[test]
    fn test_chat_command_clone() {
        let cmd = ChatCommand::Unknown("test".to_string());
        let cloned = cmd.clone();
        assert_eq!(cmd, cloned);
    }

    #[test]
    fn test_chat_command_eq() {
        assert_eq!(ChatCommand::Quit, ChatCommand::Quit);
        assert_eq!(ChatCommand::Clear, ChatCommand::Clear);
        assert_ne!(ChatCommand::Quit, ChatCommand::Clear);

        assert_eq!(
            ChatCommand::Unknown("a".to_string()),
            ChatCommand::Unknown("a".to_string())
        );
        assert_ne!(
            ChatCommand::Unknown("a".to_string()),
            ChatCommand::Unknown("b".to_string())
        );
    }

    #[test]
    fn test_command_result_debug() {
        let result = CommandResult::Exit;
        let debug_str = format!("{:?}", result);
        assert!(debug_str.contains("Exit"));
    }

    #[test]
    fn test_command_result_clone() {
        let result = CommandResult::Handled;
        let cloned = result.clone();
        assert_eq!(result, cloned);
    }

    #[test]
    fn test_command_result_eq() {
        assert_eq!(CommandResult::Exit, CommandResult::Exit);
        assert_eq!(CommandResult::Continue, CommandResult::Continue);
        assert_eq!(CommandResult::Handled, CommandResult::Handled);
        assert_ne!(CommandResult::Exit, CommandResult::Continue);
        assert_ne!(CommandResult::Exit, CommandResult::Handled);
        assert_ne!(CommandResult::Continue, CommandResult::Handled);
    }

    #[test]
    fn test_mock_conversation_new() {
        let mock = MockConversation::new();
        let (len, messages) = mock.get_history_info();
        assert_eq!(len, 0);
        assert!(messages.is_empty());
    }

    #[test]
    fn test_mock_conversation_with_messages() {
        let mock =
            MockConversation::with_messages(vec![("user", "hello"), ("assistant", "hi there")]);
        let (len, messages) = mock.get_history_info();
        assert_eq!(len, 2);
        assert_eq!(messages[0], ("user".to_string(), "hello".to_string()));
        assert_eq!(
            messages[1],
            ("assistant".to_string(), "hi there".to_string())
        );
    }

    #[test]
    fn test_mock_conversation_clear_keep_system() {
        let mut mock = MockConversation::with_messages(vec![
            ("system", "You are helpful"),
            ("user", "hello"),
            ("assistant", "hi"),
        ]);

        mock.clear_history(true);

        let (len, messages) = mock.get_history_info();
        assert_eq!(len, 1);
        assert_eq!(messages[0].0, "system");
        assert_eq!(mock.clear_calls, vec![true]);
    }

    #[test]
    fn test_mock_conversation_clear_all() {
        let mut mock =
            MockConversation::with_messages(vec![("system", "You are helpful"), ("user", "hello")]);

        mock.clear_history(false);

        let (len, _) = mock.get_history_info();
        assert_eq!(len, 0);
        assert_eq!(mock.clear_calls, vec![false]);
    }

    #[test]
    fn test_parse_and_identify_quit_commands() {
        let quit_inputs = vec!["/quit", "/exit", "/q", "/QUIT", "/Exit", "/Q"];

        for input in quit_inputs {
            let cmd = parse_command(input);
            assert_eq!(cmd, ChatCommand::Quit, "Failed for input: {}", input);
        }
    }

    #[test]
    fn test_parse_and_identify_clear_commands() {
        let clear_inputs = vec!["/clear", "/reset", "/CLEAR", "/Reset"];

        for input in clear_inputs {
            let cmd = parse_command(input);
            assert_eq!(cmd, ChatCommand::Clear, "Failed for input: {}", input);
        }
    }

    #[test]
    fn test_all_valid_commands_recognized() {
        let commands = vec![
            ("/quit", ChatCommand::Quit),
            ("/exit", ChatCommand::Quit),
            ("/q", ChatCommand::Quit),
            ("/clear", ChatCommand::Clear),
            ("/reset", ChatCommand::Clear),
            ("/clearall", ChatCommand::ClearAll),
            ("/system", ChatCommand::ShowSystem),
            ("/history", ChatCommand::ShowHistory),
            ("/help", ChatCommand::Help),
        ];

        for (input, expected) in commands {
            let result = parse_command(input);
            assert_eq!(result, expected, "Failed for input: {}", input);
        }
    }

    #[test]
    fn test_parse_command_empty_after_slash() {
        // Just "/" should be unknown
        let cmd = parse_command("/");
        assert!(matches!(cmd, ChatCommand::Unknown(_)));
    }

    #[test]
    fn test_parse_command_spaces() {
        // Commands with leading/trailing spaces in the unknown part
        let cmd = parse_command("/ help");
        assert!(matches!(cmd, ChatCommand::Unknown(_)));
    }

    #[test]
    fn test_format_welcome_message_special_chars() {
        let msg = format_welcome_message("model-with-special_chars.v1", "Device<Wgpu>");
        assert!(msg.contains("model-with-special_chars.v1"));
        assert!(msg.contains("Device<Wgpu>"));
    }

    #[test]
    fn test_mock_conversation_multiple_clears() {
        let mut mock = MockConversation::with_messages(vec![
            ("system", "sys"),
            ("user", "u1"),
            ("assistant", "a1"),
        ]);

        mock.clear_history(true);
        mock.clear_history(false);

        assert_eq!(mock.clear_calls, vec![true, false]);
        let (len, _) = mock.get_history_info();
        assert_eq!(len, 0);
    }

    #[test]
    fn test_mock_conversation_unicode() {
        let mock =
            MockConversation::with_messages(vec![("user", "こんにちは"), ("assistant", "你好")]);

        let (len, messages) = mock.get_history_info();
        assert_eq!(len, 2);
        assert_eq!(messages[0].1, "こんにちは");
        assert_eq!(messages[1].1, "你好");
    }

    #[test]
    fn test_mock_conversation_empty_messages() {
        let mock = MockConversation::with_messages(vec![("user", ""), ("assistant", "")]);

        let (len, messages) = mock.get_history_info();
        assert_eq!(len, 2);
        assert_eq!(messages[0].1, "");
        assert_eq!(messages[1].1, "");
    }

    #[test]
    fn test_mock_conversation_long_content() {
        let long_content = "a".repeat(10000);
        let mock = MockConversation::with_messages(vec![("user", &long_content)]);

        let (_, messages) = mock.get_history_info();
        assert_eq!(messages[0].1.len(), 10000);
    }
}
