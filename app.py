"""
Qwen3.6-35B-A3B Chat UI — Vast.ai GPU Edition
Features: file upload, persistent chat history, multiple conversations
Compatible with Gradio 3.x and 4.x
"""

import os
import glob
import time
import gradio as gr
from llama_cpp import Llama

import db
from file_utils import extract_text

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_REPO   = "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive"
MODEL_FILE   = os.getenv("MODEL_FILE", "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive-Q4_K_M.gguf")
N_GPU_LAYERS = int(os.getenv("N_GPU_LAYERS", "-1"))
N_CTX        = int(os.getenv("N_CTX", "8192"))
HOST         = os.getenv("HOST", "0.0.0.0")
PORT         = int(os.getenv("PORT", "7860"))

DEFAULT_SYSTEM_PROMPT = os.getenv(
    "SYSTEM_PROMPT",
    "You are a helpful, knowledgeable AI assistant. Answer clearly and concisely."
)

# ─── Init DB ──────────────────────────────────────────────────────────────────
db.init_db()

# ─── Load Model ───────────────────────────────────────────────────────────────
print(f"Loading model: {MODEL_REPO} / {MODEL_FILE}")
print(f"  GPU layers : {N_GPU_LAYERS}")
print(f"  Context    : {N_CTX}")

local_paths = glob.glob(f"./{MODEL_FILE}") + glob.glob(f"./models/{MODEL_FILE}")
if local_paths:
    print(f"  Using local file: {local_paths[0]}")
    llm = Llama(model_path=local_paths[0], n_gpu_layers=N_GPU_LAYERS, n_ctx=N_CTX, verbose=True)
else:
    print("  Downloading from HuggingFace (first run only)...")
    llm = Llama.from_pretrained(
        repo_id=MODEL_REPO, filename=MODEL_FILE,
        n_gpu_layers=N_GPU_LAYERS, n_ctx=N_CTX, verbose=True,
    )
print("Model loaded!\n")


# ─── Helpers ──────────────────────────────────────────────────────────────────

def build_context(conv_id: str, system_prompt: str) -> list[dict]:
    """Build the full message list for the model (always uses dict format)."""
    messages = []

    sys_parts = [system_prompt or DEFAULT_SYSTEM_PROMPT]

    files = db.get_files(conv_id)
    if files:
        sys_parts.append("\n\n--- UPLOADED FILES ---")
        for f in files:
            sys_parts.append(f"\n### File: {f['filename']}\n{f['text_content'] or '[binary file]'}")
        sys_parts.append("\n--- END FILES ---\n")

    messages.append({"role": "system", "content": "\n".join(sys_parts)})

    for msg in db.get_messages(conv_id):
        messages.append({"role": msg["role"], "content": msg["content"]})

    return messages


def db_messages_to_tuples(conv_id: str) -> list[list]:
    """Convert DB messages to Gradio tuple format: [[user, bot], ...]"""
    msgs = db.get_messages(conv_id)
    tuples = []
    i = 0
    while i < len(msgs):
        user_msg = msgs[i]["content"] if msgs[i]["role"] == "user" else ""
        bot_msg = None
        if i + 1 < len(msgs) and msgs[i + 1]["role"] == "assistant":
            bot_msg = msgs[i + 1]["content"]
            i += 2
        else:
            i += 1
        tuples.append([user_msg, bot_msg])
    return tuples


def get_conv_choices() -> list[tuple[str, str]]:
    convs = db.list_conversations()
    if not convs:
        return []
    choices = []
    for c in convs:
        t = time.strftime("%m/%d %H:%M", time.localtime(c["updated_at"]))
        label = f"{c['title'][:45]}  ({t})"
        choices.append((label, c["id"]))
    return choices


# ─── Gradio App ───────────────────────────────────────────────────────────────

CUSTOM_CSS = """
    footer { display: none !important; }
    .file-list { font-size: 0.85em; }
    .contain { max-width: 960px !important; margin: auto; }
"""
THEME = gr.themes.Soft(primary_hue="blue", neutral_hue="slate")

with gr.Blocks(title="Qwen3.6 Chat") as demo:

    conv_id_state = gr.State(value=None)

    gr.Markdown("## Qwen3.6-35B-A3B — GPU Chat")
    gr.Markdown(f"`{MODEL_FILE}` &nbsp;|&nbsp; Context: {N_CTX} &nbsp;|&nbsp; Persistent history via SQLite")

    with gr.Row():
        # ── Left sidebar ──
        with gr.Column(scale=1):
            gr.Markdown("### Conversations")
            new_chat_btn = gr.Button("+ New Chat", variant="primary", size="sm")
            conv_dropdown = gr.Dropdown(
                label="Select conversation",
                choices=get_conv_choices(),
                interactive=True,
                value=None,
            )
            delete_btn = gr.Button("Delete selected", variant="stop", size="sm")

            gr.Markdown("---")
            gr.Markdown("### Upload Files")
            file_upload = gr.File(
                label="Upload files to this chat",
                file_count="multiple",
                file_types=[
                    ".txt", ".md", ".py", ".js", ".ts", ".json", ".csv", ".xml",
                    ".html", ".css", ".yaml", ".yml", ".toml", ".sql", ".sh",
                    ".java", ".c", ".cpp", ".go", ".rs", ".rb", ".php",
                    ".pdf", ".log", ".env", ".ini", ".cfg",
                ],
            )
            file_status = gr.Markdown("", elem_classes="file-list")
            files_display = gr.Markdown("", elem_classes="file-list")

            gr.Markdown("---")
            with gr.Accordion("Settings", open=False):
                system_prompt_box = gr.Textbox(
                    value=DEFAULT_SYSTEM_PROMPT, label="System Prompt", lines=3,
                )
                temperature = gr.Slider(0.0, 2.0, value=0.7, step=0.05, label="Temperature")
                top_p = gr.Slider(0.0, 1.0, value=0.9, step=0.05, label="Top-P")
                max_tokens = gr.Slider(64, N_CTX, value=2048, step=64, label="Max Tokens")

        # ── Right: chat ──
        with gr.Column(scale=3):
            chatbot = gr.Chatbot(height=560, type="tuples")
            with gr.Row():
                msg_input = gr.Textbox(
                    placeholder="Type a message... (Shift+Enter for newline)",
                    show_label=False, scale=6, lines=2, max_lines=8,
                )
                send_btn = gr.Button("Send", variant="primary", scale=1)

    # ── Event handlers ────────────────────────────────────────────────────────

    def create_new_chat():
        cid = db.create_conversation(DEFAULT_SYSTEM_PROMPT)
        choices = get_conv_choices()
        return (
            cid,
            [],
            gr.update(choices=choices, value=cid),
            "",
            DEFAULT_SYSTEM_PROMPT,
        )

    new_chat_btn.click(
        create_new_chat,
        outputs=[conv_id_state, chatbot, conv_dropdown, files_display, system_prompt_box],
    )

    def select_conversation(conv_id):
        if not conv_id:
            return None, [], "", DEFAULT_SYSTEM_PROMPT
        conv = db.get_conversation(conv_id)
        if not conv:
            return None, [], "", DEFAULT_SYSTEM_PROMPT
        chat_tuples = db_messages_to_tuples(conv_id)
        files = db.get_files(conv_id)
        file_text = ""
        if files:
            file_text = "**Attached files:**\n" + "\n".join(
                f"- {f['filename']} ({f['filetype']})" for f in files
            )
        return conv_id, chat_tuples, file_text, conv.get("system_prompt", DEFAULT_SYSTEM_PROMPT)

    conv_dropdown.change(
        select_conversation,
        inputs=[conv_dropdown],
        outputs=[conv_id_state, chatbot, files_display, system_prompt_box],
    )

    def delete_selected(conv_id):
        if conv_id:
            db.delete_conversation(conv_id)
        choices = get_conv_choices()
        new_val = choices[0][1] if choices else None
        if new_val:
            _, tuples, ftxt, sp = select_conversation(new_val)
            return None, tuples, gr.update(choices=choices, value=new_val), ftxt, sp, new_val
        return None, [], gr.update(choices=choices, value=None), "", DEFAULT_SYSTEM_PROMPT, None

    delete_btn.click(
        delete_selected,
        inputs=[conv_id_state],
        outputs=[conv_id_state, chatbot, conv_dropdown, files_display, system_prompt_box, conv_id_state],
    )

    def handle_file_upload(files, conv_id):
        if not files:
            return conv_id, "", ""
        if not conv_id:
            conv_id = db.create_conversation(DEFAULT_SYSTEM_PROMPT)
        results = []
        for file in files:
            filepath = file.name if hasattr(file, "name") else file
            filename = os.path.basename(filepath)
            filetype, text_content = extract_text(filepath)
            db.save_file(conv_id, filename, filepath, filetype, text_content)
            size_kb = os.path.getsize(filepath) / 1024
            results.append(f"- **{filename}** ({filetype}, {size_kb:.0f} KB)")
        all_files = db.get_files(conv_id)
        file_display = "**Attached files:**\n" + "\n".join(
            f"- {f['filename']} ({f['filetype']})" for f in all_files
        )
        return conv_id, f"Uploaded {len(results)} file(s)", file_display

    file_upload.upload(
        handle_file_upload,
        inputs=[file_upload, conv_id_state],
        outputs=[conv_id_state, file_status, files_display],
    ).then(
        lambda: gr.update(choices=get_conv_choices()),
        outputs=[conv_dropdown],
    )

    def user_message(message, chat_history, conv_id):
        """Add user message — returns tuple-format history."""
        if not message.strip():
            return "", chat_history, conv_id
        if not conv_id:
            conv_id = db.create_conversation(DEFAULT_SYSTEM_PROMPT)
        db.add_message(conv_id, "user", message)
        chat_history = chat_history + [[message, None]]
        return "", chat_history, conv_id

    def bot_response(chat_history, conv_id, system_prompt, temp, tp, max_tok):
        """Stream the model response — uses tuple format."""
        if not conv_id or not chat_history:
            yield chat_history
            return

        context = build_context(conv_id, system_prompt)
        full_response = ""

        try:
            for chunk in llm.create_chat_completion(
                messages=context,
                temperature=temp,
                top_p=tp,
                max_tokens=max_tok,
                stream=True,
            ):
                delta = chunk["choices"][0]["delta"].get("content", "")
                if delta:
                    full_response += delta
                    chat_history[-1][1] = full_response
                    yield chat_history
        except Exception as e:
            full_response = f"[Error: {e}]"
            chat_history[-1][1] = full_response
            yield chat_history

        if full_response:
            db.add_message(conv_id, "assistant", full_response)

    # Wire send (Enter key + button)
    msg_input.submit(
        user_message,
        inputs=[msg_input, chatbot, conv_id_state],
        outputs=[msg_input, chatbot, conv_id_state],
    ).then(
        bot_response,
        inputs=[chatbot, conv_id_state, system_prompt_box, temperature, top_p, max_tokens],
        outputs=[chatbot],
    ).then(
        lambda: gr.update(choices=get_conv_choices()),
        outputs=[conv_dropdown],
    )

    send_btn.click(
        user_message,
        inputs=[msg_input, chatbot, conv_id_state],
        outputs=[msg_input, chatbot, conv_id_state],
    ).then(
        bot_response,
        inputs=[chatbot, conv_id_state, system_prompt_box, temperature, top_p, max_tokens],
        outputs=[chatbot],
    ).then(
        lambda: gr.update(choices=get_conv_choices()),
        outputs=[conv_dropdown],
    )

    # ── Auto-load last conversation on page load ──
    def on_load():
        convs = db.list_conversations()
        choices = get_conv_choices()
        if convs:
            cid = convs[0]["id"]
            _, tuples, ftxt, sp = select_conversation(cid)
            return cid, tuples, gr.update(choices=choices, value=cid), ftxt, sp
        cid = db.create_conversation(DEFAULT_SYSTEM_PROMPT)
        choices = get_conv_choices()
        return cid, [], gr.update(choices=choices, value=cid), "", DEFAULT_SYSTEM_PROMPT

    demo.load(
        on_load,
        outputs=[conv_id_state, chatbot, conv_dropdown, files_display, system_prompt_box],
    )


if __name__ == "__main__":
    demo.launch(server_name=HOST, server_port=PORT, share=False, theme=THEME, css=CUSTOM_CSS)
