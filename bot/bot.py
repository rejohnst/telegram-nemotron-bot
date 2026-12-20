"""
Telegram <-> OpenAI-compatible local LLM bridge (default: Nemotron 3 Nano).

- Talks to Telegram via long-polling (outbound only; no inbound ports).
- Talks to NIM via its OpenAI-compatible API.
- Persists per-chat conversation history in SQLite so it survives restarts.
- Strips Nemotron's <think> reasoning traces before replying.
"""

import asyncio
import logging
import os
import re
import sqlite3
import time

from openai import AsyncOpenAI
from telegram import Update, constants
from telegram.ext import (
    Application,
    CommandHandler,
    ContextTypes,
    MessageHandler,
    filters,
)

# --------------------------------------------------------------------------- #
# Config (from environment / docker-compose)
# --------------------------------------------------------------------------- #
TELEGRAM_BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
OPENAI_BASE_URL = os.environ.get("OPENAI_BASE_URL", "http://nim:8000/v1")
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "not-needed")
MODEL_NAME = os.environ.get("MODEL_NAME", "nvidia/nemotron-3-nano")
SYSTEM_PROMPT = os.environ.get("SYSTEM_PROMPT", "You are a helpful, concise assistant.")
MAX_HISTORY_TURNS = int(os.environ.get("MAX_HISTORY_TURNS", "12"))
DB_PATH = os.environ.get("DB_PATH", "/data/conversations.db")
TELEGRAM_MAX_LEN = 4096

# Sampling. Nemotron 3 recommends temp=1.0/top_p=0.95; the 49B preferred ~0.6.
TEMPERATURE = float(os.environ.get("TEMPERATURE", "1.0"))
TOP_P = float(os.environ.get("TOP_P", "0.95"))
MAX_TOKENS = int(os.environ.get("MAX_TOKENS", "2048"))

# How this model controls/returns reasoning. Different families differ:
#   "nemotron3" — Nemotron 3 (e.g. 120b-a12b): toggle via chat_template_kwargs;
#                 reasoning comes back in a separate `reasoning_content` field, so
#                 the visible content is already clean.
#   "directive" — Llama-Nemotron Super 49B: toggle via a "detailed thinking on/off"
#                 system phrase; reasoning is wrapped in <think>…</think> in content.
#   "inkling"   — Inkling 2: chat_template_kwargs.reasoning_effort, "none" when
#                 off and REASONING_EFFORT when on; reasoning_content like nemotron3.
#   "mistral"   — Mistral 5: top-level reasoning_effort. Reasoning cannot be turned
#                 off, so /think off sends "low" and on sends REASONING_EFFORT.
#   "none"      — model has no reasoning control; /think becomes a no-op.
REASONING_STYLE = os.environ.get("REASONING_STYLE", "nemotron3").lower()
# Effort when /think is on. Inkling 2: minimal, low, medium, high, xhigh or max.
# Mistral 5: low, high or max only.
REASONING_EFFORT = os.environ.get("REASONING_EFFORT", "").strip() or "high"
MISTRAL_EFFORTS = ("low", "high", "max")
# Optional cap on reasoning length for nemotron3 (256–16384). Empty = model default.
_budget = os.environ.get("REASONING_BUDGET", "").strip()
REASONING_BUDGET = int(_budget) if _budget else None

# Optional allowlist: comma-separated numeric Telegram user IDs. Empty = open.
_allowed = os.environ.get("ALLOWED_USER_IDS", "").strip()
ALLOWED_USER_IDS = {int(x) for x in _allowed.split(",") if x.strip()} if _allowed else set()

logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s | %(message)s", level=logging.INFO
)
log = logging.getLogger("nemotron-bot")
if REASONING_STYLE == "mistral" and REASONING_EFFORT not in MISTRAL_EFFORTS:
    log.warning("REASONING_EFFORT=%s is not one of %s; using high",
                REASONING_EFFORT, ", ".join(MISTRAL_EFFORTS))

client = AsyncOpenAI(base_url=OPENAI_BASE_URL, api_key=OPENAI_API_KEY)

# 49B-style reasoning directive (used only when REASONING_STYLE == "directive").
THINK_DIRECTIVE = {True: "detailed thinking on", False: "detailed thinking off"}
# Safety net: strip any <think>…</think> that leaks into visible content. Harmless
# when none is present (nemotron3 returns reasoning in a separate field).
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def build_request_kwargs(reasoning: bool, system: str):
    """Return (messages-system-content, extra_body) for the active REASONING_STYLE."""
    extra_body = {}
    if REASONING_STYLE == "directive":
        # 49B: prepend the on/off phrase to the system prompt.
        system = f"{THINK_DIRECTIVE[reasoning]}\n\n{system}"
    elif REASONING_STYLE == "nemotron3":
        # Nemotron 3: toggle thinking through the chat template.
        kwargs = {"enable_thinking": reasoning}
        extra_body["chat_template_kwargs"] = kwargs
        if reasoning and REASONING_BUDGET:
            extra_body["reasoning_budget"] = REASONING_BUDGET
    elif REASONING_STYLE == "inkling":
        # Always explicit: the server's default effort applies to other clients.
        effort = REASONING_EFFORT if reasoning else "none"
        extra_body["chat_template_kwargs"] = {"reasoning_effort": effort}
    elif REASONING_STYLE == "mistral":
        # The server rejects other values (and chat_template_kwargs) with HTTP 400.
        effort = REASONING_EFFORT if REASONING_EFFORT in MISTRAL_EFFORTS else "high"
        extra_body["reasoning_effort"] = effort if reasoning else "low"
    # "none": leave system unchanged and send no extra_body.
    return system, extra_body


# --------------------------------------------------------------------------- #
# SQLite persistence (run via asyncio.to_thread to avoid blocking the loop)
# --------------------------------------------------------------------------- #
def _db():
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA journal_mode=WAL")
    return conn


def init_db():
    with _db() as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS messages (
                   chat_id INTEGER NOT NULL,
                   role    TEXT    NOT NULL,
                   content TEXT    NOT NULL,
                   ts      REAL    NOT NULL
               )"""
        )
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_chat ON messages(chat_id, ts)"
        )
        conn.execute(
            """CREATE TABLE IF NOT EXISTS settings (
                   chat_id   INTEGER PRIMARY KEY,
                   reasoning INTEGER NOT NULL DEFAULT 0
               )"""
        )


def _save_message(chat_id: int, role: str, content: str):
    with _db() as conn:
        conn.execute(
            "INSERT INTO messages (chat_id, role, content, ts) VALUES (?,?,?,?)",
            (chat_id, role, content, time.time()),
        )


def _load_history(chat_id: int) -> list[dict]:
    # Last MAX_HISTORY_TURNS user+assistant pairs, oldest first.
    limit = MAX_HISTORY_TURNS * 2
    with _db() as conn:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE chat_id=? ORDER BY ts DESC LIMIT ?",
            (chat_id, limit),
        ).fetchall()
    return [{"role": r, "content": c} for r, c in reversed(rows)]


def _clear_history(chat_id: int):
    with _db() as conn:
        conn.execute("DELETE FROM messages WHERE chat_id=?", (chat_id,))


def _get_reasoning(chat_id: int) -> bool:
    with _db() as conn:
        row = conn.execute(
            "SELECT reasoning FROM settings WHERE chat_id=?", (chat_id,)
        ).fetchone()
    return bool(row[0]) if row else False


def _set_reasoning(chat_id: int, on: bool):
    with _db() as conn:
        conn.execute(
            "INSERT INTO settings (chat_id, reasoning) VALUES (?,?) "
            "ON CONFLICT(chat_id) DO UPDATE SET reasoning=excluded.reasoning",
            (chat_id, int(on)),
        )


# --------------------------------------------------------------------------- #
# Auth
# --------------------------------------------------------------------------- #
def _authorized(update: Update) -> bool:
    if not ALLOWED_USER_IDS:
        return True
    user = update.effective_user
    return bool(user and user.id in ALLOWED_USER_IDS)


# --------------------------------------------------------------------------- #
# Telegram handlers
# --------------------------------------------------------------------------- #
async def cmd_start(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await update.message.reply_text(
        "👋 Hi! I'm a local LLM running on your DGX Spark.\n\n"
        "Just send a message to chat.\n\n"
        "Commands:\n"
        "/reset — clear this conversation's memory\n"
        "/think — toggle the model's reasoning mode\n"
        "/help — show this help"
    )


async def cmd_help(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    await cmd_start(update, ctx)


async def cmd_reset(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not _authorized(update):
        return
    await asyncio.to_thread(_clear_history, update.effective_chat.id)
    await update.message.reply_text("🧹 Conversation memory cleared.")


async def cmd_think(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not _authorized(update):
        return
    chat_id = update.effective_chat.id
    new = not await asyncio.to_thread(_get_reasoning, chat_id)
    await asyncio.to_thread(_set_reasoning, chat_id, new)
    await update.message.reply_text(
        f"🧠 Reasoning mode {'ON' if new else 'OFF'}. "
        + ("Replies may be slower but more thorough." if new else "Faster, direct replies.")
    )


async def _reply_chunked(update: Update, text: str):
    """Telegram caps messages at 4096 chars; split on boundaries."""
    text = text.strip() or "(empty response)"
    for i in range(0, len(text), TELEGRAM_MAX_LEN):
        await update.message.reply_text(text[i : i + TELEGRAM_MAX_LEN])


async def on_message(update: Update, ctx: ContextTypes.DEFAULT_TYPE):
    if not _authorized(update):
        await update.message.reply_text("⛔ Not authorized.")
        return

    chat_id = update.effective_chat.id
    user_text = update.message.text
    reasoning = await asyncio.to_thread(_get_reasoning, chat_id)

    # Build the request: system prompt + persisted history + new turn. Reasoning
    # control varies by model family (see build_request_kwargs).
    history = await asyncio.to_thread(_load_history, chat_id)
    system, extra_body = build_request_kwargs(reasoning, SYSTEM_PROMPT)
    messages = [{"role": "system", "content": system}]
    messages += history
    messages.append({"role": "user", "content": user_text})

    # Keep the "typing…" indicator alive while the model generates.
    async def keep_typing():
        try:
            while True:
                await ctx.bot.send_chat_action(chat_id, constants.ChatAction.TYPING)
                await asyncio.sleep(4)
        except asyncio.CancelledError:
            pass

    typing = asyncio.create_task(keep_typing())
    try:
        resp = await client.chat.completions.create(
            model=MODEL_NAME,
            messages=messages,
            temperature=TEMPERATURE,
            top_p=TOP_P,
            max_tokens=MAX_TOKENS,
            extra_body=extra_body or None,
        )
        raw = resp.choices[0].message.content or ""
    except Exception as e:  # noqa: BLE001 — surface any backend error to the user
        log.exception("Inference error")
        typing.cancel()
        await update.message.reply_text(f"⚠️ Error talking to the model: {e}")
        return
    finally:
        typing.cancel()

    # Strip reasoning traces before showing/saving the visible answer.
    answer = _THINK_RE.sub("", raw).strip()

    # Persist the turn (store the cleaned answer, not the raw think-block).
    await asyncio.to_thread(_save_message, chat_id, "user", user_text)
    await asyncio.to_thread(_save_message, chat_id, "assistant", answer)

    await _reply_chunked(update, answer)


def main():
    init_db()
    app = Application.builder().token(TELEGRAM_BOT_TOKEN).build()
    app.add_handler(CommandHandler("start", cmd_start))
    app.add_handler(CommandHandler("help", cmd_help))
    app.add_handler(CommandHandler("reset", cmd_reset))
    app.add_handler(CommandHandler("think", cmd_think))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, on_message))

    log.info("Starting bot. Model=%s base_url=%s", MODEL_NAME, OPENAI_BASE_URL)
    app.run_polling(allowed_updates=Update.ALL_TYPES)


if __name__ == "__main__":
    main()
