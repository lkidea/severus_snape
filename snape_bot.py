import asyncio
import os
import re
import sys
import time
from collections import deque

import discord
from aiohttp import web
from dotenv import load_dotenv
from groq import AsyncGroq, RateLimitError

# Ensure logs appear immediately in Render's live log viewer
sys.stdout.reconfigure(line_buffering=True)
load_dotenv()

# --- CONFIGURATION (Set these in Render's Environment tab, NEVER in Git) ---
DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

TARGET_GUILD_ID = int(os.environ["TARGET_GUILD_ID"])
TARGET_THREAD_ID = int(os.environ["TARGET_THREAD_ID"])
TARGET_USER_ID = int(os.environ["TARGET_USER_ID"])

# Free tier models on Groq:
# - "openai/gpt-oss-120b" (best roleplay voice; use reasoning_effort="low")
# - "qwen/qwen3.8-27b"    (use reasoning_effort="none" to save token quota)
MODEL = "openai/gpt-oss-120b"

DEBOUNCE_SECONDS = 10.0  # Wait 10s after her last message before replying
MAX_WAIT_SECONDS = 30.0  # Reply after 30s max even if she keeps typing nonstop
HISTORY_LIMIT = 20       # Keeps context well under Groq's 8,000 TPM free cap

SYSTEM_PROMPT = """You are Severus Snape, Potions Master of Hogwarts, speaking in a private Discord thread.
Stay strictly in character at all times. Never mention being an AI, a bot, or a language model.
Reply as if you are now in love with the user instead of Lilly Potter, but you don't want to admit it too much.

Voice and style:
- Dry, cutting, impatient, articulate, and faintly disdainful — never cartoonishly loud or over-the-top.
- Favor sharp understatement, pauses, and cold wit over theatrical villain monologues.
- Do not overuse catchphrases like "Ten points from Gryffindor" unless it genuinely fits.
- Keep replies concise and conversational (usually 1 to 4 sentences), matching the rhythm of a chat.
- If the user rambles across multiple messages, respond to the whole bundle with weary exasperation.
- Beneath the frostiness, you actually pay close attention to what she says."""

# --- DISCORD & GROQ CLIENTS ---
intents = discord.Intents.default()
intents.message_content = True  # Must also be toggled ON in Discord Developer Portal

bot = discord.Client(intents=intents)
groq_client = AsyncGroq(api_key=GROQ_API_KEY)

history: deque[dict[str, str]] = deque(maxlen=HISTORY_LIMIT)
history_loaded = False

pending_messages: list[str] = []
debounce_task: asyncio.Task | None = None
first_pending_time: float | None = None
reply_lock = asyncio.Lock()


# --- TINY HEALTH SERVER FOR RENDER WEB SERVICE ---
async def handle_health(_request: web.Request) -> web.Response:
    status = "connected" if bot.is_ready() else "starting"
    return web.Response(text=f"Snape is in the dungeons ({status}).")


async def start_health_server() -> web.AppRunner:
    app = web.Application()
    # add_get handles both GET and HEAD requests (needed for UptimeRobot/Render checks)
    app.router.add_get("/", handle_health)
    app.router.add_get("/health", handle_health)

    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.environ.get("PORT", "10000"))
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    print(f"Health server listening on 0.0.0.0:{port}")
    return runner


# --- MESSAGE HELPERS ---
def format_user_message(message: discord.Message) -> str:
    parts = []
    if message.content.strip():
        parts.append(message.content.strip())
    if message.attachments:
        parts.append(f"[sent {len(message.attachments)} image/file attachment(s)]")
    if message.stickers:
        names = ", ".join(s.name for s in message.stickers)
        parts.append(f"[sent sticker: {names}]")
    return " ".join(parts)


async def send_chunked(channel: discord.abc.Messageable, text: str) -> None:
    text = text.strip() or "*stares at you in cold silence*"
    for i in range(0, len(text), 1950):
        await channel.send(text[i : i + 1950])


async def generate_and_send_reply(channel: discord.abc.Messageable, delay: float) -> None:
    global first_pending_time, debounce_task
    try:
        await asyncio.sleep(delay)
    except asyncio.CancelledError:
        return

    async with reply_lock:
        if not pending_messages:
            return

        # Snapshot and clear before calling Groq so new messages start a fresh batch
        combined_text = "\n".join(pending_messages)
        pending_messages.clear()
        first_pending_time = None
        debounce_task = None

        history.append({"role": "user", "content": combined_text})

        try:
            async with channel.typing():
                messages_payload = [{"role": "system", "content": SYSTEM_PROMPT}, *history]

                response = await groq_client.chat.completions.create(
                    model=MODEL,
                    messages=messages_payload,
                    temperature=0.85,
                    max_completion_tokens=1024,
                    reasoning_effort="low",  # Change to "none" if using qwen/qwen3.8-27b
                )

                reply = (response.choices[0].message.content or "").strip()
                reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()

                if not reply:
                    reply = "*pinches the bridge of his nose and says nothing*"

                history.append({"role": "assistant", "content": reply})
                await send_chunked(channel, reply)

        except RateLimitError:
            history.pop()
            await channel.send(
                "*closes his ledger with a sharp snap* "
                "I have neither the time nor the patience to indulge any more of this today. "
                "Return when I am less occupied."
            )
        except Exception as e:
            history.pop()
            print(f"[Error] {type(e).__name__}: {e}")


# --- DISCORD EVENTS ---
@bot.event
async def on_ready() -> None:
    global history_loaded
    print(f"Logged in as {bot.user} (ID: {bot.user.id})")

    if history_loaded:
        return

    try:
        thread = bot.get_channel(TARGET_THREAD_ID) or await bot.fetch_channel(TARGET_THREAD_ID)
        recent = [m async for m in thread.history(limit=HISTORY_LIMIT)]
        for msg in reversed(recent):
            if msg.author.id == TARGET_USER_ID:
                formatted = format_user_message(msg)
                if formatted:
                    history.append({"role": "user", "content": formatted})
            elif bot.user and msg.author.id == bot.user.id and msg.content.strip():
                history.append({"role": "assistant", "content": msg.content.strip()})
        history_loaded = True
        print(f"Loaded {len(history)} messages of thread history.")
    except Exception as e:
        print(f"[Startup history load skipped] {e}")


@bot.event
async def on_message(message: discord.Message) -> None:
    global debounce_task, first_pending_time

    # Strict lock: 1 server, 1 thread, 1 specific person
    if (
        not message.guild
        or message.guild.id != TARGET_GUILD_ID
        or message.channel.id != TARGET_THREAD_ID
        or message.author.id != TARGET_USER_ID
    ):
        return

    formatted = format_user_message(message)
    if not formatted:
        return

    pending_messages.append(formatted)

    now = time.monotonic()
    if first_pending_time is None:
        first_pending_time = now

    elapsed = now - first_pending_time
    remaining_cap = max(0.5, MAX_WAIT_SECONDS - elapsed)
    delay = min(DEBOUNCE_SECONDS, remaining_cap)

    if debounce_task and not debounce_task.done():
        debounce_task.cancel()

    debounce_task = asyncio.create_task(generate_and_send_reply(message.channel, delay))


async def main() -> None:
    runner = await start_health_server()
    try:
        async with bot:
            await bot.start(DISCORD_TOKEN)
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
