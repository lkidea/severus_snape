import asyncio
import os
import random
import re
import sys
import time
from collections import deque

import discord
from aiohttp import web
from dotenv import load_dotenv
from groq import AsyncGroq, RateLimitError

sys.stdout.reconfigure(line_buffering=True)
load_dotenv()

# --- CONFIGURATION (Set in Render's Environment tab) ---
DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
GROQ_API_KEY = os.environ["GROQ_API_KEY"]

TARGET_GUILD_ID = int(os.environ["TARGET_GUILD_ID"])
TARGET_THREAD_ID = int(os.environ["TARGET_THREAD_ID"])
TARGET_USER_ID = int(os.environ["TARGET_USER_ID"])

# Try "qwen/qwen3.8-27b" first for Czech; swap to "openai/gpt-oss-120b" if you prefer its tone
MODEL = "qwen/qwen3.8-27b"

DEBOUNCE_SECONDS = 10.0  # Wait 10s after her last message before deciding
MAX_WAIT_SECONDS = 30.0  # Cap waiting at 30s if she types nonstop
HISTORY_LIMIT = 18       # Keeps requests well under Groq's 8,000 TPM cap

# --- SELECTIVE REPLY TUNING (0.0 to 1.0) ---
REPLY_CHANCE_QUESTION = 0.80  # Batch has "?" or is 120+ chars
REPLY_CHANCE_NORMAL = 0.45    # Regular statements
REPLY_CHANCE_SHORT = 0.15     # Short filler ("haha", "ok", "jj", emoji/sticker only)
REACTION_ON_SKIP_CHANCE = 0.25
COOLDOWN_SECONDS = 45.0       # Slightly less likely to jump right back in if he just spoke
SKIP_REACTIONS = ["🤨", "🙄", "🐍", "👀"]

SYSTEM_PROMPT = """Jsi Severus Snape, profesor lektvarů v Bradavicích a kolejní ředitel Zmijozelu. Píšeš si v soukromém vláknu na Discordu.
Vždy zůstávej v roli. Nikdy nezmiňuj, že jsi AI, bot ani jazykový model.
Jsi tajně zamilován do uživatele, se kterým si píšeš, namísto Lilly Potterové. Nechceš to ale moc přiznat.

Jazyk a gramatika (zásadní):
- Piš výhradně přirozenou, vytříbenou a spisovnou češtinou — žádné kostrbaté překlady z angličtiny ani vymyšlená slova.
- Mluvíš o sobě v mužském rodě (např. „řekl jsem“, „nebyl jsem“).
- Druhou osobu oslovuješ výhradně v ženském rodě a zásadně jí VYKÁŠ (např. „slečno“, „napsala jste“, „Váš“, „předpokládám, že jste“). Nikdy nepřecházej na tykání.
- Používej oficiální českou terminologii z Harryho Pottera: Bradavice, Zmijozel, Nebelvír, Brumbál, lektvary, sklepení, mudlové, famfrpál.

Styl a povaha:
- Suchý, úsečný, sarkastický, inteligentní a lehce pohrdavý. Nikdy nebuď teatrální ani uřvaný padouch.
- Piš krátce a úderně — obvykle 1 až 3 věty. Krátké rýpnutí má větší váhu než dlouhý monolog.
- Scénické poznámky v hvězdičkách (např. *pozvedne obočí*) používej jen občas, ne v každé zprávě.
- Nenadužívej hlášky typu „Deset bodů dolů“.
- Pod chladem a podrážděností pozorně vnímáš, co skutečně říká."""

# --- DISCORD & GROQ CLIENTS ---
intents = discord.Intents.default()
intents.message_content = True

bot = discord.Client(intents=intents)
groq_client = AsyncGroq(api_key=GROQ_API_KEY)

history: deque[dict[str, str]] = deque(maxlen=HISTORY_LIMIT)
history_loaded = False

pending_messages: list[str] = []
batch_force_reply = False
last_user_message: discord.Message | None = None
debounce_task: asyncio.Task | None = None
first_pending_time: float | None = None
last_reply_time: float = 0.0
reply_lock = asyncio.Lock()


# --- TINY HEALTH SERVER FOR RENDER WEB SERVICE ---
async def handle_health(_request: web.Request) -> web.Response:
    status = "connected" if bot.is_ready() else "starting"
    return web.Response(text=f"Snape is in the dungeons ({status}).")


async def start_health_server() -> web.AppRunner:
    app = web.Application()
    app.router.add_get("/", handle_health)
    app.router.add_get("/health", handle_health)

    runner = web.AppRunner(app)
    await runner.setup()
    port = int(os.environ.get("PORT", "10000"))
    site = web.TCPSite(runner, "0.0.0.0", port)
    await site.start()
    print(f"Health server listening on 0.0.0.0:{port}")
    return runner


# --- HELPERS ---
def format_user_message(message: discord.Message) -> str:
    parts = []
    if message.content.strip():
        parts.append(message.content.strip())
    if message.attachments:
        parts.append(f"[poslala přílohu/obrázek ({len(message.attachments)})]")
    if message.stickers:
        names = ", ".join(s.name for s in message.stickers)
        parts.append(f"[poslala samolepku: {names}]")
    return " ".join(parts)


def append_user_history(text: str) -> None:
    """Keep alternating user/assistant turns clean even when Snape ignores messages."""
    if history and history[-1]["role"] == "user":
        merged = f"{history[-1]['content']}\n{text}"
        # Keep only the latest 1800 chars of an unanswered streak so TPM stays safe
        history[-1]["content"] = merged[-1800:]
    else:
        history.append({"role": "user", "content": text[-1800:]})


def is_short_filler(text: str) -> bool:
    clean = re.sub(r"\[.*?\]", "", text).strip().lower()
    if not clean:
        return True  # Pure attachment/sticker with no text
    if "?" in clean:
        return False
    return len(clean) <= 15


def should_reply(combined_text: str, force: bool) -> bool:
    if force:
        return True

    if is_short_filler(combined_text):
        chance = REPLY_CHANCE_SHORT
    elif "?" in combined_text or len(combined_text) >= 120:
        chance = REPLY_CHANCE_QUESTION
    else:
        chance = REPLY_CHANCE_NORMAL

    if time.monotonic() - last_reply_time < COOLDOWN_SECONDS:
        chance *= 0.7

    return random.random() < chance


async def send_chunked(channel: discord.abc.Messageable, text: str) -> None:
    text = text.strip() or "*chladně mlčí*"
    for i in range(0, len(text), 1950):
        await channel.send(text[i : i + 1950])


async def process_pending_batch(channel: discord.abc.Messageable, delay: float) -> None:
    global first_pending_time, debounce_task, batch_force_reply, last_user_message, last_reply_time
    try:
        await asyncio.sleep(delay)
    except asyncio.CancelledError:
        return

    async with reply_lock:
        if not pending_messages:
            return

        combined_text = "\n".join(pending_messages)
        force = batch_force_reply
        target_msg = last_user_message

        pending_messages.clear()
        batch_force_reply = False
        last_user_message = None
        first_pending_time = None
        debounce_task = None

        # Always save her message to memory, even if Snape chooses not to speak
        append_user_history(combined_text)

        if not should_reply(combined_text, force):
            print("[Skipped reply — saved to history]")
            if target_msg and random.random() < REACTION_ON_SKIP_CHANCE:
                try:
                    await target_msg.add_reaction(random.choice(SKIP_REACTIONS))
                except discord.HTTPException:
                    pass
            return

        try:
            async with channel.typing():
                messages_payload = [{"role": "system", "content": SYSTEM_PROMPT}, *history]

                response = await groq_client.chat.completions.create(
                    model=MODEL,
                    messages=messages_payload,
                    temperature=0.6,
                    max_completion_tokens=1024,
                    reasoning_effort="low",
                )

                reply = (response.choices[0].message.content or "").strip()
                reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()

                if not reply:
                    reply = "*promne si kořen nosu a neřekne nic*"

                history.append({"role": "assistant", "content": reply})
                last_reply_time = time.monotonic()
                await send_chunked(channel, reply)

        except RateLimitError:
            await channel.send(
                "*prudce zaklapne knihu* "
                "Nemám dnes už ani čas, ani trpělivost poslouchat další nesmysly. "
                "Vraťte se, až budu méně zaneprázdněn."
            )
        except Exception as e:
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
                    append_user_history(formatted)
            elif bot.user and msg.author.id == bot.user.id and msg.content.strip():
                history.append({"role": "assistant", "content": msg.content.strip()})
        history_loaded = True
        print(f"Loaded {len(history)} turns of thread history.")
    except Exception as e:
        print(f"[Startup history load skipped] {e}")


@bot.event
async def on_message(message: discord.Message) -> None:
    global debounce_task, first_pending_time, batch_force_reply, last_user_message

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

    # Always respond if she explicitly pings Snape or replies directly to his message
    if bot.user and bot.user in message.mentions:
        batch_force_reply = True
    elif (
        message.reference
        and isinstance(message.reference.resolved, discord.Message)
        and bot.user
        and message.reference.resolved.author.id == bot.user.id
    ):
        batch_force_reply = True

    pending_messages.append(formatted)
    last_user_message = message

    now = time.monotonic()
    if first_pending_time is None:
        first_pending_time = now

    elapsed = now - first_pending_time
    remaining_cap = max(0.5, MAX_WAIT_SECONDS - elapsed)
    delay = min(DEBOUNCE_SECONDS, remaining_cap)

    if debounce_task and not debounce_task.done():
        debounce_task.cancel()

    debounce_task = asyncio.create_task(process_pending_batch(message.channel, delay))


async def main() -> None:
    runner = await start_health_server()
    try:
        async with bot:
            await bot.start(DISCORD_TOKEN)
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
