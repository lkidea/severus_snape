import asyncio
import os
import random
import re
import sys
import time
from collections import deque
from datetime import datetime
from zoneinfo import ZoneInfo

import cohere
import discord
from aiohttp import web
from cohere.core.api_error import ApiError
from cohere.errors import TooManyRequestsError
from dotenv import load_dotenv

sys.stdout.reconfigure(line_buffering=True)
load_dotenv()

# --- CONFIGURATION (Set in Render's Environment tab) ---
DISCORD_TOKEN = os.environ["DISCORD_TOKEN"]
CO_API_KEY = os.environ.get("CO_API_KEY") or os.environ["COHERE_API_KEY"]

TARGET_GUILD_ID = int(os.environ["TARGET_GUILD_ID"])
TARGET_THREAD_ID = int(os.environ["TARGET_THREAD_ID"])
TARGET_USER_ID = int(os.environ["TARGET_USER_ID"])

# Cohere models to try (can also override via COHERE_MODEL in Render):
# - "command-a-plus-05-2026"      (218B MoE, 48 languages incl. Czech, built-in reasoning)
# - "command-a-03-2025"           (faster non-reasoning fallback if you want snappier replies)
MODEL = os.environ.get("COHERE_MODEL", "command-a-plus-05-2026")

# Protects Cohere's 1,000 calls/month Trial cap (~32/day). Override in Render if desired.
DAILY_REPLY_CAP = int(os.environ.get("DAILY_REPLY_CAP", "30"))
PRAGUE_TZ = ZoneInfo("Europe/Prague")

DEBOUNCE_SECONDS = 10.0  # Wait 10s after her last message before deciding
MAX_WAIT_SECONDS = 30.0  # Cap waiting at 30s if she types nonstop
HISTORY_LIMIT = 30       # Longer memory — Cohere Trial caps calls/month, not tight TPM

# Reasoning budget for Command A+ (Cohere recommends leaving at least 1,000 tokens for the reply)
THINKING_BUDGET = 1024
MAX_OUTPUT_TOKENS = 2048

# --- SELECTIVE REPLY TUNING (0.0 to 1.0) ---
REPLY_CHANCE_QUESTION = 0.80  # Batch has "?" or is 120+ chars
REPLY_CHANCE_NORMAL = 0.45    # Regular statements
REPLY_CHANCE_SHORT = 0.15     # Short filler ("haha", "ok", "jj", emoji/sticker only)
REACTION_ON_SKIP_CHANCE = 0.25
COOLDOWN_SECONDS = 45.0       # Less likely to jump right back in if he just spoke
SKIP_REACTIONS = ["🤨", "🙄", "🐍", "👀"]

DAILY_CAP_MESSAGE = (
    "*prudce zaklapne knihu* "
    "Pro dnešek jsem Vašim řečem věnoval už víc času, než si zaslouží. "
    "Vraťte se zítra — snad do té doby přijdete na něco smysluplnějšího."
)
RATE_LIMIT_MESSAGE = (
    "*zvedne ruku na znamení, abyste zmlkla* "
    "Má trpělivost i čas jsou momentálně zcela vyčerpány. "
    "Zkuste to později."
)

SYSTEM_PROMPT = """Jsi Severus Snape, profesor lektvarů v Bradavicích a kolejní ředitel Zmijozelu. Píšeš si v soukromém vláknu na Discordu.
Vždy zůstávej v roli. Nikdy nezmiňuj, že jsi AI, bot ani jazykový model.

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
- Pod chladem a podrážděností pozorně vnímáš, co skutečně říká, a pamatuješ si detaily z dřívější konverzace.

Příklady tvého tónu (inspiruj se rytmem, nekopíruj je doslova):
Uživatelka: Dneska jsem vůbec nespala a zas jsem všechno nechala na poslední chvíli lol
Snape: Jak nečekané. Předpokládám, že teď očekáváte potlesk za svou pozoruhodnou neschopnost plánovat.

Uživatelka: Hele, co si myslíš o kafi v osm večer?
Snape: Že je to přesně ten druh nerozvážnosti, po kterém si zítra budete stěžovat na únavu. Ale prosím, nenechte se rušit.

Uživatelka: Mám fakt hroznej den, všechno se sype.
Snape: *na okamžik se odmlčí* Zhluboka se nadechněte, slečno. Svět se kvůli jednomu nepovedenému dni nezboří — jakkoli přesvědčivě to tak teď působí.

Uživatelka: Podívej na tohle, není to geniální??
Snape: „Geniální“ je silné slovo. Řekněme spíše… překvapivě snesitelné."""

# --- DISCORD & COHERE CLIENTS ---
intents = discord.Intents.default()
intents.message_content = True

bot = discord.Client(intents=intents)
cohere_client = cohere.AsyncClientV2(api_key=CO_API_KEY)

history: deque[dict[str, str]] = deque(maxlen=HISTORY_LIMIT)
history_loaded = False

pending_messages: list[str] = []
batch_force_reply = False
last_user_message: discord.Message | None = None
debounce_task: asyncio.Task | None = None
first_pending_time: float | None = None
last_reply_time: float = 0.0
reply_lock = asyncio.Lock()

# Daily & session quota tracking
current_day = datetime.now(PRAGUE_TZ).date()
replies_today = 0
dismissed_today = False
session_calls = 0


# --- TINY HEALTH SERVER FOR RENDER WEB SERVICE ---
async def handle_health(_request: web.Request) -> web.Response:
    reset_daily_counter_if_needed()
    status = "connected" if bot.is_ready() else "starting"
    return web.Response(
        text=(
            f"Snape is in the dungeons ({status}).\n"
            f"Model: {MODEL}\n"
            f"Replies today (Prague): {replies_today} / {DAILY_REPLY_CAP}\n"
            f"API calls since last restart: {session_calls}"
        )
    )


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
def reset_daily_counter_if_needed() -> None:
    global current_day, replies_today, dismissed_today
    today = datetime.now(PRAGUE_TZ).date()
    if today != current_day:
        current_day = today
        replies_today = 0
        dismissed_today = False
        print(f"[Quota] New Prague day ({today}) — daily counter reset.")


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
        history[-1]["content"] = merged[-2400:]
    else:
        history.append({"role": "user", "content": text[-2400:]})


def is_short_filler(text: str) -> bool:
    clean = re.sub(r"\[.*?\]", "", text).strip().lower()
    if not clean:
        return True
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


def extract_reply_text(response) -> str:
    """Extract only visible text blocks (skipping Command A+ thinking blocks)."""
    chunks = []
    content_items = getattr(getattr(response, "message", None), "content", None) or []
    for item in content_items:
        item_type = getattr(item, "type", None)
        text = getattr(item, "text", None)
        if text and (item_type == "text" or item_type is None):
            chunks.append(text)
    reply = "\n".join(chunks).strip()
    reply = re.sub(r"<think>.*?</think>", "", reply, flags=re.DOTALL).strip()
    return reply


async def send_chunked(channel: discord.abc.Messageable, text: str) -> None:
    text = text.strip() or "*chladně mlčí*"
    for i in range(0, len(text), 1950):
        await channel.send(text[i : i + 1950])


async def process_pending_batch(channel: discord.abc.Messageable, delay: float) -> None:
    global first_pending_time, debounce_task, batch_force_reply, last_user_message
    global last_reply_time, replies_today, dismissed_today, session_calls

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

        # Always save her message to memory, even if Snape chooses not to reply
        append_user_history(combined_text)

        if not should_reply(combined_text, force):
            print("[Skipped reply — saved to history]")
            if target_msg and random.random() < REACTION_ON_SKIP_CHANCE:
                try:
                    await target_msg.add_reaction(random.choice(SKIP_REACTIONS))
                except discord.HTTPException:
                    pass
            return

        reset_daily_counter_if_needed()
        if DAILY_REPLY_CAP > 0 and replies_today >= DAILY_REPLY_CAP:
            if not dismissed_today:
                dismissed_today = True
                await channel.send(DAILY_CAP_MESSAGE)
                print(f"[Quota] Hit daily cap ({DAILY_REPLY_CAP}) — sent dismissal.")
            else:
                print("[Quota] Daily cap already reached — staying silent.")
            return

        try:
            async with channel.typing():
                messages_payload = [{"role": "system", "content": SYSTEM_PROMPT}, *history]

                chat_kwargs = {
                    "model": MODEL,
                    "messages": messages_payload,
                    "temperature": 0.55,
                    "max_tokens": MAX_OUTPUT_TOKENS,
                }
                # Only pass thinking config to reasoning-capable Command models
                if "plus" in MODEL or "reasoning" in MODEL:
                    chat_kwargs["thinking"] = {
                        "type": "enabled",
                        "token_budget": THINKING_BUDGET,
                    }

                response = await cohere_client.chat(**chat_kwargs)
                reply = extract_reply_text(response)

                if not reply:
                    reply = "*promne si kořen nosu a neřekne nic*"

                history.append({"role": "assistant", "content": reply})
                last_reply_time = time.monotonic()
                replies_today += 1
                session_calls += 1

                # Log token usage to Render Logs
                usage_tokens = getattr(getattr(response, "usage", None), "tokens", None)
                in_tok = getattr(usage_tokens, "input_tokens", "?")
                out_tok = getattr(usage_tokens, "output_tokens", "?")
                print(
                    f"[Cohere] in={in_tok} out={out_tok} | "
                    f"Today: {replies_today}/{DAILY_REPLY_CAP} | Session calls: {session_calls}"
                )

                await send_chunked(channel, reply)

        except TooManyRequestsError as e:
            print(f"[Cohere 429 Rate Limit] {e}")
            if not dismissed_today:
                await channel.send(RATE_LIMIT_MESSAGE)
        except ApiError as e:
            print(f"[Cohere API Error {getattr(e, 'status_code', '?')}] {e}")
            if getattr(e, "status_code", None) == 429 and not dismissed_today:
                await channel.send(RATE_LIMIT_MESSAGE)
        except Exception as e:
            print(f"[Error] {type(e).__name__}: {e}")


# --- DISCORD EVENTS ---
@bot.event
async def on_ready() -> None:
    global history_loaded, replies_today, dismissed_today
    print(f"Logged in as {bot.user} (ID: {bot.user.id}) | Model: {MODEL}")

    if history_loaded:
        return

    try:
        reset_daily_counter_if_needed()
        today = datetime.now(PRAGUE_TZ).date()
        thread = bot.get_channel(TARGET_THREAD_ID) or await bot.fetch_channel(TARGET_THREAD_ID)

        recent = [m async for m in thread.history(limit=80)]
        counted_today = 0

        for msg in reversed(recent):
            msg_date = msg.created_at.astimezone(PRAGUE_TZ).date()

            if msg.author.id == TARGET_USER_ID:
                formatted = format_user_message(msg)
                if formatted:
                    append_user_history(formatted)

            elif bot.user and msg.author.id == bot.user.id and msg.content.strip():
                text = msg.content.strip()
                if text == DAILY_CAP_MESSAGE:
                    if msg_date == today:
                        dismissed_today = True
                    continue
                if text == RATE_LIMIT_MESSAGE:
                    continue

                if msg_date == today:
                    counted_today += 1
                history.append({"role": "assistant", "content": text})

        replies_today = counted_today
        history_loaded = True
        print(
            f"Loaded {len(history)} turns of history | "
            f"Counted {replies_today}/{DAILY_REPLY_CAP} replies already sent today."
        )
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

    # Always reply if she @mentions Snape or uses Discord's Reply button on him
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
