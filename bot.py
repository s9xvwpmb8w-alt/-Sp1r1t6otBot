import asyncio
import json
import os
from aiogram import Bot, Dispatcher, types
from aiogram.filters import CommandStart
from openai import AsyncOpenAI
from ddgs import DDGS
from upstash_redis.asyncio import Redis

# Настройки берутся из переменных окружения облака
BOT_TOKEN = os.getenv("BOT_TOKEN")
ALLOWED_USER_ID = int(os.getenv("ALLOWED_USER_ID", "0"))  # Ваш ID в Telegram
API_KEY = os.getenv("LLM_API_KEY")
BASE_URL = os.getenv("LLM_BASE_URL", "https://groq.com")
MODEL = os.getenv("LLM_MODEL", "llama-3.3-70b-versatile")

redis = Redis(
    url=os.getenv("UPSTASH_REDIS_REST_URL"),
    token=os.getenv("UPSTASH_REDIS_REST_TOKEN"),
)
llm = AsyncOpenAI(api_key=API_KEY, base_url=BASE_URL)
bot = Bot(token=BOT_TOKEN)
dp = Dispatcher()


async def get_memory() -> list[str]:
    data = await redis.get("user_memory")
    return json.loads(data) if data else []


async def add_memory(fact: str, current: list[str]):
    if fact and fact.upper() != "НЕТ" and fact not in current:
        current.append(fact)
        await redis.set("user_memory", json.dumps(current, ensure_ascii=False))


def search_web(query: str) -> str:
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=3))
        if not results:
            return ""
        return "\n".join([f"- {r['title']}: {r['body']}" for r in results])
    except Exception:
        return ""


async def learn_from_message(user_text: str, memory: list[str]):
    """Фоновое извлечение фактов и правил из вашего сообщения."""
    prompt = (
        f"Текущая база знаний о пользователе: {memory}\n"
        f"Сообщение пользователя: '{user_text}'\n"
        "Если в сообщении есть новый факт о пользователе, его интересах, правилах общения "
        "или полезная информация для запоминания — сформулируй её в одно краткое предложение. "
        "Если запоминать нечего — ответь строго одним словом: НЕТ"
    )
    resp = await llm.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.1,
    )
    fact = resp.choices[0].message.content.strip()
    await add_memory(fact, memory)


@dp.message(CommandStart())
async def cmd_start(message: types.Message):
    if ALLOWED_USER_ID and message.from_user.id != ALLOWED_USER_ID:
        return
    await message.answer("Бот запущен в облаке. Память и поиск в интернете активны.")


@dp.message()
async def handle_message(message: types.Message):
    if ALLOWED_USER_ID and message.from_user.id != ALLOWED_USER_ID:
        return
    if not message.text:
        return

    memory = await get_memory()
    web_info = ""

    # Если запрос требует свежих данных — ищем в сети
    triggers = ("найди", "погода", "курс", "новости", "сейчас", "кто такой", "что такое", "цена", "2026")
    if any(t in message.text.lower() for t in triggers):
        web_info = await asyncio.to_thread(search_web, message.text)

    system_prompt = (
        "Ты персональный ИИ-помощник с постоянной памятью и доступом в интернет. "
        "Отвечай на русском языке.\n"
        f"Твоя накопленная память о пользователе: {memory}\n"
    )
    if web_info:
        system_prompt += f"\nСвежие результаты поиска в интернете:\n{web_info}"

    resp = await llm.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": message.text},
        ],
        temperature=0.6,
    )
    await message.answer(resp.choices[0].message.content)

    # Асинхронно обновляем память после ответа
    asyncio.create_task(learn_from_message(message.text, memory))


async def main():
    await dp.start_polling(bot)


if __name__ == "__main__":
    asyncio.run(main())
