# Bale Bot API Integration Guide

This document explains how to connect a bot to the Bale messaging platform using Python.

## Available Python Packages

### 1. `python-bale-bot`
- Install: `pip install python-bale-bot`
- GitHub: https://github.com/python-bale-bot/python-bale-bot
- Features: async API wrapper, event handlers, built-in types support
- License: GPL-2.0

### 2. `balepy`
- Install: `pip install balepy`
- GitHub: https://github.com/balepy/balepy
- Features: async/sync support, practical bot development
- License: MIT

## Getting Your Bot Token

1. Contact Bale Bot Manager (similar to Telegram `@BotFather`).
2. Receive a token in the format: `0123456789:XXXXXXXXXXXXXXXXXXXXXXXXXXXXXXX`
3. Use this token to initialize your bot client.

## Basic Bot Example with `python-bale-bot`

```python
from bale import Bot, Message
from bale.handlers import CommandHandler, MessageHandler

client = Bot(token="YOUR_BOT_TOKEN")

@client.listen('on_ready')
async def on_ready_handler():
    print(f"{client.user} is Ready!")

@client.handle(CommandHandler("start"))
async def start_command(message: Message):
    await message.reply(f'Hi {message.author.first_name}!')

@client.handle(MessageHandler())
async def echo_handler(message: Message):
    await message.reply(message.content)

client.run()
```

## Basic Bot Example with `BalePy`

```python
from balepy import Client, filters

bot = Client("MyBot", "YOUR_BOT_TOKEN")

@bot.on_message(filters.command("start"))
async def start_handler(message):
    await message.reply("سلام! ربات شروع شد 🌿")

@bot.on_message(filters.text)
async def echo(message):
    await message.reply(message.text)

bot.run()
```

## Photo Attachment Example

```python
from bale import Bot, Message
from bale.handlers import CommandHandler, MessageHandler
from bale.checks import PHOTOS

client = Bot("YOUR_TOKEN")

@client.handle(CommandHandler('photo'))
async def photo_command(message: Message):
    return await message.reply_photo(
        photo='./photo.png',
        caption="This is a photo"
    )

@client.handle(MessageHandler(PHOTOS))
async def save_photo_handler(message: Message):
    file = open('./attachment.png', 'wb')
    await message.photos[0].save_to_memory(file)
    return await message.reply("Image saved!")

client.run()
```

## Key Differences from Telegram

- **Platform**: Bale is an Iranian messaging platform, Telegram is global.
- **API endpoint**: Bale uses `https://dev.bale.ai/`, Telegram uses `https://api.telegram.org`.
- **Authentication**: Both use token-based auth.
- **Handler style**: Bale libraries use event handlers and decorators.
- **Message types**: Similar support for text, media, files, and callbacks.

## Authentication Requirements

- Use a single bot token.
- No OAuth flow is required.
- Token is supplied when creating the bot client.

## Useful Resources

- Bale API docs: https://dev.bale.ai/
- Python Bale Bot docs: https://docs.python-bale-bot.ir/
- BalePy repo: https://github.com/balepy/balepy
- Community: Discord https://discord.gg/bYHEzyDe2j
- Telegram: https://t.me/pbblib

## Notes

- `python-bale-bot` is the most popular and well-documented option.
- `balepy` is a strong alternative with a clean API.
- Both libraries are async-first and support common bot features.
