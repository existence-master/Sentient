# Getting started

This guide takes you from install to a useful assistant in about ten minutes. No account and no technical
background needed.

## 1. Install

Download the newest version from [Releases](https://github.com/existence-master/Sentient/releases).

- **Windows:** run `Sentient-Setup-….exe`. It installs for your user only, needs no administrator rights and
  brings everything it needs. Windows may warn that the app is unrecognised because builds are not signed yet:
  choose **More info → Run anyway**.
- **macOS:** open the `.dmg` that ends in `arm64` for Apple silicon (M1 and newer) or `x64` for Intel, and drag
  Sentient to Applications. It isn't signed yet either: if macOS blocks it, allow it in **System Settings → Privacy &
  Security**.
- **Linux** (Intel or AMD, 64-bit; on ARM, [run from source](DEVELOPING.md)): allow the `.AppImage` to run as a program, then open it.

The macOS and Linux apps are built and checked automatically, but not tested by hand yet. If one doesn't start for
you, please [tell us](https://github.com/existence-master/Sentient/issues), or [run from source](DEVELOPING.md).

Your data lives in one folder, `~/.sentient` (on Windows `C:\Users\<you>\.sentient`). Uninstalling the app keeps
it, so you can reinstall without losing anything.

## 2. Choose a brain

When Sentient opens it asks a few questions about you, then which model to use. You have two choices.

**Free and private, on your computer.** Install [Ollama](https://ollama.com/download), then in a terminal:

```bash
ollama pull qwen3:8b
ollama pull nomic-embed-text
```

`qwen3:8b` needs a computer with about 8 GB of graphics memory or 16 GB of RAM. Older small models such as
`qwen3:4b` cannot use tools, so Sentient answers without them.

**Faster, with your own key.** Paste a key from Anthropic, OpenAI, Gemini, OpenRouter or another provider. Keys go
into your system keychain, never into a file.

You can mix both and change your mind any time in **Settings → Models**: for example a cloud model for chat and a
local one for background work. **Test** next to each model checks that it works and can use tools. One chat can
also keep its own model: pick it with the model button in that chat's message box, and pick **Use the default** to
go back.

## 3. Things to try

- **Chat:** "What's the weather in Pune this weekend?" Watch the tool cards show what Sentient does.
- **Remember:** "My sister Anika is moving to Berlin next month." Ask about it tomorrow.
- **A task:** in **Tasks**, type "Every weekday at 9, summarise my unread email". Sentient drafts a plan; approve
  it and it runs on schedule.
- **A watcher:** "Tell me when the price of this headphone drops below 25,000." Sentient writes a small check that
  runs on its own and only wakes the model when something changes.
- **Voice:** click the microphone, or turn on **Hey Sentient** in Settings → Voice. In the installed app,
  download the speech pack first (setup offers it, or Settings → Voice). It turns your voice into text on your own
  computer and then works without internet. You can also pick a cloud speech service there; what you say in voice
  chats is then sent to it.

## 4. Connect your apps

Open **Integrations**. Each app has a **Connect** button with step-by-step instructions. Web search, weather, maps,
news, web pages and charts work without any setup. Connecting Gmail and Calendar lets Sentient notice things and
suggest actions in **Notifications**; approve one and it becomes a task.

## 5. Take it with you

- **Phone:** open **Devices → Add a device**, turn on *Allow devices on my Wi-Fi*, and scan the QR code. Your phone
  can then show notifications from Sentient, share its location when asked, and talk to it.
- **Telegram:** create a bot with [@BotFather](https://t.me/BotFather), paste its token in **Devices → Messaging
  apps → Telegram**, then send the pairing code to your bot. Only paired chats can talk to Sentient.
- **Smart glasses and your own hardware:** see [NODES.md](NODES.md) and the reference firmware in `firmware/`.

## 6. Stay in control

- Sentient asks before it sends, deletes, buys or runs code. Change how often in **Settings → Approvals & safety**.
- **Memory** and **About you** show everything it remembers and believes about you. Correct or delete anything.
- New skills Sentient writes for itself wait in **Skills → Pending review** until you approve them.
- What leaves your computer, and when, is explained in [PRIVACY.md](PRIVACY.md).

## Troubleshooting

### Optional: Wake the computer for a task

In a task's schedule, turn on **Wake the computer for this task** for a specific time or a recurring routine.
Keep Sentient open. The app asks the system to wake one minute before the earliest opted-in task is due. The **If
the run is missed** setting applies if the computer stays asleep or Sentient is unavailable.

- **Windows:** Scheduled Tasks must allow wake timers under the active power plan.
- **macOS:** Scheduling wake events needs administrator authorization. On systems with sudo 1.9.10 or later,
  an administrator can use `sudo visudo -f /etc/sudoers.d/sentient-wake` to authorize only Sentient-named
  one-time wake events. Replace `YOUR_SHORT_USERNAME` with the account that runs Sentient:

  ```sudoers
  YOUR_SHORT_USERNAME ALL=(root) NOPASSWD: /usr/bin/pmset ^schedule (cancel )?wake [0-9]{2}/[0-9]{2}/[0-9]{2} [0-9]{2}:[0-9]{2}:[0-9]{2} com[.]sentient[.]taskwake[.][0-9a-f]{16}$
  ```

  To remove access, turn off wake requests or quit Sentient before removing the rule so Sentient can clear its alarm.
  Use `pmset -g sched` to check the registered alarms.

### Common issues

| What you see | What to do |
|---|---|
| "Ollama isn't running" | Start Ollama, then click **Check again**. Or use a cloud key instead. |
| Replies are slow | Local models on a laptop take 15 to 45 seconds with tools. A cloud model answers in a few seconds. Close other apps that use the graphics card. |
| "This model can't use tools" | Pick a model that supports tools, for example `qwen3:8b` or larger. **Test** in Settings → Models tells you. |
| A photo question says the model can't see images | Choose a vision model for the Vision role, for example `ollama_chat/qwen2.5vl:3b`. |
| Something else | Ask in [Discussions](https://github.com/existence-master/Sentient/discussions/categories/q-a) and include the end of `~/.sentient/logs/backend.log`, with personal details removed. |
