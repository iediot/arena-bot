# Script mode (macOS, Chrome)

Script mode plays **Snake (IQOS Flow)** from the game's own messages instead of screenshots. Maze keeps playing by
vision. Pick it with the **Vision | Script** toggle next to Auto | Maze | Snake; the choice is remembered. On
Windows and Linux the toggle is hidden and the app uses Vision.

What it does and doesn't do:

- It **reads** the game socket's messages (snake cells, food, items, bars, score, timer, level events) through a
  small Chrome extension that copies them to the app on `127.0.0.1`.
- It presses **ordinary arrow keys**, as in Vision mode, so the game window must be in front while it plays.
- It never sends, changes or replays anything to the game's server, never calls a game API and never touches your
  login.

## One-time setup: load the extension

The extension ships inside the app, in `Arena Bot.app/Contents/Resources/app/arena_bot/direct/extension`. The
disk image also has a copy in its `Chrome Extension` folder; copy that folder somewhere permanent if you use it.

1. Open `chrome://extensions` in Chrome and turn on **Developer mode** (top right).
2. Click **Load unpacked**. In the folder dialog press **Cmd+Shift+G**, paste
   `/Applications/Arena Bot.app/Contents/Resources/app/arena_bot/direct/extension` and press **Select**.
3. "Arena Bot direct read" **1.1.0** appears in the list. It is active only on `iqos.ro` and `gft-dev.ro` pages and
   only copies the Arena game socket.

## Playing

1. In the app pick **Snake** and **Script**, then press **Start**.
2. **Reload the game page** (Cmd+R; in the installed IQOS CLUB app use its menu → **Reload**). A page that was open
   before the extension was loaded or reloaded does not get it until it is reloaded.
3. The status line shows `extension connected, 0 game frames (reload the game page)` until a game page feeds the
   app, then `receiving frames (N)` once a level starts.

When a round ends the app finds **"Începe din nou"** on screen and clicks it once (an on-device text scan and one
ordinary click, as in Vision mode). If no round starts within 45 s, the status line asks you to press it yourself.

## Restart gate

Both modes use the same restart gate. At the round's first triple pickup, if the score just before it (doubled
while the x50 combo can still fire) is below the threshold, the bot ends the round early so a new one starts. The
threshold is `snake_restart_threshold` in `~/Library/Application Support/ArenaBot/settings.json` (default 300;
`0` keeps every round). A round the bot joined part-way is always kept.

## Troubleshooting

- `waiting for the extension` / `extension disconnected`: check that the extension is on in `chrome://extensions`
  and that the app is running in Script mode.
- `extension connected, 0 game frames`: reload the game page.
- After reloading the extension, always reload the game page too. The page console (Cmd+Option+J, filter
  `arena-direct`) shows `hook installed`, then `hooked wss://...` when a level starts.
- Keep the game tab visible and in front. The game reads keys once per drawn frame, and it reloads itself when a
  hidden tab becomes visible again, which ends the round. The app warns when the page draws fewer than 20 frames a
  second.

Each Script-mode run is recorded to `~/Library/Application Support/ArenaBot/direct/<time>.jsonl` (messages and
keys, for replaying a round). To remove Script mode, remove the extension in `chrome://extensions` and switch the
toggle back to **Vision**.
