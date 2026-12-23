# Script mode (macOS, Chrome)

Script mode plays **Snake (IQOS Flow)** and **Maze** from the game's own messages instead of screenshots. Pick it with
the **Vision | Script** toggle next to Auto | Maze | Snake; the choice is remembered for each game on its own. On
Windows and Linux the toggle is hidden and the app uses Vision.

What it does and doesn't do:

- It **reads** the game socket's messages (positions, food or dots, items, score, timer, level events) through a small
  Chrome extension that copies them to the app on `127.0.0.1`. The extension also reports where the page shows its
  start or restart button. It clicks nothing itself.
- It presses **ordinary arrow keys**, as in Vision mode, so the game window must be in front while it plays.
- It never sends, changes or replays anything to the game's server, never calls a game API and never touches your
  login.

## One-time setup: load the extension

The extension ships inside the app, in `Arena Bot.app/Contents/Resources/app/arena_bot/direct/extension`. The
disk image also has a copy in its `Chrome Extension` folder; copy that folder somewhere permanent if you use it.

1. Open `chrome://extensions` in Chrome and turn on **Developer mode** (top right).
2. Click **Load unpacked**. In the folder dialog press **Cmd+Shift+G**, paste
   `/Applications/Arena Bot.app/Contents/Resources/app/arena_bot/direct/extension` and press **Select**.
3. "Arena Bot direct read" **1.2.0** appears in the list. It is active only on `iqos.ro` and `gft-dev.ro` pages and
   only copies the Arena game socket and the button's position.

**Updating from an older version:** click the circular arrow on the extension in `chrome://extensions`, check that it
shows 1.2.0, then reload the game page. If it still shows an older version it was loaded from another folder: remove it
and load the folder above.

## Playing

1. In the app pick **Maze** or **Snake**, then **Script**, then press **Start**.
2. **Reload the game page** (Cmd+R; in the installed IQOS CLUB app use its menu → **Reload**). A page that was open
   before the extension was loaded or reloaded does not get it until it is reloaded.
3. The status line shows `extension connected, 0 game frames (reload the game page)` until a game page feeds the
   app, then `receiving frames (N)` once a level starts.

When a round ends the app clicks **"Începe din nou"** with one ordinary mouse click, at the place the extension
reports. Without a usable report it looks for the button with an on-device text scan of the game window, at most 40
times per round end. If no round starts within 45 s, the status line asks you to press it yourself.

## Maze

- Walls, dots, power-ups and their kind, flames, effect timers, lives, the clock and the score all come from the
  game's messages. The bot decides once per server tick, when the tick arrives.
- If the messages stop during a level, the extension disconnects, or the bot's dot count disagrees with the server's,
  the bot plays on by **vision**. It keeps listening and goes back to Script when it can follow the game again, at the
  latest from the next level.
- Script is the recommended mode for Maze: the planner was tuned with it.

## Restart gate (Snake)

Both modes use the same restart gate. At the round's first triple pickup, if the score just before it (doubled
while the x50 combo can still fire) is below the threshold, the bot ends the round early so a new one starts. The
threshold is `snake_restart_threshold` in `~/Library/Application Support/ArenaBot/settings.json` (default 300;
`0` keeps every round). In Script mode the decision can fall as soon as that triple appears. A round the bot joined
part-way is always kept.

## Troubleshooting

- `waiting for the extension` / `extension disconnected`: check that the extension is on in `chrome://extensions`
  and that the app is running in Script mode.
- `extension connected, 0 game frames`: reload the game page.
- After reloading the extension, always reload the game page too. The page console (Cmd+Option+J, filter
  `arena-direct`) shows `hook installed`, then `hooked wss://...` when a level starts.
- Keep the game tab visible and in front. The game reads keys once per drawn frame, and it reloads itself when a
  hidden tab becomes visible again, which ends the round. The app warns when the page draws fewer than 20 frames a
  second.

Each Script-mode run is recorded to `~/Library/Application Support/ArenaBot/direct/<time>.jsonl` (Snake) or
`<time>-maze.jsonl` (Maze): messages and keys, for replaying a round. The files stay on this Mac and are never
uploaded. They hold the game's raw messages, which can include session details, so look through a file before you share
it.

`"maze_capture": true` in `settings.json` also records the Maze messages while Maze plays by **vision**, for comparing
the two modes. It is off by default, and it opens the same local port as Script mode while it is on.

To remove Script mode, remove the extension in `chrome://extensions` and switch the
toggle back to **Vision**.
