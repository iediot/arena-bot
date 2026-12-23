<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/banner-dark.png">
    <img src="assets/banner-light.png" alt="Arena Bot: plays the maze and snake mini-games for you on macOS, Windows and Linux" width="840">
  </picture>
</p>

# Arena Bot

Arena Bot is a desktop app for macOS, Windows and Linux that plays two browser mini-games, a maze
game and a snake game, by watching the screen and pressing the arrow keys. By default it only reads
pixels. On macOS an optional [Script mode](#script-mode-macos) reads the game's own messages through a
small Chrome extension instead. Neither mode sends anything to the game's server or changes the game.

It is a computer-vision and planning project: screen capture (Quartz on macOS, `mss` on Windows
and Linux), board recognition with OpenCV and NumPy, a small Qt (PySide6) window, and
search-based planners that decide each move in real time.

> **Disclaimer.** This project is for educational purposes. Respect the terms of the sites you
> use it on. Automated play may be against a site's rules, and you are responsible for how you
> use it. The project is not affiliated with or endorsed by any game publisher or brand.

## Features

- **Two games, one app.** The Auto | Maze | Snake toggle picks the game. **Auto** (the default)
  plays whichever game is open and switches with it; Maze or Snake fixes the game. The app
  remembers your choice.
- **Maze planner.** It plans time-indexed safe paths around the moving hazards, picks up
  power-ups, and adapts to the board size and the measured input delay. It leaves one dot on the
  board until the time is up, because clearing the level early gives up the rest of its time. See
  [Maze mode](#maze-mode).
- **Snake planner.** It takes the shortest route through the bonus items and then the food, and
  only detours when the snake could not get back to its own tail. It learns the game's speed and
  the input delay while it plays and times each turn to land on the planned cell. It plays level
  after level (barriers from level 2 on) and keeps steering through short display freezes. See
  [Snake mode](#snake-mode).
- **Vision or Script (macOS).** Vision reads the screen. Script reads the game's own messages
  through a small Chrome extension that ships with the app, and still presses ordinary arrow keys.
  It works for Maze and Snake, each with its own remembered setting. Script is recommended for Maze.
  See [Script mode](#script-mode-macos).
- **Works in Chrome or the installed IQOS CLUB web app.** Chrome tabs and Chrome's installed web
  app (PWA) windows are both recognised as the game window. On Windows, Edge works too; on
  Linux, Chromium and Edge.
- **Safe by default.** The window opens *Stopped*. Nothing is captured or pressed until you
  click **Start**. The bot pauses on its own when the game window is not in front, the display
  sleeps or locks, or the board leaves the screen, and resumes when things are back.
- **Instance lock.** Only one bot can drive the game at a time, so a second copy can't fight the
  first over the keys.
- **Start and restart buttons.** It presses the game's start button ("Începe acum") and, after a
  lost round, the restart button ("Începe din nou"), using the OS's text recognition.
- **Decision recorder.** It keeps a compact local log of each game (board snapshots and decisions)
  so you can check a bad run afterwards. The log is stored in the `rec` folder of the log
  directory (see [Usage](#usage)) and capped in size, with a separate budget for Snake and Maze
  games. It is never uploaded. Set `ARENA_REC=0` to turn it off.
- **Low CPU.** Capture is paced to the game's own tick and the planners have a CPU budget, so the
  bot runs comfortably next to the browser.

## Snake mode

The snake game runs on a 21 x 14 board. Each level lasts until its timer runs out; if the snake is
still alive, the game moves on to the next level by itself, a little faster each time. A round's
score only counts when all five levels are finished. In 70 live rounds on macOS with snake planner
v19.8, 56% finished level 5; finished rounds averaged about 16 million points and the best scored
about 38 million. 1.5.0 ships v19.13, which has no checked live results yet.

**Board.** The bot recognises the head, the body rings, the food, the bonus items and, from level 2
on, the barriers: dark grey bars of 3-4 cells that kill like a wall. When parts of the snake are
hidden for a moment (a meal, an item, the edge crossing under the helmet), it rebuilds the body from
the previous frames instead of giving up on the board.

**Items.**

| Item | Looks like | Effect | What the bot does |
|---|---|---|---|
| Triple | red hexagon, "3x" | multiplies the score by 3 | takes it, on a route that arrives in time |
| +50, +10 | orange / purple hexagon | 50 or 10 points | takes it; the first three score items of one kind earn the game's one-time x2 combo |
| Scissors | teal scissors | halves the length | takes it |
| Lightning bolt | orange bolt | faster snake for about 5 s | takes it on every level (an uncollected one blocks new items) |
| Helmet | teal helmet | walls wrap for a few seconds | takes it; follows the wrap while it is active |
| Snowflake | orange-red snowflake | the snake stops for a moment | avoids it; resumes steering as soon as the snake moves |

The game spawns a new item only at a meal and only when no other item is on the board. Near the
end of levels 1-4 the bot stops eating, because an item spawned then would be wiped by the level end
and still count against the round's limits.

**How it plays.** It takes the shortest route that collects every item on the board and then the
food. Each leg accounts for where the body will be by the time the head gets to each cell, and a
plan is accepted only if the snake can still reach its own tail afterwards; that is the only reason
to take a longer way. Among equally short routes it prefers fewer turns and turns that stay safe if
a key lands a cell late. One-cell U-turns are sent as a pair of keys. When the cell ahead is a wall,
a barrier or the body, the game waits a moment for a turn key, and the bot sends that turn at once.
Each key is sent at the moment that makes the turn land on the planned cell; the game's tick and the
input delay are learned while it plays and kept per level in `flow_timing.json`. When the browser
stops redrawing the board for a moment, the bot keeps track of where the snake must be, sends only
the turns needed to stay alive, and resynchronises when frames come again. After the round's tenth
triple (the most a round can spawn) it plays for safety until level 5 ends. It presses "Începe acum"
on the Snake intro card and "Începe din nou" on the result card.

**Restart gate.** A round's final score is roughly its score at the first triple multiplied by 3 for
every triple after it, so a round that starts weak cannot catch up. At the first triple pickup, if
the score just before it (doubled while the x50 combo can still fire) is below
`snake_restart_threshold` (default 300), the bot ends the round on purpose and starts a new one.
In Script mode it can decide as soon as that triple appears.
Set `"snake_restart_threshold": 0` in `settings.json` (see [Usage](#usage)) to keep every round. A
round the bot joined part-way is always kept.

## Maze mode

The maze game has five levels, each with its own timer, and flames that chase the player. The bot
plans a few seconds ahead, avoids cells a flame could reach in time, and eats flames while they are
blue. A diamond is taken whenever a safe enough route exists. Dots are collected on the way to
other targets, and one dot is kept until the level's time is up.

**Use Script mode for Maze on macOS.** The planner in 1.5.0 (v24) was developed and tuned with
Script mode's exact, once-per-tick data. Live, in Script mode:

- Planner v22b: 21 complete games checked; all 21 finished level 5, with a median score of about
  143,000.
- Planner v23b: 4 complete games when checked, too few for a comparison.
- Planner v24, the one in 1.5.0: no checked live results yet. In simulation it does not differ
  measurably from v23b.

**Vision mode for Maze** (the only mode on Windows and Linux) uses the same planner but is not better
than in 1.4.0. In 300 simulated Vision games against the 1.4.0 planner, v24 lost more lives (429
against 366) and its median score was lower on both test sets (about 104,000 against 114,000, and
92,000 against 116,000; the score differences are within the noise). The simulation used macOS
timing, not Windows or Linux.

Known limit: the bot still turns back and forth more than it should in some positions.

## Script mode (macOS)

Script mode plays Maze and Snake from the game's own WebSocket messages instead of screenshots. It
still presses ordinary arrow keys and clicks "Începe din nou" on screen, so the game window must
stay in front. Script mode is macOS and Chrome only; on Windows and Linux the toggle is hidden and
both games play by vision.

1. Load the extension once: open `chrome://extensions`, turn on **Developer mode**, click **Load
   unpacked**, press **Cmd+Shift+G** and choose
   `/Applications/Arena Bot.app/Contents/Resources/app/arena_bot/direct/extension` (the disk image
   also has a copy in its `Chrome Extension` folder). "Arena Bot direct read" 1.2.0 appears. It
   runs only on `iqos.ro` and `gft-dev.ro` pages. It forwards the game socket's messages, and where
   the page shows its start or restart button, to the app on `127.0.0.1`.
2. In Arena Bot choose **Maze** or **Snake**, then **Script**, then press **Start**. The choice is
   remembered for each game.
3. Reload the game page (Cmd+R). A page that was open before the extension was loaded does not
   get it until it is reloaded. The status line shows `receiving frames (N)` once a level starts.

**Updating from 1.4.0:** the extension changed. Click the circular arrow on "Arena Bot direct read"
in `chrome://extensions`, check that it shows 1.2.0 (if not, remove it and load the folder above
again), then reload the game page.

If the messages stop during a Maze level, the bot plays on by vision and goes back to Script when
it can follow the game again.

More detail and troubleshooting: [arena_bot/direct/README.md](arena_bot/direct/README.md).

## Screenshots

<p align="center">
  <img src="assets/screenshots/window-maze-ready.png" alt="Arena Bot window, Maze mode, ready" width="480"><br>
  <img src="assets/screenshots/window-snake-running.png" alt="Snake mode, running" width="300">
  <img src="assets/screenshots/window-maze-paused.png" alt="Maze mode, paused while the game is not in front" width="300">
</p>

## Platform support

| Platform | Status | Capture | Keys and clicks | Text recognition |
|---|---|---|---|---|
| **macOS** 13+ (Apple silicon) | Full support, tested; Script mode | Quartz | Quartz events | Apple Vision |
| **Windows** 10/11 x64 | New in 1.1, not yet tested on a live game | `mss` | `SendInput` (scan codes) | Windows OCR, Tesseract as fallback |
| **Linux** x64, X11 session | New in 1.1, not yet tested on a live game | `mss` | XTEST | Tesseract |
| **Linux**, Wayland session | Limited: not supported | | | |

Wayland does not let one app capture the screen or send keys to another app's window. Under
Wayland the bot shows a message that explains this instead of starting. Your options:

- Log out and choose an X11/Xorg session at the login screen (for example "Ubuntu on Xorg").
- Or run Chrome through XWayland (`google-chrome --ozone-platform=x11`) and start Arena Bot with
  `ARENA_FORCE_X11=1`. This only works if your compositor lets XWayland apps see and send input
  to each other, which many do not.
- `ydotool` can send keys under Wayland, but the bot does not use it: the bot still could not
  see the screen or find the game window.

## Install

Download the file for your OS from the [Releases](../../releases) page. Each release has a
`SHA256SUMS.txt` to check your download against: `shasum -a 256 -c SHA256SUMS.txt --ignore-missing`
on macOS, `sha256sum -c SHA256SUMS.txt --ignore-missing` on Linux, or
`Get-FileHash Arena-Bot-*-Windows-x64.zip` in PowerShell on Windows (compare the hash by eye).

### macOS

1. Download `Arena-Bot-<version>-macOS.zip` (or the `.dmg`).
2. Unzip it and move **Arena Bot.app** to `/Applications`.
3. First launch: the app is ad-hoc signed, not notarized, so Gatekeeper blocks a normal
   double-click.
   - Right-click (or Control-click) the app, choose **Open**, then confirm with **Open**.
   - On recent macOS versions, if there is no Open button: try to open the app once, then go to
     **System Settings → Privacy & Security** and click **Open Anyway** next to the
     "Arena Bot" message.
   - From Terminal you can instead clear the download flag with
     `xattr -dr com.apple.quarantine "/Applications/Arena Bot.app"`.

Requirements: macOS 13 or later on Apple silicon. The app bundles its own Python, so nothing else
needs to be installed. It needs two [permissions](#permissions).

### Windows

1. Download `Arena-Bot-<version>-Windows-x64.zip` and extract the whole `ArenaBot` folder, for
   example to `%LOCALAPPDATA%\Programs`. Keep `ArenaBot.exe` next to its `_internal` folder.
2. Run `ArenaBot.exe`. The build is not code-signed, so SmartScreen may show "Windows protected
   your PC": click **More info**, then **Run anyway**.

Requirements: Windows 10 or 11, 64-bit. Python and all libraries are bundled. Text recognition
uses the OCR engine built into Windows, which needs the OCR files of a display language (Windows
installs them with the language pack). If the bot reports that no OCR language is available, add
English under **Settings → Time & language → Language & region**, or install
[Tesseract](https://github.com/UB-Mannheim/tesseract/wiki) as a fallback.

### Linux (X11)

```sh
tar -xzf Arena-Bot-<version>-Linux-x64.tar.gz
sudo apt install tesseract-ocr libxcb-cursor0     # Debian/Ubuntu; elsewhere: tesseract, xcb-util-cursor
./ArenaBot/ArenaBot
```

Or, when the release has one, use the AppImage:
`chmod +x Arena-Bot-<version>-Linux-x64.AppImage && ./Arena-Bot-<version>-Linux-x64.AppImage`.
It still needs `tesseract-ocr` for the in-game text.

Requirements: x86-64 with glibc 2.35 or newer (Ubuntu 22.04, Debian 12, Fedora 36 or later) and
an X11 session.

### Run from source (any OS)

```sh
git clone https://github.com/iediot/arena-bot.git
cd arena-bot
python3 -m venv .venv                         # Python 3.11 or newer
.venv/bin/pip install -r requirements.txt     # Windows: .venv\Scripts\pip install -r requirements.txt
.venv/bin/python -m arena_bot.simple_ui       # add --game maze or --game flow (snake) to pick a mode
```

`requirements.txt` selects the packages for each OS. The exact versions the releases are built
with are in `requirements-lock.txt` (macOS), `requirements-lock-windows.txt` and
`requirements-lock-linux.txt`. On Linux, also install `tesseract-ocr` and `libxcb-cursor0` as
shown above.

On macOS you can also double-click **Arena Bot.command**. It creates the virtualenv on first run.
When run from source, macOS gives the permissions to the app that starts Python (Terminal, iTerm
or your IDE), not to "Arena Bot".

## Permissions

### macOS

Arena Bot needs two permissions. macOS asks the first time they are used. You can also grant them
in **System Settings → Privacy & Security**:

| Permission | Why |
|---|---|
| **Screen & System Audio Recording** | To see the game board. Frames are analysed in memory. |
| **Accessibility** | To press the arrow keys and click the in-game restart button. |

After you grant Screen Recording, quit and reopen the app. macOS applies it only to new processes.

The permissions belong to the app's bundle identifier *and* its code signature. An ad-hoc signed
build counts as a different app each time it is rebuilt or updated. If the bot suddenly can't see
the board or press keys after an update, remove **Arena Bot** from both lists with the **–**
button, add it again, and relaunch.

### Windows

There are no permission prompts. Two things can still block the bot:

- **A browser running as administrator.** Windows does not let a normal app send keys to an
  elevated window. Start the browser normally, or (not recommended) start Arena Bot as
  administrator too. The bot detects this case and says so.
- **The lock screen or a UAC prompt.** The game window is no longer in front, so the bot pauses.

While it runs, the bot keeps the system and the display awake. It is DPI-aware, so coordinates
match the screen on scaled displays.

### Linux

There are no permission prompts on X11: any X11 app can read the screen and send input through
the XTEST extension, which every common X server has. The bot finds the browser window through
the window manager's EWMH properties, so it needs an EWMH window manager (GNOME, KDE, Xfce,
Cinnamon, MATE and most others). The screen saver is not blocked: turn off screen blanking while
you play.

## Usage

1. Open the game in Chrome (or the installed web app) and keep the board fully visible.
2. Open Arena Bot and choose **Auto** (plays whichever game is open), **Maze** or **Snake**. On
   macOS both games can also run in **Script** mode, recommended for Maze (see
   [Script mode](#script-mode-macos)).
3. Click **Start**. The title bar shows the state: *Running*, *Paused: reason* or
   *Stopped: reason*.
4. Click **Stop** at any time. Moving the game window or switching apps also pauses the bot.

Files the app writes, all outside the app folder:

| What | macOS | Windows | Linux |
|---|---|---|---|
| settings (last selected game, Auto mode, Vision or Script for each game, `snake_restart_threshold`; `flow_timing.json`: learned Snake timing) | `~/Library/Application Support/ArenaBot/settings.json` | `%APPDATA%\ArenaBot\settings.json` | `~/.config/arena-bot/settings.json` |
| log directory | `~/Library/Logs/ArenaBot/` | `%LOCALAPPDATA%\ArenaBot\Logs\` | `~/.local/state/arena-bot/` |

Script mode records each run to `~/Library/Application Support/ArenaBot/direct/` (the game's
messages and the keys, for replaying a round).

The log directory holds the decision recorder (`rec/`, `ARENA_REC=0` disables it), `app.log`
(messages when the app was not started from a terminal) and the instance lock `bot.lock`. On
Linux, `$XDG_CONFIG_HOME` and `$XDG_STATE_HOME` are honoured.

Environment variables for unusual setups:

| Variable | Effect |
|---|---|
| `ARENA_BROWSERS` | Comma-separated browser identifiers to accept as the game window instead of the defaults (Windows: process names such as `chrome.exe,msedge.exe,brave.exe`; Linux: window classes such as `google-chrome,chromium`). |
| `ARENA_DISPLAY_SCALE` | Linux: the desktop scale factor (for example `2`) when `Xft.dpi` does not report it. |
| `ARENA_FORCE_X11` | Linux: `1` uses X11 (XWayland) even in a Wayland session. |
| `ARENA_FLOW_KEY_HOLD_MS` | Snake: how long each arrow key is held, in ms (default 70; `0` sends an instant tap). |
| `ARENA_FLOW_TIMING_STORE` | Snake: `0` does not save the learned timing in `flow_timing.json`. |

## Build from source

### macOS app

```sh
release/build_app.sh                  # -> dist/Arena Bot.app
release/make_release.sh               # -> dist/release/*.zip, *.dmg, SHA256SUMS.txt
```

`build_app.sh` needs the Xcode command line tools (`xcode-select --install`) and
[uv](https://docs.astral.sh/uv/). It downloads a relocatable CPython (python-build-standalone)
and the wheels pinned in `requirements-lock.txt` into the bundle. It trims PySide6 to the Qt
modules the app uses, compiles a small launcher that embeds Python, and signs the result ad hoc.
It ends with a smoke test:

```sh
"dist/Arena Bot.app/Contents/MacOS/ArenaBot" --version       # prints the version, no window
"dist/Arena Bot.app/Contents/MacOS/ArenaBot" --self-check    # imports every dependency, no window
```

To keep the macOS permissions across rebuilds, sign with a stable certificate instead of the ad-hoc
identity. Create a self-signed certificate in Keychain Access (Certificate Assistant → Create a
Certificate…, type *Code Signing*), then run:

```sh
CODESIGN_IDENTITY="Arena Bot Local" release/build_app.sh
```

### Windows and Linux packages

GitHub Actions builds the release packages with PyInstaller (see [Releases](#releases)). To build
one yourself, on that OS:

```sh
python -m venv .venv-build
.venv-build/bin/pip install -r requirements-lock-linux.txt "pyinstaller>=6.10,<7"   # Windows: requirements-lock-windows.txt
.venv-build/bin/pyinstaller --noconfirm --clean --distpath dist/pyinstaller --workpath build/pyinstaller release/pyinstaller/arena_bot.spec
dist/pyinstaller/ArenaBot/ArenaBot --self-check    # imports every dependency, no window
```

The result is a one-folder app in `dist/pyinstaller/ArenaBot/`. On Windows (paths with
`\Scripts\` and `.exe`) the program has no console: set `ARENA_BOT_REPORT=report.txt` to get the
`--version` and `--self-check` output in a file. `release/pyinstaller/make_appimage.sh` wraps
the Linux folder in an AppImage.

## Releases

Releases are listed on the [Releases](../../releases) page, and the changes in each version are in
[CHANGELOG.md](CHANGELOG.md).

The workflow `.github/workflows/release.yml` runs the unit tests on Linux, Windows and macOS for
every push and pull request. When a `v*` tag is pushed, it also builds
`Arena-Bot-<version>-Windows-x64.zip`, `Arena-Bot-<version>-Linux-x64.tar.gz` and the AppImage,
checks that each starts (`--version`, `--self-check`), and attaches them with `SHA256SUMS.txt` to
the release for that tag. The tag must match `APP_VERSION` in `arena_bot/appinfo.py`. The macOS
app is built locally with `release/build_app.sh` and `release/make_release.sh` and uploaded to
the same release; its checksums are added to `SHA256SUMS.txt`.

## Development

```sh
.venv/bin/python -m unittest discover -s tests -t .
```

The repository layout:

```
arena_bot/      application package (vision, planners, controller, Qt UI)
arena_bot/platform/  capture, windows, input, OCR and keep-awake for each OS (macos, windows, linux)
profiles/       default board calibrations for each game
tests/          unit tests (no screen access needed; the OS APIs are replaced by fakes)
assets/         icon sources (SVG), rendered icons and the README banners
release/        macOS app bundle build (build_app.sh, make_release.sh), launcher, icon renderer,
                PyInstaller spec for Windows and Linux (release/pyinstaller/)
.github/        CI: tests on three OSes, release packages
```

## License

MIT, see [LICENSE](LICENSE). Third-party components and the licenses of everything bundled in the
app are listed in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
