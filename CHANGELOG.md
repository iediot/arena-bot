# Changelog

All notable changes to Arena Bot. Versions follow [Semantic Versioning](https://semver.org/).

## [1.5.0]

Script mode for Maze on macOS, a new Maze planner (v24), and Snake planner v19.13. **Script mode is
the recommended way to play Maze on macOS**: the new planner was developed and tuned with it.

What is known so far, live and simulated kept apart:

- **Live, Maze in Script mode.** With planner v22b, 21 complete games were checked: all 21 finished
  level 5, with a median score of about 143,000. Planner v23b had 4 complete games when checked, too
  few for a comparison. Planner v24, the one in this release, has no checked live results yet.
- **Simulated, Maze in Script mode.** v24 does not differ measurably from v23b in deaths or score
  over 300 games. It leaves exactly one dot in 97% of levels (v23b: 93%).
- **Simulated, Maze in Vision mode (the only mode on Windows and Linux).** Not an improvement over
  1.4.0: in 300 simulated games with macOS timing, v24 lost more lives than the 1.4.0 planner (429
  against 366), and its median score was lower on both test sets (about 104,000 against 114,000, and
  92,000 against 116,000; the score differences are within the noise).
- **Snake v19.13** has no checked live results yet. In simulated Script-mode rounds it finished 100
  of 100, against 90 of 100 for v19.12.

### Added

- **Script mode for Maze (macOS).** The **Vision | Script** toggle now works for Maze as well as
  Snake and is remembered for each game. The bot reads walls, dots, power-ups, flames, effect timers,
  lives and the clock from the game's own messages and decides once per server tick. Keys stay
  ordinary arrow key presses, so the game window must be in front. If the messages stop during a
  level, the bot plays on by vision and goes back to Script when it can follow the game again.
- **Chrome extension 1.2.0.** It also reports where the page shows its start or restart button, so
  the app can click it without searching the screen. It still sends nothing to the game. **If you
  used Script mode in 1.4.0, reload the extension** in `chrome://extensions` (check that it shows
  1.2.0), then reload the game page.
- **`maze_capture` setting (macOS).** `"maze_capture": true` in `settings.json` records the game's
  Maze messages while Maze plays by vision, for comparing the two modes. Off by default.

### Changed

- **Maze planner v24.** The planner behind Vision mode too, on every platform.
  - It leaves exactly one dot, chosen away from the others, until the level's time is up.
  - Of two routes that both arrive in time, it takes the one with more dots.
  - It avoids clearing a level by accident when a key comes late, and enters areas that have only
    one entrance when there is room to dodge inside.
  - It saves some dots for late power-ups on levels 1 and 2.
  - It turns back less often when nothing is near. It still turns back and forth more than it should
    in some positions.
  - It can use a power-up as a way out, follows blue flames with a better estimate of their speed,
    and looks for routes to diamonds that are further away.
  - When every way out is risky, it compares the risks instead of turning round at each step.
  - In Script mode it knows whether a shield is still held.
- **Snake v19.13.** Mostly Script mode: the second key of a one-cell U-turn is sent right after the
  first one lands, circling without a meal is detected and broken, no keys are sent while the snake is
  frozen, and turns after a server stall leave room for a late key. Before the first triple it eats
  food that lies on the way to an item, and the restart gate can decide as soon as the triple appears.
- **Windows Maze changes from 1.3.0** (direct hunt, level 4 and 5 safety, HUD reader) are kept on top
  of the new planner. That combination has not been tested on a live game.

### Fixed

- **Automatic restart in Script mode.** The screen search for "Începe din nou" is limited to the game
  window and stops after 40 scans per round end. If a click at the place the extension reported has
  no effect, it falls back to that search. The result card's "Ai rămas fără încercări" title no
  longer counts as "no attempts left" while the restart button is shown.

## [1.4.0]

Snake planner v19.12, a new Script mode for Snake on macOS, a restart gate, and Maze fixes. In 70
live rounds on macOS with v19.8, 56% of rounds finished level 5; finished rounds averaged about 16
million points and the best scored about 38 million (1.3.0's best was about 2.17 million). The
Snake changes have only been tested live on macOS.

### Added

- **Script mode (macOS, Snake).** A **Vision | Script** toggle sits next to Auto | Maze | Snake.
  Script reads the game's own WebSocket messages through a small read-only Chrome extension that
  ships inside the app (and in the disk image's `Chrome Extension` folder) and forwards them to the
  app on `127.0.0.1`. Keys stay ordinary arrow key presses and the round restart stays an on-screen
  click, so the game window must be in front. Load the extension once with **Load unpacked**, press
  Start, then reload the game page. On Windows and Linux the toggle is hidden and the app uses
  Vision. Setup and troubleshooting: `arena_bot/direct/README.md`.
- **Restart gate (Snake, both modes).** At the first triple pickup the bot checks the score just
  before it (doubled while the x50 combo can still fire). Below `snake_restart_threshold` in
  `settings.json` (default 300) it ends the round on purpose and a new one starts. `0` keeps every
  round. A round the bot joined part-way is always kept.
- **Automatic restart in Script mode.** When a round ends, the app finds "Începe din nou" on screen
  and clicks it once. If no round starts within 45 s, it asks you to press it.
- **Error pages (Snake).** When the game site replaces the page with its error page, the bot stops
  instead of waiting on it.

### Changed

- **Snake planner rewritten (v19).** It now takes the shortest route through every item on the
  board and then the food, and only detours when the snake could not get back to its own tail.
  The helmet and the lightning bolt are taken on every level; an uncollected lightning bolt blocks
  new items. One-cell U-turns are sent as a pair of keys.
- **End of level and end of round.** No meals near the end of levels 1-4, where a new item would be
  wiped by the level end and still count against the round's limits. After the round's tenth triple
  the bot plays for safety until level 5 ends, because a round only counts when all five levels are
  finished. The first three score items are kept of one kind to earn the x2 combo, and pickups are no
  longer counted twice when the score is read before the board shows them.
- **Display freezes.** After a freeze the bot resynchronises its timing, can make one escape turn
  during the freeze, and handles keys sent during it more carefully.
- **macOS speed.** Snake runs cache the permission checks for a second, reuse the window check made
  right before a key, and run the capture and worker threads at interactive priority.
- **Maze (v16.12+).** A board read as a slightly too wide lattice is snapped to the known board
  size instead of being rejected as clipped. The edge-banner reading is off again (it saw phantom
  dots in the top row and could clear a level early). A blinking item no longer turns its cell into
  a wall for a frame. The Windows changes from 1.3.0 stay as they were.

## [1.3.0]

Snake planner v18.1, a much steadier Snake mode, plus Maze improvements for Windows and a new
Auto mode. In live rounds on macOS, v18.1 reached level 5 in 5 of 7 rounds and played the level-5
clock to the end in 2 of them. Its best round scored about 2.17 million points (1.2.0's best was
about 290,000). One of the 7 rounds ended because the game site showed an error page, not because
of the bot. The Snake changes have only been tested live on macOS so far.

### Added

- **Auto mode.** The game toggle is now **Auto | Maze | Snake**. Auto, the default, plays
  whichever game is open and switches when you change games. It tells the games apart by the
  page's "IQOS Maze | IQOS Flow" tabs, by text that only one game shows, or by the board, and it
  only looks while no round is being played. After 4 switches in a minute it stops and asks you to
  press Start. Choosing Maze or Snake turns Auto off. The choice is remembered.
- **Whole-route planning for Snake.** A new decision core plans the whole route to the next target
  and sticks to it instead of replanning on every frame. It knows where the body will be by the
  time the head gets to each cell, and it prefers turns that stay safe even if the key lands one
  cell early or late. It notices when the snake keeps circling near the food and breaks the loop.
- **Display freezes.** Sometimes the browser stops redrawing the board for a moment while the game
  keeps running. The bot now notices identical frames, keeps track of where the snake must be,
  sends only the turns needed to avoid a wall or the body, and catches up as soon as a new frame
  arrives, even when the snake has jumped several cells in the meantime.
- **Capture hangs (macOS).** A screen capture call once hung for 30 seconds in a live round and
  no key could be sent. In Snake mode the capture now runs on its own thread with a 0.25 s
  deadline. A late frame counts as a frozen one, so steering continues, and a capture that stays
  stuck is restarted with another macOS capture API. Windows and Linux capture as before.
- **Board checks.** A Snake board that is partly cut off is located again. No keys are sent on a
  board that is not the 21 x 14 game board, such as the intro preview or a dialog.

### Changed

- **Points first.** The triple (score x 3) gets a route that arrives in time, ahead of everything
  else, then +50 and +10. The first three score items are kept of one kind to earn the game's
  one-time x2 combo. The lightning bolt and the scissors come after the score items. When an item
  is about to disappear and the bot is not taking it, the bot eats the next food just after the item
  has gone, because the game only spawns a new item at a meal when no other item is on the board.
  On level 5, food routes need a wider safety margin.
- **Helmet.** The helmet is no longer a target: the bot runs over it when it is in the way and
  still follows the wall wrap while it is active.
- **Timing.** The bot learns the game's speed from every move. A sudden change in the measured
  speed is only believed once several moves agree. Timing saved in earlier sessions is checked
  against each level's normal speed when it is loaded, and no timing is saved while the lightning
  is active. The input delay is learned from the first key of each turn only. Turns are aimed with
  a fixed lead, and the first moves after a level starts are not used for learning. A turn is
  recognised as soon as the head starts to turn, about 60 ms earlier than before.
- **Turns at a wall.** When the cell ahead is a wall, a barrier or the body, the game waits a moment
  for a turn key. The bot now plans with this in mind, sends that turn at once instead of waiting
  for the previous key to show, and sends it again if the move is overdue.
- **Snake start button.** The intro card is now confirmed by the selected "IQOS Flow" tab. In a
  live window the Snake game art under the card was often cut off, so the old check failed.

### Fixed

- **The helmet stopped the bot.** While the helmet is active the board's border changes colour,
  and the bot took that for a lost board and stopped steering. The border is now only checked
  when the board is located.
- **Tail and body errors.** Cells the tail has just left are no longer treated as body. A sudden
  drop in the visible length is only believed once it lasts a few frames (or straight away after
  the scissors); until then the missing part is rebuilt from earlier frames. A ring next to the
  neck at the start of a level is read as food, not body.
- **Keys that could kill.** The bot never sends the reverse of the current heading or of the
  turn still in flight. When a chained turn would now hit a wall, it sends the straight key that
  cancels it. No key goes out once the snake has stopped moving (death screen) or in the last
  moments of a level.
- **Waiting for a key to show.** The wait for a turn to appear on screen is shorter, and it
  never runs while the snake is heading into a wall.
- **Missed food.** When a turn lands one cell late and the snake passes the food, the route goes
  back for it.

### Maze on Windows

Based on PR #1 by @Vladica777.

- **Faster capture on Windows.** Maze frames are captured at 1.5 pixels per CSS pixel instead of 2.
  `ARENA_NATIVE_DPR` still overrides it.
- **Lives and score.** The HUD is read more reliably on every OS. Words are grouped into rows by
  their height on screen, "o", "i" and "l" inside numbers are read as digits, the strip is a little
  wider, and the lives pill is read a second time when the first read finds no lives.
- **Small hidden patches (Windows).** The bot keeps playing when a small part of the board (12
  cells or fewer) is covered, instead of skipping the frame.
- **Direct hunt (Windows).** While the blue flames can be eaten, the bot takes the shortest safe
  route to the nearest one. It never clears the level early (one dot always stays) and never
  hunts while a diamond is on the board.
- **Levels 4 and 5 (high input delay).** Extra safety margins apply when the measured key delay is
  360 ms or more. Before a measurement exists, they are on for Windows.
- On macOS, Maze play is unchanged: these options are off there. The profile keys
  `maze_small_patch`, `maze_direct_hunt` and `maze_l45_safety` turn them on or off on any OS.
- The decision recorder keeps the raw HUD text and counts why early turn keys were held back.

## [1.2.0]

A much stronger Snake mode (snake planner v12): it now plays level after level, with barriers,
recognises every bonus item, and avoids the traps that ended most rounds in 1.1.0. In live rounds
on macOS it has reached level 5 and about 290,000 points. Windows and Linux use the same code but
have still not been tested on a live game. Maze play is unchanged.

### Added

- **Levels 2 and up, with barriers.** When level 1's timer runs out with the snake alive, the game
  moves on to the next level by itself, and from level 2 on the board has dark grey bars of 3-4
  cells. 1.1.0 took every level-2 board for an overlay and stopped steering; the bars are now
  recognised as walls and the bot keeps playing through the level changes. The learned timing is
  kept per level, because the game speeds up from level to level.
- **Snake start and retry buttons, found like in Maze mode.** The Snake page shows an intro card
  ("Premii zilnice garantate") with an **"Începe acum"** button before the game starts. The bot now
  presses it in Snake mode, and only when the Snake game art is next to the card (another game's
  page uses the same card). After a lost round, the Snake result card ("... nu ai completat
  nivelul." above **"Începe din nou"**) is recognised anywhere in the window, as the Maze card
  is, and the quick search around the board covers the same padded area as in Maze mode, so a
  card reaching past the board is found within half a second. It works with the text recognition
  of every OS (on Linux, Tesseract now also reads dark labels on light buttons). Maze mode is
  unchanged.
- **Per-game recording retention.** Snake and Maze recordings each get their own budget (1.5 GB
  each, 300 MB for anything else), so a night of Snake no longer deletes your Maze recordings.
  The oldest games of that type go first, the game being recorded is never deleted. It works in
  the recorder folder of every OS's log directory.
- The recorder logs level changes and barrier layouts; `flow_facts` reports them.

### Changed

- **New app icon.** A flat mark replaces the robot: one route on a 5 x 5 grid that reads as a
  snake and as a maze corridor, ending one cell short of a dot. It is used for the macOS app, the
  Windows executable (with sharp small sizes) and the Linux AppImage. The README banner has a
  light and a dark version.
- **Key hold and timing learning.** Each Snake key is still held for 70 ms, and the bot keeps
  learning the game's tick and its own input delay while it plays. Two turns in a row are no
  longer chained when that keeps landing late, the send timing keeps enough slack at the faster
  levels, and a turn that would be fatal if it landed one cell early is aimed later.
- **Bonus items: recognition and policy.** Every item is recognised from its colour and shape,
  also while the board is briefly hard to read. The **triple multiplies the score by 3** (measured:
  29 of 29 pickups), so it is always taken when it can be reached in time, ahead of food and +50.
  +10, +50, the helmet and the scissors are taken when worth the detour, the helmet's wall wrap is
  followed from the board's border colour, and the lightning bolt and the snowflake are avoided. A detour to an item is taken only if the snake,
  grown by everything it eats on the way, can still get back safely.
- **Board continuity.** When parts of the snake are hidden for a moment (a meal, an item, the edge
  crossing under the helmet), the full body is rebuilt from the previous frames instead of being
  dropped. Rings next to the body that belong to a coiled tail are counted as body, not food.
  The board was unreadable 23 % of the time in 1.1.0 and about 3 % now.
- **Length estimate.** The bot keeps its own count of the snake's length (one more per meal,
  halved by the scissors) and, when the visible body is shorter, plans as if the missing part of
  the tail were still there, so it no longer steers on a body shorter than the real one.

### Fixed

- **Running into its own tail.** In this game the cell the tail is leaving still counts as body
  on that tick. The planner treated it as free, which caused most of the self-collisions; it is
  now solid.
- **U-turns at the edge.** The snake no longer turns into the edge row or column with a one-wide
  U-turn that needs a second key on the very next tick when a safe alternative exists. Food at the
  edge is approached along the edge.
- **Traps.** Turns beside a dead end (a pocket between a bar, a wall or its own body that needs an
  immediate second turn) are avoided, and when the snake has to follow its tail it prefers moves
  that keep a way out.
- **Snowflake.** When the snake does pick up a snowflake, the bot no longer waits a fixed 5 seconds:
  as soon as the snake moves again it steers again (a snake that kept moving used to run into a wall).
- **Intro animation.** The animated snake on the Snake page is no longer played as if it were a
  round (it is ignored until the score, timer or level appear).

## [1.1.0]

Windows and Linux support, through a new platform layer, and a working Snake mode.

### Fixed

- **Snake mode turns again.** The snake game reads the arrow keys once per animation frame, so
  1.0.0's instant key taps (key-down and key-up back to back) were usually missed and the snake
  ran into the wall after a few seconds. Snake keys are now held for 70 ms (about four frames;
  `ARENA_FLOW_KEY_HOLD_MS` changes it, `0` restores the instant tap). A new key first releases any
  key still held. This works on all three platforms. Maze keys are unchanged.
- The decision recorder now also runs in the packaged apps, as documented (it was only active
  when started from source). `ARENA_REC=0` still turns it off.
- The recorder works on Python 3.13 (a name clash with `threading.Thread` stopped it from writing).

### Added

- **Snake timing (snake planner v3).** The bot learns the game's tick and its own key-to-screen
  latency while it plays, sends each turn at the moment it lands on the planned cell, chains two
  turns in consecutive cells, and no longer stops input when one turn is missed. Learned values
  are kept per board size and level in `flow_timing.json` next to the settings file.
- **Snake items.** Bonus items are recognised from their colour and shape: +10, +50, triple
  points, the helmet (walls wrap for a while) and scissors are collected when worth the detour
  and reachable in time; the lightning bolt and the snowflake are avoided. Items no longer make
  the board recognition give up. Turns next to a wall are sent slightly earlier.

- **Windows 10/11 (x64).** Screen capture with `mss`, window detection with the Win32 API,
  arrow keys sent as hardware scan codes with `SendInput`, per-monitor DPI awareness, and the
  built-in Windows OCR engine for the HUD and the restart button (Tesseract as a fallback).
  Chrome and Edge tabs and installed web apps are recognised as the game window. The system
  and display stay awake while the bot runs.
- **Linux with an X11 session.** Capture with `mss`, window detection through the window
  manager's EWMH properties, keys and clicks through XTEST, OCR with Tesseract. Chrome,
  Chromium and Edge windows and installed web apps are recognised by their window class.
- **Wayland detection.** A Wayland session gets a clear message that explains why it is not
  supported and how to switch to an X11 session, instead of failing silently.
- **Downloads for every OS.** GitHub Actions builds `Arena-Bot-<version>-Windows-x64.zip`,
  `Arena-Bot-<version>-Linux-x64.tar.gz` and an AppImage with PyInstaller, and attaches them
  to the release with `SHA256SUMS.txt`. The unit tests run on Linux, Windows and macOS for
  every push.
- `--self-check` checks the modules of the running OS and prints the desktop backend.
  Windowed builds can write its output to `$ARENA_BOT_REPORT`.

### Changed

- The macOS capture, input, window, OCR and App Nap code moved behind a common interface in
  `arena_bot/platform/`, without changes in behaviour. `arena_bot.native` re-exports the
  same names as before.
- Settings and logs use the usual folders on each OS (see the README). macOS paths are unchanged.
- On scaled Windows and Linux displays, captures for the game's vision are resampled to the
  pixel density the recognisers were tuned on (Retina, about two pixels per CSS pixel), and
  the restart-button search margins follow the display scale.
- The single-instance lock also works on Windows.
- `flow_facts` (the recorder summary for Snake) reports turn timing and items.

## [1.0.0]

First public release: one macOS app that plays a browser maze game and a browser snake game by
watching the screen.

- Maze | Snake toggle in one window; the app remembers the last mode.
- Maze planner: time-indexed safe paths around moving hazards, power-up handling, and adaptation
  to the board size and the measured input delay.
- Snake planner: a Hamiltonian cycle with safe shortcuts, plus BFS routing checked against the
  snake's own tail.
- Works in Chrome or the installed IQOS CLUB web app.
- Safe by default: opens Stopped, and pauses when the game is not in front, the display sleeps or
  locks, or the board moves off-screen.
- Instance lock, local decision recorder (`ARENA_REC=0` turns it off), low CPU use.
- macOS 13 or later on Apple silicon; Python and all libraries bundled in the app.
