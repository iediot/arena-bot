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

### Downloads

- macOS (Apple silicon): `Arena-Bot-1.5.0-macOS.dmg` (includes the Script mode `Chrome Extension` folder) or `Arena-Bot-1.5.0-macOS.zip`.
- Windows x64: `Arena-Bot-1.5.0-Windows-x64.zip`. Linux x64 (X11): `Arena-Bot-1.5.0-Linux-x64.tar.gz` or `.AppImage`. Script mode is macOS only.
- Checksums: `SHA256SUMS.txt`.
