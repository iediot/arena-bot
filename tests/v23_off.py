"""The tests of older maze versions check those versions' rules: their modules run with the v23 and v24 planner
switches off."""
import arena_bot.v14_planner as VP

NAMES = ("MAZE_ALL_DOTS_V23", "MAZE_DOTS_ON_WAY_V23", "MAZE_KEEP_ONE_V23", "MAZE_SHIELD_TRUE_V24", "MAZE_CORNERED_V24",
         "MAZE_THREAT_REV_V24", "MAZE_GOLD_TURN_V24", "MAZE_FINISH_V24")
_old = []


def setUpModule():
    _old.append({n: getattr(VP, n) for n in NAMES})
    for n in NAMES:
        setattr(VP, n, False)


def tearDownModule():
    for n, v in _old.pop().items():
        setattr(VP, n, v)
