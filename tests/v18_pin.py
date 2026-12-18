"""Snake v19: test classes that check a v18 strategy layer bypassed by Controller.FLOW_SIMPLE_V19 (frozen / hold
escapes, fatal re-sends, chained core pairs, still-head keys, the core's item and helmet rules) run with the switch
off, so the v18.7 code path they test is still covered. Decorate the class with ``@v18_strategy``."""
from arena_bot.controller import Controller


def v18_strategy(cls):
    old_setup = cls.__dict__.get("setUpClass")
    old_teardown = cls.__dict__.get("tearDownClass")

    @classmethod
    def setUpClass(klass):
        klass._v19_saved = Controller.FLOW_SIMPLE_V19
        Controller.FLOW_SIMPLE_V19 = False
        if old_setup is not None:
            old_setup.__func__(klass)
        else:
            super(cls, klass).setUpClass()

    @classmethod
    def tearDownClass(klass):
        try:
            if old_teardown is not None:
                old_teardown.__func__(klass)
            else:
                super(cls, klass).tearDownClass()
        finally:
            Controller.FLOW_SIMPLE_V19 = klass._v19_saved

    cls.setUpClass = setUpClass
    cls.tearDownClass = tearDownClass
    return cls
