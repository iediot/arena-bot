"""Script mode ("direct read"): game state from the page's own WebSocket messages instead of screenshots.

Read-only by design: the bot observes the game socket (through the unpacked extension in ``extension/`` or Chrome
DevTools ``Network.webSocketFrame*`` events) and sends ordinary key events. It never sends, alters or replays a
message to the game server, and it never calls a game API. See
"""
