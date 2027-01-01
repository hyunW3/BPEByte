"""Deprecated shim: this module was renamed to `generate_online` (the loop is not
bt-specific -- it drives whatever patch rule the model was trained with). Kept so
existing imports and scripts keep working."""
from apps.aunet.generate_online import *            # noqa: F401,F403
from apps.aunet.generate_online import (            # noqa: F401
    online_decode_loop, generate_online, generate_lookahead_retok, OFFSET,
    online_bt_loop, generate_online_bt,
)
