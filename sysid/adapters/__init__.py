"""Explicit adapter registry. No dynamic import paths from recording metadata.

A future transport adds a small adapter and a reviewed registry entry. Robot
names, topology and SDK payload conversion never enter shared algorithms.
"""


def validate_adapter(c):
    name = c["transport"].get("adapter")
    if name == "z1_sdk_udp":
        from .z1_transport import validate_contract

        validate_contract(c)
        return name
    if name == "b1_sdk":
        from .b1_transport import validate_contract

        validate_contract(c)
        return name
    if name != "go2_sdk2":
        raise ValueError(
            f"Unsupported transport adapter: {name!r}; supported: go2_sdk2, b1_sdk, z1_sdk_udp"
        )
    if c["transport"].get("motor_mode") != 1:
        raise ValueError("Go2 SDK2 adapter requires PMSM motor mode 1")
    return name


def create_transport(c, interface, on_state, on_stop=None):
    name = validate_adapter(c)
    if name == "z1_sdk_udp":
        from .z1_transport import Z1Transport

        return Z1Transport(c, interface, on_state, on_stop=on_stop)
    if name == "go2_sdk2":
        from .go2_transport import Go2Transport

        return Go2Transport(c, interface, on_state, on_stop=on_stop)
    if name == "b1_sdk":
        from .b1_transport import B1Transport

        return B1Transport(c, interface, on_state, on_stop=on_stop)
    raise ValueError(f"Unsupported transport adapter: {name}")
