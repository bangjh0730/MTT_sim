def apply_births(env, schedule):
    """Spawn this slot's scheduled target, if any (unknown to the agent)."""
    return [env.spawn_target()] if env.t in schedule.births else []
