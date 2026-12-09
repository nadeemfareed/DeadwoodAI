def classFactory(iface):
    from .plugin import DeadwoodAIPlugin

    return DeadwoodAIPlugin(iface)
