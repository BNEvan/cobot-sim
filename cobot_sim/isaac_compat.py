"""Process-local adaptation for Isaac Lab 3.0 with the host's Kit Warp 1.17."""


def unwrap_warp_proxies():
    import warp
    from isaaclab.utils.warp.proxy_array import ProxyArray

    if warp.__version__ != "1.17.0":
        return
    launch = warp.launch

    def unwrap(values):
        return [] if values is None else [value.warp if isinstance(value, ProxyArray) else value for value in values]

    # Kit's Warp 1.17 rejects ProxyArray in pack_arg. The Isaac Lab proxy
    # exposes the same underlying GPU allocation through its .warp accessor.
    def launch_with_arrays(kernel, dim, inputs=None, outputs=None, *args, **kwargs):
        return launch(kernel, dim, unwrap(inputs), unwrap(outputs), *args, **kwargs)

    warp.launch = launch_with_arrays
