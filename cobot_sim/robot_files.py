"""Select a matching URDF and USD from the workspace or the shipped robot."""
from pathlib import Path

BUNDLED = Path("assets/robot")
LOCAL_URDF = Path("build/cobot.urdf")
LOCAL_USD = Path("build/usd/cobot.usd")


def default_usd():
    if LOCAL_URDF.is_file() and LOCAL_USD.is_file():
        return LOCAL_USD
    return BUNDLED / "cobot.usd"


def default_urdf(usd=None):
    # An explicit bundled USD must use its own geometry even on a calibrated host.
    if usd is None:
        usd = default_usd()
    if usd.resolve() == (BUNDLED / "cobot.usd").resolve() or not LOCAL_URDF.is_file():
        return BUNDLED / "cobot.urdf"
    return LOCAL_URDF
