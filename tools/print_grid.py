"""Produce an A4 landscape AprilTag 36h11 board at the configured metric scale."""
import argparse
import json
from pathlib import Path

import cv2

from cobot_sim.calibration import corners


def board_svg(board):
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_APRILTAG_36h11)
    count = board["rows"] * board["cols"]
    first = board.get("first_id", 0)
    if first < 0 or first + count > len(dictionary.bytesList):
        raise ValueError("Tag IDs outside the 36h11 dictionary")
    w, h = corners(board, first + count - 1)[2, :2] * 1000
    size = board["size_m"] * 1000
    modules = dictionary.markerSize + 2
    if w > 270 or h > 175 or board["gap_m"] * 1000 < size / modules:
        raise ValueError("Check A4 margins and leave at least one white module between tags")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="297mm" height="210mm" viewBox="0 0 297 210">',
           '<rect width="297" height="210" fill="white"/>',
           f'<g transform="translate({(297-w)/2} {(208-h)/2})">']
    for ident in range(first, first + count):
        x, y = corners(board, ident)[0, :2] * 1000
        bits = cv2.aruco.generateImageMarker(dictionary, ident, modules)
        path = "".join(f"M{u} {v}h1v1h-1z" for v, row in enumerate(bits)
                       for u, value in enumerate(row) if value == 0)
        svg.append(f'<path transform="translate({x} {y}) scale({size/modules})" d="{path}"/>')
    svg += ['</g>', '<g font-family="sans-serif" font-size="3.2" text-anchor="middle">',
            f'<text x="148.5" y="10">APRILTAG 36h11   /   IDs {first}–{first+count-1}   /   '
            f'{size:g} mm   /   PRINT AT 100%</text>',
            '<path d="M98.5 197v4m0-2h100m0-2v4" fill="none" stroke="black" stroke-width=".25"/>',
            '<text x="148.5" y="197">100 mm</text></g></svg>']
    return "\n".join(svg)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    args.output.write_text(board_svg(json.loads(args.manifest.read_text())["board"]))
