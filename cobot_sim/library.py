"""Directory-based recording library. Paths are always relative to the runs root."""
from collections import defaultdict
import json
import os
from pathlib import Path
import re

# These are storage directories within a batch, not separate experiments.
MEDIA_DIRS = {"episode", "episodes", "data", "hdf5", "preview", "previews", "video", "videos", "reports"}
REPORTS = {"summary.json", "evaluation.json", "validation.json", "quality.json", "report.json"}
NUMBER = re.compile(r"^(?:(?:episode|video)[_-])?(\d+)(?:[_-]|$)", re.I)


def storage_dir(name):
    return name.lower() in MEDIA_DIRS or name.lower().startswith("video_")


def owner(relative):
    """Keep the first path component as project even if it is named 'data'."""
    parts = relative.parent.parts
    end = next((i for i, name in enumerate(parts) if i and storage_dir(name)), len(parts))
    return Path(*parts[:end])


def scan(root, *, batch=False):
    for directory, dirs, names in os.walk(root):
        parent = Path(directory)
        dirs[:] = [d for d in dirs if not d.startswith(".") and not (parent / d).is_symlink()
                   and (not batch or parent != root or storage_dir(d))]
        for name in names:
            if name.startswith("."):
                continue
            path = parent / name
            if path.is_symlink() or not path.is_file():
                continue
            group = {".hdf5": "episodes", ".mp4": "videos", ".pt": "checkpoints",
                     ".jpg": "images", ".png": "images"}.get(path.suffix)
            if name in REPORTS or name.endswith("-validation.json") or (
                    parent.name == "reports" and path.suffix == ".json"):
                group = "reports"
            if group:
                yield group, path


def manifest(folder):
    path = folder / "project.json"
    try:
        if path.is_symlink() or not path.is_file() or path.stat().st_size > 4_000_000:
            return {}
        obj = json.loads(path.read_text())
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def catalog(root):
    """Only index names. No HDF5 or video is opened during discovery."""
    items = {key: [] for key in ("episodes", "checkpoints", "videos", "images", "reports")}
    folders = {}
    items["replay"] = []
    for group, path in scan(root):
        items[group].append(str(path))
        if group not in ("episodes", "videos", "reports"):
            continue
        key = str(owner(path.relative_to(root)))
        if key not in folders:
            info = manifest(root / key)
            folders[key] = dict(path=key, name=info.get("name"), legacy_query=info.get("legacy_query"),
                                replay=info.get("replay", True), teaching=info.get("teaching", True),
                                episodes=0, videos=0, reports=[], modified=0)
        folder = folders[key]
        if group == "episodes" and folder["replay"]:
            items["replay"].append(str(path))
        if group == "reports":
            folder["reports"].append(str(path))
        else:
            folder[group] += 1
        try:
            folder["modified"] = max(folder["modified"], path.stat().st_mtime_ns // 1_000_000)
        except FileNotFoundError:
            pass  # The user may be reorganizing files while refreshing.
    for paths in items.values():
        paths.sort()
    items["folders"] = sorted(folders.values(), key=lambda x: (-x["modified"], x["path"]))
    return items


def natural(path):
    return [int(s) if s.isdigit() else s.casefold() for s in re.split(r"(\d+)", str(path))]


def entries(episodes, videos, labels):
    """Pair by exact stem or unique episode number, keeping unpaired videos accessible."""
    by_stem, by_number = defaultdict(list), defaultdict(list)
    clips = defaultdict(list)
    for path in episodes:
        by_stem[path.stem].append(path)
        if match := NUMBER.match(path.stem):
            by_number[int(match[1])].append(path)
    standalone = []
    for path in sorted(videos, key=natural):
        candidates = [path.stem, *reversed(path.parent.parts)]
        exact = next((by_stem[s] for s in candidates if s in by_stem), None)
        number = next((m for s in candidates if (m := NUMBER.match(s))), None)
        matches = exact or (by_number[int(number[1])] if number else episodes)
        if len(matches) == 1:
            clips[matches[0]].append(str(path))
        else:
            standalone.append(dict(path=str(path), label=path.stem, videos=[str(path)], video_only=True))
    rows = []
    for path in sorted(episodes, key=natural):
        label = labels.get(str(path))
        rows.append(dict(path=str(path), label=label if isinstance(label, str) else path.stem,
                         videos=clips[path], video_only=False))
    return rows + standalone


def recordings(root, folder):
    key = Path(folder)
    if key.is_absolute() or ".." in key.parts or any(s.startswith(".") for s in key.parts):
        raise ValueError("无效的项目目录")
    directory = root
    for part in key.parts:
        directory /= part
        if directory.is_symlink():
            raise ValueError("不支持符号链接目录")
    if not directory.is_dir() or not directory.resolve().is_relative_to(root.resolve()):
        raise FileNotFoundError(folder)
    groups = defaultdict(list)
    for group, path in scan(directory, batch=True):
        if group in ("episodes", "videos", "reports") and owner(path.relative_to(root)) == key:
            groups[group].append(path.relative_to(directory))
    labels = manifest(directory).get("labels", {})
    rows = entries(groups["episodes"], groups["videos"], labels if isinstance(labels, dict) else {})
    reports = sorted(groups["reports"], key=lambda p: (p.name != "summary.json", natural(p)))
    return dict(base=str(directory), entries=rows, reports=list(map(str, reports)))


def video_output(root, episode, uid):
    relative = episode.relative_to(root.resolve())
    folder = root.resolve() / owner(relative)
    target = folder / "videos" / episode.stem / uid
    if target.resolve() != target:
        raise ValueError("视频输出目录不能使用符号链接")
    return target
