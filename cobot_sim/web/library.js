"use strict";

// The server supplies relative paths within a single directory. Only the
// selected recording gets a video URL, even when a batch has many episodes.
function recordingLibrary() {
  let folders = [], active, content, visible = [], selected, request = 0;
  const params = new URLSearchParams(location.search);
  const storageKey = "cobot.recording";
  let saved = {};
  try { saved = JSON.parse(localStorage.getItem(storageKey)) || {} } catch {}
  const project = folder => folder.path.split("/")[0];
  const full = path => content.base + "/" + path;
  const option = (text, value) => new Option(text, value);

  function remember(row) {
    saved = {folder: active.path, file: row.path};
    try { localStorage.setItem(storageKey, JSON.stringify(saved)) } catch {}
    const url = new URL(location.href);
    const alias = active.legacy_query;
    if (alias) url.searchParams.delete(alias);
    url.searchParams.set("folder", saved.folder);
    url.searchParams.set("file", saved.file);
    url.hash = "files";
    history.replaceState(null, "", url);
  }

  function configure(listing, reportPath) {
    folders = listing.folders;
    const groups = new Map();
    for (const folder of folders) {
      const key = project(folder);
      if (!groups.has(key)) groups.set(key, key === "." ? "根目录" : key);
      if (folder.path === key && folder.name) groups.set(key, folder.name + " · " + key);
    }
    $("project").replaceChildren(...Array.from(groups, ([id, name]) => option(name, id)));
    const target = folders.find(f => reportPath && f.reports.includes(reportPath)) ||
      folders.find(f => f.path === active?.path) ||
      folders.find(f => f.path === params.get("folder")) ||
      folders.find(f => f.legacy_query && params.has(f.legacy_query)) ||
      folders.find(f => f.path === saved.folder) ||
      folders.find(f => f.episodes || f.videos) || folders[0];
    if (!target) {
      request++;
      active = undefined;
      $("project").disabled = true;
      show("batchField", false);
      set("folderCounts", "暂无项目");
      set("folderPath", "在 runs 下添加项目文件夹，再点击「刷新资源」。");
      clear("没有可浏览的文件");
      return;
    }
    $("project").disabled = false;
    $("project").value = project(target);
    batches(target, reportPath);
  }

  function batches(target, reportPath) {
    const matches = folders.filter(f => project(f) === val("project"));
    $("batch").replaceChildren(...matches.map(f => {
      const name = f.path.split("/").slice(1).join("/") || "项目根目录";
      return option(name + " · " + (f.episodes ? f.episodes + " 条" : f.videos ? f.videos + " 个视频" : "仅报告"), f.path);
    }));
    show("batchField", matches.length > 1 || matches[0].path.includes("/"));
    $("batch").value = (target || matches[0]).path;
    openFolder(reportPath);
  }

  function clear(message) {
    selected = undefined;
    visible = [];
    content = undefined;
    $("fileSearch").disabled = true;
    $("recordings").replaceChildren();
    $("reports").replaceChildren();
    set("report", "");
    set("matchCount", "");
    show("reportPanel", false);
    empty(message);
  }

  function empty(message) {
    $("episode").value = "";
    $("movies").replaceChildren();
    $("recordPrev").disabled = $("recordNext").disabled = true;
    show("episodeActions", false);
    show("teachingStats", false);
    set("recordingTitle", "录像预览");
    set("recordingPath", "");
    set("listMessage", message);
    show("listMessage", true);
    loadMovie(message);
  }

  async function openFolder(reportPath) {
    const token = ++request;
    const folder = folders.find(f => f.path === val("batch"));
    const same = folder.path === active?.path;
    const focus = same ? selected?.path : !active ? params.get("file") : null;
    const oldNumber = !active && folder.legacy_query ? params.get(folder.legacy_query) : null;
    const oldVideo = same && val("movies");
    const oldReport = same && val("reports");
    const expanded = same && $("reportDetails").open;
    active = folder;
    if (!same) $("fileSearch").value = "";
    set("folderPath", folder.path === "." ? "runs/" : "runs/" + folder.path + "/");
    set("folderCounts", folder.episodes + " 条示教 · " + folder.videos + " 个视频");
    clear("正在读取目录…");
    try {
      const response = await fetch("/api/recordings?folder=" + encodeURIComponent(folder.path));
      const result = await response.json();
      if (token !== request || current !== "files") return;
      if (!response.ok) throw Error(result.detail || "读取目录失败");
      content = result;
      content.entries.forEach((row, i) => {
        const number = row.path.split("/").pop().match(/^episode_(\d+)\.hdf5$/i)?.[1];
        row.number = number && number.length <= 6 ? String(Number(number)).padStart(2, "0") : String(i + 1).padStart(2, "0");
      });
      $("fileSearch").disabled = !content.entries.length;
      const desired = focus || (folder.path === saved.folder && saved.file);
      const wanted = content.entries.find(r => oldNumber !== null && Number(r.number) === Number(oldNumber)) ||
        content.entries.find(r => r.path === desired);
      filter(wanted, oldVideo);
      const reports = content.reports.map(full);
      $("reports").replaceChildren(...content.reports.map(r => option(r, full(r))));
      const requested = reportPath || oldReport;
      if (reports.includes(requested)) $("reports").value = requested;
      show("reportPanel", reports.length > 0);
      set("reportCount", reports.length + " 份");
      $("reportDetails").open = !!(expanded || reportPath || !content.entries.length);
      if ($("reportDetails").open && reports.length) {
        await $("reports").onchange();
        if (token === request && reportPath) $("reports").scrollIntoView({block: "center"});
      }
    } catch (error) {
      if (token === request) clear(error.message || "目录读取失败，请刷新资源");
    }
  }

  function filter(wanted, video) {
    const query = val("fileSearch").trim().toLocaleLowerCase();
    visible = content.entries.filter(row =>
      [row.number, row.label, row.path, ...row.videos].some(v => v.toLocaleLowerCase().includes(query)));
    set("matchCount", query ? visible.length + " / " + content.entries.length : visible.length + " 项");
    $("recordings").replaceChildren(...visible.map((row, index) => {
      const button = document.createElement("button");
      const id = document.createElement("span");
      id.className = "rec-id";
      id.textContent = row.number;
      const info = document.createElement("span");
      info.className = "rec-info";
      const title = document.createElement("span");
      title.textContent = row.label;
      const kind = document.createElement("span");
      kind.className = "rec-kind";
      kind.textContent = row.video_only ? "独立录像" : "HDF5 · " +
        (row.videos.length ? row.videos.length + " 个视频" : "暂无录像");
      info.append(title, kind);
      button.append(id, info);
      button.title = row.path;
      button.onclick = () => select(index);
      return button;
    }));
    if (!visible.length) {
      selected = undefined;
      empty(query ? "没有匹配的文件" : "此目录没有示教或录像");
      return;
    }
    select(Math.max(0, visible.indexOf(wanted)), video);
  }

  function select(index, video) {
    const row = visible[index];
    if (!row) return;
    selected = row;
    const list = $("recordings"), button = list.children[index];
    list.querySelector("[aria-current]")?.removeAttribute("aria-current");
    button.setAttribute("aria-current", "true");
    const offset = button.getBoundingClientRect().top - list.getBoundingClientRect().top;
    if (offset < 0 || offset + button.offsetHeight > list.clientHeight)
      list.scrollTop += offset - (list.clientHeight - button.offsetHeight) / 2;
    show("listMessage", false);
    $("recordPrev").disabled = index === 0;
    $("recordNext").disabled = index === visible.length - 1;
    set("recordingTitle", row.number + " · " + row.label);
    set("recordingPath", row.path);
    $("episode").value = row.video_only ? "" : full(row.path);
    show("episodeActions", !row.video_only);
    show("teachingStats", false);
    show("setReplay", active.replay !== false);
    show("checkTeachingButton", active.teaching !== false);
    if (!row.video_only) {
      $("download").href = resource(val("episode"));
      $("caldata").value = val("episode");
    }
    const previous = (video || val("movies")).split("/").pop();
    $("movies").replaceChildren(...row.videos.map(path => option(path, full(path))));
    const match = row.videos.find(p => full(p) === video) || row.videos.find(p => p.split("/").pop() === previous);
    if (match) $("movies").value = full(match);
    loadMovie("暂无对应录像，可点击「生成视频」");
    remember(row);
  }

  function loadMovie(message) {
    const path = val("movies"), player = $("movie");
    show("movie", !!path);
    show("movieEmpty", !path);
    show("videoBar", !!path);
    if (!path) {
      player.pause();
      player.removeAttribute("src");
      player.load();
      $("downloadMovie").removeAttribute("href");
      set("movieEmpty", message);
      return;
    }
    const url = resource(path);
    if (player.getAttribute("src") !== url) player.src = url;
    $("downloadMovie").href = url;
  }

  $("project").onchange = () => batches();
  $("batch").onchange = () => openFolder();
  $("fileSearch").oninput = () => filter(selected, val("movies"));
  $("recordPrev").onclick = () => select(visible.indexOf(selected) - 1);
  $("recordNext").onclick = () => select(visible.indexOf(selected) + 1);
  $("movies").onchange = () => loadMovie();
  $("movie").onerror = () => {
    if (!val("movies")) return;
    show("movie", false);
    show("movieEmpty", true);
    set("movieEmpty", "录像无法播放，请刷新资源或下载视频查看");
  };
  $("reportDetails").ontoggle = () => {
    if ($("reportDetails").open && val("reports") && !$("report").textContent) $("reports").onchange();
  };
  return {configure};
}
