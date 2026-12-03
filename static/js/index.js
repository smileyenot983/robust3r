"use strict";

const byId = (id) => document.getElementById(id);
const selectedChoice = (group) => group.querySelector('button[aria-pressed="true"]');
function bindChoices(group, onChange) {
  const buttons = [...group.querySelectorAll("button")];
  buttons.forEach((button) => {
    button.disabled = false;
    button.addEventListener("click", () => {
      if (button.getAttribute("aria-pressed") === "true") return;
      buttons.forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
      onChange();
    });
  });
}

const roomCondition = byId("room-condition");
const roomScene = byId("room-scene");
const roomVideos = byId("outage-comparison").querySelectorAll("video");
let roomChange = 0;
let roomPosition = 0;
let roomPreviousScene = selectedChoice(roomScene).dataset.value;
function showRoomCondition() {
  const change = ++roomChange;
  if (roomPreviousScene !== selectedChoice(roomScene).dataset.value) roomPosition = 0;
  else if (roomVideos[0].readyState >= 1) roomPosition = roomVideos[0].currentTime;
  roomPreviousScene = selectedChoice(roomScene).dataset.value;
  const position = roomPosition;
  const full = selectedChoice(roomCondition).dataset.value === "full";
  byId("outage-comparison").dataset.scene = selectedChoice(roomScene).dataset.value;
  const root = "robust3r_renders/norgb/" + selectedChoice(roomScene).dataset.value + "/" + (full ? "rgb_depth" : "midskip") + "/";
  roomVideos.forEach((video, i) => {
    video.preload = "metadata";
    video.dataset.seekTime = String(position);
    video.addEventListener("loadedmetadata", () => {
      if (change !== roomChange) return;
      video.currentTime = Math.min(position, Math.max(0, video.duration - 1 / 12));
      delete video.dataset.seekTime;
    }, {once: true});
    setClip(video, root + methodFiles[i]);
    video.setAttribute("aria-label", methodFiles[i].slice(3) + " reconstruction of " + selectedChoice(roomScene).textContent + " with " + (full ? "full RGB-D" : "RGB outage"));
  });
  outageExplorer.select(root);
}

const experiments = {
  depth: {
    scenes: [["Table", "baddepth"], ["Room", "baddepth2"]],
    conditions: [
      ["rgb_corrupt_depth_strong", "Noisy prior", "RGB remains available and the supplied depth maps are strongly corrupted."],
      ["rgb_only", "RGB only", "All frames supply RGB. This reference omits depth and camera priors."]
    ]
  },
  camera: {
    scenes: [["Living room", "badpose"], ["Bedroom", "badpose2"]],
    conditions: [
      ["rgb_corrupt_poseintr_strong", "Noisy prior", "RGB remains available. Strong perturbations affect camera rotation, translation, focal length and principal point."],
      ["rgb_only", "RGB only", "All frames supply RGB. This reference omits depth and camera priors."]
    ]
  }
};

function setClip(video, stem) {
  video.pause();
  const version = stem.startsWith("robust3r_renders/norgb/scene0709_00/midskip/")
    ? "kitchen-alignment-v1"
    : stem.startsWith("robust3r_renders/norgb/scene0717_00/midskip/")
    ? "bedroom-alignment-v1"
    : stem.startsWith("robust3r_renders/baddepth2/") ? "scene0718-v1" : "light-v3";
  video.poster = "static/images/frames/" + stem + ".webp?v=" + version;
  video.src = stem + ".mp4?v=" + version;
  video.load();
}

const comparison = byId("comparison");
const condition = byId("condition");
const scene = byId("scene");
const methodFiles = ["01_Robust3R", "02_Pow3R", "03_MapAnything"];
const priorExplorer = new ComparisonExplorer(byId("sensor-failures"), comparison);
const outageExplorer = new ComparisonExplorer(byId("rgb-outage"), byId("outage-comparison"));
let task = "depth";
bindChoices(roomCondition, showRoomCondition);
bindChoices(roomScene, showRoomCondition);
showRoomCondition();

function showComparison() {
  const experiment = experiments[task];
  const folder = experiment.scenes[Number(selectedChoice(scene).dataset.value)][1];
  const [conditionFolder] = experiment.conditions[Number(selectedChoice(condition).dataset.value)];
  const root = "robust3r_renders/" + folder + "/" + conditionFolder + "/";
  comparison.querySelectorAll("video").forEach((video, i) => setClip(video, root + methodFiles[i]));
  priorExplorer.select(root);
}

document.querySelectorAll("[data-task]").forEach((button) => {
  button.addEventListener("click", () => {
    if (task === button.dataset.task) return;
    task = button.dataset.task;
    const experiment = experiments[task];
    scene.querySelectorAll("button").forEach((button, i) => {
      button.textContent = experiment.scenes[i][0];
    });
    document.querySelectorAll("[data-task]").forEach((item) => item.setAttribute("aria-pressed", String(item === button)));
    showComparison();
  });
});
bindChoices(scene, showComparison);
bindChoices(condition, showComparison);

document.querySelectorAll("[data-play]").forEach((button) => {
  const videos = [...byId(button.dataset.play).querySelectorAll("video")];
  const controls = button.closest(".playback-controls");
  const restart = controls.querySelector("[data-restart]");
  const playing = () => videos.every((video) => !video.paused && !video.ended);
  let playRequest = 0;
  controls.hidden = videos.every((video) => video.hidden);

  function updateLabel() {
    button.textContent = playing() ? "Pause" : "Play";
    button.setAttribute("aria-pressed", String(playing()));
  }
  videos.forEach((video) => {
    ["play", "pause", "ended", "error"].forEach((event) => video.addEventListener(event, updateLabel));
    video.addEventListener("emptied", () => {
      playRequest += 1;
      updateLabel();
    });
  });
  button.addEventListener("click", async () => {
    const request = ++playRequest;
    if (playing()) {
      videos.forEach((video) => video.pause());
      return;
    }
    const position = videos[0].ended ? 0 : Number(videos[0].dataset.seekTime ?? videos[0].currentTime);
    try {
      await Promise.all(videos.map((video) => {
        if (video.readyState >= 1) video.currentTime = position;
        return video.play();
      }));
      if (request === playRequest && playing()) {
        videos.forEach((video) => { video.currentTime = position; });
      }
    } catch (error) {
      if (request !== playRequest) return;
      videos.forEach((video) => video.pause());
      if (error.name !== "AbortError") button.textContent = "Retry playback";
    }
  });
  restart.addEventListener("click", () => {
    videos.forEach((video) => { video.currentTime = 0; });
  });
  updateLabel();
});

byId("copy").addEventListener("click", async () => {
  const citation = byId("citation-text");
  const status = byId("copy-status");
  try {
    await navigator.clipboard.writeText(citation.textContent);
    status.textContent = "Citation copied.";
  } catch {
    const range = document.createRange();
    range.selectNodeContents(citation);
    const selection = window.getSelection();
    selection.removeAllRanges();
    selection.addRange(range);
    status.textContent = document.execCommand("copy") ? "Citation copied." : "Citation selected. Use your device’s copy command.";
  }
});

const showcaseTeaser = byId("showcase-teaser");
if (window.matchMedia("(max-width: 600px)").matches) {
  showcaseTeaser.src = "static/media/outage-teaser-mobile.mp4";
  showcaseTeaser.poster = "static/images/experiments/outage-teaser-mobile.webp";
  showcaseTeaser.width = 720;
  showcaseTeaser.height = 1260;
  showcaseTeaser.classList.add("teaser-mobile");
}
if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) {
  showcaseTeaser.autoplay = false;
  showcaseTeaser.pause();
}
