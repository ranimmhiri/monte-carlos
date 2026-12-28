// Background music, sound effects and their two switches. The player lives in `window`, so the
// music goes on from one page of the app to the next.

const MUSIC = 0.2 // soft: the effects must stand out
const DUCKED = 0.06 // while an effect plays
const EFFECTS = { shuffle: 1.6, chkobba: 1.1, winner: 0.85, loser: 1.7 } // the files are not equally loud
const FADE = 1.5 // seconds shared by the end and the start of the music

export default function (component) {
  const { data, parentElement } = component
  const player = window.chkobbaSound ??= createPlayer(data)
  const root = parentElement.querySelector(".switches")
  if (!root.childElementCount) {
    root.append(
      createSwitch(player, "music", "Music", "M9 18V5l11-2v13M9 18a3 3 0 1 1-3-3 3 3 0 0 1 3 3zM20 16a3 3 0 1 1-3-3 3 3 0 0 1 3 3z"),
      createSwitch(player, "effects", "Effects", "M4 9v6h4l6 5V4L8 9zM18 8a6 6 0 0 1 0 8"),
    )
  }
  return placeInBar(parentElement.host ?? parentElement)
}

// --- Switches ---

function createSwitch(player, name, label, path) {
  const button = document.createElement("button")
  button.role = "switch"
  button.title = button.ariaLabel = label
  button.innerHTML = `<svg viewBox="0 0 24 24" aria-hidden="true"><path d="${path}"/></svg><span>${label}</span><i></i>`
  const show = () => { button.ariaChecked = String(player.on[name]) }
  button.onclick = () => { player.toggle(name); show() }
  show()
  return button
}

// Stay on the left of Streamlit's own buttons, whose width depends on where the app runs.
function placeInBar(host) {
  const holder = host.closest(".st-key-sound")
  const bar = document.querySelector('[data-testid="stToolbar"]')
  if (!holder || !bar) return
  const place = () => {
    const parts = ["stToolbarActions", "stAppDeployButton", "stMainMenu"]
      .flatMap(id => [...document.querySelectorAll(`[data-testid="${id}"]`)])
      .map(node => node.getBoundingClientRect()).filter(rect => rect.width > 0)
    const left = Math.min(window.innerWidth - 16, ...parts.map(rect => rect.left))
    holder.style.right = `${window.innerWidth - left + 12}px`
  }
  place()
  const sizes = new ResizeObserver(place)
  sizes.observe(bar)
  const changes = new MutationObserver(place)
  changes.observe(bar, { childList: true, subtree: true })
  return () => { sizes.disconnect(); changes.disconnect() }
}

// --- Player ---

function createPlayer(urls) {
  const sounds = {}
  for (const [name, url] of Object.entries(urls)) sounds[name] = load(url)
  const player = { on: { music: read("music"), effects: read("effects") }, context: null, played: [] }
  let music = null // volume of the music
  let effects = null
  let quietUntil = 0

  const setMusic = () => {
    if (!music) return
    const now = player.context.currentTime
    const level = !player.on.music ? 0 : now < quietUntil ? DUCKED : MUSIC
    music.gain.setTargetAtTime(level, now, 0.15)
  }

  // Browsers allow sound only after a click or a key.
  const unlock = async () => {
    if (player.context) return player.context.resume()
    const context = player.context = new AudioContext()
    music = context.createGain()
    music.gain.value = 0
    music.connect(context.destination)
    effects = context.createDynamicsCompressor() // no crackle when two effects meet
    effects.connect(context.destination)
    const source = context.createBufferSource()
    source.buffer = seamless(await sounds.jazz)
    source.loop = true
    source.connect(music)
    source.start()
    setMusic()
  }
  for (const event of ["pointerdown", "keydown"]) window.addEventListener(event, unlock, true)

  // `times` repeats the sound, for several cards dealt one after the other.
  const play = async ({ name, delay = 0, times = 1 }) => {
    const { context } = player
    if (!player.on.effects || context?.state !== "running") return
    const start = context.currentTime + delay / 1000
    const buffer = await sounds[name]
    if (player.played.some(other => other.name === name && Math.abs(other.start - start) < 0.3)) return
    player.played = [...player.played.slice(-9), { name, start }]
    for (let i = 0; i < times; i++) {
      const source = context.createBufferSource()
      const volume = context.createGain()
      source.buffer = buffer
      volume.gain.value = EFFECTS[name]
      source.connect(volume).connect(effects)
      source.start(Math.max(context.currentTime, start + i * 0.12))
    }
    const end = start + times * 0.12 + buffer.duration
    setTimeout(() => { quietUntil = Math.max(quietUntil, end); setMusic() }, delay)
    setTimeout(setMusic, 1000 * (end - context.currentTime) + 60)
  }
  window.addEventListener("chkobba-sound", event => play(event.detail))

  player.toggle = name => {
    player.on[name] = !player.on[name]
    try { localStorage.setItem(`chkobba-${name}`, player.on[name] ? "on" : "off") } catch { /* private */ }
    setMusic()
  }
  return player
}

function read(name) {
  try { return localStorage.getItem(`chkobba-${name}`) !== "off" } catch { return true }
}

async function load(url) {
  const answer = await fetch(new URL(url, document.baseURI))
  // This context only decodes: it needs no click.
  return new OfflineAudioContext(2, 1, 44100).decodeAudioData(await answer.arrayBuffer())
}

// The file ends with a silence. Cut it, and blend the end into the start: the loop never stops.
function seamless(buffer) {
  const rate = buffer.sampleRate
  const channels = Array.from({ length: buffer.numberOfChannels }, (_, c) => buffer.getChannelData(c))
  let end = buffer.length
  const step = Math.round(rate / 10)
  const level = i => Math.sqrt(channels[0].subarray(i, i + step).reduce((sum, x) => sum + x * x, 0) / step)
  while (end > step && level(end - step) < 0.05) end -= step
  const fade = Math.min(Math.round(FADE * rate), Math.floor(end / 3))
  const loop = new AudioBuffer({ length: end - fade, numberOfChannels: channels.length, sampleRate: rate })
  channels.forEach((input, c) => {
    const output = loop.getChannelData(c)
    output.set(input.subarray(0, end - fade))
    for (let i = 0; i < fade; i++) {
      const part = (Math.PI / 2) * (i / fade)
      output[i] = input[i] * Math.sin(part) + input[end - fade + i] * Math.cos(part)
    }
  })
  return loop
}
