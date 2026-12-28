// Shows the votes of a search. Every number comes from Python.
// With worlds: a tally sheet, filled in one world at a time. Without: one bar per move.

const shown = new WeakMap() // what each place shows, to avoid replaying the same search
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)")
const STEP = 600 // milliseconds between two worlds

export default function (component) {
  const { data, parentElement } = component
  const root = parentElement.querySelector(".search")
  const before = shown.get(parentElement)
  if (before && before.id === data.id && root.childElementCount) return
  if (before) before.stop()

  root.replaceChildren()
  if (!data.worlds.length) {
    shown.set(parentElement, { id: data.id, stop: () => {} })
    drawBars(root, data)
    return
  }

  const sheet = drawSheet(root, data)
  let timer = null
  let observer = null
  const stop = () => { clearTimeout(timer); observer.disconnect() }
  const play = () => {
    clearTimeout(timer)
    const last = data.worlds.length
    if (reduced.matches) return sheet.show(last)
    let step = 0
    const next = () => {
      sheet.show(step)
      if (step++ < last) timer = setTimeout(next, step === 1 ? 250 : STEP)
    }
    next()
  }
  sheet.show(0)
  sheet.replay.onclick = play
  // Wait until the reader can see it.
  observer = new IntersectionObserver(entries => {
    if (!entries.some(entry => entry.isIntersecting)) return
    observer.disconnect()
    play()
  }, { threshold: 0.2 })
  observer.observe(root)
  shown.set(parentElement, { id: data.id, stop })
}

function element(tag, className, text) {
  const node = document.createElement(tag)
  node.className = className
  if (text !== undefined) node.textContent = text
  return node
}

// --- Tally sheet ---

function worldRow(world) {
  const row = element("tr", "world")
  const hand = element("td", "hand")
  const cards = element("div", "")
  for (const card of world.hand) {
    const image = document.createElement("img")
    image.src = card.src
    image.alt = card.label
    cards.append(image)
  }
  hand.append(cards)
  row.append(hand)
  const most = Math.max(...world.visits)
  for (const visits of world.visits) {
    const cell = element("div", visits === most ? "cell best" : "cell")
    const bar = element("i", "")
    bar.style.setProperty("--part", `${100 * visits / most}%`)
    cell.append(element("span", "", visits), bar)
    const holder = element("td", "")
    holder.append(cell)
    row.append(holder)
  }
  return row
}

function drawSheet(root, data) {
  const head = element("div", "head")
  const status = element("span", "")
  const replay = element("button", "", "Count again")
  head.append(status, replay)

  const table = element("table", "sheet")
  table.style.minWidth = `${122 + 92 * data.moves.length}px`
  const titles = element("tr", "")
  titles.append(element("th", "hand", "Imagined hand"))
  for (const move of data.moves) titles.append(element("th", "", move.label))
  const rows = data.worlds.map(worldRow)
  const total = element("tr", "total")
  total.append(element("td", "", "All votes"))
  const cells = data.moves.map(() => {
    const cell = element("td", "")
    cell.append(element("b", ""), element("small", ""))
    total.append(cell)
    return cell
  })
  table.append(titles, ...rows, total)
  const scroll = element("div", "scroll")
  scroll.append(table)
  root.append(head, scroll)

  // Count the votes of the first `n` worlds.
  const show = n => {
    const finished = n === data.worlds.length
    rows.forEach((row, i) => row.classList.toggle("on", i < n))
    let sum = 0
    data.moves.forEach((move, m) => {
      const votes = data.worlds.slice(0, n).reduce((count, world) => count + world.visits[m], 0)
      sum += votes
      const [number, note] = cells[m].children
      number.textContent = votes
      note.textContent = finished ? `${move.expected}% expected` : "\u00a0"
      cells[m].classList.toggle("chosen", finished && m === data.chosen)
    })
    status.textContent = finished ? `${sum} simulations. The agent plays ${data.moves[data.chosen].label}.`
      : `${n} of ${data.worlds.length} worlds, ${sum} simulations`
  }
  return { show, replay }
}

// --- Bars ---

function drawBars(root, data) {
  const fills = data.moves.map((move, i) => {
    const row = element("div", i === data.chosen ? "vote played" : "vote")
    const track = element("div", "track")
    const fill = element("div", "fill")
    track.append(fill)
    row.append(element("div", "label", move.label),
      element("div", "count", `${move.visits} votes, ${move.expected}% expected`), track)
    root.append(row)
    return fill
  })
  requestAnimationFrame(() => requestAnimationFrame(() => fills.forEach((fill, i) => {
    fill.style.width = `${100 * data.moves[i].visits / data.total}%`
  })))
}
