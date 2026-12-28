// Draws the game table and animates the last move. It knows no rule of the game: Python sends
// the legal moves, and receives the index of the one that was clicked.

const memories = new WeakMap() // what each table showed last, to animate the difference
const reduced = window.matchMedia("(prefers-reduced-motion: reduce)")

export default function (component) {
  const { data, parentElement, setTriggerValue } = component
  const root = parentElement.querySelector(".game")
  const before = memories.get(parentElement)
  const rects = before ? measure(root) : null

  draw(root, data)
  connect(root, data, setTriggerValue)
  const newGame = !before || before.game !== data.game
  const nextMove = !newGame && before.number + 1 === data.number
  if (!reduced.matches) {
    if (nextMove) animateMove(root, data, before, rects)
    else if (newGame) dealCards(root, root.querySelectorAll(".card"), 0)
  }
  if (data.result && before && !before.result && !reduced.matches) showResult(root, nextMove ? 1300 : 100)
  if (newGame) {
    if (data.hand.length && !data.ending) sound(root, "shuffle", 0, 4)
  } else soundsOfMove(root, data, before, nextMove)
  memories.set(parentElement, data)
}

// --- Sounds, played by sound.js ---

function sound(root, name, delay = 0, times = 1) {
  const { top, bottom } = root.getBoundingClientRect()
  if (bottom < 0 || top > window.innerHeight) return // a table further down the page stays silent
  window.dispatchEvent(new CustomEvent("chkobba-sound", { detail: { name, delay, times } }))
}

// The delays are those of the animations below.
function soundsOfMove(root, data, before, nextMove) {
  if (nextMove) {
    if (chkobbaMade(data, before)) sound(root, "chkobba", 500)
    if (data.hand.length > before.hand.length) {
      sound(root, "shuffle", data.last.capture.length ? 1250 : 450, 3)
    }
  }
  if (data.ending && !before.ending) sound(root, data.ending, nextMove ? 1500 : 300)
}

function chkobbaMade(data, before) {
  return data.piles[data.last_player].chkobbas > before.piles[data.last_player].chkobbas
}

// --- Drawing ---

function element(tag, className, text) {
  const node = document.createElement(tag)
  node.className = className
  if (text !== undefined) node.textContent = text
  return node
}

function cardElement(card, tag = "div") {
  const node = element(tag, "card")
  const image = document.createElement("img")
  image.src = card.src
  image.alt = card.label
  image.draggable = false
  node.append(image)
  node.dataset.card = card.id
  return node
}

function side(name, pile, className) {
  const node = element("div", `side ${className}`)
  if (name) node.append(element("b", "", name))
  if (pile) {
    node.append(element("span", "count", pile.cards), `cards won`, element("br", ""))
    node.append(`chkobbas: ${pile.chkobbas}`)
  }
  return node
}

function draw(root, data) {
  root.replaceChildren()
  if (data.opponent) {
    const row = element("div", "row opponent")
    const hand = element("div", "cards")
    if (data.opponent.hand) { // only in a duel between agents
      hand.append(...data.opponent.hand.map(card => cardElement(card)))
    } else {
      for (let i = 0; i < data.opponent.cards; i++) hand.append(element("div", "card-back"))
      hand.role = "img"
      hand.ariaLabel = `${data.opponent.cards} hidden cards`
    }
    row.append(side(data.opponent.name, null, "left"), hand, side("", data.piles[1], "right pile1"))
    root.append(row)
  }

  const felt = element("div", "row felt")
  if (data.deck !== null) {
    const holder = element("div", "side")
    const deck = element("div", data.deck ? "deck" : "deck empty")
    deck.append(element("div", "card-back"))
    holder.append(deck, `deck: ${data.deck}`)
    felt.append(holder)
  }
  const table = element("div", "cards")
  table.append(...data.table.map(card => cardElement(card)))
  if (data.result) table.append(element("div", "result", data.result.text)) // end of a duel
  felt.append(table)
  if (data.deck !== null) felt.append(element("div", "side"))
  root.append(felt)

  const mine = element("div", "row mine")
  const hand = element("div", "cards")
  const tag = data.moves.length ? "button" : "div"
  hand.append(...data.hand.map(card => cardElement(card, tag)))
  if (data.result?.trophy) {
    const trophy = element("img", "trophy")
    trophy.src = data.result.trophy
    trophy.alt = "A golden trophy"
    hand.append(trophy)
  }
  if (data.piles) mine.append(side(data.player, null, "left"), hand, side("", data.piles[0], "right pile0"))
  else mine.append(hand)
  root.append(mine)

  const status = element("div", "status")
  status.ariaLive = "polite"
  root.append(status, element("div", "options"), element("div", "burst", "Chkobba! شكبّة"))
}

// --- Choosing a move ---

function describe(move) {
  if (!move.capture.length) return `Place ${move.card.label} on the table`
  return `${move.card.label} takes ${move.capture.map(card => card.label).join(" + ")}`
}

function connect(root, data, setTriggerValue) {
  const status = root.querySelector(".status")
  const options = root.querySelector(".options")
  const movesOf = id => data.moves.filter(move => move.card.id === id)
  const show = moves => {
    const targets = new Set(moves.flatMap(move => move.capture.map(card => card.id)))
    for (const node of root.querySelectorAll(".felt .card")) {
      node.classList.toggle("target", targets.has(node.dataset.card))
    }
  }
  const idle = () => {
    show([])
    if (data.status !== null) status.textContent = data.status
    else if (data.hint !== null) status.textContent = `Hint: ${describe(data.moves[data.hint])}`
    else if (data.moves.length) status.textContent = "Your turn: click a card in your hand"
    else status.textContent = data.opponent && data.opponent.cards ? `${data.opponent.name} is thinking…` : ""
  }
  const play = move => {
    for (const button of root.querySelectorAll("button")) button.disabled = true
    setTriggerValue("played", { move: data.moves.indexOf(move), number: data.number })
  }

  idle()
  if (data.hint !== null) {
    const id = data.moves[data.hint].card.id
    root.querySelector(`.mine [data-card="${id}"]`).classList.add("hinted")
  }
  for (const button of root.querySelectorAll(".mine button")) {
    const moves = movesOf(button.dataset.card)
    const preview = () => {
      if (options.childElementCount) return
      show(moves)
      status.textContent = moves.map(describe).join("  or  ")
    }
    button.onmouseenter = button.onfocus = preview
    button.onmouseleave = button.onblur = () => { if (!options.childElementCount) idle() }
    button.onclick = () => {
      if (moves.length === 1) return play(moves[0])
      for (const other of root.querySelectorAll(".mine button")) {
        other.classList.toggle("selected", other === button)
      }
      status.textContent = "Several moves are possible: choose one"
      show(moves)
      options.replaceChildren(...moves.map(move => {
        const option = element("button", "", describe(move))
        option.onmouseenter = option.onfocus = () => show([move])
        option.onclick = () => play(move)
        return option
      }))
    }
  }
}

// --- Animations ---

function box(node, origin) {
  const rect = node.getBoundingClientRect()
  return { x: rect.left - origin.left, y: rect.top - origin.top, width: rect.width, height: rect.height }
}

function measure(root) {
  const origin = root.getBoundingClientRect()
  const cards = {}
  for (const node of root.querySelectorAll("[data-card]")) cards[node.dataset.card] = box(node, origin)
  const back = root.querySelector(".opponent .cards > :last-child")
  return { cards, opponent: back && box(back, origin) }
}

function shift(from, to) {
  const x = from.x + from.width / 2 - to.x - to.width / 2
  const y = from.y + from.height / 2 - to.y - to.height / 2
  return `translate(${x}px, ${y}px) scale(${from.width / to.width})`
}

function slide(node, from, to, options) {
  return node.animate([{ transform: shift(from, to) }, { transform: "none" }],
    { duration: 420, easing: "cubic-bezier(.2,.8,.3,1)", fill: "backwards", ...options })
}

function dealCards(root, nodes, delay) {
  const origin = root.getBoundingClientRect()
  const deck = root.querySelector(".deck")
  const from = deck ? box(deck, origin) : null
  Array.from(nodes).forEach((node, i) => {
    const to = box(node, origin)
    const start = from ? shift(from, to) : "translateY(-30px) rotateY(90deg)"
    node.animate([{ transform: start, opacity: 0 }, { transform: "none", opacity: 1 }],
      { duration: 380, delay: delay + 70 * i, easing: "ease-out", fill: "backwards" })
  })
}

// The name of the winner, then its trophy, once the last cards have left the table.
function showResult(root, delay) {
  root.querySelectorAll(".result, .trophy").forEach((node, i) => {
    node.animate([{ transform: "scale(.3)", opacity: 0 }, { transform: "scale(1.12)", opacity: 1, offset: 0.7 }, { transform: "none", opacity: 1 }],
      { duration: 520, delay: delay + 260 * i, easing: "ease-out", fill: "backwards" })
  })
}

// A card played from a hidden hand turns over while it slides.
function flip(node) {
  const back = element("div", "card-back flipping")
  node.append(back)
  node.animate([{ rotate: "y 180deg" }, { rotate: "y 0deg" }], { duration: 420 })
  back.animate([{ opacity: 1 }, { opacity: 1 }], { duration: 210 }).onfinish = () => back.remove()
}

// A copy of a card that flies above the table, then disappears.
function ghost(root, card, at) {
  const node = element("div", "ghost taken")
  const image = document.createElement("img")
  image.src = card.src
  image.alt = ""
  node.append(image)
  Object.assign(node.style, { left: `${at.x}px`, top: `${at.y}px`, width: `${at.width}px` })
  root.append(node)
  return node
}

function animateMove(root, data, before, rects) {
  const origin = root.getBoundingClientRect()
  const { card, capture } = data.last
  const from = rects.cards[card.id] ?? rects.opponent
  const hidden = !rects.cards[card.id]
  const taking = capture.length > 0
  const fresh = []

  for (const node of root.querySelectorAll("[data-card]")) {
    const old = node.dataset.card === card.id ? from : rects.cards[node.dataset.card]
    if (old) {
      const to = box(node, origin)
      slide(node, old, to)
      if (hidden && node.dataset.card === card.id) flip(node)
    } else fresh.push(node)
  }
  dealCards(root, fresh, taking ? 1250 : 450)
  if (!taking || !from) return

  const first = rects.cards[capture[0].id]
  const spot = { ...first, x: first.x + first.width * 0.3, y: first.y + first.height * 0.22 }
  const pile = box(root.querySelector(`.pile${data.last_player}`), origin)
  const ghosts = capture.map(taken => [ghost(root, taken, rects.cards[taken.id]), rects.cards[taken.id]])
  const played = ghost(root, card, spot)
  slide(played, from, spot, { duration: 480 })
  if (hidden) flip(played)
  ghosts.push([played, spot])
  for (const [node, at] of ghosts) {
    node.animate([{ transform: "none", opacity: 1 }, { transform: `${shift(pile, at)} scale(.4)`, opacity: 0 }],
      { duration: 480, delay: 820, easing: "ease-in", fill: "forwards" }).onfinish = () => node.remove()
  }

  if (chkobbaMade(data, before)) {
    root.querySelector(".burst").animate([
      { opacity: 1, transform: "translateX(-101%)" },
      { opacity: 1, transform: "none", offset: 0.2, easing: "linear" },
      { opacity: 1, transform: "none", offset: 0.8, easing: "ease-in" },
      { opacity: 1, transform: "translateX(101%)" },
    ], { duration: 1900, delay: 500, easing: "ease-out" })
  }
}
