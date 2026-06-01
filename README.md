# Backgammon AI Engine (Clojure)

A complete backgammon game engine with a **TD-Gammon–style neural network AI** that trains itself through self-play and acts as a human opponent.

---

## Architecture

```
src/backgammon/
├── engine.clj   – Game rules, board representation, move generation
├── ai.clj       – Neural network, TD(λ) training, move selection
└── core.clj     – Interactive CLI (Human vs AI)
```

### Game Engine (`engine.clj`)

| Component | Description |
|-----------|-------------|
| Board state | 26-element vector: indices 1–24 are points (positive=White, negative=Black), index 0=White bar, index 25=Black bar |
| Move generation | Full legal move enumeration respecting bar entry, hitting blots, bearing off |
| Win detection | First to bear off all 15 checkers wins |
| Doubles | Doubles give 4 moves; all handled by `all-legal-move-sequences` |

### AI (`ai.clj`)

| Component | Description |
|-----------|-------------|
| Network | 198 → 40 → 1 fully connected (sigmoid activations) |
| Input | Tesauro's 198-feature board encoding (4 units per point per player + bar/off/turn) |
| Output | P(White wins) ∈ [0, 1] |
| Training | TD(λ) with λ=0.7, α=0.001, ε-greedy exploration decaying 0.30→0.05 |
| Self-play | Engine plays itself; both sides update the same network |

---

## Quick Start

### Prerequisites

```bash
# Install Clojure + Leiningen
brew install leiningen          # macOS
# or: https://leiningen.org/#install
```

### Run (REPL)

```bash
cd backgammon
lein run
```

### Run Tests

```bash
lein test
```

### Build Uberjar

```bash
lein uberjar
java -jar target/uberjar/backgammon-ai-1.0.0-standalone.jar
```

---

## Playing the Game

```
╔═════════════════════════════════════════════╗
║          BACKGAMMON AI ENGINE               ║
║   TD-Gammon Neural Network Opponent         ║
╚═════════════════════════════════════════════╝

Options:
  [1] Train a new model
  [2] Load existing model
  [3] Use untrained model (random-ish play)
```

- **You are White (W)**, AI is Black (B)
- On your turn the engine shows all legal move sequences numbered 0–N
- Enter the number of the sequence you want to play
- Move notation when entering manually: `13 7` (point 13 to point 7), `bar 20` (enter from bar), `6 off` (bear off from point 6)

---

## Training

```clojure
;; From the REPL:
(require '[backgammon.ai :as ai])

;; Train for 5000 episodes (~2–3 min on a laptop)
(def net (ai/train 5000))

;; Save / load
(ai/save-model net "model.edn")
(def net (ai/load-model "model.edn"))

;; Evaluate a position
(ai/evaluate net (backgammon.engine/new-board))
;; => ~0.5 (untrained)  →  more accurate after training
```

Training progress is printed every 100 episodes with the current ε value.

| Episodes | Skill Level |
|----------|-------------|
| 0        | Random      |
| 1 000    | Beginner    |
| 10 000   | Intermediate|
| 100 000  | Strong      |

---

## Extending the Engine

### Add a new game rule

All rules live in `engine.clj`. The key functions to modify:

- `legal-moves-for-die` – single-die legal moves
- `all-legal-move-sequences` – full move sequence enumeration
- `apply-move` – board mutation

### Improve the AI

- **Bigger network**: Change `HIDDEN-SIZE` in `ai.clj`
- **Better features**: Extend `encode-board` (e.g., prime detection, blot exposure count)
- **Different algorithm**: Replace the TD update with Monte Carlo or MCTS
- **Rollout evaluation**: Use `play-episode` for rollout-based move scoring

### Add a GUI

The engine is pure data — boards are Clojure maps. Wrap `engine.clj` with any frontend:
- **ClojureScript + Reagent** for a browser board
- **Quil** (Processing wrapper) for a desktop canvas

---

## Board Coordinate System

```
  13  14  15  16  17  18 | BAR | 19  20  21  22  23  24
 ───────────────────────────────────────────────────────
 [Black's outer board]         [Black's home board]

 [White's outer board]         [White's home board]
 ───────────────────────────────────────────────────────
  12  11  10   9   8   7 | BAR |  6   5   4   3   2   1
```

- **White** moves from high → low (24 → 1), bears off at point 1
- **Black** moves from low → high (1 → 24), bears off at point 24

---

## References

- Tesauro, G. (1994). *TD-Gammon, a self-teaching backgammon program.* Machine Learning.
- Sutton & Barto (2018). *Reinforcement Learning: An Introduction.* (TD(λ), Chapter 12)
