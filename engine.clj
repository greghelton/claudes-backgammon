(ns backgammon.engine
  "Core backgammon game engine: board representation, rules, and move generation.")

;;; ============================================================
;;; Board Representation
;;; ============================================================
;;
;;  Points 1-24 indexed from White's home board (1-6) perspective.
;;  Point 1  = White's 1-point (bottom-right)
;;  Point 24 = Black's 1-point (top-right)
;;
;;  board is a map:
;;    :points  - vector of 26 entries:
;;               idx 0  = White's bar
;;               idx 25 = Black's bar
;;               idx 1-24 = point count (positive = White, negative = Black)
;;    :off-white  - checkers White has borne off
;;    :off-black  - checkers Black has borne off
;;    :turn    - :white or :black
;;    :dice    - vector of remaining dice pips

(def initial-board
  {:points    (into [0  ;; idx 0 = white bar
                     0 0 0 0 0 -5  ;; 1-6
                     0 -3 0 0 0 0  ;; 7-12
                     5 0 0 0 0 0   ;; 13-18
                     0 3 0 0 0 0   ;; 19-24 (wait: need correct setup)
                     0]            ;; idx 25 = black bar
                    [])
   :off-white 0
   :off-black 0
   :turn      :white
   :dice      []})

;; Standard backgammon starting position
;; White moves from 24→1, Black moves from 1→24
(defn new-board []
  {:points    [0          ;; 0 = white bar
               2          ;; 1  white has 2 on black's 1-point
               0 0 0 0    ;; 2-5
               -5         ;; 6  black has 5 on white's bar-point
               0          ;; 7
               -3         ;; 8  black has 3 on white's mid-point
               0 0 0 0    ;; 9-12
               5          ;; 13 white has 5 on black's bar-point
               0          ;; 14
               0 0 0      ;; 15-17
               -5         ;; 18 black's home mid
               0          ;; 19
               0 0 0      ;; 20-22
               -2         ;; 23 black has 2 on white's 1-point (mirror)
               0          ;; 24
               0]         ;; 25 = black bar
   :off-white 0
   :off-black 0
   :turn      :white
   :dice      []})

;;; ============================================================
;;; Helpers
;;; ============================================================

(defn white? [player] (= player :white))
(defn black? [player] (= player :black))
(defn opponent [player] (if (white? player) :black :white))

(defn checker-owner
  "Returns :white if count > 0, :black if count < 0, nil if empty."
  [count]
  (cond (pos? count) :white
        (neg? count) :black
        :else nil))

(defn bar-idx [player] (if (white? player) 0 25))
(defn bar-count [board player] (nth (:points board) (bar-idx player)))
(defn on-bar? [board player] (pos? (Math/abs (bar-count board player))))

(defn bearing-off-zone
  "Returns the home-board point range for a player."
  [player]
  (if (white? player) (range 1 7) (range 19 25)))

(defn all-in-home?
  "True if all of player's remaining checkers are in their home board."
  [board player]
  (let [pts (:points board)
        home (set (bearing-off-zone player))
        sign (if (white? player) pos? neg?)]
    (and (zero? (bar-count board player))
         (every? (fn [i]
                   (let [v (nth pts i)]
                     (not (sign v))))
                 (remove home (range 1 25))))))

(defn direction [player] (if (white? player) -1 1))

(defn target-point
  "Point that checker lands on after moving `die` pips."
  [from die player]
  (+ from (* die (direction player))))

(defn point-count
  "Raw value at point idx (positive=white, negative=black)."
  [board idx]
  (nth (:points board) idx))

(defn occupied-by? [board idx player]
  (let [v (point-count board idx)
        sign (if (white? player) pos? neg?)]
    (sign v)))

(defn blot?
  "True if exactly one enemy checker is on the point."
  [board idx player]
  (let [v (point-count board idx)
        enemy (opponent player)]
    (= (Math/abs v) 1)
    (and (= (Math/abs v) 1)
         (= (checker-owner v) enemy))))

(defn blocked?
  "True if opponent has 2+ checkers (a prime) on this point."
  [board idx player]
  (let [v (point-count board idx)]
    (and (>= (Math/abs v) 2)
         (= (checker-owner v) (opponent player)))))

(defn valid-target? [board to player]
  (and (>= to 0) (<= to 25)
       (not (blocked? board to player))))

;;; ============================================================
;;; Move Application
;;; ============================================================

(defn update-point [board idx delta]
  (update board :points #(assoc % idx (+ (nth % idx) delta))))

(defn sign [player] (if (white? player) 1 -1))

(defn apply-hit
  "If a blot is on `to`, send it to the opponent's bar."
  [board to player]
  (if (blot? board to player)
    (let [opp (opponent player)
          bar (bar-idx opp)
          opp-sign (sign opp)]
      (-> board
          (update-point to (sign player))      ;; remove enemy blot
          (update-point bar (- opp-sign))))    ;; put on bar (bar stores positive)
    board))

(defn apply-move
  "Apply a single checker move (from, to) for player.
   `from` or `to` can be :bar or :off for bar/bear-off."
  [board player from to]
  (let [s (sign player)]
    (cond
      ;; Bear off
      (= to :off)
      (let [off-key (if (white? player) :off-white :off-black)]
        (-> board
            (update-point from (- s))
            (update off-key inc)))

      ;; Enter from bar
      (= from :bar)
      (let [bar (bar-idx player)]
        (-> board
            (update-point bar (- s))         ;; remove from bar
            (apply-hit to player)            ;; hit blot if any
            (update-point to s)))            ;; place checker

      ;; Normal move
      :else
      (-> board
          (update-point from (- s))
          (apply-hit to player)
          (update-point to s)))))

;;; ============================================================
;;; Legal Move Generation
;;; ============================================================

(defn bear-off-target
  "Returns :off if checker can legally bear off from `from` with `die`."
  [board player from die]
  (when (all-in-home? board player)
    (let [dest (target-point from die player)]
      (if (white? player)
        ;; White bears off going to point 0
        (when (<= dest 0)
          (if (= dest 0)
            :off
            ;; Higher die than needed – allowed if no checker on higher pts
            (let [higher (filter #(occupied-by? board % player)
                                 (range (inc from) 7))]
              (when (empty? higher) :off))))
        ;; Black bears off going to point 25
        (when (>= dest 25)
          (if (= dest 25)
            :off
            (let [higher (filter #(occupied-by? board % player)
                                 (range 19 from))]
              (when (empty? higher) :off))))))))

(defn legal-moves-for-die
  "Returns set of [from to] moves a player can make with a single die pip."
  [board player die]
  (let [pts (:points board)]
    (if (on-bar? board player)
      ;; Must enter from bar first
      (let [from :bar
            enter-point (if (white? player)
                          (- 25 die)
                          die)]
        (when (and (>= enter-point 1) (<= enter-point 24)
                   (valid-target? board enter-point player))
          #{[from enter-point]}))
      ;; Normal moves
      (into #{}
            (keep (fn [from]
                    (when (occupied-by? board from player)
                      (let [normal-to (target-point from die player)
                            bear-to   (bear-off-target board player from die)]
                        (cond
                          bear-to [from :off]
                          (and (>= normal-to 1) (<= normal-to 24)
                               (valid-target? board normal-to player))
                          [from normal-to]))))
                  (range 1 25))))))

(defn all-legal-move-sequences
  "Returns all legal complete move sequences for the current dice.
   Each sequence is a vector of [from to] moves."
  [board player dice]
  (if (empty? dice)
    [[]]
    (let [unique-dice (distinct dice)]
      (loop [die-options unique-dice
             results     #{}]
        (if (empty? die-options)
          (if (empty? results)
            ;; No moves possible – pass
            [[]]
            (let [max-len (apply max (map count results))]
              (filter #(= (count %) max-len) results)))
          (let [die     (first die-options)
                moves   (legal-moves-for-die board player die)
                rest-dice (remove-first die dice)]
            (recur
             (rest die-options)
             (into results
                   (mapcat (fn [[from to]]
                             (let [new-board (apply-move board player from to)
                                   sub-seqs  (all-legal-move-sequences
                                              new-board player rest-dice)]
                               (map #(into [[from to]] %) sub-seqs)))
                           moves)))))))))

(defn remove-first [x coll]
  (let [[before after] (split-with #(not= % x) coll)]
    (concat before (rest after))))

;;; ============================================================
;;; Dice
;;; ============================================================

(defn roll-dice []
  (let [d1 (inc (rand-int 6))
        d2 (inc (rand-int 6))]
    (if (= d1 d2)
      [d1 d1 d1 d1]
      [d1 d2])))

;;; ============================================================
;;; Game State Transitions
;;; ============================================================

(defn apply-move-sequence
  "Apply a full sequence of [from to] moves and switch turn."
  [board player moves]
  (let [board' (reduce (fn [b [from to]]
                         (apply-move b player from to))
                       board
                       moves)]
    (-> board'
        (assoc :turn (opponent player))
        (assoc :dice []))))

;;; ============================================================
;;; Win Condition
;;; ============================================================

(defn winner
  "Returns :white, :black, or nil."
  [board]
  (cond
    (= (:off-white board) 15) :white
    (= (:off-black board) 15) :black
    :else nil))

(defn game-over? [board]
  (some? (winner board)))

;;; ============================================================
;;; Board Display
;;; ============================================================

(defn point-str [v]
  (cond
    (zero? v) "  .  "
    (pos? v)  (str "  " (if (> v 9) v (str "W" v)) " ")
    :else     (str "  " (if (> (Math/abs v) 9)
                          (Math/abs v)
                          (str "B" (Math/abs v))) " ")))

(defn print-board [board]
  (let [pts (:points board)]
    (println "\n  13  14  15  16  17  18 | BAR | 19  20  21  22  23  24")
    (println " -------------------------------------------------------")
    (doseq [row (range 5)]
      (print " ")
      (doseq [i (range 13 25)]
        (when (= i 19) (print (str " | " (if (pos? (nth pts 25))
                                           (str "B" (nth pts 25))
                                           "   ") " | ")))
        (let [v (nth pts i)
              owner (checker-owner v)]
          (if (and owner (> (Math/abs v) row))
            (print (if (= owner :white) "  W  " "  B  "))
            (print "  .  "))))
      (println))
    (println " -------------------------------------------------------")
    (println " -------------------------------------------------------")
    (doseq [row (range 4 -1 -1)]
      (print " ")
      (doseq [i (range 12 0 -1)]
        (when (= i 6) (print (str " | " (if (pos? (Math/abs (nth pts 0)))
                                          (str "W" (Math/abs (nth pts 0)))
                                          "   ") " | ")))
        (let [v (nth pts i)
              owner (checker-owner v)]
          (if (and owner (> (Math/abs v) row))
            (print (if (= owner :white) "  W  " "  B  "))
            (print "  .  "))))
      (println))
    (println " -------------------------------------------------------")
    (println "  12  11  10   9   8   7 | BAR |  6   5   4   3   2   1")
    (println (str "\n  Off: White=" (:off-white board) "  Black=" (:off-black board)))
    (println (str "  Dice: " (:dice board)
                  "  Turn: " (name (:turn board)) "\n"))))
