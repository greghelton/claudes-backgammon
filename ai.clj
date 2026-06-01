(ns backgammon.ai
  "TD-Gammon inspired reinforcement learning AI for backgammon.

   Architecture:
   - Neural network: input(198) → hidden(40) → output(1)
   - Input: Tesauro's 198-feature encoding of board state
   - Output: estimated probability that White wins
   - Training: TD(λ) temporal difference learning
   - Eligibility traces for credit assignment across moves"
  (:require [backgammon.engine :as eng]))

;;; ============================================================
;;; Neural Network
;;; ============================================================

(def INPUT-SIZE  198)
(def HIDDEN-SIZE 40)
(def OUTPUT-SIZE 1)

(defn sigmoid [x]
  (/ 1.0 (+ 1.0 (Math/exp (- x)))))

(defn sigmoid-deriv [out]
  (* out (- 1.0 out)))

(defn random-weight []
  (* 0.1 (- (* 2.0 (rand)) 1.0)))

(defn new-network []
  {:w1 (vec (repeatedly (* INPUT-SIZE HIDDEN-SIZE) random-weight))
   :b1 (vec (repeat HIDDEN-SIZE 0.0))
   :w2 (vec (repeatedly (* HIDDEN-SIZE OUTPUT-SIZE) random-weight))
   :b2 (vec (repeat OUTPUT-SIZE 0.0))})

(defn mat-mul-add
  "Multiply input vector by weight matrix (row-major) and add bias.
   Returns output vector of size `out-size`."
  [input weights bias in-size out-size]
  (mapv (fn [o]
          (+ (nth bias o)
             (reduce + (map-indexed (fn [i inp]
                                      (* inp (nth weights (+ (* i out-size) o))))
                                    input))))
        (range out-size)))

(defn forward
  "Returns {:hidden <vec> :output <vec>} given raw input features."
  [net input]
  (let [h-raw (mat-mul-add input (:w1 net) (:b1 net) INPUT-SIZE HIDDEN-SIZE)
        hidden (mapv sigmoid h-raw)
        o-raw  (mat-mul-add hidden (:w2 net) (:b2 net) HIDDEN-SIZE OUTPUT-SIZE)
        output (mapv sigmoid o-raw)]
    {:hidden hidden :output output}))

(defn evaluate
  "Returns win probability estimate for White given board state."
  [net board]
  (let [features (encode-board board)
        result   (forward net features)]
    (first (:output result))))

;;; ============================================================
;;; Board Feature Encoding (Tesauro 1994 encoding)
;;; ============================================================
;;
;; For each of the 24 points, encode the checker occupancy
;; using 4 units per point per player = 192 features.
;; Plus 6 more for bar/off counts = 198 total.

(defn encode-point-features
  "4-unit encoding for `n` checkers of a player on one point."
  [n]
  [(if (>= n 1) 1.0 0.0)
   (if (>= n 2) 1.0 0.0)
   (if (>= n 3) 1.0 0.0)
   (if (>= n 4) (/ (- n 3.0) 2.0) 0.0)])

(defn encode-board
  "Encode board into 198-element feature vector for the neural network."
  [board]
  (let [pts        (:points board)
        features   (transient [])]
    ;; For each of 24 points, encode white and black checker counts
    (doseq [i (range 1 25)]
      (let [v     (nth pts i)
            white (if (pos? v) v 0)
            black (if (neg? v) (Math/abs v) 0)]
        (doseq [f (encode-point-features white)] (conj! features f))
        (doseq [f (encode-point-features black)]  (conj! features f))))
    ;; White bar, Black bar (normalized by 2)
    (conj! features (/ (Math/abs (nth pts 0)) 2.0))
    (conj! features (/ (Math/abs (nth pts 25)) 2.0))
    ;; White off, Black off (normalized by 15)
    (conj! features (/ (:off-white board) 15.0))
    (conj! features (/ (:off-black board) 15.0))
    ;; Turn indicator
    (conj! features (if (= (:turn board) :white) 1.0 0.0))
    (conj! features (if (= (:turn board) :black) 1.0 0.0))
    (persistent! features)))

;;; ============================================================
;;; TD(λ) Learning
;;; ============================================================

(def ALPHA  0.001)  ;; learning rate
(def LAMBDA 0.7)    ;; eligibility trace decay

(defn zero-like [net]
  {:w1 (vec (repeat (count (:w1 net)) 0.0))
   :b1 (vec (repeat (count (:b1 net)) 0.0))
   :w2 (vec (repeat (count (:w2 net)) 0.0))
   :b2 (vec (repeat (count (:b2 net)) 0.0))})

(defn add-grads [a b scale]
  (reduce-kv (fn [m k v]
               (assoc m k (mapv #(+ %1 (* scale %2)) (get a k) v)))
             {} b))

(defn compute-gradients
  "Backprop: compute dL/dW and dL/db for a single forward pass.
   Returns gradient maps with same keys as network."
  [net input]
  (let [features (if (vector? input) input (encode-board input))
        h-raw    (mat-mul-add features (:w1 net) (:b1 net) INPUT-SIZE HIDDEN-SIZE)
        hidden   (mapv sigmoid h-raw)
        o-raw    (mat-mul-add hidden (:w2 net) (:b2 net) HIDDEN-SIZE OUTPUT-SIZE)
        output   (mapv sigmoid o-raw)

        ;; Output layer delta (treating output[0] as the value)
        delta-o  [(sigmoid-deriv (first output))]

        ;; w2 gradient: outer product of hidden × delta-o
        grad-w2  (vec (for [h hidden, d delta-o] (* h d)))
        grad-b2  (vec delta-o)

        ;; Hidden layer delta
        delta-h  (mapv (fn [j hj]
                         (* (sigmoid-deriv hj)
                            (reduce + (map-indexed
                                       (fn [k d]
                                         (* d (nth (:w2 net) (+ (* j OUTPUT-SIZE) k))))
                                       delta-o))))
                       (range HIDDEN-SIZE) hidden)

        ;; w1 gradient
        grad-w1  (vec (for [i (range INPUT-SIZE), j (range HIDDEN-SIZE)]
                        (* (nth features i) (nth delta-h j))))
        grad-b1  (vec delta-h)]

    {:w1 grad-w1 :b1 grad-b1 :w2 grad-w2 :b2 grad-b2}))

(defn update-eligibility
  "Decay traces and add current gradients."
  [traces grads]
  (reduce-kv (fn [m k v]
               (assoc m k (mapv #(+ (* LAMBDA %1) %2) (get traces k) v)))
             {} grads))

(defn update-weights
  "Apply TD error × eligibility traces to weights."
  [net traces td-error]
  (reduce-kv (fn [m k v]
               (assoc m k (mapv #(+ %1 (* ALPHA td-error %2)) (get net k) v)))
             {} traces))

(defn td-update
  "Perform one TD(λ) update step.
   Returns [updated-net updated-traces]."
  [net traces board next-board terminal-reward]
  (let [v-t     (evaluate net board)
        v-t1    (if (some? terminal-reward)
                  terminal-reward
                  (evaluate net next-board))
        td-err  (- v-t1 v-t)
        grads   (compute-gradients net (encode-board board))
        traces' (update-eligibility traces grads)
        net'    (update-weights net traces' td-err)]
    [net' traces']))

;;; ============================================================
;;; AI Move Selection (Greedy + Explore)
;;; ============================================================

(defn score-position
  "Evaluate a board position from a player's perspective."
  [net board player]
  (let [v (evaluate net board)]
    (if (= player :white) v (- 1.0 v))))

(defn best-move
  "Pick the legal move sequence that maximises the AI's position value."
  [net board player dice]
  (let [seqs (eng/all-legal-move-sequences board player dice)]
    (if (or (empty? seqs) (= seqs [[]]))
      []
      (apply max-key
             (fn [move-seq]
               (let [b' (eng/apply-move-sequence board player move-seq)]
                 (score-position net b' player)))
             seqs))))

(defn epsilon-greedy-move
  "Select a move epsilon-greedily (explore during training)."
  [net board player dice epsilon]
  (let [seqs (eng/all-legal-move-sequences board player dice)]
    (if (or (< (rand) epsilon) (empty? seqs))
      (rand-nth (if (empty? seqs) [[]] seqs))
      (best-move net board player dice))))

;;; ============================================================
;;; Self-Play Training Episode
;;; ============================================================

(defn play-episode
  "Run one full game between the AI and itself for TD learning.
   Returns updated network."
  [net epsilon]
  (loop [board   (eng/new-board)
         net     net
         traces  (zero-like net)
         moves   0]
    (if (or (eng/game-over? board) (> moves 500))
      ;; Terminal update
      (let [reward (if-let [w (eng/winner board)]
                     (if (= w :white) 1.0 0.0)
                     0.5)]
        (first (td-update net traces board nil reward)))
      ;; Make a move
      (let [player (:turn board)
            dice   (eng/roll-dice)
            board  (assoc board :dice dice)
            move   (epsilon-greedy-move net board player dice epsilon)
            board' (eng/apply-move-sequence board player move)
            [net' traces'] (td-update net traces board board' nil)]
        (recur board' net' traces' (inc moves))))))

;;; ============================================================
;;; Training Loop
;;; ============================================================

(defn train
  "Train the AI for `episodes` self-play games.
   Returns the trained network.
   `progress-fn` called every 100 episodes with (episode net)."
  ([episodes] (train episodes (fn [_ _] nil)))
  ([episodes progress-fn]
   (let [net0 (new-network)]
     (loop [net net0
            ep  0]
       (if (>= ep episodes)
         (do (println (str "\nTraining complete after " episodes " episodes."))
             net)
         (let [;; Epsilon anneals from 0.3 down to 0.05
               epsilon (max 0.05 (- 0.3 (* 0.25 (/ ep episodes))))
               net'    (play-episode net epsilon)]
           (when (zero? (mod ep 100))
             (print (str "\rEpisode " ep "/" episodes
                         "  ε=" (format "%.3f" epsilon) "   "))
             (flush)
             (progress-fn ep net'))
           (recur net' (inc ep))))))))

;;; ============================================================
;;; Model Persistence (EDN serialization)
;;; ============================================================

(defn save-model [net path]
  (spit path (pr-str net))
  (println (str "Model saved to " path)))

(defn load-model [path]
  (read-string (slurp path)))
