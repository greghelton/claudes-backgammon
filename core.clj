(ns backgammon.core
  "Interactive CLI: Human vs AI backgammon with training support."
  (:require [backgammon.engine :as eng]
            [backgammon.ai     :as ai])
  (:gen-class))

;;; ============================================================
;;; Utilities
;;; ============================================================

(defn prompt [msg]
  (print msg)
  (flush)
  (read-line))

(defn parse-int [s]
  (try (Integer/parseInt (clojure.string/trim s))
       (catch Exception _ nil)))

(defn parse-move-input
  "Parse user input like '13 7' or 'bar 20' or '6 off' into [from to]."
  [s]
  (let [parts (clojure.string/split (clojure.string/trim s) #"\s+")]
    (when (= 2 (count parts))
      (let [[a b] parts
            from (cond (= a "bar") :bar
                       (parse-int a) (parse-int a))
            to   (cond (= b "off") :off
                       (parse-int b) (parse-int b))]
        (when (and from to) [from to])))))

;;; ============================================================
;;; Human Input
;;; ============================================================

(defn display-legal-sequences [seqs]
  (println "\nLegal move sequences:")
  (dorun (map-indexed (fn [i s]
                        (println (str "  [" i "] "
                                      (if (empty? s)
                                        "(pass)"
                                        (clojure.string/join " → "
                                          (map (fn [[f t]]
                                                 (str (if (= f :bar) "BAR" f)
                                                      " → "
                                                      (if (= t :off) "OFF" t)))
                                               s))))))
                      seqs)))

(defn human-choose-sequence [seqs]
  (display-legal-sequences seqs)
  (if (= seqs [[]])
    (do (println "  No legal moves – passing.") [])
    (loop []
      (let [raw (prompt (str "Choose move [0-" (dec (count seqs)) "]: "))
            n   (parse-int raw)]
        (if (and n (>= n 0) (< n (count seqs)))
          (nth seqs n)
          (do (println "Invalid choice – try again.")
              (recur)))))))

;;; ============================================================
;;; Game Loop
;;; ============================================================

(defn human-turn [board]
  (println "\n=== Your turn (White) ===")
  (eng/print-board board)
  (let [dice  (eng/roll-dice)
        board (assoc board :dice dice)
        _     (println (str "You rolled: " dice))
        seqs  (eng/all-legal-move-sequences board :white dice)
        seqs  (if (empty? seqs) [[]] seqs)
        move  (human-choose-sequence seqs)]
    (eng/apply-move-sequence board :white move)))

(defn ai-turn [net board]
  (println "\n=== AI's turn (Black) ===")
  (let [dice  (eng/roll-dice)
        board (assoc board :dice dice)
        _     (println (str "AI rolled: " dice))
        move  (ai/best-move net board :black dice)
        _     (if (empty? move)
                (println "  AI passes.")
                (println (str "  AI plays: "
                              (clojure.string/join " → "
                                (map (fn [[f t]]
                                       (str (if (= f :bar) "BAR" f)
                                            " → "
                                            (if (= t :off) "OFF" t)))
                                     move)))))]
    (eng/apply-move-sequence board :black move)))

(defn play-game [net]
  (println "\n╔══════════════════════════════════════╗")
  (println "║      BACKGAMMON  –  Human vs AI      ║")
  (println "╚══════════════════════════════════════╝")
  (println "You are White (W). AI is Black (B).")
  (println "Move notation: enter point numbers, 'bar', or 'off'.")
  (println "Example: '13 7' moves checker from point 13 to point 7.\n")

  (loop [board (eng/new-board)]
    (cond
      (eng/game-over? board)
      (let [w (eng/winner board)]
        (eng/print-board board)
        (println (str "\n🎲 Game over! " (if (= w :white) "YOU WIN! 🎉" "AI wins.") "\n")))

      (= (:turn board) :white)
      (recur (human-turn board))

      :else
      (recur (ai-turn net board)))))

;;; ============================================================
;;; Training Menu
;;; ============================================================

(defn run-training []
  (let [n-str    (prompt "How many training episodes? (default 1000): ")
        episodes (or (parse-int n-str) 1000)
        _        (println (str "\nTraining for " episodes " self-play episodes..."))
        _        (println "This may take a minute.\n")
        net      (ai/train episodes
                           (fn [ep _]
                             (when (pos? ep)
                               (println (str "  checkpoint ep=" ep)))))]
    (let [path (prompt "Save model to file? (leave blank to skip): ")]
      (when (not (clojure.string/blank? path))
        (ai/save-model net path)))
    net))

(defn load-or-train []
  (println "\nOptions:")
  (println "  [1] Train a new model")
  (println "  [2] Load existing model")
  (println "  [3] Use untrained model (random-ish play)")
  (loop []
    (let [choice (prompt "Choice: ")]
      (case (clojure.string/trim choice)
        "1" (run-training)
        "2" (let [path (prompt "Model path: ")]
              (try
                (let [net (ai/load-model path)]
                  (println "Model loaded.")
                  net)
                (catch Exception e
                  (println (str "Error: " (.getMessage e)))
                  (recur))))
        "3" (do (println "Using fresh (random) model.") (ai/new-network))
        (do (println "Enter 1, 2, or 3.") (recur))))))

;;; ============================================================
;;; Entry Point
;;; ============================================================

(defn -main [& args]
  (println "╔═════════════════════════════════════════════╗")
  (println "║          BACKGAMMON AI ENGINE               ║")
  (println "║   TD-Gammon Neural Network Opponent         ║")
  (println "╚═════════════════════════════════════════════╝")
  (let [net (load-or-train)]
    (loop []
      (play-game net)
      (let [again (prompt "Play again? [y/n]: ")]
        (when (= (clojure.string/lower-case (clojure.string/trim again)) "y")
          (recur)))))
  (println "Thanks for playing!"))
