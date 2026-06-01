(ns backgammon.engine-test
  (:require [clojure.test :refer [deftest is testing run-tests]]
            [backgammon.engine :as eng]))

(deftest test-new-board
  (testing "Board initializes with 15 checkers per side"
    (let [board (eng/new-board)
          pts   (:points board)]
      (is (= 15 (reduce + (filter pos? pts))))
      (is (= 15 (Math/abs (reduce + (filter neg? pts)))))
      (is (zero? (:off-white board)))
      (is (zero? (:off-black board))))))

(deftest test-opponent
  (is (= :black (eng/opponent :white)))
  (is (= :white (eng/opponent :black))))

(deftest test-on-bar
  (testing "Player is on bar only if bar point is non-zero"
    (let [board (eng/new-board)]
      (is (not (eng/on-bar? board :white)))
      (is (not (eng/on-bar? board :black))))))

(deftest test-apply-move
  (testing "Normal move decrements source and increments destination"
    (let [board  (eng/new-board)
          board' (eng/apply-move board :white 13 7)]
      (is (= 4 (eng/point-count board' 13)))
      (is (= 1 (eng/point-count board' 7)))))

  (testing "Hit sends blot to bar"
    (let [board  (eng/new-board)
          ;; place a lone black on point 7
          board  (assoc-in board [:points 7] -1)
          board' (eng/apply-move board :white 13 7)]
      ;; Black should now be on bar (idx 25)
      (is (neg? (eng/point-count board' 25))))))

(deftest test-winner
  (testing "No winner on new board"
    (is (nil? (eng/winner (eng/new-board)))))
  (testing "White wins when all 15 off"
    (let [board (assoc (eng/new-board) :off-white 15)]
      (is (= :white (eng/winner board)))))
  (testing "Black wins when all 15 off"
    (let [board (assoc (eng/new-board) :off-black 15)]
      (is (= :black (eng/winner board))))))

(deftest test-roll-dice
  (testing "Dice always valid"
    (dotimes [_ 100]
      (let [dice (eng/roll-dice)]
        (is (every? #(and (>= % 1) (<= % 6)) dice))
        (is (or (= 2 (count dice)) (= 4 (count dice))))))))

(deftest test-legal-moves-from-bar
  (testing "When on bar, must enter"
    (let [board (-> (eng/new-board)
                    (assoc-in [:points 0] 1)   ;; white on bar
                    (assoc :turn :white))
          moves (eng/legal-moves-for-die board :white 3)]
      ;; entering on point 25-3=22 (if valid)
      (is (every? #(= :bar (first %)) moves)))))

(run-tests)
