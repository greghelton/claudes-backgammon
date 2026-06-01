(defproject backgammon-ai "1.0.0"
  :description "Backgammon game engine with TD-learning AI opponent"
  :url "https://github.com/example/backgammon-ai"
  :license {:name "MIT"}
  :dependencies [[org.clojure/clojure "1.11.1"]
                 [org.clojure/data.json "2.4.0"]]
  :main backgammon.core
  :target-path "target/%s"
  :profiles {:uberjar {:aot :all}
             :dev {:dependencies [[org.clojure/test.check "1.1.1"]]}})
