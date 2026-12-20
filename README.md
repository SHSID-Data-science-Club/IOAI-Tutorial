<img align="right" width="128" height="110" alt="SHSID Data Science Club" src="https://github.com/user-attachments/assets/61a0d5dd-37e3-45b0-a58e-e7724aa2579c" />

# International Olympiad in Artificial Intelligence Guide

A free course for high school students by the **SHSID Data Science Club**, inspired by Beaver-Edge’s USAAIO course outline.

[Problem bank](#problem-bank) · [Course](#course) · [Worked solutions](Solutions/README.md) · [IOAI 2026](Practice/astana.md) · [Website](#website)

## Where should I start?

You get 500 paintings and only four labels. Two models agree on all four. One gets 70% on the released validation set, the other 98.4%. **How would you choose before seeing those scores?** Try [the first hour of a contest](Practice/fieldwork.md) with the real IOAI 2025 data.

| If you have… | Try this | Come away able to… |
|---|---|---|
| 10 minutes | [Change one line in a math notebook](Practice/math.md) | explain how a loss can stay flat while its parameters move |
| 20 minutes | [One Singapore NOAI exercise](Practice/singapore.md) | catch a sign error or handle an empty cluster |
| 30 minutes | [German word segmentation](Practice/baselines.md#words) | score spans by hand and beat a naive split |
| 45 minutes | [Potato](Practice/baselines.md#potato) | test a guessing strategy against two simulated judges |
| A study group | [IOAI 2026 practice room](Practice/astana.md) | divide nine tasks among teammates and challenge one modelling decision per task |

Start with a prediction on paper. Write down one example that would prove it wrong. Then compare against [five CPU implementations](Practice/baselines.md) or [fourteen longer write-ups](Solutions/README.md).

<!-- problem-bank -->
## Problem bank

**601 entries** across nine topics. Pick a topic, then work down from level 1 to 5. Search this page for `China NOAI`, `Singapore NOAI`, `AICC`, `AIIC` or an event year. One row can represent a whole theory paper. Reused tasks can appear in separate rounds.

[Theory (140)](#theory) · [Tabular (109)](#tabular) · [Vision (144)](#vision) · [Language (111)](#language) · [Signals (21)](#signals) · [Audio (19)](#audio) · [Agents (10)](#agents) · [Multimodal (20)](#multimodal) · [Algorithms (27)](#algorithms)

**1** single skill · **2** standard baseline · **3** combine techniques · **4** custom modelling · **5** research challenge. Ratings are for practice, never official scores. **~** marks provisional estimates. The [source notes](Practice/sources.md) explain coverage, attribution, data access and [CSV](Practice/problems.csv) updates.

Open a title for the statement or archive card. **See source** means the index lists solution material on the linked page. A dash means we have no separate solution link. **Hint** is the official GAITE hint. Some competition platforms require a login or acceptance of their rules.

### Theory

Check your answers by varying one assumption.

| Level | Event | Problem | After trying |
|---:|---|---|---|
| 1 | Hungary HAIO 2024 · Summer National Final | [Scientific Task – Neural Playground](https://ioai.artix.tech/problems/hu-haio-2024-summer-national-neural-playground) | — |
| 1 | Hungary HAIO 2025 · Summer National Final | [Theory Questions](https://ioai.artix.tech/problems/hu-haio-2025-summer-national-theory-questions) | See source |
| 1 | IAIO 2024 · Scientific (theory) round | [AI ethics and probability](https://ioai.artix.tech/problems/iaio-2024-sci-q2-ethics) | See source |
| 1 | IAIO 2024 · Scientific (theory) round | [Evaluation metrics under class imbalance](https://ioai.artix.tech/problems/iaio-2024-sci-q1-metrics) | See source |
| 1 | IAIO 2024 · Scientific (theory) round | [Transformer parameter counting](https://ioai.artix.tech/problems/iaio-2024-sci-q4-parameter-count) | See source |
| 1 | Indonesia IOAI selection 2025 · OSN 2025 AI Exhibition – Final | [Monte Carlo Simulation](https://ioai.artix.tech/problems/id-ioai-sel-2025-osn-ai-exhibition-final-monte-carlo-simulation) | — |
| 1 | Kazakhstan FAIO 2024 · Main competition | [A. Math Test Results](https://ioai.artix.tech/problems/kz-faio-2024-main-a-math-test-results) | — |
| 1 | Kazakhstan FAIO 2024 · Qualification (Yandex Contest) | [A. Choosing rocket](https://ioai.artix.tech/problems/kz-faio-2024-qual-a-choosing-rocket) | — |
| 1 | Kazakhstan FAIO 2024 · Qualification (Yandex Contest) | [B. Expected Value](https://ioai.artix.tech/problems/kz-faio-2024-qual-b-expected-value) | — |
| 1 | Kazakhstan FAIO 2024 · Qualification (Yandex Contest) | [C. Flight Speed](https://ioai.artix.tech/problems/kz-faio-2024-qual-c-flight-speed) | — |
| 1 | Kazakhstan FAIO 2024 · Qualification (Yandex Contest) | [D. Flight Speed 2: Data Lost](https://ioai.artix.tech/problems/kz-faio-2024-qual-d-flight-speed-2) | — |
| 1 | Kazakhstan FAIO 2024 · Qualification (Yandex Contest) | [E. Ray is behaving bad](https://ioai.artix.tech/problems/kz-faio-2024-qual-e-ray-behaving-bad) | — |
| 1 | Kazakhstan FAIO 2024 · Qualification (Yandex Contest) | [F. Gravitational Matrix](https://ioai.artix.tech/problems/kz-faio-2024-qual-f-gravitational-matrix) | — |
| 1 | Kazakhstan FAIO 2025 · Online qualification (Yandex Contest) | [Problem 1: Stats 101](https://ioai.artix.tech/problems/kz-faio-2025-qual-1-stats-101) | — |
| 1 | Kazakhstan FAIO 2025 · Online qualification (Yandex Contest) | [Problem 2: Probability Theory 101](https://ioai.artix.tech/problems/kz-faio-2025-qual-2-probability-101) | — |
| 1 | Kazakhstan FAIO 2025 · Online qualification (Yandex Contest) | [Problem 3: Medicine](https://ioai.artix.tech/problems/kz-faio-2025-qual-3-medicine) | — |
| 1 | Malaysia MAIO 2025 · Malaysia AI Olympiad (national competition) | [Multiple choice questions](https://ioai.artix.tech/problems/my-maio-2025-mcq) | [Notebook](https://github.com/jaredliw/ioai-tsp-2025/blob/main/maio-2025/maio_2025_mcq.ipynb) |
| 1 | Philippines IOAI selection 2026 · Semi-Finals (Round 2) | [Theory Assessment](https://ioai.artix.tech/problems/ph-ioaiph-2026-semi-finals-theory-assessment) | — |
| 1 | Russia VsOSh AI 2026 · Final Stage, Tour 1 (theory) | [The Line Rotates Again](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-1-line-rotates-again) | See source |
| 1 | Russia VsOSh AI 2026 · Municipal Stage (Moscow), grades 9–11 | [Decision Non-Making Tree](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-municipal-moscow-decision-non-making-tree) | See source |
| 1 | Russia VsOSh AI 2026 · Municipal Stage (Moscow), grades 9–11 | [Group By](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-municipal-moscow-group-by) | See source |
| 1 | Russia VsOSh AI 2026 · Municipal Stage (Moscow), grades 9–11 | [Maximum Trace over All Permutations](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-municipal-moscow-maximum-trace) | See source |
| 1 | Russia VsOSh AI 2026 · Municipal Stage (Moscow), grades 9–11 | [Minimising L1 and L2](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-municipal-moscow-minimising-l1-and-l2) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Moscow), grades 9–11 | [Clusters on the Number Line](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-moscow-friendly-clusters) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Moscow), grades 9–11 | [Guess the Coefficients](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-moscow-guess-the-coefficients) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Moscow), grades 9–11 | [Neural Network Training Report](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-moscow-training-report) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Moscow), grades 9–11 | [Pink Lemurs: Classification Metrics](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-moscow-pink-lemurs-metrics) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Moscow), grades 9–11 | [Special Decision Tree](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-moscow-special-decision-tree) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Moscow), grades 9–11 | [Weighted Voting of Three Models](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-moscow-weighted-voting) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 1), grades 9–11 | [Forecasting Task Types](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-1-task-type-forecast) | See source |
| ~1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 1), grades 9–11 | [Four Decision Trees](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-1-four-decision-trees) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 1), grades 9–11 | [Plots Above the Median](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-1-botanists-median) | See source |
| ~1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 1), grades 9–11 | [k Nearest Neighbours on Three Points](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-1-knn-three-points) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 2), grades 9–11 | [Choosing a Model by MSE](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-2-model-selection-mse) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 2), grades 9–11 | [Forecasting Ball Colours](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-2-ball-machine-forecast) | See source |
| ~1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 2), grades 9–11 | [Interquartile-Range Outliers](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-2-iqr-outliers) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 2), grades 9–11 | [Majority Vote of Three Advisers](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-2-majority-vote) | See source |
| ~1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 3), grades 9–11 | [Independent Groups in Federated Learning](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-3-federated-components) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 3), grades 9–11 | [Outliers Relative to the Mean](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-3-mean-outliers) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 3), grades 9–11 | [Word Meaning Vectors](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-3-word-vectors) | See source |
| ~1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 3), grades 9–11 | [k-NN Point with All Four Predictions](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-3-knn-all-four-classes) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 4), grades 9–11 | [Background Blur Rule](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-4-background-blur-rule) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 4), grades 9–11 | [Chatbot Context Window](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-4-chatbot-context-window) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 4), grades 9–11 | [Falsifying a Hypothesis](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-4-falsifying-a-hypothesis) | See source |
| ~1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 4), grades 9–11 | [From Precision to Accuracy](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-4-precision-to-accuracy) | See source |
| 1 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 4), grades 9–11 | [Probability Threshold](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-4-probability-threshold) | See source |
| 1 | Singapore NOAI 2025 · Final | [K-Means Clustering](https://github.com/AISGNUSNOAI/NOAI-2025/blob/main/NOAI2025-Section_2_Questions.ipynb) | [Guide](Practice/singapore.md#clustering) · [Official](https://github.com/AISGNUSNOAI/NOAI-2025/blob/main/NOAI2025-Section2Solutions.ipynb) |
| 1 | Singapore NOAI 2025 · Final | [Linear Regression Using Gradient Descent](https://github.com/AISGNUSNOAI/NOAI-2025/blob/main/NOAI2025-Section_2_Questions.ipynb) | [Guide](Practice/singapore.md#regression) · [Official](https://github.com/AISGNUSNOAI/NOAI-2025/blob/main/NOAI2025-Section2Solutions.ipynb) |
| 1 | Singapore NOAI 2025 · Final | [Retrieval Augmented Generation](https://github.com/AISGNUSNOAI/NOAI-2025/blob/main/NOAI2025-Section_2_Questions.ipynb) | [Guide](Practice/singapore.md#retrieval) · [Official](https://github.com/AISGNUSNOAI/NOAI-2025/blob/main/NOAI2025-Section2Solutions.ipynb) |
| 1 | Singapore NOAI 2025 · Final | [Section 1: Multiple-Choice Questions](https://ioai.artix.tech/problems/sg-noai-2025-final-mcq) | See source |
| 1 | USA USAAIO 2025 · Round 1 | [Neural Network Basics](https://ioai.artix.tech/problems/us-usaaio-2025-round-1-neural-network-basics) | See source |
| 1 | USA USAAIO 2026 · Round 1 | [Derivative of tanh and a Vectorised MSE Gradient](https://ioai.artix.tech/problems/us-usaaio-2026-round-1-tanh-derivative-vectorised-gradient) | — |
| 1 | USA USAAIO 2026 · Round 1 | [Machine Learning Concepts (Multiple Choice)](https://ioai.artix.tech/problems/us-usaaio-2026-round-1-ml-concepts-multiple-choice) | — |
| 1 | USA USAAIO 2026 · Round 1 | [Matrix of a Linear Map and Rank-One Decomposition](https://ioai.artix.tech/problems/us-usaaio-2026-round-1-matrix-rank-one-decomposition) | — |
| 1 | USA USAAIO 2026 · Round 1 | [Ordering CNN Feature Maps](https://ioai.artix.tech/problems/us-usaaio-2026-round-1-ordering-cnn-feature-maps) | — |
| 1 | USA USAAIO 2026 · Round 1 | [Projection onto a Principal Component](https://ioai.artix.tech/problems/us-usaaio-2026-round-1-principal-component-projection) | — |
| ~2 | Bangladesh BdAIO 2024 · Preliminary Round (Toph) | [D. Can you predict?](https://ioai.artix.tech/problems/bdaio-bd-2024-prelim-d-can-you-predict) | — |
| ~2 | Bangladesh BdAIO 2024 · Preliminary Round (Toph) | [E. Cycle of life](https://ioai.artix.tech/problems/bdaio-bd-2024-prelim-e-cycle-of-life) | — |
| ~2 | Brazil OBOIA 2026 · Phase 1 (online MCQ, 31 Aug to 6 Sep 2026) | [First-phase test (Yann LeCun level)](https://ioai.artix.tech/problems/oboia-br-2026-phase1-mcq) | See source |
| ~2 | Brazil ONIA 2025 · Phase 1 | [First-phase test (all categories)](https://ioai.artix.tech/problems/onia-br-2025-phase1-mcq) | See source |
| ~2 | Brazil ONIA 2025 · Phase 2 | [Second-phase test (all categories)](https://ioai.artix.tech/problems/onia-br-2025-phase2-mcq) | See source |
| ~2 | Brazil ONIA 2025 · Phase 3 (Regular category) | [Third-phase multiple-choice test](https://ioai.artix.tech/problems/onia-br-2025-phase3-mcq-regular) | — |
| 2 | Bulgaria team selection 2026 · IOAI Team Selection | [Hidden Digits](https://ioai.artix.tech/problems/bg-tst-2026-team-selection-hidden-digits) | See source |
| 2 | Canada CAIO 2025 · National Qualifier | [AI Fundamentals Challenge](https://ioai.artix.tech/problems/ca-caio-2025-national-qualifier-ai-fundamentals-challenge) | — |
| 2 | Hungary HAIO 2024 · Summer National Final | [Music Classification](https://ioai.artix.tech/problems/hu-haio-2024-summer-national-music-classification) | See source |
| 2 | Hungary HAIO 2024 · Summer National Final | [Needle in a Haystack](https://ioai.artix.tech/problems/hu-haio-2024-summer-national-needle-in-a-haystack) | See source |
| 2 | Hungary HAIO 2024 · Summer National Final | [Scientific Task – ChatGPT](https://ioai.artix.tech/problems/hu-haio-2024-summer-national-chatgpt) | — |
| 2 | IAIO 2024 · Scientific (theory) round | [MDPs and Bellman equations](https://ioai.artix.tech/problems/iaio-2024-sci-q6-mdp) | See source |
| 2 | IAIO 2024 · Scientific (theory) round | [k-means by hand](https://ioai.artix.tech/problems/iaio-2024-sci-q3-kmeans) | See source |
| 2 | IAI²O / AIIC · Form A Q1.1 | [Regularization and feature scaling](IAI2O-AIIC/IAI2O_Final_Form_A_Questions.pdf#page%3D1) | [Study notes](IAI2O-AIIC/output/IAI2O_Form_A_Competition_Study_Guide.pdf) |
| 2 | IAI²O / AIIC · Form A Q1.2 | [Support vector machines](IAI2O-AIIC/IAI2O_Final_Form_A_Questions.pdf#page%3D1) | [Study notes](IAI2O-AIIC/output/IAI2O_Form_A_Competition_Study_Guide.pdf) |
| 2 | IAI²O / AIIC · Form A Q1.3 | [Gradient boosting and XGBoost](IAI2O-AIIC/IAI2O_Final_Form_A_Questions.pdf#page%3D1) | [Study notes](IAI2O-AIIC/output/IAI2O_Form_A_Competition_Study_Guide.pdf) |
| 2 | IAI²O / AIIC · Form A Q1.4 | [A* search](IAI2O-AIIC/IAI2O_Final_Form_A_Questions.pdf#page%3D2) | [Study notes](IAI2O-AIIC/output/IAI2O_Form_A_Competition_Study_Guide.pdf) |
| 2 | IAI²O / AIIC · Form A Q1.5 | [Neural networks and softmax](IAI2O-AIIC/IAI2O_Final_Form_A_Questions.pdf#page%3D2) | [Study notes](IAI2O-AIIC/output/IAI2O_Form_A_Competition_Study_Guide.pdf) |
| 2 | India INAIO 2025 · Stage 1 | [Stage 1 Test](https://ioai.artix.tech/problems/in-inaio-2025-stage-1-test) | See source |
| 2 | India INAIO 2026 · Stage 1 | [Stage 1 Alternate Test (28 February 2026)](https://ioai.artix.tech/problems/in-inaio-2026-stage-1-alternate-test) | — |
| 2 | India INAIO 2026 · Stage 1 | [Stage 1 Test (18 January 2026)](https://ioai.artix.tech/problems/in-inaio-2026-stage-1-original-test) | — |
| 2 | Indonesia IOAI selection 2025 · OSN 2025 AI Exhibition – Final | [Essay Paper](https://ioai.artix.tech/problems/id-ioai-sel-2025-osn-ai-exhibition-final-essay) | — |
| 2 | Indonesia IOAI selection 2025 · OSN 2025 AI Exhibition – Online Selection | [Online Selection Test](https://ioai.artix.tech/problems/id-ioai-sel-2025-osn-ai-exhibition-selection-selection-test) | — |
| 2 | Kazakhstan FAIO 2024 · Main competition | [C. Radioactive Decay](https://ioai.artix.tech/problems/kz-faio-2024-main-c-radioactive-decay) | — |
| 2 | Kazakhstan FAIO 2024 · Main competition | [F. SVM](https://ioai.artix.tech/problems/kz-faio-2024-main-f-svm) | — |
| 2 | Kazakhstan FAIO 2024 · Qualification (Yandex Contest) | [G. Into Space](https://ioai.artix.tech/problems/kz-faio-2024-qual-g-into-space) | — |
| 2 | Kazakhstan FAIO 2024 · Qualification (Yandex Contest) | [H. Meteorites with Gold](https://ioai.artix.tech/problems/kz-faio-2024-qual-h-meteorites-with-gold) | — |
| 2 | Kazakhstan FAIO 2024 · Qualification (Yandex Contest) | [I. Ray Is Misbehaving 2: Interference](https://ioai.artix.tech/problems/kz-faio-2024-qual-i-ray-misbehaving-2) | — |
| 2 | Malaysia MAIO 2025 · Malaysia AI Olympiad (national competition) | [Footprint of a Letter](https://ioai.artix.tech/problems/my-maio-2025-maio-footprint-of-a-letter) | [Notebook](https://github.com/jaredliw/ioai-tsp-2025/blob/main/maio-2025/maio_2025_letter_footprint.ipynb) |
| 2 | Philippines IOAI selection 2026 · National Finals | [Theory & Technical Concepts](https://ioai.artix.tech/problems/ph-ioaiph-2026-national-finals-theory-and-technical-concepts) | — |
| ~2 | Romania ROAI 2024 · County Stage | [Problem 1](https://ioai.artix.tech/problems/ro-roai-2024-county-problem-1) | See source |
| 2 | Romania ROAI 2025 · Selection Camp – Theory Test | [Theory Test (17 problems)](https://ioai.artix.tech/problems/ro-roai-2025-camp-theory-theory) | — |
| 2 | Romania ROAI 2026 · Local Stage | [ANPC: National Agency for the Protection of Researchers](https://ioai.artix.tech/problems/ro-roai-2026-local-anpc) | See source |
| 2 | Russia VsOSh AI 2026 · Final Stage, Tour 1 (theory) | [Random Generator](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-1-random-generator) | See source |
| 2 | Russia VsOSh AI 2026 · Municipal Stage (Moscow), grades 9–11 | [Maths in a Chatbot](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-municipal-moscow-maths-in-a-chatbot) | See source |
| 2 | Russia VsOSh AI 2026 · Regional Stage, Tour 1 (mathematics) | [Lonely Circle](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-1-lonely-circle) | See source |
| 2 | Russia VsOSh AI 2026 · Regional Stage, Tour 1 (mathematics) | [MAE](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-1-mae) | See source |
| 2 | Russia VsOSh AI 2026 · Regional Stage, Tour 1 (mathematics) | [Matrices and Forgotten Activations](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-1-matrices-and-forgotten-activations) | See source |
| 2 | Russia VsOSh AI 2026 · Regional Stage, Tour 1 (mathematics) | [Mean and Median](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-1-mean-and-median) | See source |
| 2 | Russia VsOSh AI 2026 · Regional Stage, Tour 1 (mathematics) | [NLP](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-1-nlp) | See source |
| 2 | Russia VsOSh AI 2026 · Regional Stage, Tour 1 (mathematics) | [Natural Numbers](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-1-natural-numbers) | See source |
| 2 | Russia VsOSh AI 2026 · School Stage (Moscow), grades 9–11 | [Minimise the Loss](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-moscow-minimise-the-loss) | See source |
| 2 | Russia VsOSh AI 2026 · School Stage (Moscow), grades 9–11 | [Two Positive Examples](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-moscow-two-positives) | See source |
| 2 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 1), grades 9–11 | [Shuffled Safe Codes](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-1-safe-codes) | See source |
| 2 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 1), grades 9–11 | [Spam Filter Metrics](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-1-spam-filter-metrics) | See source |
| 2 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 2), grades 9–11 | [Cat or Dog Threshold](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-2-cat-or-dog-threshold) | See source |
| 2 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 2), grades 9–11 | [Photo Contest: Range of Recall](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-2-photo-contest-recall) | See source |
| 2 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 3), grades 9–11 | [From Accuracy to Precision](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-3-accuracy-to-precision) | See source |
| 2 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 3), grades 9–11 | [The Flower-Shop Intern](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-3-flower-intern) | See source |
| 2 | Russia VsOSh AI 2026 · School Stage (Sirius platform, region group 4), grades 9–11 | [Homework or Answer Key](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-school-sirius-group-4-homework-or-cheat-sheet) | See source |
| 2 | Singapore NOAI 2026 · Final Assessment | [Section 1: Multiple-Choice Questions](https://ioai.artix.tech/problems/sg-noai-2026-final-mcq) | See source |
| 2 | Singapore NOAI 2026 · Preliminary Round | [Preliminary Round Assessment (300 MCQs)](https://ioai.artix.tech/problems/sg-noai-2026-preliminary-300-mcqs) | See source |
| 2 | Slovakia OAI 2026 · Home Preparation | [The Mischievous but Wise Eraser](https://ioai.artix.tech/problems/sk-oai-2026-home-mischievous-eraser) | See source |
| 2 | USA USAAIO 2025 · Round 1 | [Linear Recurrences and Spectral Decomposition](https://ioai.artix.tech/problems/us-usaaio-2025-round-1-linear-recurrence-spectral-decomposition) | See source |
| 2 | USA USAAIO 2025 · Round 1 | [Logistic Regression from Scratch](https://ioai.artix.tech/problems/us-usaaio-2025-round-1-logistic-regression-from-scratch) | See source |
| 2 | USA USAAIO 2025 · Round 2 | [CLIP Image–Text Matching](https://ioai.artix.tech/problems/us-usaaio-2025-round-2-clip-image-text-matching) | See source |
| 2 | USA USAAIO 2026 · Round 1 | [Hand-Built Threshold MLP for a Triangle](https://ioai.artix.tech/problems/us-usaaio-2026-round-1-threshold-mlp-triangle) | — |
| ~3 | Brazil ONIA 2025 · Phase 4, stage 1 (20 May 2025) | [Fourth-phase stage 1 test](https://ioai.artix.tech/problems/onia-br-2025-phase4-stage1) | See source |
| ~3 | Brazil ONIA 2025 · Phase 4, stage 2 (13 Jun 2025) | [Fourth-phase stage 2 test with justifications](https://ioai.artix.tech/problems/onia-br-2025-phase4-stage2) | See source |
| 3 | France OFIA 2025 · Stage 1 (first online selection round) | [Mushroom Mission on ExoMycelia-7](https://ioai.artix.tech/problems/fr-ofia-2025-stage-1-mushroom-mission) | — |
| ~3 | Hungary HAIO 2026 · Summer National Final | [Theory Round](https://ioai.artix.tech/problems/hu-haio-2026-summer-national-theory-round) | See source |
| ~3 | Hungary HAIO 2026 · Winter National Qualifier (17 Oct 2026), theory round | [Winter Qualifier Theory Paper](https://ioai.artix.tech/problems/haio-hu-2026-winter-theory) | See source |
| 3 | IAI²O / AIIC · Form A Q2 | [Classical machine learning](IAI2O-AIIC/IAI2O_Final_Form_A_Questions.pdf#page%3D2) | [Study notes](IAI2O-AIIC/output/IAI2O_Form_A_Competition_Study_Guide.pdf) |
| 3 | IAI²O / AIIC · Form A Q3 | [CNNs, softmax and backpropagation](IAI2O-AIIC/IAI2O_Final_Form_A_Questions.pdf#page%3D3) | [Study notes](IAI2O-AIIC/output/IAI2O_Form_A_Competition_Study_Guide.pdf) |
| 3 | India INAIO 2025 · Stage 2 | [Theory Problems](https://ioai.artix.tech/problems/in-inaio-2025-stage-2-theory) | — |
| 3 | India INAIO 2025 · Stage 3 | [Theory (Part 1)](https://ioai.artix.tech/problems/in-inaio-2025-stage-3-theory) | — |
| 3 | India INAIO 2026 · Stage 2 | [Theory](https://ioai.artix.tech/problems/in-inaio-2026-stage-2-theory) | — |
| 3 | Kazakhstan FAIO 2024 · Qualification (Yandex Contest) | [J. Dividing the Stars](https://ioai.artix.tech/problems/kz-faio-2024-qual-j-dividing-the-stars) | — |
| ~3 | RAISE Cup 2026 · RAISE Cup 2026 (17 Oct 2026, Bucharest + online) | [Is this even AI?](https://ioai.artix.tech/problems/raise-ro-2026-cup-is-this-even-ai) | — |
| 3 | Romania ROAI 2026 · Selection Camp – Theory Test | [Theory Test (21 problems)](https://ioai.artix.tech/problems/ro-roai-2026-camp-theory-theory) | See source |
| 3 | Russia VsOSh AI 2026 · Final Stage, Tour 1 (theory) | [A Fictional Situation](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-1-fictional-situation) | See source |
| 3 | Russia VsOSh AI 2026 · Final Stage, Tour 1 (theory) | [Gradient Descent on Paper](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-1-gradient-descent-on-paper) | See source |
| 3 | Russia VsOSh AI 2026 · Final Stage, Tour 1 (theory) | [New Sample](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-1-new-sample) | See source |
| 3 | Russia VsOSh AI 2026 · Municipal Stage (Moscow), grades 9–11 | [Heat Map](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-municipal-moscow-heat-map) | See source |
| 3 | Russia VsOSh AI 2026 · Regional Stage, Tour 1 (mathematics) | [Segments](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-1-segments) | See source |
| 3 | Slovakia OAI 2026 · National Round | [About Cinderella](https://ioai.artix.tech/problems/sk-oai-2026-national-cinderella) | See source |
| 3 | USA USAAIO 2025 · Round 2 | [Multi-Head Attention and Its Variants (GQA and MLA)](https://ioai.artix.tech/problems/us-usaaio-2025-round-2-attention-variants-gqa-mla) | See source |
| 3 | USA USAAIO 2025 · Round 2 | [Physics-Informed Neural Network for the Heat Equation](https://ioai.artix.tech/problems/us-usaaio-2025-round-2-pinn-heat-equation) | See source |
| 3 | USA USAAIO 2026 · Round 1 | [Word Embedding Similarity and Low-Rank Approximation](https://ioai.artix.tech/problems/us-usaaio-2026-round-1-word-embedding-similarity-low-rank) | — |
| 3 | USA USAAIO 2026 · Round 2 | [Diffusion Models](https://ioai.artix.tech/problems/us-usaaio-2026-round-2-diffusion-models) | — |
| 3 | USA USAAIO 2026 · Round 2 | [Linear Attention Is All You Need](https://ioai.artix.tech/problems/us-usaaio-2026-round-2-linear-attention) | — |
| 4 | IAIO 2024 · Scientific (theory) round | [Kernel perceptron](https://ioai.artix.tech/problems/iaio-2024-sci-q5-kernel-perceptron) | See source |
| 4 | IAI²O / AIIC · Form A Q4 | [Attention invariances](IAI2O-AIIC/IAI2O_Final_Form_A_Questions.pdf#page%3D4) | [Study notes](IAI2O-AIIC/output/IAI2O_Form_A_Competition_Study_Guide.pdf) |
| 4 | Russia VsOSh AI 2026 · Final Stage, Tour 1 (theory) | [Laser](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-1-laser) | See source |

[Back to topics](#problem-bank)

### Tabular

Fit a simple baseline and inspect individual errors before tuning.

| Level | Event | Problem | After trying |
|---:|---|---|---|
| 1 | APOAI 2025 · Mock competition | [Basketball Shooting Percentage](https://ioai.artix.tech/problems/apoai-2025-mock-basketball) | See source |
| 1 | China NOAI 2024 · R2 | [Predicting the Shooting Percentage of Basketball Stars](https://github.com/jaredliw/ioai-tsp-2025/tree/main/noai-china-2024/basketball-shooting) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2024-round-2-basketball-shooting/editorial/) · [Notebook](https://github.com/jaredliw/ioai-tsp-2025/blob/main/noai-china-2024/basketball-shooting/basketball-shooting.ipynb) |
| 1 | Indonesia IOAI selection 2025 · OSN 2025 AI Exhibition – Final | [Exploratory Data Analysis of Cinema Ticket Sales](https://ioai.artix.tech/problems/id-ioai-sel-2025-osn-ai-exhibition-final-cinema-ticket-eda) | — |
| 1 | Kazakhstan FAIO 2024 · Main competition | [B. The Story of a Meteorologist](https://ioai.artix.tech/problems/kz-faio-2024-main-b-meteorologist) | — |
| 1 | Kazakhstan FAIO 2024 · Main competition | [D. K-means](https://ioai.artix.tech/problems/kz-faio-2024-main-d-kmeans) | — |
| 1 | Practice · mlcompete | [Diamonds](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/mlcompete/others/diamonds.ipynb) | Solved notebook |
| 1 | Practice · mlcompete | [Iris](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/mlcompete/others/iris.ipynb) | Solved notebook |
| 1 | Practice · simulare-01 | [Credit score](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/simulare-01/credit-score/credit-score.ipynb) | Solved notebook |
| 1 | Practice · simulare-01 | [Livrare pachete](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/simulare-01/livrare-pachete/livrare-pachete.ipynb) | Solved notebook |
| 1 | Practice · simulare-02 | [House prices](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/simulare-02/pret-casa/pret-casa.ipynb) | Solved notebook |
| 1 | Practice · simulare-03 | [Admission](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/simulare-03/admitere-liceu/admitere-liceu.ipynb) | Solved notebook |
| 1 | Practice · simulare-03 | [Exam score](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/simulare-03/scor-examen/scor-examen.ipynb) | Solved notebook |
| 1 | Romania ONIA 2026 · Local Stage | [Analysis and Classification of Churn in Telecommunications Services](https://ioai.artix.tech/problems/ro-onia-2026-local-telecom-churn) | See source |
| 1 | Romania ONIA 2026 · Local Stage | [Museums in Romania](https://ioai.artix.tech/problems/ro-onia-2026-local-museums-in-romania) | See source |
| 1 | Romania ROAI 2025 · County Stage | [Calorie Consumption](https://ioai.artix.tech/problems/ro-roai-2025-county-calorie-consumption) | See source |
| 1 | Romania ROAI 2025 · County Stage | [SmartCargo – Optimising Deliveries in Romania](https://ioai.artix.tech/problems/ro-roai-2025-county-smartcargo) | See source |
| 1 | Romania ROAI 2026 · Local Stage | [Soil Quality Prediction](https://ioai.artix.tech/problems/ro-roai-2026-local-soil-quality) | See source |
| 1 | Russia VsOSh AI 2026 · Regional Stage, Tour 2 (data analysis and machine learning) | [Recommendation Islands](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-2-recommendation-islands) | See source |
| 1 | USA USAAIO 2026 · Round 1 | [Breast Cancer Classification with k-NN](https://ioai.artix.tech/problems/us-usaaio-2026-round-1-breast-cancer-knn) | — |
| 2 | Bangladesh BdAIO 2024 · BdAIO 2024 problems (round not stated) | [Ace the Grades](https://ioai.artix.tech/problems/bd-bdaio-2024-kaggle-problems-ace-the-grades) | — |
| 2 | Bangladesh BdAIO 2024 · BdAIO 2024 problems (round not stated) | [Segment & Conquer](https://ioai.artix.tech/problems/bd-bdaio-2024-kaggle-problems-segment-and-conquer) | — |
| 2 | Benin selection 2025 · Selection test (Kaggle) | [Binary Classification on Synthetic Tabular Data](https://ioai.artix.tech/problems/bj-onia-2025-kaggle-selection-binary-classification) | — |
| 2 | Bulgaria NCAI 2026 · National Competition in AI, final (in-person) round | [Wild Blueberry Yield Prediction](https://ioai.artix.tech/problems/bg-ncai-2026-ncai-final-wild-blueberry-yield) | — |
| 2 | Bulgaria team selection 2025 · IOAI Team Selection | [Salary Prediction](https://ioai.artix.tech/problems/bg-tst-2025-team-selection-salary-prediction) | See source |
| ~2 | Canada CAIO 2025 · National Qualifier | [Applied Problem Solving: Loan Default Prediction](https://ioai.artix.tech/problems/ca-caio-2025-national-qualifier-loan-default-prediction) | See source |
| 2 | Cyprus AI Camp 2026 · IOAI Selection Camp | [Cyprus Cars Price Oracle](https://ioai.artix.tech/problems/cy-tst-2026-camp-cyprus-cars-price-oracle) | — |
| 2 | Cyprus AI Camp 2026 · IOAI Selection Camp | [The Enigma of Wine Quality](https://ioai.artix.tech/problems/cy-tst-2026-camp-the-enigma-of-wine-quality) | — |
| 2 | Hungary HAIO 2025 · Summer Online Qualifier | [University Admissions](https://ioai.artix.tech/problems/hu-haio-2025-summer-online-university-admissions) | See source |
| 2 | Hungary HAIO 2026 · Summer Online Qualifier | [Counting Snowmen](https://ioai.artix.tech/problems/hu-haio-2026-summer-online-counting-snowmen) | — |
| 2 | IOAI 2025 · Individual Day 2 | [Antique Painting Authentication](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Antique/Antique.ipynb) | [Guide](Solutions/IOAI-2025/Individual/05%20Antique%20Painting%20Authentication.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Antique/Solution/Antique_Solution.ipynb) · [CPU code](Practice/code/antique.py) |
| 2 | Kazakhstan IOAI TST 2025 · IOAI Team Selection Test | [Football Player Clustering](https://ioai.artix.tech/problems/kz-tst-2025-tst-football-player-clustering) | See source |
| 2 | Malaysia MAIO 2025 · Malaysia AI Olympiad (national competition) | [Eye for Feature Engineering](https://ioai.artix.tech/problems/my-maio-2025-maio-eye-for-feature-engineering) | [Notebook](https://github.com/jaredliw/ioai-tsp-2025/blob/main/maio-2025/maio_2025_eye_for_feature_engineering.ipynb) |
| ~2 | Moldova AI Olympiad 2026 · Simulation #1 (selection round) | [The Golden Card of the Codru](https://ioai.artix.tech/problems/md-onia-2026-simulation-1-golden-card) | — |
| 2 | NEOAI 2025 · Day 1 | [Tricy Table Data](https://ioai.artix.tech/problems/neoai-2025-d1-tricy-table) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2025/day_1/1_tricy_table.ipynb) |
| 2 | NEOAI 2026 · Homework (take-home) | [Code Stars](https://ioai.artix.tech/problems/neoai-2026-hw-code-stars) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2026/homework/1_codestars.ipynb) |
| 2 | Peru OPEIA 2026 · Virtual Phase | [Sentinel of the Metropolis](https://ioai.artix.tech/problems/pe-opeia-2026-sentinel-of-the-metropolis) | — |
| 2 | Practice · mlcompete | [Solar energy](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/mlcompete/others/energie_solara.ipynb) | Solved notebook |
| 2 | Practice · simulare-02 | [Patient status](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/simulare-02/status-pacient/status-pacient.ipynb) | Solved notebook |
| ~2 | Romania ONIA 2026 · County Stage, Grades 11–12 | [Sparks](https://ioai.artix.tech/problems/ro-onia-2026-county-11-12-sparks) | — |
| 2 | Romania ONIA 2026 · County Stage, Grades 9–10 | [Fire Distinguisher](https://ioai.artix.tech/problems/ro-onia-2026-county-9-10-fire-distinguisher) | — |
| 2 | Romania ONIA 2026 · County Stage, Grades 9–10 | [Robots in the Maze](https://ioai.artix.tech/problems/ro-onia-2026-county-9-10-robots-in-the-maze) | — |
| ~2 | Romania ROAI 2024 · County Stage | [Points Classifier](https://ioai.artix.tech/problems/ro-roai-2024-county-points-classifier) | See source |
| 2 | Romania ROAI 2025 · Simulare OJIA 1 | [Livrare pachete](https://ioai.artix.tech/problems/ro-roai-2025-sim-ojia-1-livrare-pachete) | — |
| 2 | Romania ROAI 2025 · Simulare OJIA 2 | [Predicția prețului unei case](https://ioai.artix.tech/problems/ro-roai-2025-sim-ojia-2-house-price) | — |
| 2 | Romania ROAI 2025 · Simulare OJIA 2 | [Predicția statusului pacientului](https://ioai.artix.tech/problems/ro-roai-2025-sim-ojia-2-patient-status) | — |
| 2 | Romania ROAI 2025 · Simulare OJIA 3 | [Predicția scorului la examen](https://ioai.artix.tech/problems/ro-roai-2025-sim-ojia-3-exam-score) | — |
| 2 | Romania ROAI 2025 · Simulare OJIA 3 | [Problema Admiterii la un liceu de elită](https://ioai.artix.tech/problems/ro-roai-2025-sim-ojia-3-elite-admission) | — |
| 2 | Romania ROAI 2026 · County Stage, Grades 11–12 | [The Good Nurse vs. Andrew Anarchy](https://ioai.artix.tech/problems/ro-roai-2026-county-11-12-good-nurse) | See source |
| 2 | Romania ROAI 2026 · County Stage, Grades 9–10 | [Asteroids](https://ioai.artix.tech/problems/ro-roai-2026-county-9-10-asteroids) | See source |
| 2 | Russia NTO AI 2026 · Stage 1 (qualifying), engineering tour | [Classification of Space Objects](https://ioai.artix.tech/problems/ru-nto-ai-2026-stage-1-space-object-classification) | See source |
| 2 | Russia VsOSh AI 2026 · Final Stage, Tour 2 (practical) | [What to Watch?](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-2-what-to-watch) | See source |
| 2 | Russia VsOSh AI 2026 · Regional Stage, Tour 2 (data analysis and machine learning) | [Clustering](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-2-clustering) | See source |
| 2 | Singapore NOAI 2026 · Final Assessment | [Gradient Boosting from Scratch](https://github.com/AISGNUSNOAI/NOAI-2026/blob/main/question_1_v20022026.ipynb) | [Official](https://github.com/AISGNUSNOAI/NOAI-2026/blob/main/question_1_solution.ipynb) |
| 2 | Singapore team selection 2025 · IOAI 2025 selection test (ML) | [Mental Health ML Task](https://ioai.artix.tech/problems/sg-tst-2025-selection-ml-mental-health) | — |
| 2 | Slovakia OAI 2026 · Home Preparation | [Predicting the Energy Value of Meals and Designing a Healthier Alternative with AI](https://ioai.artix.tech/problems/sk-oai-2026-home-meal-energy) | — |
| 2 | Slovakia OAI 2026 · National Round | [Recognising Grains (Dry Bean Varieties)](https://ioai.artix.tech/problems/sk-oai-2026-national-bean-varieties) | — |
| 2 | Spain selection camp 2026 · Camp day 2 (Kaggle) | [Tenerife day2 - weather prediction](https://ioai.artix.tech/problems/es-camp-2026-day2-weather-prediction) | — |
| 2 | Sweden SAIO  · Open | [Relay the delay!](https://ioai.artix.tech/problems/se-saio-trains3) | — |
| 2 | pre-IAIO (unofficial) 2026 · Unofficial pre-IAIO contest (Nitro) | [The Hidden Noise](https://ioai.artix.tech/problems/preiaio-2026-the-hidden-noise) | See source |
| 3 | AICC 2025 · Round 0 | [Deceptive Points](https://www.kaggle.com/competitions/deceptive-points-aicc-round-0) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-0/deceptive-points.ipynb) |
| 3 | AICC 2026 · Round 11 | [Cosmos Cosmic Run](https://www.kaggle.com/competitions/cosmos-cosmic-run-aicc-round-11/) | — |
| ~3 | AICC 2026 · Round 12 | [Moonlight At Midday](https://www.kaggle.com/competitions/moonlight-at-midday-aicc-round-12/) | — |
| 3 | AICC 2026 · Round 3 | [Morty's Time Paradox](https://www.kaggle.com/competitions/mortys-time-paradox-aicc-round-3/overview) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-3/morty-time-paradox.ipynb) |
| ~3 | AOAI (African Olympiad in AI) 2026 · Contest, Task 3 (Kaggle) | [Moth Hardness Task](https://ioai.artix.tech/problems/aoai-2026-contest-task3-moth-hardness) | See source |
| ~3 | AOAI (African Olympiad in AI) 2026 · Contest, Task 4 (Kaggle) | [Cirrhosis Outcomes Prediction Task](https://ioai.artix.tech/problems/aoai-2026-contest-task4-cirrhosis-outcomes) | See source |
| ~3 | APOAI 2026 · Contest | [Cosmic Probe: Star-Galaxy-Quasar Classification](https://ioai.artix.tech/problems/apoai-2026-cosmic-probe) | — |
| ~3 | Brazil OIAA (Olimpíada de IA Aplicada, Goiás) 2025 · 1st qualifying stage (online, Kaggle, Sep to Oct 2025) | [Aprendizado de Máquina - 1ª Fase (movie recommender)](https://ioai.artix.tech/problems/oiaa-br-2025-stage1-movie-ratings) | — |
| ~3 | China NOAI 2025 · R2 | [Chemical Reaction Kinetics Simulation](https://www.bohrium.com/en/competitions/25136176824) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2025-round-2-chemical-reaction-kinetics/editorial/) |
| ~3 | Colombia AI Olympiad 2025 · Problem 1 (round not stated) | [Heart Disease Risk Prediction](https://ioai.artix.tech/problems/co-oacia-2025-problem-1-heart-disease-risk) | See source |
| 3 | Cyprus AI Camp 2026 · IOAI Selection Camp | [Binary Classification in Space](https://ioai.artix.tech/problems/cy-tst-2026-camp-binary-classification-in-space) | — |
| ~3 | Georgia AI Olympiad 2026 · Georgian AI League I (practice contest) | [Data Reduction Optimisation](https://ioai.artix.tech/problems/ge-gaia-2026-ai-league-1-data-reduction) | — |
| ~3 | Georgia AI Olympiad 2026 · Georgian AI League I (practice contest) | [Memory Trace](https://ioai.artix.tech/problems/ge-gaia-2026-ai-league-1-memory-trace) | — |
| ~3 | Georgia AI Olympiad 2026 · Georgian AI League I (practice contest) | [Planet X Model Selection](https://ioai.artix.tech/problems/ge-gaia-2026-ai-league-1-planet-x-model-selection) | — |
| 3 | Hungary HAIO 2026 · Summer Online Qualifier | [Production Line Quality Control](https://ioai.artix.tech/problems/hu-haio-2026-summer-online-production-line-quality-control) | See source |
| 3 | IOAI 2024 · Scientific Round, On-Site | [Lost in Hyperspace](https://github.com/IOAI-official/IOAI-2024/blob/main/On-Site-Round/Lost_in_Hyperspace/Lost_in_Hyperspace.ipynb) | [Guide](Solutions/IOAI-2024/On-Site/01%20Lost%20in%20Hyperspace%20%28ML%29.md) · [Official](https://github.com/IOAI-official/IOAI-2024/blob/main/On-Site-Round/Lost_in_Hyperspace/Solution/Lost_in_Hyperspace_Solution.ipynb) · [CPU code](Practice/code/hyperspace.py) |
| 3 | IOAI 2025 · Online practice | [Chemical Reaction Kinetics](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/ioai/2025/mock-contest/baseline/IOAI2025%20Online%20Practice%20Contest%20Chemical%20Reaction%20Kinetics%20Simulation%20S1.ipynb) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/ioai/2025/mock-contest/02-chem-simulation.ipynb) |
| 3 | India INAIO 2025 · Stage 2 | [Classifying the Unnown: Decoding the Mystery of Genetics and Terrain](https://ioai.artix.tech/problems/in-inaio-2025-stage-2-classifying-the-unnown) | — |
| ~3 | Indonesia IOAI selection 2025 · Pelatnas IOAI practice 3 (Kaggle, Jun 2025) | [Wine Category Classification](https://ioai.artix.tech/problems/id-ioai-sel-2025-pelatnas-latihan-3-wine) | — |
| ~3 | Kazakhstan AI Olymp 2026 · Second Round (Nitro AI Judge) | [Zhuldyzzhan's Detective Agency](https://ioai.artix.tech/problems/kz-ai-olymp-2026-r2-detective-agency) | — |
| ~3 | Kazakhstan FAIO 2025 · Round 1 (Kaggle) | [Kazakh Letters](https://ioai.artix.tech/problems/kz-faio-2025-r1-kazakh-letters) | — |
| 3 | NEOAI 2026 · Day 1 | [Kaggleforces](https://ioai.artix.tech/problems/neoai-2026-d1-kaggleforces) | — |
| 3 | Peru OPEIA 2025 · Competition | [The Mistic Alpaca](https://ioai.artix.tech/problems/pe-opeia-2025-mistic-alpaca) | — |
| 3 | Poland OAI 2025 · Stage II | [Credit Taking – Explaining Model Decisions](https://ioai.artix.tech/problems/pl-oai-2025-stage-2-credit-taking) | See source |
| 3 | Romania ONIA 2026 · County Stage, Grades 11–12 | [Juditis Mission](https://ioai.artix.tech/problems/ro-onia-2026-county-11-12-juditis-mission) | — |
| 3 | Romania ONIA 2026 · National Stage | [The Ghost in the Machine](https://ioai.artix.tech/problems/ro-onia-2026-national-ghost-in-the-machine) | — |
| 3 | Romania ROAI 2025 · Simulare OJIA 1 | [Credit Score](https://ioai.artix.tech/problems/ro-roai-2025-sim-ojia-1-credit-score) | — |
| 3 | Russia NTO AI 2024 · Stage 1 (qualifying), engineering tour | [PN-expert: Parkinson's Exercise Classification](https://ioai.artix.tech/problems/ru-nto-ai-2024-stage-1-pn-expert) | See source |
| ~3 | Russia NTO AI 2026 · Stage 2 (qualifying), engineering tour | [Predicting the Rating of the Next Book Read](https://ioai.artix.tech/problems/ru-nto-ai-2026-stage-2-next-book-rating) | See source |
| ~3 | Russia NTO AI 2026 · Stage 2 (qualifying), engineering tour | [Ranking Candidate Books by Three-level Relevance](https://ioai.artix.tech/problems/ru-nto-ai-2026-stage-2-candidate-book-ranking) | See source |
| 3 | Russia VsOSh AI 2026 · Final Stage, Tour 2 (practical) | [A Beginner's Mistake](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-2-beginners-mistake) | See source |
| 3 | Russia VsOSh AI 2026 · Regional Stage, Tour 2 (data analysis and machine learning) | [Apartment Rental Prices](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-2-apartment-rental-prices) | See source |
| ~3 | Russia VsOSh AI 2026 · Regional Stage, Tour 2 (data analysis and machine learning) | [The Martian Archivist](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-regional-tour-2-martian-archivist) | See source |
| ~3 | Saudi Arabia KAUST IOAI training camp 2026 · Day 5 exam (private Kaggle) | [Agent Rumble](https://ioai.artix.tech/problems/sa-kaust-2026-day5-exam-agent-rumble) | — |
| ~3 | Saudi Arabia KAUST IOAI training camp 2026 · KAUST-IOAI L1 2026, Round 2 (Kaggle) | [Cyber Attack Detection and Classification](https://ioai.artix.tech/problems/sa-kaust-2026-l1-round2-cyber-attack) | — |
| 3 | Singapore team selection 2025 · IOAI 2025 residential camp final selection (ML) | [When Machine Learning meet Cybersecurity (HDB resale recovery)](https://ioai.artix.tech/problems/sg-tst-2025-camp-ml-hdb-recovery) | — |
| 3 | Sweden SAIO  · Open | [Disaster in Chongmetry](https://ioai.artix.tech/problems/se-saio-chongmetry) | — |
| 3 | Sweden SAIO  · Open | [Fraudster](https://ioai.artix.tech/problems/se-saio-fraudster) | — |
| 3 | pre-IAIO (unofficial) 2026 · Unofficial pre-IAIO contest (Nitro) | [Meaning of Life](https://ioai.artix.tech/problems/preiaio-2026-meaning-of-life) | See source |
| 4 | AICC 2025 · Round 0 | [Latent Model Classification](https://www.kaggle.com/competitions/latent-model-classification-aicc-round-0/) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-0/latent-model-classification.ipynb) |
| 4 | AICC 2026 · Round 6 | [Massive Problem](https://www.kaggle.com/competitions/massive-problem-aicc-round-6) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-6/massive-problem.ipynb) |
| ~4 | Georgia AI Olympiad 2025 · Final Round | [Predicting Students' Future: The Secret of the Lost Code](https://ioai.artix.tech/problems/ge-gaia-2025-final-three-models) | — |
| 4 | Hungary HAIO 2026 · Summer National Final | [Corrupt Codex](https://ioai.artix.tech/problems/hu-haio-2026-summer-national-corrupt-codex) | See source |
| 4 | Hungary HAIO 2026 · Winter National Qualifier (17 Oct 2026), practical round | [Kettős Könyvelés (Double Entry)](https://ioai.artix.tech/problems/hu-haio-2026-winter-national-double-bookkeeping) | See source |
| 4 | IOAI 2024 · Scientific Round, At-Home | [Save the Factory](https://ioai-official.org/wp-content/uploads/2025/06/At-home-problems.zip) | [ZIP](https://ioai-official.org/wp-content/uploads/2025/06/Best-solutions-at-home-problems.zip) |
| ~4 | Kazakhstan FAIO 2025 · Round 2 (Kaggle) | [HearMe: Personalized Music Recommender](https://ioai.artix.tech/problems/kz-faio-2025-r2-hearme-recommender) | — |
| 4 | Poland OAI 2026 · Stage II | [Decision Trees](https://ioai.artix.tech/problems/pl-oai-2026-stage-2-decision-trees) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2026-stage-2-decision-trees/editorial/) |
| ~4 | Russia IAIO selection 2026 · IAIO 2026 team selection (online, Dec 2025) | [Recommend music](https://ioai.artix.tech/problems/iaio-sel-ru-2026-day1-recommend-music) | — |
| 4 | Russia NTO AI 2026 · Final Stage, engineering tour (team) | [Lost Interactions](https://ioai.artix.tech/problems/ru-nto-ai-2026-final-lost-interactions) | See source |
| ~4 | Spain selection camp 2026 · Contest 2 in IOAI format (day 10) | [Clustering](https://ioai.artix.tech/problems/es-camp-2026-day10-clustering) | — |

[Back to topics](#problem-bank)

### Vision

Plot the image and its label after applying every transformation.

| Level | Event | Problem | After trying |
|---:|---|---|---|
| 1 | APOAI 2025 · Mock competition | [Real or Fake Image Recognition](https://ioai.artix.tech/problems/apoai-2025-mock-real-or-fake) | See source |
| 1 | Bangladesh BdAIO 2024 · BdAIO 2024 problems (round not stated) | [The Clothing Sale](https://ioai.artix.tech/problems/bd-bdaio-2024-kaggle-problems-the-clothing-sale) | [Editorial](https://checklist.sota-ai.org/problems/bdaio-bangladesh-2024-kaggle-problems-the-clothing-sale/editorial/) |
| 1 | China NOAI 2024 · R2 | [Real or Fake Image Recognition Task](https://github.com/jaredliw/ioai-tsp-2025/tree/main/noai-china-2024/real-or-fake-image) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2024-round-2-real-or-fake-images/editorial/) · [Notebook](https://github.com/jaredliw/ioai-tsp-2025/blob/main/noai-china-2024/real-or-fake-image/real-or-fake-image.ipynb) |
| 1 | Hungary HAIO 2024 · Summer National Final | [Hidden Treasure](https://ioai.artix.tech/problems/hu-haio-2024-summer-national-hidden-treasure) | See source |
| 1 | Hungary HAIO 2024 · Summer National Final | [Smart Farmer John](https://ioai.artix.tech/problems/hu-haio-2024-summer-national-smart-farmer-john) | See source |
| 1 | Russia NTO AI 2025 · Stage 1 (qualifying), engineering tour | [Multi-class Classification of Animals in Camera-trap Photos](https://ioai.artix.tech/problems/ru-nto-ai-2025-stage-1-camera-trap-group-classification) | See source |
| 1 | Singapore team selection 2024 · IOAI 2024 selection test (CV) | [Image Classification on CIFAR-10 via ResNet](https://ioai.artix.tech/problems/sg-tst-2024-selection-cv-cifar10-resnet) | — |
| 1 | Sweden SAIO  · Open | [MiNISTer](https://ioai.artix.tech/problems/se-saio-minister) | — |
| 1 | USA USAAIO 2026 · Round 1 | [ResNet-50 Parameters and a Frozen Backbone](https://ioai.artix.tech/problems/us-usaaio-2026-round-1-resnet50-parameters-frozen-backbone) | — |
| 2 | AICC 2025 · Round 2 | [Face Matching](https://www.kaggle.com/competitions/face-matching-aicc-round-2) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-2/face-matching.ipynb) |
| ~2 | Benin selection 2026 · Phase 1 | [Road Segment Detection](https://ioai.artix.tech/problems/bj-onia-2026-phase-1-road-segment-detection) | — |
| 2 | Bulgaria team selection 2026 · IOAI Team Selection | [Are You Surprised? (Facial Emotion Recognition)](https://ioai.artix.tech/problems/bg-tst-2026-team-selection-emotion-recognition) | See source |
| 2 | Cyprus AI Camp 2026 · IOAI Selection Camp | [Galaxy10 Classification](https://ioai.artix.tech/problems/cy-tst-2026-camp-galaxy-10-classification) | — |
| ~2 | EUROAI (CEOAI) 2026 · Practice Round 1 | [Star Observatory](https://ioai.artix.tech/problems/ceoai-2026-practice1-star-observatory) | — |
| 2 | Hungary HAIO 2024 · Summer National Final | [Transfer Learning](https://ioai.artix.tech/problems/hu-haio-2024-summer-national-transfer-learning) | See source |
| 2 | Hungary HAIO 2026 · Summer National Final | [Shredded Documents](https://ioai.artix.tech/problems/hu-haio-2026-summer-national-shredded-documents) | See source |
| 2 | IOAI 2024 · Practical Round (team) | [Album Cover Design](https://ioai-official.org/wp-content/uploads/2025/06/Practical-Round-problems.zip) | [ZIP](https://ioai-official.org/wp-content/uploads/2025/06/Practical-round-best-solutions.zip) |
| 2 | India INAIO 2025 · Stage 2 | [Drone Patrol: From Vivid Landscapes to Monochrome Missions](https://ioai.artix.tech/problems/in-inaio-2025-stage-2-drone-patrol) | — |
| 2 | Peru OPEIA 2025 · Competition | [AI Challenge: Mission EMO — Teaching Machines to Feel](https://ioai.artix.tech/problems/pe-opeia-2025-mission-emo) | — |
| 2 | Philippines IOAI selection 2026 · National Finals | [Typhoon Intensity Estimation](https://ioai.artix.tech/problems/ph-ioaiph-2026-national-finals-typhoon-intensity-estimation) | — |
| 2 | Poland OAI 2024 · Stage I | [Adversarial Attacks](https://ioai.artix.tech/problems/pl-oai-2024-stage-1-adversarial-attacks) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2024-stage-1-adversarial-attacks/editorial/) |
| 2 | Poland OAI 2024 · Stage I | [Imbalanced Classification](https://ioai.artix.tech/problems/pl-oai-2024-stage-1-imbalanced-classification) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2024-stage-1-imbalanced-classification/editorial/) |
| 2 | Poland OAI 2025 · Final (Stage III) | [Inpainting with Implicit Neural Representations](https://ioai.artix.tech/problems/pl-oai-2025-final-inpainting) | See source |
| 2 | Poland OAI 2026 · Stage I | [Convolutional Filters](https://ioai.artix.tech/problems/pl-oai-2026-stage-1-convolutional-filters) | — |
| 2 | Poland OAI 2026 · Stage I | [Multi-Label Classification](https://ioai.artix.tech/problems/pl-oai-2026-stage-1-multi-label-classification) | — |
| 2 | Poland OAI 2026 · Stage I | [Multispectral Data Segmentation](https://ioai.artix.tech/problems/pl-oai-2026-stage-1-multispectral-segmentation) | See source |
| 2 | Romania ONIA 2026 · National Stage | [Gender biases shall not pass: Test-time debiasing of pretrained embeddings](https://ioai.artix.tech/problems/ro-onia-2026-national-gender-bias-debiasing) | See source |
| 2 | Romania ROAI 2026 · County Stage, Grades 11–12 | [Nuclear Data Analysis from a Webcam](https://ioai.artix.tech/problems/ro-roai-2026-county-11-12-nuclear-webcam) | See source |
| ~2 | Romania ROAI 2026 · Selection Camp Qualifier | [Professor Grammar vs. the Box Avalanche](https://ioai.artix.tech/problems/ro-roai-2026-camp-qualifier-professor-grammar) | — |
| 2 | Russia NTO AI 2025 · Stage 2 (qualifying), engineering tour | [Multi-class Animal Species Classification in Camera-trap Photos](https://ioai.artix.tech/problems/ru-nto-ai-2025-stage-2-camera-trap-species-classification) | — |
| 2 | Singapore NOAI 2026 · Final Assessment | [The Segmentation Fracture (Debugging U-Net)](https://github.com/AISGNUSNOAI/NOAI-2026/blob/main/question_2_v20022026.ipynb) | [Official](https://github.com/AISGNUSNOAI/NOAI-2026/blob/main/question_2_solution.ipynb) |
| 2 | Singapore team selection 2025 · IOAI 2025 residential camp final selection (CV part 1) | [Image Generation with DCGAN](https://ioai.artix.tech/problems/sg-tst-2025-camp-cv-dcgan) | — |
| 2 | Singapore team selection 2025 · IOAI 2025 residential camp final selection (CV part 2) | [StyleGAN Latent Space Editing](https://ioai.artix.tech/problems/sg-tst-2025-camp-cv-stylegan-editing) | — |
| 2 | USA USAAIO 2026 · Round 2 | [Classifying Geometric Shapes from RGB Images](https://ioai.artix.tech/problems/us-usaaio-2026-round-2-geometric-shape-classification) | — |
| 3 | AICC 2025 · Round 0 | [Find Brain Tumors](https://www.kaggle.com/competitions/aicc-round-0-brain-tumor) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-0/brain-tumors.ipynb) |
| 3 | AICC 2025 · Round 1 | [The Defected Nuts](https://www.kaggle.com/competitions/the-defected-nuts-aicc-round-1-2) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-1/defected-nuts.ipynb) |
| 3 | AICC 2026 · Round 11 | [Guessing Animals Again](https://www.kaggle.com/competitions/guess-animals-again-aicc-round-11) | — |
| 3 | AICC 2026 · Round 4 | [Sticky Note Blindness](https://www.kaggle.com/competitions/sticky-note-blindness-aicc-round-4) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-4/sticky-note-blindness.ipynb) |
| 3 | AICC 2026 · Round 5 | [Watermark Removal](https://www.kaggle.com/competitions/watermark-removal-aicc-round-5) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-5/watermark-removal.ipynb) |
| 3 | AICC 2026 · Round 6 | [Nuclei Reconstruction](https://www.kaggle.com/competitions/nuclei-reconstruction-aicc-round-6) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-6/nuclei-reconstruction.ipynb) |
| ~3 | AOAI (African Olympiad in AI) 2026 · Contest (Kaggle, invitation only) | [Sports Master (SportSnap)](https://ioai.artix.tech/problems/aoai-2026-contest-sports-master) | See source |
| ~3 | APOAI 2026 · Contest | [Spot the Spots: Leopard Cat Re-identification](https://ioai.artix.tech/problems/apoai-2026-spot-the-spots) | — |
| ~3 | Belarus national stage 2026 · National stage (Minsk, 31 Mar to 2 Apr 2026) | [Galaxy Morphology Classification](https://ioai.artix.tech/problems/by-nat-2026-galaxy-morphology) | — |
| ~3 | Belarus national stage 2026 · National stage (Minsk, 31 Mar to 2 Apr 2026) | [Martian Terrain Classification](https://ioai.artix.tech/problems/by-nat-2026-mars-terrain) | — |
| ~3 | Belarus national stage 2026 · National stage (Minsk, 31 Mar to 2 Apr 2026) | [Transient Detection by Difference Imaging (ATLAS)](https://ioai.artix.tech/problems/by-nat-2026-atlas-transients) | — |
| ~3 | Brazil OBOIA 2026 · Phase 2 (Kaggle contest, 26 Sep 2026), problem 3 | [Impostor](https://ioai.artix.tech/problems/oboia-br-2026-phase2-p3-impostor) | See source |
| ~3 | Brazil OIAA (Olimpíada de IA Aplicada, Goiás) 2025 · 1st qualifying stage (online, Kaggle, Sep to Oct 2025) | [Visão Computacional - 1ª Fase (traffic signs)](https://ioai.artix.tech/problems/oiaa-br-2025-stage1-traffic-signs) | — |
| 3 | Bulgaria team selection 2025 · IOAI Team Selection | [Dual-Task Tile Recognition Challenge](https://ioai.artix.tech/problems/bg-tst-2025-team-selection-dual-task-tile-recognition) | See source |
| ~3 | China NOAI 2025 · R2 | [Grid Collage Classification](https://www.bohrium.com/en/competitions/91782452314) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2025-round-2-grid-collage-classification/editorial/) |
| ~3 | China NOAI 2026 · R2 | [Maze Information Prediction](https://www.bohrium.com/en/competitions/53918161357) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2026-round-2-maze-information-prediction/editorial/) |
| 3 | EUROAI (CEOAI) 2026 · Practice Round 2 (day 0) | [Panda MNIST](https://ioai.artix.tech/problems/ceoai-2026-practice2-panda-mnist) | — |
| 3 | Hungary HAIO 2025 · Summer National Final | [Petike and the Parametric Palette](https://ioai.artix.tech/problems/hu-haio-2025-summer-national-petike-and-the-parametric-palette) | See source |
| 3 | IOAI 2025 · At-Home | [Radar](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Radar/Radar.ipynb) | [Guide](Solutions/IOAI-2025/At-Home/01%20Radar.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Radar/Radar_Solution.ipynb) |
| 3 | IOAI 2025 · At-Home | [Satellite Weather Forecasting](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Weather/Weather.ipynb) | [Guide](Solutions/IOAI-2025/At-Home/02%20Satellite%20Weather%20Forecasting.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Weather/Weather_Solution.ipynb) |
| 3 | IOAI 2025 · Individual Day 1 | [Chicken Counting](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Chicken_Counting/Chicken_Counting.ipynb) | [Guide](Solutions/IOAI-2025/Individual/02%20Chicken%20Counting.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Chicken_Counting/Chicken_Counting_Solution.ipynb) |
| 3 | IOAI 2025 · Individual Day 2 | [Pixel Efficiency](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Pixel/Pixel.ipynb) | [Guide](Solutions/IOAI-2025/Individual/06%20Pixel%20Efficiency.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Pixel/Pixel_Solution.ipynb) |
| 3 | IOAI 2025 · Online practice | [Dark Matter Halos](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/ioai/2025/mock-contest/baseline/IOAI2025%20Online%20Practice%20Contest%20Search%20for%20Dark%20Matter%20Halos%20S1.ipynb) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/ioai/2025/mock-contest/01-dark-matter.ipynb) |
| 3 | IOAI 2025 · Online practice | [Grid Collage Classification](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/ioai/2025/mock-contest/baseline/IOAI2025%20Online%20Practice%20Contest%20Grid%20Collage%20Classification%20S1.ipynb) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/ioai/2025/mock-contest/03-grid-collage.ipynb) |
| 3 | Indonesia IOAI selection 2025 · OSN 2025 AI Exhibition – Final | [Face or Flag?](https://ioai.artix.tech/problems/id-ioai-sel-2025-osn-ai-exhibition-final-face-or-flag) | — |
| ~3 | Indonesia IOAI selection 2025 · Seminar Soal IOAI (problem seminar, Kaggle) | [Pencurian Kanvas (Canvas Theft)](https://ioai.artix.tech/problems/id-ioai-sel-2025-seminar-pencurian-kanvas) | — |
| ~3 | Kazakhstan AI Olymp 2026 · Second Round (Nitro AI Judge) | [Forgotten labels](https://ioai.artix.tech/problems/kz-ai-olymp-2026-r2-forgotten-labels) | — |
| ~3 | Kazakhstan FAIO 2025 · Online qualification (Yandex Contest) | [Problem 6: Simple Objects](https://ioai.artix.tech/problems/kz-faio-2025-qual-6-simple-objects) | — |
| ~3 | Kazakhstan FAIO 2025 · Round 2 (Kaggle) | [Lost in the Museum](https://ioai.artix.tech/problems/kz-faio-2025-r2-lost-in-the-museum) | — |
| 3 | Kazakhstan IOAI TST 2025 · IOAI Team Selection Test | [Image Restoration](https://ioai.artix.tech/problems/kz-tst-2025-tst-image-restoration) | See source |
| 3 | Malaysia TSP 2025 · Training and Selection Programme, Selection Test 2 | [Dropped Tarots](https://ioai.artix.tech/problems/my-tsp-2025-selection-2-dropped-tarots) | See source |
| 3 | NEOAI 2025 · Day 1 | [Underfitting CV](https://ioai.artix.tech/problems/neoai-2025-d1-underfitting-cv) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2025/day_1/2_underfitting_cv.ipynb) |
| 3 | NEOAI 2025 · Day 2 | [Cluster Pictures](https://ioai.artix.tech/problems/neoai-2025-d2-cluster-pictures) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2025/day_2/4_cluster_images.ipynb) |
| 3 | NEOAI 2026 · Day 1 | [Terminal Cuties Segmentation](https://ioai.artix.tech/problems/neoai-2026-d1-terminal-cuties) | — |
| 3 | Peru OPEIA 2026 · Virtual Phase | [Crowd Counting](https://ioai.artix.tech/problems/pe-opeia-2026-crowd-counting) | — |
| 3 | Philippines IOAI selection 2026 · Team Selection | [Holy Week Maritime Reconnaissance](https://ioai.artix.tech/problems/ph-ioaiph-2026-team-selection-holy-week-maritime-reconnaissance) | — |
| 3 | Poland OAI 2024 · Stage I | [Colour Quantisation](https://ioai.artix.tech/problems/pl-oai-2024-stage-1-colour-quantisation) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2024-stage-1-colour-quantisation/editorial/) |
| 3 | Poland OAI 2024 · Stage I | [Object Tracking](https://ioai.artix.tech/problems/pl-oai-2024-stage-1-object-tracking) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2024-stage-1-object-tracking/editorial/) |
| 3 | Poland OAI 2024 · Stage II – Final | [Anomaly Detection](https://ioai.artix.tech/problems/pl-oai-2024-final-anomaly-detection) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2024-final-anomaly-detection/editorial/) |
| 3 | Poland OAI 2025 · Final (Stage III) | [Machine (Un)learning](https://ioai.artix.tech/problems/pl-oai-2025-final-unlearning) | See source |
| 3 | Poland OAI 2025 · Stage I | [Noise in Data Labels](https://ioai.artix.tech/problems/pl-oai-2025-stage-1-noise-in-data-labels) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2025-stage-1-noise-in-data-labels/editorial/) |
| 3 | Poland OAI 2025 · Stage II | [Non-Normal Distribution](https://ioai.artix.tech/problems/pl-oai-2025-stage-2-non-normal-distribution) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2025-stage-2-non-normal-distribution/editorial/) |
| ~3 | Poland OAI 2026 · Stage II | [Colourisation with a GAN](https://ioai.artix.tech/problems/pl-oai-2026-stage-2-colourisation-with-gan) | See source |
| 3 | Poland OAI 2026 · Stage II | [Painter's Optimiser](https://ioai.artix.tech/problems/pl-oai-2026-stage-2-painters-optimiser) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2026-stage-2-painters-optimiser/editorial/) |
| 3 | Practice · algolymp | [Lunar Craters](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/algolymp/preojia-11-12-2026/lunar-craters.ipynb) | Solved notebook |
| 3 | Practice · mlcompete | [Emoji counting](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/mlcompete/emoji_cnt/notebook.ipynb) | Solved notebook |
| 3 | Romania ONIA 2026 · Team Selection Camp (Extended Squad) – Test 1 | [Glitch Hunter 2: G3P1T Reloaded](https://ioai.artix.tech/problems/ro-onia-2026-camp-test-1-glitch-hunter-2) | — |
| 3 | Romania ONIA 2026 · Team Selection Camp (Extended Squad) – Test 2 | [Puzzle](https://ioai.artix.tech/problems/ro-onia-2026-camp-test-2-puzzle) | — |
| ~3 | Romania ROAI 2024 · National Stage | [ROAI TransportationCo](https://ioai.artix.tech/problems/ro-roai-2024-national-roai-transportationco) | — |
| 3 | Romania ROAI 2025 · National Stage | [Byzantine Notation](https://ioai.artix.tech/problems/ro-roai-2025-national-byzantine-notation) | See source |
| 3 | Romania ROAI 2025 · Selection Camp – Test 1 | [HotSpot](https://ioai.artix.tech/problems/ro-roai-2025-camp-test-1-hotspot) | See source |
| 3 | Romania ROAI 2026 · County Stage, Grades 9–10 | [The Orient-Inator vs. Perry the Platypus](https://ioai.artix.tech/problems/ro-roai-2026-county-9-10-orient-inator) | See source |
| ~3 | Romania ROAI 2026 · National Stage, Grades 11–12 | [Music Sheet Optimizer](https://ioai.artix.tech/problems/ro-roai-2026-national-11-12-music-sheet-optimizer) | — |
| ~3 | Romania ROAI 2026 · National Stage, Grades 9–10 | [A matter of perspective](https://ioai.artix.tech/problems/ro-roai-2026-national-9-10-a-matter-of-perspective) | — |
| ~3 | Russia IAIO selection 2026 · IAIO 2026 team selection (online, Dec 2025) | [Image classification (GeoGuessr country)](https://ioai.artix.tech/problems/iaio-sel-ru-2026-day2-geoguessr-image-classification) | — |
| ~3 | Russia NTO AI 2025 · Stage 2 (qualifying), engineering tour | [Multi-class Animal Detection in Camera-trap Photos](https://ioai.artix.tech/problems/ru-nto-ai-2025-stage-2-camera-trap-detection) | — |
| 3 | Russia VsOSh AI 2026 · Final Stage, Tour 2 (practical) | [Suspicious Cakes](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-2-suspicious-cakes) | See source |
| 3 | Singapore team selection 2024 · IOAI 2024 residential camp final selection (CV) | [IOAI Final Selection Test (Computer Vision)](https://ioai.artix.tech/problems/sg-tst-2024-camp-cv-cifar10) | — |
| 3 | Singapore team selection 2025 · IOAI 2025 selection test (CV) | [Semantic Segmentation with U-Net](https://ioai.artix.tech/problems/sg-tst-2025-selection-cv-unet) | — |
| ~3 | Spain national selection 2026 · IOAI 2026 national selection (Kaggle, May 2026) | [Natural Scene Vision](https://ioai.artix.tech/problems/es-sel-2026-natural-scene-vision) | — |
| 3 | Spain selection camp 2026 · Camp day 4 (Kaggle) | [Are they the same?](https://ioai.artix.tech/problems/es-camp-2026-day4-are-they-the-same) | See source |
| 3 | Spain selection camp 2026 · Camp day 8 (Kaggle) | [Watermarks](https://ioai.artix.tech/problems/es-camp-2026-day8-watermarks) | See source |
| 3 | Sweden SAIO  · Open | [Chicken Jockey](https://ioai.artix.tech/problems/se-saio-chickenjockey) | — |
| 3 | Sweden SAIO  · Open | [Colorize](https://ioai.artix.tech/problems/se-saio-colorize) | — |
| 3 | Sweden SAIO  · Open | [Scribble](https://ioai.artix.tech/problems/se-saio-scribble) | — |
| 3 | Sweden SAIO  · Open | [Time Guessing](https://ioai.artix.tech/problems/se-saio-time) | — |
| 4 | AICC 2026 · Round 10 | [What I Want and What I Don't](https://www.kaggle.com/competitions/what-i-want-and-what-i-dont-aicc-round-10) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-10/what-i-want-and-what-i-dont.ipynb) |
| 4 | AICC 2026 · Round 3 | [Drawn Apart](https://www.kaggle.com/competitions/drawn-apart-aicc-round-3/overview) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-3/drawn-apart.ipynb) |
| 4 | AICC 2026 · Round 6 | [Classifier Classifier](https://www.kaggle.com/competitions/classifier-classifier-aicc-round-6) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-6/classifier-classifier.ipynb) |
| 4 | AICC 2026 · Round 7 | [Oriented Ship](https://www.kaggle.com/competitions/oriented-ship-aicc-round-7) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-7/oriented-ships.ipynb) |
| 4 | AICC 2026 · Round 8 | [Dice Counting](https://judge.nitro-ai.org/competitions/aicc/aicc-round-8/1/view) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-8/dice-counting.ipynb) |
| 4 | Bulgaria NCAI 2026 · National Competition in AI, final (in-person) round | [Training-Free Statistical Defect Localisation in Latent Space](https://ioai.artix.tech/problems/bg-ncai-2026-ncai-final-latent-defect-localisation) | — |
| 4 | China NOAI 2026 · R2 | [Product · Sum](https://www.bohrium.com/en/competitions/84762591785) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2026-round-2-product-sum/editorial/) |
| ~4 | Colombia AI Olympiad 2025 · Final Round | [The Five Artists](https://ioai.artix.tech/problems/co-oacia-2025-final-five-artists) | See source |
| 4 | Cyprus AI Camp 2026 · IOAI Selection Camp | [Cuties Segmentation](https://ioai.artix.tech/problems/cy-tst-2026-camp-cuties-segmentation) | — |
| ~4 | Cyprus AI Camp 2026 · IOAI Selection Camp | [Document Layout Analysis](https://ioai.artix.tech/problems/cy-tst-2026-camp-document-layout-analysis) | — |
| ~4 | Cyprus AI Camp 2026 · IOAI Selection Camp | [Fashion Classifier](https://ioai.artix.tech/problems/cy-tst-2026-camp-fashion-classifier) | — |
| ~4 | EUROAI (CEOAI) 2026 · Contest Day 1 | [TextSnap](https://ioai.artix.tech/problems/ceoai-2026-d1-textsnap) | — |
| ~4 | EUROAI (CEOAI) 2026 · Contest Day 2 | [Odd One Out](https://ioai.artix.tech/problems/ceoai-2026-d2-odd-one-out) | — |
| ~4 | EUROAI (CEOAI) 2026 · Contest Day 2 | [Stowaway](https://ioai.artix.tech/problems/ceoai-2026-d2-stowaway) | — |
| ~4 | Georgia AI Olympiad 2025 · Final Round | [Image Classification with Weak Labels](https://ioai.artix.tech/problems/ge-gaia-2025-final-weak-label-image-classification) | — |
| 4 | Hungary HAIO 2026 · Summer Camp Qualifier | [Blind Curator](https://ioai.artix.tech/problems/hu-haio-2026-summer-camp-blind-curator) | See source |
| 4 | Hungary HAIO 2026 · Summer Camp Qualifier | [Model Extension](https://ioai.artix.tech/problems/hu-haio-2026-summer-camp-model-extension) | See source |
| 4 | IOAI 2024 · Scientific Round, At-Home | [Lost in Translation](https://ioai-official.org/wp-content/uploads/2025/06/At-home-problems.zip) | [ZIP](https://ioai-official.org/wp-content/uploads/2025/06/Best-solutions-at-home-problems.zip) |
| 4 | IOAI 2024 · Scientific Round, On-Site | [The Madarian Cow Mystery](https://github.com/IOAI-official/IOAI-2024/blob/main/On-Site-Round/Madarian_Cow/Madarian_Cow.ipynb) | [Guide](Solutions/IOAI-2024/On-Site/03%20Madarian%20Cow%20%28CV%29.md) · [Official](https://github.com/IOAI-official/IOAI-2024/blob/main/On-Site-Round/Madarian_Cow/Solution/Madarian_Cow_Solution.ipynb) |
| 4 | IOAI 2025 · Individual Day 1 | [Radar](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Radar/Radar.ipynb) | [Guide](Solutions/IOAI-2025/Individual/01%20Radar.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Radar/Solution/Radar_Solution.ipynb) |
| 4 | IOAI 2025 · Individual Day 2 | [Restroom Icon Matching](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Restroom/Restroom.ipynb) | [Guide](Solutions/IOAI-2025/Individual/04%20Restroom%20Icon%20Matching.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Restroom/Solution/Restroom_Solution.ipynb) |
| 4 | IOAI 2026 · Individual Day 2 | [Double Agent Dilemma](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/4_Double_Agent_Dilemma/statement.md) | [Guide](Practice/astana.md#task4) · [Hint](https://github.com/IOAI-official/IOAI-2026/blob/main/GAITE-Contest/4_Double_Agent_Dilemma/hint.md) |
| 4 | IOAI 2026 · Individual Day 2 | [IOAI Field](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/6_IOAI_Field/statement.md) | [Guide](Practice/astana.md#task6) · [Hint](https://github.com/IOAI-official/IOAI-2026/blob/main/GAITE-Contest/6_IOAI_Field/hint.md) |
| 4 | NEOAI 2025 · Day 2 | [The Hogspell Challenge](https://ioai.artix.tech/problems/neoai-2025-d2-hogspell) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2025/day_2/6_hogspell.ipynb) |
| 4 | NEOAI 2025 · Day 3 | [Cuties Segmentation](https://ioai.artix.tech/problems/neoai-2025-d3-cuties-segmentation) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2025/day_3/7_cuties_segmentation.ipynb) |
| 4 | NEOAI 2026 · Day 2 | [Creatures of the Static](https://ioai.artix.tech/problems/neoai-2026-d2-creatures-of-the-static) | [Editorial](https://checklist.sota-ai.org/problems/neoai-2026-day-2-creatures-of-the-static/editorial/) |
| 4 | NEOAI 2026 · Homework (take-home) | [Terminal Animals](https://ioai.artix.tech/problems/neoai-2026-hw-terminal-animals) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2026/homework/2_terminal_animals.ipynb) |
| 4 | Philippines IOAI selection 2026 · National Finals | [The Eye of the Storm](https://ioai.artix.tech/problems/ph-ioaiph-2026-national-finals-eye-of-the-storm) | — |
| ~4 | Poland OAI 2025 · Final (Stage III) | [Data Prototypes](https://ioai.artix.tech/problems/pl-oai-2025-final-data-prototypes) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2025-final-data-prototypes/editorial/) |
| 4 | Poland OAI 2025 · Stage I | [Coin Counting Machine](https://ioai.artix.tech/problems/pl-oai-2025-stage-1-coin-counting-machine) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2025-stage-1-coin-counting-machine/editorial/) |
| ~4 | Poland OAI 2026 · Final (Stage III) | [Decision Localisation](https://ioai.artix.tech/problems/pl-oai-2026-final-decision-localisation) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2026-final-decision-localisation/editorial/) |
| 4 | Poland OAI 2026 · Final (Stage III) | [Pixels](https://ioai.artix.tech/problems/pl-oai-2026-final-pixels) | See source |
| 4 | Romania ONIA 2026 · National Stage | [The Broken Keyboard](https://ioai.artix.tech/problems/ro-onia-2026-national-broken-keyboard) | — |
| 4 | Romania ROAI 2025 · Selection Camp – Test 1 | [Angry Birds](https://ioai.artix.tech/problems/ro-roai-2025-camp-test-1-angry-birds) | See source |
| ~4 | Romania ROAI 2026 · Selection Camp – CPU Practical Round | [Too Easy Fairy](https://ioai.artix.tech/problems/ro-roai-2026-camp-cpu-too-easy-fairy) | — |
| ~4 | Romania ROAI 2026 · Selection Camp – GPU Practical Round | [Corrupt Decoder](https://ioai.artix.tech/problems/ro-roai-2026-camp-gpu-corrupt-decoder) | — |
| ~4 | Romania ROAI 2026 · Selection Camp – GPU Practical Round | [Fake it until you make it](https://ioai.artix.tech/problems/ro-roai-2026-camp-gpu-fake-it-until-you-make-it) | — |
| 4 | Russia NTO AI 2025 · Final Stage, engineering tour (team) | [Amur Tiger Re-identification](https://ioai.artix.tech/problems/ru-nto-ai-2025-final-amur-tiger-reidentification) | See source |
| ~4 | Spain selection camp 2026 · Camp day 3 (Kaggle) | [Segmentation](https://ioai.artix.tech/problems/es-camp-2026-day3-segmentation) | — |
| 4 | Spain selection camp 2026 · Camp day 5 (Kaggle) | [The Defected Nuts](https://ioai.artix.tech/problems/es-camp-2026-day5-defected-nuts) | — |
| ~4 | Spain selection camp 2026 · Contest 1 in IOAI format (day 9) | [CV steering](https://ioai.artix.tech/problems/es-camp-2026-day9-cv-steering) | — |
| ~4 | Spain selection camp 2026 · Contest 2 in IOAI format (day 10) | [Defected shapes](https://ioai.artix.tech/problems/es-camp-2026-day10-defected-shapes) | — |
| 5 | AICC 2026 · Round 4 | [Extreme Condensation](https://www.kaggle.com/competitions/extreme-condensation-aicc-round-4) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-4/extreme-condensation.ipynb) |
| 5 | AICC 2026 · Round 5 | [Visual Relations](https://www.kaggle.com/competitions/visual-relations-aicc-round-5) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-5/visual-relations.ipynb) |

[Back to topics](#problem-bank)

### Language

Check the tokens, the mask and the scoring unit on a short string.

| Level | Event | Problem | After trying |
|---:|---|---|---|
| 1 | APOAI 2025 · Mock competition | [News Text Classification](https://ioai.artix.tech/problems/apoai-2025-mock-news-classification) | See source |
| 1 | Bulgaria team selection 2025 · IOAI Team Selection | [Embedding Compression for Clustering](https://ioai.artix.tech/problems/bg-tst-2025-team-selection-embedding-compression) | See source |
| 1 | China NOAI 2024 · R2 | [News Text Classification Task](https://github.com/jaredliw/ioai-tsp-2025/tree/main/noai-china-2024/news-text-classification) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2024-round-2-news-text-classification/editorial/) · [Notebook](https://github.com/jaredliw/ioai-tsp-2025/blob/main/noai-china-2024/news-text-classification/news-text-classification-BERT.ipynb) |
| 1 | Hungary HAIO 2024 · Summer National Final | [Spam Text Messages](https://ioai.artix.tech/problems/hu-haio-2024-summer-national-spam-text-messages) | See source |
| 1 | Hungary HAIO 2024 · Summer National Final | [Twitter Sentiment Analysis](https://ioai.artix.tech/problems/hu-haio-2024-summer-national-twitter-sentiment-analysis) | See source |
| 1 | Malaysia MAIO 2025 · Malaysia AI Olympiad (national competition) | [Baku or pasar](https://ioai.artix.tech/problems/my-maio-2025-baku-or-pasar) | [Notebook](https://github.com/jaredliw/ioai-tsp-2025/blob/main/maio-2025/maio_2025_baku_or_pasar.ipynb) |
| 2 | AICC 2025 · Round 2 | [Essay Gap](https://www.kaggle.com/competitions/essay-gap-aicc-round-2) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-2/essay-gap.ipynb) |
| 2 | AICC 2026 · Round 7 | [Scientific Facts](https://www.kaggle.com/competitions/scientific-facts-aicc-round-7) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-7/scientific-facts.ipynb) |
| 2 | Bulgaria team selection 2025 · IOAI Team Selection | [SAT Classifier: Predicting Satisfiability of 3-CNF Boolean Formulas](https://ioai.artix.tech/problems/bg-tst-2025-team-selection-sat-classifier) | See source |
| 2 | Bulgaria team selection 2026 · IOAI Team Selection, Day 1 Task 1 | [Многокласова класификация на емоции (Multi-class emotion classification)](https://ioai.artix.tech/problems/bg-tst-2026-team-selection-text-emotion) | See source |
| 2 | China NOAI 2025 · R2 | [Compound Word Segmentation](https://www.bohrium.com/en/competitions/53892361357) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2025-round-2-compound-word-segmentation/editorial/) |
| 2 | Hungary HAIO 2024 · Summer National Final | [Machine Translation](https://ioai.artix.tech/problems/hu-haio-2024-summer-national-machine-translation) | — |
| 2 | Hungary HAIO 2025 · Summer National Final | [Epic Emojis](https://ioai.artix.tech/problems/hu-haio-2025-summer-national-epic-emojis) | See source |
| 2 | IOAI 2025 · At-Home | [Chameleon](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Chameleon/Chameleon.ipynb) | [Guide](Solutions/IOAI-2025/At-Home/03%20Chameleon.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/At-Home-Round/Chameleon/Chameleon_Solution.ipynb) |
| 2 | IOAI 2025 · GAITE | [Combinatorial Word Segmentation](https://github.com/IOAI-official/IOAI-2025/blob/main/GAITE-Contest/Word_Segmentation/IOAI2025%20GAITE%20Task%204%20Combinatorial%20Word%20Segmentation%20Baseline.ipynb) | [Guide](Solutions/IOAI-2025/GAITE/01%20Combinatorial%20Word%20Segmentation.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/GAITE-Contest/Word_Segmentation/IOAI2025%20GAITE%20Task%204%20Combinatorial%20Word%20Segmentation%20Ref%20Result.ipynb) · [CPU code](Practice/code/words.py) |
| 2 | India INAIO 2025 · Stage 2 | [Analogy Oracle: Cracking the Code of Word Relationships](https://ioai.artix.tech/problems/in-inaio-2025-stage-2-analogy-oracle) | — |
| ~2 | Indonesia IOAI selection 2025 · National Training Camp 2 – Simulations | [Tweet Emotion Class and Intensity](https://ioai.artix.tech/problems/id-ioai-sel-2025-pelatnas-2-simulations-tweet-emotion-intensity) | — |
| 2 | Indonesia IOAI selection 2025 · OSN 2025 AI Exhibition – Final | [Shuffled Documents](https://ioai.artix.tech/problems/id-ioai-sel-2025-osn-ai-exhibition-final-shuffled-documents) | — |
| ~2 | Indonesia IOAI selection 2025 · Pelatnas practice (Kaggle, Jul 2025) | [Practice #1: Which Sentence Means Me? (Martian language)](https://ioai.artix.tech/problems/id-ioai-sel-2025-practice-1-martian-retrieval) | — |
| ~2 | Indonesia IOAI selection 2025 · Pelatnas practice (Kaggle, Jul 2025) | [Practice #2: Martian Translation with Keywords](https://ioai.artix.tech/problems/id-ioai-sel-2025-practice-2-martian-translation) | — |
| 2 | Kazakhstan FAIO 2025 · Online qualification (Yandex Contest) | [Problem 4: Who Speaks What?](https://ioai.artix.tech/problems/kz-faio-2025-qual-4-who-speaks-what) | See source |
| ~2 | Moldova AI Olympiad 2026 · Simulation #1 (selection round) | [The Whispering Codru](https://ioai.artix.tech/problems/md-onia-2026-simulation-1-whispering-codru) | — |
| 2 | Peru OPEIA 2025 · Competition | [IOAI Perú: Information Retrieval Challenge](https://ioai.artix.tech/problems/pe-opeia-2025-information-retrieval) | — |
| 2 | Poland OAI 2024 · Stage I | [Riddles](https://ioai.artix.tech/problems/pl-oai-2024-stage-1-riddles) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2024-stage-1-riddles/editorial/) |
| 2 | Practice · mlcompete | [Lyrics author](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/mlcompete/others/autor_versuri.ipynb) | Solved notebook |
| 2 | Practice · mlcompete | [Text emotion](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/mlcompete/text_emotion_cls/notebook.ipynb) | Solved notebook |
| 2 | Romania ROAI 2025 · National Stage | [Human vs AI](https://ioai.artix.tech/problems/ro-roai-2025-national-human-vs-ai) | See source |
| 2 | Romania ROAI 2025 · Selection Camp – Test 2 | [How Toxic Are You Online?](https://ioai.artix.tech/problems/ro-roai-2025-camp-test-2-toxic-comments) | See source |
| ~2 | Romania ROAI 2026 · Selection Camp Qualifier | [Fake friends..](https://ioai.artix.tech/problems/ro-roai-2026-camp-qualifier-fake-friends) | — |
| 2 | Singapore NOAI 2026 · Final Assessment | [The Attention Mechanism (Building the "Brain")](https://github.com/AISGNUSNOAI/NOAI-2026/blob/main/question_3_v20022026.ipynb) | [Official](https://github.com/AISGNUSNOAI/NOAI-2026/blob/main/question_3_solution.ipynb) |
| 2 | Singapore team selection 2024 · IOAI 2024 selection test (NLP) | [Deep Learning for NLP: CNN sentence classification](https://ioai.artix.tech/problems/sg-tst-2024-selection-nlp-cnn-sentiment) | — |
| 2 | Singapore team selection 2025 · IOAI 2025 selection test (NLP) | [Implicit Toxic Comment Detection](https://ioai.artix.tech/problems/sg-tst-2025-selection-nlp-implicit-toxicity) | — |
| 2 | Sweden SAIO  · Open | [Harald Krukmakare and the Cursed LLM](https://ioai.artix.tech/problems/se-saio-ngramps) | — |
| 2 | Sweden SAIO  · Open | [Michaelin Suns](https://ioai.artix.tech/problems/se-saio-michaelinsuns) | — |
| 2 | Sweden SAIO  · Open | [Nonsense](https://ioai.artix.tech/problems/se-saio-struntprat) | — |
| 2 | pre-IAIO (unofficial) 2026 · Unofficial pre-IAIO contest (Nitro) | [The Hieroglyph Hunter](https://ioai.artix.tech/problems/preiaio-2026-hieroglyph-hunter) | See source |
| 3 | AICC 2025 · Round 1 | [Autocorrect](https://www.kaggle.com/competitions/autocorrect-aicc-round-1-2) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-1/autocorrect.ipynb) |
| 3 | AICC 2026 · Round 10 | [Moment Match](https://www.kaggle.com/competitions/moment-match-aicc-round-10/overview) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-10/moment-match.ipynb) |
| 3 | AICC 2026 · Round 5 | [Lost Interpreter](https://www.kaggle.com/competitions/lost-interpreter-aicc-round-5/) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-5/lost-interpreter.ipynb) |
| 3 | AICC 2026 · Round 7 | [Polarity](https://www.kaggle.com/competitions/polarity-aicc-round-7) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-7/polarity.ipynb) |
| ~3 | AOAI (African Olympiad in AI) 2026 · At-home task (Kaggle) | [Limbako Classification (at-home)](https://ioai.artix.tech/problems/aoai-2026-athome-limbako-classification) | — |
| ~3 | AOAI (African Olympiad in AI) 2026 · Contest (Kaggle, invitation only) | [Limbako Classification (unsupervised)](https://ioai.artix.tech/problems/aoai-2026-contest-limbako-unsupervised) | See source |
| ~3 | Bangladesh BdAIO 2025 · National Round | [Constrained Headline Generator](https://ioai.artix.tech/problems/bd-bdaio-2025-national-constrained-headline-generator) | — |
| ~3 | Brazil OIAA (Olimpíada de IA Aplicada, Goiás) 2025 · 1st qualifying stage (online, Kaggle, Sep to Oct 2025) | [Linguagem Natural - 1ª Fase (restore a manuscript)](https://ioai.artix.tech/problems/oiaa-br-2025-stage1-masked-words) | — |
| 3 | Bulgaria NCAI 2026 · National Competition in AI, final (in-person) round | [Nahuatl–Spanish Sentence Retrieval](https://ioai.artix.tech/problems/bg-ncai-2026-ncai-final-nahuatl-spanish-retrieval) | — |
| 3 | Bulgaria team selection 2025 · IOAI Team Selection | [CyrillicCross: Recovering Visual Features Across Languages](https://ioai.artix.tech/problems/bg-tst-2025-team-selection-cyrillic-cross) | See source |
| ~3 | China NOAI 2026 · R2 | [User Intent Recognition in Zhihu Scenarios](https://www.bohrium.com/en/competitions/25394676824) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2026-round-2-user-intent-recognition/editorial/) |
| 3 | Cyprus AI Camp 2026 · IOAI Selection Camp | [Broken BERT](https://ioai.artix.tech/problems/cy-tst-2026-camp-broken-bert) | — |
| 3 | Hungary HAIO 2026 · Summer Camp Qualifier | [Sentiment Update](https://ioai.artix.tech/problems/hu-haio-2026-summer-camp-sentiment-update) | See source |
| 3 | Hungary HAIO 2026 · Summer National Final | [Constrained Generation](https://ioai.artix.tech/problems/hu-haio-2026-summer-national-constrained-generation) | See source |
| 3 | IOAI 2024 · Scientific Round, On-Site | [Help BOBAI: More Classification](https://github.com/IOAI-official/IOAI-2024/blob/main/On-Site-Round/Help_BOBAI/Help_BOBAI.ipynb) | [Guide](Solutions/IOAI-2024/On-Site/02%20Help%20BOBAI%20%28NLP%29.md) · [Official](https://github.com/IOAI-official/IOAI-2024/blob/main/On-Site-Round/Help_BOBAI/Solution/Help_BOBAI_Solution.ipynb) |
| ~3 | IOAI 2026 · At-Home | [The Analytical Language of John Wilkins](https://github.com/IOAI-official/IOAI-2026/blob/main/At-Home-Round/Home-Task-3.ipynb) | [Guide](Practice/astana.md#home3) |
| 3 | Indonesia IOAI selection 2026 · National Training Camp 1 – Simulation 2 | [Missing Token](https://ioai.artix.tech/problems/id-ioai-sel-2026-pelatnas-1-simulation-2-missing-token) | — |
| 3 | Kazakhstan AI Olymp 2025 · Final | [Which Paper Is Newer?](https://ioai.artix.tech/problems/kz-ai-olymp-2025-final-which-paper-is-newer) | — |
| ~3 | Kazakhstan AI Olymp 2026 · First Round (Nitro AI Judge) | [Jimmy and Aibek brotherhood](https://ioai.artix.tech/problems/kz-ai-olymp-2026-r1-jimmy-and-aibek) | — |
| ~3 | Kazakhstan FAIO 2024 · Main competition | [E. Text Classification](https://ioai.artix.tech/problems/kz-faio-2024-main-e-text-classification) | — |
| 3 | Kazakhstan FAIO 2025 · Round 1 (Kaggle) | [Who is the best pitcher?](https://ioai.artix.tech/problems/kz-faio-2025-r1-best-pitcher) | See source |
| 3 | Kazakhstan IOAI TST 2025 · IOAI Team Selection Test | [LeetCode Difficulty Prediction from Solution Descriptions](https://ioai.artix.tech/problems/kz-tst-2025-tst-problem-difficulty-classification) | See source |
| 3 | Kazakhstan IOAI TST 2025 · IOAI Team Selection Test | [Missing Word Position in Kazakh Sentences](https://ioai.artix.tech/problems/kz-tst-2025-tst-kazakh-missing-word-position) | See source |
| 3 | Malaysia TSP 2025 · Training and Selection Programme, Selection 2 | [Concept swapping horses and unicorns](https://ioai.artix.tech/problems/my-tsp-2025-selection-2-concept-swapping) | — |
| ~3 | NEOAI 2025 · Day 2 | [Broken BERT](https://ioai.artix.tech/problems/neoai-2025-d2-broken-bert) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2025/day_2/5_broken_bert.ipynb) |
| ~3 | NEOAI 2025 · Day 3 | [Intent Detection and Slot Filling](https://ioai.artix.tech/problems/neoai-2025-d3-intent-slot) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2025/day_3/8_intent_detection.ipynb) |
| 3 | NEOAI 2026 · Day 2 | [CutiesNLP](https://ioai.artix.tech/problems/neoai-2026-d2-cutiesnlp) | [Editorial](https://checklist.sota-ai.org/problems/neoai-2026-day-2-cutiesnlp/editorial/) |
| 3 | NEOAI 2026 · Homework (take-home) | [Find Comments](https://ioai.artix.tech/problems/neoai-2026-hw-find-comments) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2026/homework/3_find_comments.ipynb) |
| 3 | Philippines IOAI selection 2026 · Team Selection | [Katotohanan: Filipino Fake News Classifier](https://ioai.artix.tech/problems/ph-ioaiph-2026-team-selection-katotohanan-fake-news-classifier) | — |
| 3 | Poland OAI 2024 · Stage I | [Dependency Parsing](https://ioai.artix.tech/problems/pl-oai-2024-stage-1-dependency-parsing) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2024-stage-1-dependency-parsing/editorial/) |
| 3 | Poland OAI 2024 · Stage II – Implementation Contest | [Machine Translation](https://ioai.artix.tech/problems/pl-oai-2024-implementation-machine-translation) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2024-implementation-machine-translation/editorial/) |
| 3 | Poland OAI 2025 · Stage I | [Hallucination Detection](https://ioai.artix.tech/problems/pl-oai-2025-stage-1-hallucination-detection) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2025-stage-1-hallucination-detection/editorial/) |
| 3 | Poland OAI 2025 · Stage II | [Source Extraction](https://ioai.artix.tech/problems/pl-oai-2025-stage-2-source-extraction) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2025-stage-2-source-extraction/editorial/) |
| 3 | Poland OAI 2026 · Final (Stage III) | [The Void](https://ioai.artix.tech/problems/pl-oai-2026-final-the-void) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2026-final-the-void/editorial/) |
| 3 | Poland OAI 2026 · Stage I | [Semantic Change of Words](https://ioai.artix.tech/problems/pl-oai-2026-stage-1-semantic-change) | See source |
| 3 | Poland OAI 2026 · Stage II | [Token Predictor](https://ioai.artix.tech/problems/pl-oai-2026-stage-2-token-predictor) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2026-stage-2-token-predictor/editorial/) |
| 3 | Practice · mlcompete | [Textual similarity oracle](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/mlcompete/textual_similarity_oracle/notebook.ipynb) | Solved notebook |
| 3 | Practice · nitro-nlp | [Find the ducks](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/nitro-nlp/2025/find-the-ducks/find-the-ducks.ipynb) | Solved notebook |
| ~3 | RAISE Cup 2026 · RAISE Cup 2026 (17 Oct 2026, Bucharest + online) | [Artsa Min](https://ioai.artix.tech/problems/raise-ro-2026-cup-artsa-min) | — |
| 3 | Romania ONIA 2026 · Team Selection Camp (Extended Squad) – Test 2 | [The Archive of Contradictions](https://ioai.artix.tech/problems/ro-onia-2026-camp-test-2-archive-of-contradictions) | — |
| 3 | Romania ROAI 2024 · National Stage | [Grammar Is Everything: Grammatical Error Correction](https://ioai.artix.tech/problems/ro-roai-2024-national-grammatical-error-correction) | — |
| 3 | Romania ROAI 2026 · National Stage, Grades 11–12 | [What does the fox say?](https://ioai.artix.tech/problems/ro-roai-2026-national-11-12-what-does-the-fox-say) | See source |
| ~3 | Romania ROAI 2026 · National Stage, Grades 9–10 | [Future Text Understanding](https://ioai.artix.tech/problems/ro-roai-2026-national-9-10-future-text-understanding) | — |
| ~3 | Russia IAIO selection 2026 · IAIO 2026 team selection (online, Dec 2025) | [Comments classification](https://ioai.artix.tech/problems/iaio-sel-ru-2026-day2-comments-classification) | — |
| 3 | Russia VsOSh AI 2026 · Final Stage, Tour 2 (practical) | [Humanity's Heritage](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-2-humanitys-heritage) | See source |
| 3 | Singapore team selection 2024 · IOAI 2024 residential camp final selection (NLP) | [Named Entity Recognition](https://ioai.artix.tech/problems/sg-tst-2024-camp-nlp-ner) | — |
| 3 | Singapore team selection 2025 · IOAI 2025 residential camp final selection (NLP) | [Cross-Lingual Affect in Tweets](https://ioai.artix.tech/problems/sg-tst-2025-camp-nlp-cross-lingual-affect) | — |
| 3 | Slovakia OAI 2026 · Home Preparation | [Diacritics: Automatic Restoration of Diacritics in Slovak Text](https://ioai.artix.tech/problems/sk-oai-2026-home-diacritics) | — |
| ~3 | Slovakia OAI 2026 · National Round | [Parrot](https://ioai.artix.tech/problems/sk-oai-2026-national-parrot) | — |
| 3 | Spain selection camp 2026 · Camp day 5 (Kaggle) | [New Language](https://ioai.artix.tech/problems/es-camp-2026-day5-new-language) | See source |
| ~3 | Sweden SAIO  · Open | [Interrelatednesses](https://ioai.artix.tech/problems/se-saio-interrelatedness) | — |
| 3 | Sweden SAIO  · Open | [Rhyme Scheme](https://ioai.artix.tech/problems/se-saio-rimord2) | — |
| 3 | Sweden SAIO  · Open | [Rätta fel](https://ioai.artix.tech/problems/se-saio-rattafel) | — |
| 4 | AICC 2026 · Round 10 | [Inverse Translation](https://www.kaggle.com/competitions/inverse-translation-aicc-round-10/overview) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-10/inverse-translation.ipynb) |
| 4 | AICC 2026 · Round 4 | [Alchemy](https://www.kaggle.com/competitions/alchemy-aicc-round-4) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-4/alchemy.ipynb) |
| 4 | AICC 2026 · Round 9 | [Word Lookups](https://www.kaggle.com/competitions/aicc-round-9-word-lookups) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-9/word-lookups.ipynb) |
| ~4 | EUROAI (CEOAI) 2026 · Contest Day 1 | [Faithful Explanations](https://ioai.artix.tech/problems/ceoai-2026-d1-faithful-explanations) | — |
| ~4 | EUROAI (CEOAI) 2026 · Contest Day 2 | [Interleaved Lines](https://ioai.artix.tech/problems/ceoai-2026-d2-interleaved-lines) | — |
| ~4 | Georgia AI Olympiad 2025 · Final Round | [Semantic Equivalence of Questions](https://ioai.artix.tech/problems/ge-gaia-2025-final-question-equivalence) | — |
| 4 | IOAI 2024 · Scientific Round, At-Home | [Help BOBAI: Classify an Unknown Language](https://ioai-official.org/wp-content/uploads/2025/06/At-home-problems.zip) | [ZIP](https://ioai-official.org/wp-content/uploads/2025/06/Best-solutions-at-home-problems.zip) |
| 4 | IOAI 2026 · Individual Day 2 | [Ghost of the Machine](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/5_Ghost_of_Machine/statement.md) | [Guide](Practice/astana.md#task5) · [Hint](https://github.com/IOAI-official/IOAI-2026/blob/main/GAITE-Contest/5_Ghost_of_Machine/hint.md) |
| 4 | Indonesia IOAI selection 2025 · National Training Camp 2 – Simulations | [Math Word Solver](https://ioai.artix.tech/problems/id-ioai-sel-2025-pelatnas-2-simulations-math-word-solver) | — |
| 4 | NEOAI 2025 · Day 1 | [Evading AI-Generated Text Detection](https://ioai.artix.tech/problems/neoai-2025-d1-evading-detection) | [Notebook](https://github.com/AI-Community-Contest/contest-solutions/blob/main/international-contests/neoai/2025/day_1/3_evading_detection.ipynb) |
| 4 | NEOAI 2026 · Day 1 | [Message Author Re-identification](https://ioai.artix.tech/problems/neoai-2026-d1-author-reid) | — |
| 4 | Peru OPEIA 2026 · Virtual Phase | [Embedding Secrets](https://ioai.artix.tech/problems/pe-opeia-2026-embedding-secrets) | — |
| ~4 | Poland OAI 2025 · Final (Stage III) | [Translation Styling](https://ioai.artix.tech/problems/pl-oai-2025-final-translation-styling) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2025-final-translation-styling/editorial/) |
| ~4 | Romania ONIA 2026 · Team Selection Camp (Extended Squad) – Test 1 | [The Legend of Algorel](https://ioai.artix.tech/problems/ro-onia-2026-camp-test-1-legend-of-algorel) | — |
| ~4 | Romania RISE 2026 · Final round (on-site, Călărași, 6 Jun 2026) | [False Friends](https://ioai.artix.tech/problems/rise-ro-2026-final-false-friends) | — |
| ~4 | Romania ROAI 2026 · Selection Camp – CPU Practical Round | [Polyglot](https://ioai.artix.tech/problems/ro-roai-2026-camp-cpu-polyglot) | — |
| ~4 | Spain selection camp 2026 · Contest 1 in IOAI format (day 9) | [Station 9 (NLP encryption)](https://ioai.artix.tech/problems/es-camp-2026-day9-station-9) | — |
| ~4 | Spain selection camp 2026 · Contest 2 in IOAI format (day 10) | [Poem parts matching](https://ioai.artix.tech/problems/es-camp-2026-day10-poem-parts) | — |
| 4 | Sweden SAIO  · Open | [Hotter or Colder](https://ioai.artix.tech/problems/se-saio-hotorcold) | — |
| 5 | AICC 2026 · Round 11 | [Tally](https://www.kaggle.com/competitions/tally-aicc-round-11/) | — |
| 5 | IOAI 2025 · Individual Day 1 | [Concepts](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Concepts/Concepts.ipynb) | [Guide](Solutions/IOAI-2025/Individual/03%20Concepts.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/Individual-Contest/Concepts/Concepts_Solution.ipynb) |
| 5 | IOAI 2026 · Individual Day 1 | [Potato](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/3_Potato/statement.md) | [Guide](Practice/astana.md#task3) · [Hint](https://github.com/IOAI-official/IOAI-2026/blob/main/GAITE-Contest/3_Potato/hint.md) · [CPU code](Practice/code/potato.py) |

[Back to topics](#problem-bank)

### Signals

Split by source or time before creating overlapping windows.

| Level | Event | Problem | After trying |
|---:|---|---|---|
| 1 | Bangladesh BdAIO 2024 · BdAIO 2024 problems (round not stated) | [Earth's Pulse](https://ioai.artix.tech/problems/bd-bdaio-2024-kaggle-problems-earths-pulse) | — |
| 2 | Bulgaria team selection 2025 · IOAI Team Selection | [Air Temperature Forecasting](https://ioai.artix.tech/problems/bg-tst-2025-team-selection-air-temperature) | See source |
| 2 | Indonesia IOAI selection 2026 · National Training Camp 1 – Simulation 2 | [Hybrid Riverflow](https://ioai.artix.tech/problems/id-ioai-sel-2026-pelatnas-1-simulation-2-hybrid-riverflow) | — |
| 2 | Kazakhstan FAIO 2025 · Online qualification (Yandex Contest) | [Problem 5: Can You Become AI Yoga Instructor?](https://ioai.artix.tech/problems/kz-faio-2025-qual-5-ai-yoga-instructor) | — |
| 2 | Philippines IOAI selection 2026 · Semi-Finals (Round 2) | [Quezon City Rainfall Sprint](https://ioai.artix.tech/problems/ph-ioaiph-2026-semi-finals-quezon-city-rainfall-sprint) | — |
| 2 | Romania ROAI 2025 · Selection Camp – Test 2 | [Skeletons Don't Lie: Can AI Decode Your Moves?](https://ioai.artix.tech/problems/ro-roai-2025-camp-test-2-skeletons) | See source |
| 3 | APOAI 2025 · Mock competition | [Pendulum Motion with Missing Data](https://ioai.artix.tech/problems/apoai-2025-mock-pendulum) | See source |
| 3 | China NOAI 2024 · R2 | [Solving the Pendulum Motion with Missing Data](https://github.com/jaredliw/ioai-tsp-2025/tree/main/noai-china-2024/pendulum-motion) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2024-round-2-pendulum-motion/editorial/) · [Notebook](https://github.com/jaredliw/ioai-tsp-2025/blob/main/noai-china-2024/pendulum-motion/pendulum-motion.ipynb) |
| ~3 | China NOAI 2026 · R2 | [Embodied Intelligence Sim2Real State Prediction Based on NVIDIA Isaac Sim](https://www.bohrium.com/en/competitions/18475433825) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2026-round-2-sim2real-state-prediction/editorial/) |
| 3 | India INAIO 2025 · Stage 2 | [SmogCast: Forecasting Air Pollution in Bangalore & Delhi](https://ioai.artix.tech/problems/in-inaio-2025-stage-2-smogcast) | — |
| 3 | Japan JOAI 2026 · Competition | [Lever Position from Mouse Brain Activity](https://ioai.artix.tech/problems/jp-joai-2026-competition-mouse-lever-position) | See source |
| 3 | Poland OAI 2024 · Stage II – Final | [Self-Supervised Learning (A Classifier in Two Minutes)](https://ioai.artix.tech/problems/pl-oai-2024-final-self-supervised-learning) | See source |
| 3 | Poland OAI 2025 · Stage I | [ECG Signal Disorder Detection](https://ioai.artix.tech/problems/pl-oai-2025-stage-1-ecg-signal-disorder-detection) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2025-stage-1-ecg-signal-disorder-detection/editorial/) |
| ~3 | RAISE Cup 2026 · RAISE Cup 2026 (17 Oct 2026, Bucharest + online) | [Have You Tried Turning It Off?](https://ioai.artix.tech/problems/raise-ro-2026-cup-turning-it-off) | — |
| ~3 | Russia IAIO selection 2026 · IAIO 2026 team selection (online, Dec 2025) | [Timeseries classification](https://ioai.artix.tech/problems/iaio-sel-ru-2026-day1-timeseries-classification) | — |
| 3 | Russia VsOSh AI 2026 · Final Stage, Tour 2 (practical) | [Seismically Active Island](https://ioai.artix.tech/problems/ru-vsosh-ai-2026-final-tour-2-seismic-island) | See source |
| 3 | Sweden SAIO  · Open | [Lost in the Mountains](https://ioai.artix.tech/problems/se-saio-mountains) | — |
| 3 | Sweden SAIO  · Open | [Windchill](https://ioai.artix.tech/problems/se-saio-windchill) | — |
| 4 | AICC 2026 · Round 9 | [Buried Fault](https://www.kaggle.com/competitions/buried-fault-aicc-round-9/) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-9/buried-fault.ipynb) |
| ~4 | EUROAI (CEOAI) 2026 · Contest Day 1 | [Clockwork Ellipses](https://ioai.artix.tech/problems/ceoai-2026-d1-clockwork-ellipses) | — |
| ~4 | Romania RISE 2026 · Final round (on-site, Călărași, 6 Jun 2026) | [Sentinel of the Servers](https://ioai.artix.tech/problems/rise-ro-2026-final-sentinel-of-the-servers) | — |

[Back to topics](#problem-bank)

### Audio

Listen to a clip, check its sample rate and inspect its spectrogram.

| Level | Event | Problem | After trying |
|---:|---|---|---|
| 2 | AICC 2025 · Round 1 | [Is that audio?](https://www.kaggle.com/competitions/is-that-audio-aicc-round-1-2) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-1/is-that-audio.ipynb) |
| 2 | AICC 2026 · Round 3 | [Sound of Nature](https://www.kaggle.com/competitions/sound-of-nature-aicc-round-3/overview) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-3/sound-of-nature.ipynb) |
| 2 | IOAI 2025 · GAITE | [Synthetic Speech Detector](https://github.com/IOAI-official/IOAI-2025/blob/main/GAITE-Contest/Synthetic_Speech_Detector/IOAI2025%20GAITE%20Task%205%20Synthetic%20Speech%20Detector%20Baseline.ipynb) | [Guide](Solutions/IOAI-2025/GAITE/02%20Synthetic%20Speech%20Detector.md) · [Official](https://github.com/IOAI-official/IOAI-2025/blob/main/GAITE-Contest/Synthetic_Speech_Detector/IOAI2025%20GAITE%20Task%205%20Synthetic%20Speech%20Detector%20Ref%20Result.ipynb) |
| 2 | Poland OAI 2026 · Stage I | [Whisper or Scream?](https://ioai.artix.tech/problems/pl-oai-2026-stage-1-whisper-or-scream) | See source |
| 3 | AICC 2025 · Round 2 | [Audio Demixing](https://www.kaggle.com/competitions/audio-demixing-aicc-round-2) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-2/audio-demixing.ipynb) |
| ~3 | China NOAI 2025 · R2 | [Synthetic Speech Detector](https://www.bohrium.com/en/competitions/18645233825) | [Editorial](https://checklist.sota-ai.org/problems/noai-china-2025-round-2-synthetic-speech-detection/editorial/) |
| 3 | Cyprus AI Camp 2026 · IOAI Selection Camp | [The Last Frequency](https://ioai.artix.tech/problems/cy-tst-2026-camp-the-last-frequency) | — |
| ~3 | Japan JOAI 2026 · Mock task 2 (Kaggle) | [Frog Audio Detection](https://ioai.artix.tech/problems/joai-jp-2026-mock-2-frog-audio-detection) | — |
| ~3 | Kazakhstan FAIO 2025 · Round 1 (Kaggle) | [Missing Fundamental Puzzle](https://ioai.artix.tech/problems/kz-faio-2025-r1-missing-fundamental) | — |
| 3 | NEOAI 2026 · Day 2 | [Sped-up Speech Detection](https://ioai.artix.tech/problems/neoai-2026-d2-sped-up-speech) | See source |
| 3 | Romania ONIA 2026 · Team Selection Camp (Extended Squad) – Test 2 | [The Talkative Robots](https://ioai.artix.tech/problems/ro-onia-2026-camp-test-2-talkative-robots) | — |
| 3 | Spain selection camp 2026 · Contest 1 in IOAI format (day 9) | [Speed-up](https://ioai.artix.tech/problems/es-camp-2026-day9-speed-up) | — |
| 3 | Sweden SAIO  · Open | [Haydn Seek](https://ioai.artix.tech/problems/se-saio-haydnseek) | — |
| 3 | Sweden SAIO  · Open | [Liszten Closely](https://ioai.artix.tech/problems/se-saio-lisztenclosely) | — |
| 3 | Sweden SAIO  · Open | [Spudcast](https://ioai.artix.tech/problems/se-saio-spudcast) | — |
| ~4 | APOAI 2026 · Contest | [Audio Event Detection](https://ioai.artix.tech/problems/apoai-2026-audio-event-detection) | — |
| 4 | IOAI 2026 · At-Home | [Operation Night Watch](https://github.com/IOAI-official/IOAI-2026/blob/main/At-Home-Round/Home-Task-1.ipynb) | [Guide](Practice/astana.md#home1) |
| 4 | Spain selection camp 2026 · Camp day 7 (Kaggle) | [Audio Demixing](https://ioai.artix.tech/problems/es-camp-2026-day7-audio-demixing) | — |
| 5 | IOAI 2026 · Individual Day 1 | [Find the Order](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/1_Find_the_Order/statement.md) | [Guide](Practice/astana.md#task1) · [Hint](https://github.com/IOAI-official/IOAI-2026/blob/main/GAITE-Contest/1_Find_the_Order/hint.md) |

[Back to topics](#problem-bank)

### Agents

Simulate a single episode by hand and record which information is visible.

| Level | Event | Problem | After trying |
|---:|---|---|---|
| ~2 | EUROAI (CEOAI) 2026 · Practice Round 1 | [The Stochastic Rift](https://ioai.artix.tech/problems/ceoai-2026-practice1-stochastic-rift) | — |
| 2 | Hungary HAIO 2025 · Summer National Final | [Catacomb Adventure](https://ioai.artix.tech/problems/hu-haio-2025-summer-national-catacomb-adventure) | See source |
| ~3 | IOAI 2025 · Team Challenge | [Factory of the Future](https://ioai.artix.tech/problems/ioai-2025-team-factory-of-the-future) | — |
| 3 | IOAI 2026 · At-Home | [Robot Delivery Academy](https://github.com/IOAI-official/IOAI-2026/blob/main/At-Home-Round/Home-Task-2.ipynb) | [Guide](Practice/astana.md#home2) |
| ~3 | IOAI 2026 · Team Challenge | [Pick / Nav / Place](https://ioai.artix.tech/problems/ioai-2026-team-pick-nav-place) | — |
| 3 | Sweden SAIO  · Open | [Jumex-train](https://ioai.artix.tech/problems/se-saio-jumextrain) | — |
| 4 | AICC 2026 · Round 8 | [Pixel Quest](https://judge.nitro-ai.org/competitions/aicc/aicc-round-8/2/view) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-8/pixel-quest.ipynb) |
| 4 | Practice · algolymp | [Markov Maze](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/algolymp/preonia-11-12-2026/markov-maze.ipynb) | Solved notebook |
| ~4 | Romania ROAI 2026 · Selection Camp – CPU Practical Round | [Smart Warehouse](https://ioai.artix.tech/problems/ro-roai-2026-camp-cpu-smart-warehouse) | — |
| 5 | IOAI 2026 · Individual Day 1 | [Robot Chasing](https://github.com/IOAI-official/IOAI-2026/blob/main/Individual-Contest/2_Robot_Chasing/statement.md) | [Guide](Practice/astana.md#task2) · [Hint](https://github.com/IOAI-official/IOAI-2026/blob/main/GAITE-Contest/2_Robot_Chasing/hint.md) · [CPU code](Practice/code/robot.py) |

[Back to topics](#problem-bank)

### Multimodal

Test one input channel at a time to see what it contributes.

| Level | Event | Problem | After trying |
|---:|---|---|---|
| ~2 | EUROAI (CEOAI) 2026 · Practice Round 1 | [Project KRAKEN](https://ioai.artix.tech/problems/ceoai-2026-practice1-project-kraken) | — |
| ~3 | AICC 2026 · Round 12 | [Alakazam](https://www.kaggle.com/competitions/alakazam-aicc-round-12) | — |
| ~3 | AICC 2026 · Round 12 | [Put the Sounds Back Together](https://www.kaggle.com/competitions/put-the-sounds-back-together-aicc-round-12/) | — |
| 3 | Cyprus AI Camp 2026 · IOAI Selection Camp | [Multimodal Skin Lesion Classification](https://ioai.artix.tech/problems/cy-tst-2026-camp-multimodal-skin-classification) | — |
| ~3 | IOAI 2024 · Practical Round (team) | [Music Video Segment](https://ioai-official.org/wp-content/uploads/2025/06/Practical-Round-problems.zip) | [ZIP](https://ioai-official.org/wp-content/uploads/2025/06/Practical-round-best-solutions.zip) |
| 3 | India INAIO 2026 · Stage 2 | [Curve Quest — Solving Polynomial Problems from Graphs](https://ioai.artix.tech/problems/in-inaio-2026-stage-2-curvequest) | — |
| 3 | Indonesia IOAI selection 2026 · National Training Camp 1 – Simulation 2 | [Complicated Outer-Space Signals](https://ioai.artix.tech/problems/id-ioai-sel-2026-pelatnas-1-simulation-2-complicated-space-signals) | — |
| 3 | Japan JOAI 2025 · Competition | [Classify Gases from Multimodal Information](https://ioai.artix.tech/problems/jp-joai-2025-competition-multimodal-gas-classification) | See source |
| ~3 | Japan JOAI 2026 · Mock task 1 (Kaggle) | [Movie Genre Multimodal](https://ioai.artix.tech/problems/jp-joai-2026-mock-1-movie-genre-multimodal) | — |
| ~3 | Japan JOAI 2026 · Mock task 3 (Kaggle) | [Video Prompt Detective](https://ioai.artix.tech/problems/joai-jp-2026-mock-3-video-prompt-detective) | — |
| 3 | Spain selection camp 2026 · Camp day 6 (Kaggle) | [CLIP](https://ioai.artix.tech/problems/es-camp-2026-day6-clip) | See source |
| 4 | Bulgaria team selection 2026 · IOAI Team Selection | [Hallucinations](https://ioai.artix.tech/problems/bg-tst-2026-team-selection-hallucinations) | See source |
| ~4 | Philippines IOAI selection 2026 · Team Selection | [The "Bayanihan" Crisis Concept Extractor](https://ioai.artix.tech/problems/ph-ioaiph-2026-team-selection-bayanihan-crisis-concept-extractor) | — |
| 4 | Practice · mlcompete | [Thousand Rooms](https://github.com/AI-Community-Contest/contest-solutions/blob/main/contests/mlcompete/thousand_rooms/vqa.ipynb) | Solved notebook |
| 4 | Romania ONIA 2026 · Team Selection Camp (Extended Squad) – Test 1 | [Video Shazam](https://ioai.artix.tech/problems/ro-onia-2026-camp-test-1-video-shazam) | — |
| ~4 | Romania RISE 2026 · Final round (on-site, Călărași, 6 Jun 2026) | [Radiologist's Assistant](https://ioai.artix.tech/problems/rise-ro-2026-final-radiologists-assistant) | — |
| ~4 | Romania ROAI 2026 · Selection Camp – GPU Practical Round | [What do you see](https://ioai.artix.tech/problems/ro-roai-2026-camp-gpu-what-do-you-see) | — |
| 5 | AICC 2026 · Round 8 | [Archivist's Cards](https://judge.nitro-ai.org/competitions/aicc/aicc-round-8/3/view) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-8/archivists-cards.ipynb) |
| 5 | AICC 2026 · Round 9 | [Shuffled](https://www.kaggle.com/competitions/shuffled-aicc-round-9/) | [Notebook](https://github.com/AI-Community-Contest/solutions/blob/main/round-9/shuffled.ipynb) |
| 5 | France OFIA 2026 · Stage 1 (qualification round) | [Where Is Spy-C?](https://ioai.artix.tech/problems/fr-ofia-2026-stage-1-where-is-spy-c) | — |

[Back to topics](#problem-bank)

### Algorithms

Solve a small instance by hand before optimizing the implementation.

| Level | Event | Problem | After trying |
|---:|---|---|---|
| 1 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [A. Dora the Explorer](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-a-dora-the-explorer) | See source |
| 1 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [C. Parrot AI](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-c-parrot-ai) | See source |
| 1 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [E. Nandan's Problem](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-e-nandans-problem) | See source |
| 1 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [F. Electric Odyssey](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-f-electric-odyssey) | See source |
| 2 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [B. Kaif the Conqueror](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-b-kaif-the-conqueror) | See source |
| 2 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [G. SmartSum AI](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-g-smartsum-ai) | See source |
| 2 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [H. The Lost Explorer's Riddle](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-h-lost-explorers-riddle) | See source |
| 2 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [I. Manage GPUs](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-i-manage-gpus) | See source |
| 2 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [J. intahAI](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-j-intahai) | See source |
| 2 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [K. Build The Stairs](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-k-build-the-stairs) | See source |
| ~2 | Bangladesh BdAIO 2025 · Preliminary Round (Toph, ICPC-style) | [L. Unbalanced](https://ioai.artix.tech/problems/bd-bdaio-2025-prelim-l-unbalanced) | See source |
| 2 | Cyprus AI Camp 2026 · Summer AI Camp 2026 (Kaggle task suite) | [Cyprus Summer AI Camp 2026 Tasks](https://ioai.artix.tech/problems/cy-tst-2026-summer-camp-tasks) | — |
| 2 | Hungary HAIO 2025 · Summer National Final | [Classifier Clone](https://ioai.artix.tech/problems/hu-haio-2025-summer-national-classifier-clone) | See source |
| 2 | Malaysia TSP 2025 · Training and Selection Programme, Selection Test 2 | [Dieting Network](https://ioai.artix.tech/problems/my-tsp-2025-selection-2-dieting-network) | See source |
| 2 | Poland OAI 2026 · Final (Stage III) | [Hidden Categories](https://ioai.artix.tech/problems/pl-oai-2026-final-hidden-categories) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2026-final-hidden-categories/editorial/) |
| 2 | Russia NTO AI 2024 · Stage 2 (qualifying) | [Lipophilicity Prediction](https://ioai.artix.tech/problems/ru-nto-ai-2024-stage-2-lipophilicity-prediction) | See source |
| ~3 | APOAI 2026 · Contest | [Molecular Energy and Dipole Moment Prediction](https://ioai.artix.tech/problems/apoai-2026-molecular-energy) | — |
| ~3 | Malaysia MAIO 2026 · Malaysian Invitational Examination 2026 | [Navigation By Starlight](https://ioai.artix.tech/problems/my-mie-2026-navigation-by-starlight) | — |
| 3 | Poland OAI 2024 · Stage I | [Pruning](https://ioai.artix.tech/problems/pl-oai-2024-stage-1-pruning) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2024-stage-1-pruning/editorial/) |
| 3 | Poland OAI 2025 · Stage I | [Hidden Subsequences](https://ioai.artix.tech/problems/pl-oai-2025-stage-1-hidden-subsequences) | [Editorial](https://checklist.sota-ai.org/problems/oai-poland-2025-stage-1-hidden-subsequences/editorial/) |
| 3 | Russia NTO AI 2024 · Stage 2 (qualifying) | [Directed Molecule Design](https://ioai.artix.tech/problems/ru-nto-ai-2024-stage-2-directed-molecule-design) | See source |
| ~3 | pre-IAIO (unofficial) 2026 · Unofficial pre-IAIO contest (Nitro) | [Vector War](https://ioai.artix.tech/problems/preiaio-2026-vector-war) | See source |
| 4 | EUROAI (CEOAI) 2026 · Practice Round 2 (day 0) | [Trace Twins](https://ioai.artix.tech/problems/ceoai-2026-practice2-trace-twins) | — |
| 4 | Russia NTO AI 2024 · Final Stage, engineering tour (team) | [Designing Chelators for Radiopharmaceuticals](https://ioai.artix.tech/problems/ru-nto-ai-2024-final-radiopharmaceutical-chelators) | See source |
| 4 | Sweden SAIO  · Open | [The Labyrinth](https://ioai.artix.tech/problems/se-saio-labyrint2) | — |
| 4 | USA USAAIO 2026 · Round 2 | [Mixed Functions Parameter Regression](https://ioai.artix.tech/problems/us-usaaio-2026-round-2-mixed-functions-regression) | — |
| 4 | USA USAAIO 2026 · Round 2 | [Recovering a Single Source Central Field from Vector Field Observations](https://ioai.artix.tech/problems/us-usaaio-2026-round-2-central-field-recovery) | — |

[Back to topics](#problem-bank)

<!-- /problem-bank -->

## Course

[All 67 lessons](Guide/README.md) start with a short question. Try it before opening the explanation. [Original club materials](Old%20Documents/README.md) and [updated math notebooks](Practice/math.md) are indexed separately.

### 0. Prerequisites
* [0.1 Environment Setup](Guide/0.%20Prerequisites/0.1.%20Basic%20Environment%20For%20Python/0.1%20Environment%20Setup.md)
* **0.2. Python For AI**
    * [0.2.1 Advanced Python Techniques For AI](Guide/0.%20Prerequisites/0.2.1.%20Advanced%20Python%20Techniques%20For%20AI/0.2.1%20Advanced%20Python%20Techniques%20For%20AI.md)
    * [0.2.2 NumPy](Guide/0.%20Prerequisites/0.2.2.%20NumPy/0.2.2%20NumPy.md)
    * [0.2.3 Pandas](Guide/0.%20Prerequisites/0.2.3.%20Pandas/0.2.3%20Pandas.md)
    * [0.2.4 Matplotlib](Guide/0.%20Prerequisites/0.2.4.%20Matplotlib/0.2.4%20Matplotlib.md)
    * [0.2.5 Seaborn](Guide/0.%20Prerequisites/0.2.5.%20Seaborn/0.2.5%20Seaborn.md)

### 1. Mathematical Methods For AI
* [1.1 Linear Algebra](Guide/1.%20Mathematical%20Methods%20For%20AI/1.1.%20Linear%20Algebra/1.1%20Linear%20Algebra.md)
* **1.2. Calculus**
    * [1.2.1 Single-Variable Derivatives](Guide/1.%20Mathematical%20Methods%20For%20AI/1.2.1.%20Single-Variable%20Derivatives/1.2.1%20Single-Variable%20Derivatives.md)
    * [1.2.2 Multi-Variable Derivatives & Gradients](Guide/1.%20Mathematical%20Methods%20For%20AI/1.2.2.%20Multi-Variable%20Derivatives%20&%20Gradients/1.2.2%20Multi-Variable%20Derivatives%20&%20Gradients.md)
    * [1.2.3 Chain Rule](Guide/1.%20Mathematical%20Methods%20For%20AI/1.2.3.%20Chain%20Rule/1.2.3%20Chain%20Rule.md)
* **1.3. Probability & Statistics**
    * [1.3.1 Discrete Distributions](Guide/1.%20Mathematical%20Methods%20For%20AI/1.3.1.%20Discrete%20Distributions/1.3.1%20Discrete%20Distributions.md)
    * [1.3.2 Continuous Distributions](Guide/1.%20Mathematical%20Methods%20For%20AI/1.3.2.%20Continuous%20Distributions/1.3.2%20Continuous%20Distributions.md)
    * [1.3.3 Mean](Guide/1.%20Mathematical%20Methods%20For%20AI/1.3.3.%20Mean/1.3.3%20Mean.md)
    * [1.3.4 Variance & Covariance](Guide/1.%20Mathematical%20Methods%20For%20AI/1.3.4.%20Variance,%20Covariance/1.3.4%20Variance%20&%20Covariance.md)
    * [1.3.5 Bayes' Rule](Guide/1.%20Mathematical%20Methods%20For%20AI/1.3.5.%20Bayes'%20Rule/1.3.5%20Bayes'%20Rule.md)
* **1.4. Convex Optimization**
    * [1.4.1 Convexity](Guide/1.%20Mathematical%20Methods%20For%20AI/1.4.1.%20Convexity/1.4.1%20Convexity.md)
    * [1.4.2 Gradient Descent](Guide/1.%20Mathematical%20Methods%20For%20AI/1.4.2.%20Gradient%20Descent/1.4.2%20Gradient%20Descent.md)
    * [1.4.3 Duality](Guide/1.%20Mathematical%20Methods%20For%20AI/1.4.3.%20Duality/1.4.3%20Duality.md)

### 2. Machine Learning Generics
* [2.0 Machine Learning Terminology](Guide/2.%20Machine%20Learning%20Generics/2.0.%20Machine%20Learning%20Terminology/2.0%20Machine%20Learning%20Terminology.md)
* [2.1 Linear & Logistic Regression](Guide/2.%20Machine%20Learning%20Generics/2.1.%20Linear%20Regression%20&%20Logistic%20Regression/2.1%20Linear%20&%20Logistic%20Regression.md)
* [2.2 Support Vector Machines](Guide/2.%20Machine%20Learning%20Generics/2.2.%20Support%20Vector%20Machines/2.2%20Support%20Vector%20Machines.md)
* [2.3 Regularization, Bias-Variance, Kernels & Cross Validation](Guide/2.%20Machine%20Learning%20Generics/2.3.%20Regularization,%20Bias-Variance%20Trade-Off,%20Kernel%20Methods,%20Cross%20Validation/2.3%20Regularization,%20Bias-Variance,%20Kernels%20&%20Cross%20Validation.md)
* [2.4 PCA & Dimensionality Reduction](Guide/2.%20Machine%20Learning%20Generics/2.4.%20Principal%20Component%20Analysis,%20Dimensionality%20Reduction/2.4%20PCA%20&%20Dimensionality%20Reduction.md)
* [2.5 Decision Trees & Random Forests](Guide/2.%20Machine%20Learning%20Generics/2.5.%20Decision%20Trees,%20Random%20Forests/2.5%20Decision%20Trees%20&%20Random%20Forests.md)
* [2.6 KNN & K-Means](Guide/2.%20Machine%20Learning%20Generics/2.6.%20K-Nearest%20Neighbors,%20Clustering%20K-Means/2.6%20KNN%20&%20K-Means.md)
* [2.7 Bagging & Boosting (XGBoost)](Guide/2.%20Machine%20Learning%20Generics/2.7.%20Bagging%20&%20Boosting%20%28XGBoost%29/2.7%20Bagging%20&%20Boosting.md)

### 3. PyTorch
* [3.1 Tensors](Guide/3.%20PyTorch/3.1.%20Tensors/3.1%20Tensors.md)
* [3.2 Autograd](Guide/3.%20PyTorch/3.2.%20Autograd/3.2%20Autograd.md)
* [3.3 Devices](Guide/3.%20PyTorch/3.3.%20Devices/3.3%20Devices.md)
* [3.4 Modules](Guide/3.%20PyTorch/3.4.%20Modules/3.4%20Modules.md)
* [3.5 Datasets](Guide/3.%20PyTorch/3.5.%20Datasets/3.5%20Datasets.md)
* [3.6 Dataloader](Guide/3.%20PyTorch/3.6.%20Dataloader/3.6%20Dataloader.md)
* [3.7 Losses](Guide/3.%20PyTorch/3.7.%20Losses/3.7%20Losses.md)
* [3.8 Optimizers](Guide/3.%20PyTorch/3.8.%20Optimizers/3.8%20Optimizers.md)

### 4. Deep Learning & Computer Vision
* [4.1 Forward Propagation & Activation Functions](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.1.%20Forward%20Propagation,%20Activation%20Functions,%20Linear%20Layer/4.1%20Forward%20Propagation%20&%20Activation%20Functions.md)
* [4.2 Backpropagation, Gradient Descent & Adam](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.2.%20Backpropagation,%20Gradient%20Descent,%20Adaptive%20Moment%20Estimation/4.2%20Backpropagation,%20Gradient%20Descent%20&%20Adam.md)
* [4.3 Initialization, BatchNorm & Dropout](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.3.%20Parameter%20Initialization,%20Batch%20Normalization,%20Dropout/4.3%20Initialization,%20BatchNorm%20&%20Dropout.md)
* [4.4 Convolutional Layers, Pooling & CNNs](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.4.%20Convolutional%20Layers,%20Pooling%20Layers,%20Convolutional%20Neural%20Network/4.4%20Convolutional%20Layers,%20Pooling%20&%20CNNs.md)
* [4.5 Image Data Augmentation](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.5.%20Image%20Data%20Augmentation/4.5%20Image%20Data%20Augmentation.md)
* [4.6 VGG](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.6.%20VGG/4.6%20VGG.md)
* [4.7 ResNet](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.7.%20ResNet/4.7%20ResNet.md)
* [4.8 GoogLeNet](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.8.%20GoogLeNet/4.8%20GoogLeNet.md)
* [4.9 Transfer Learning](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.9.%20Transfer%20Learning/4.9%20Transfer%20Learning.md)
* [4.10 Recurrent Neural Networks](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.10.%20Recurring%20Neural%20Networks/4.10%20Recurrent%20Neural%20Networks.md)
* [4.11 Reinforcement Learning](Guide/4.%20Deep%20Learning%20&%20Computer%20Vision/4.11.%20Reinforcement%20Learning/4.11%20Reinforcement%20Learning.md)

### 5. Transformers
* **5.1. Attention**
    * [5.1.1 Self-Attention](Guide/5.%20Transformers/5.1.1.%20Self-Attention/5.1.1%20Self-Attention.md)
    * [5.1.2 Cross-Attention, Masked Self-Attention & Multi-Head Attention](Guide/5.%20Transformers/5.1.2.%20Cross-Attention,%20Masked%20Self-Attention,%20Multi-Head-Attention/5.1.2%20Cross-Attention,%20Masked%20Self-Attention%20&%20Multi-Head%20Attention.md)
    * [5.1.3 LayerNorm, Word Embedding & Positional Encoding](Guide/5.%20Transformers/5.1.3.%20Layer%20Normalization,%20Word%20Embedding,%20Positional%20Encoding/5.1.3%20LayerNorm,%20Word%20Embedding%20&%20Positional%20Encoding.md)
* [5.2 Inference](Guide/5.%20Transformers/5.2.%20Inference/5.2%20Inference.md)
* [5.3 Training, Pre-Training & Fine-Tuning](Guide/5.%20Transformers/5.3.%20Training,%20Pre-Training,%20Fine-Tuning/5.3%20Training,%20Pre-Training%20&%20Fine-Tuning.md)
* [5.4 Batch Processing](Guide/5.%20Transformers/5.4.%20Batch%20Processing/5.4%20Batch%20Processing.md)
* [5.5 BERT, T5 & GPT](Guide/5.%20Transformers/5.5.%20BERT,%20T5,%20GPT/5.5%20BERT,%20T5%20&%20GPT.md)
* [5.6 RL with Human Feedback for LLMs](Guide/5.%20Transformers/5.6.%20RL%20with%20Human%20Feedback%20for%20LLMs/5.6%20RL%20with%20Human%20Feedback%20for%20LLMs.md)
* [5.7 Modern LLM Optimizers, Mixture-of-Experts & RAG (DeepSeek Case Study)](Guide/5.%20Transformers/5.7.%20Modern%20LLM%20Optimizers,%20Mixture-of-Experts,%20Retrieval%20Augmented%20Generation/5.7%20Modern%20LLM%20Optimizers,%20Mixture-of-Experts%20&%20RAG.md)

### 6. Natural Language Processing & Graph Neural Networks
* [6.1 Character, Subword & Word Tokenization](Guide/6.%20Natural%20Language%20Processing%20&%20Graph%20Neural%20Networks/6.1.%20Character,%20Subword%20&%20Word%20Tokenization/6.1%20Character,%20Subword%20&%20Word%20Tokenization.md)
* [6.2 Word Embedding Methods](Guide/6.%20Natural%20Language%20Processing%20&%20Graph%20Neural%20Networks/6.2.%20Word%20Embedding%20Methods/6.2%20Word%20Embedding%20Methods.md)
* [6.3 Skip-Gram, CBOW & GloVe](Guide/6.%20Natural%20Language%20Processing%20&%20Graph%20Neural%20Networks/6.3.%20Skip-Gram,%20Continuous%20Word%20Bag,%20Global%20Vectors/6.3%20Skip-Gram,%20CBOW%20&%20GloVe.md)
* [6.4 Encoder-Only & Decoder-Only Transformers](Guide/6.%20Natural%20Language%20Processing%20&%20Graph%20Neural%20Networks/6.4.%20Encoder-Only%20&%20Decoder-Only%20Transformers/6.4%20Encoder-Only%20&%20Decoder-Only%20Transformers.md)
* [6.5 Message-Passing Neural Networks](Guide/6.%20Natural%20Language%20Processing%20&%20Graph%20Neural%20Networks/6.5.%20Message-Passing%20Neural%20Networks/6.5%20Message-Passing%20Neural%20Networks.md)
* [6.6 Graph Convolutional Networks](Guide/6.%20Natural%20Language%20Processing%20&%20Graph%20Neural%20Networks/6.6.%20Graph%20Convolutional%20Networks/6.6%20Graph%20Convolutional%20Networks.md)
* [6.7 Vision Transformers](Guide/6.%20Natural%20Language%20Processing%20&%20Graph%20Neural%20Networks/6.7.%20Vision%20Transformers/6.7%20Vision%20Transformers.md)

### 7. OpenCV & Generative AI
* [7.1 Object Detection](Guide/7.%20OpenCV%20&%20Generative%20AI/7.1.%20Object%20Detection/7.1%20Object%20Detection.md)
* [7.2 UNet](Guide/7.%20OpenCV%20&%20Generative%20AI/7.2.%20UNet/7.2%20UNet.md)
* [7.3 Autoencoder & Variational Autoencoder](Guide/7.%20OpenCV%20&%20Generative%20AI/7.3.%20Autoencoder,%20Variational%20Autoencoder/7.3%20Autoencoder%20&%20Variational%20Autoencoder.md)
* [7.4 GAN & Adversarial Attacks](Guide/7.%20OpenCV%20&%20Generative%20AI/7.4.%20Generative%20Adversarial%20Network,%20Adversarial%20Attack/7.4%20GAN%20&%20Adversarial%20Attacks.md)
* [7.5 Stable Diffusion & DDPM](Guide/7.%20OpenCV%20&%20Generative%20AI/7.5.%20Stable%20Diffusion,%20Denoising%20Diffusion%20Probabilistic%20Methods/7.5%20Stable%20Diffusion%20&%20DDPM.md)
* [7.6 State Space Models & Mamba](Guide/7.%20OpenCV%20&%20Generative%20AI/7.6.%20State%20Space%20Models,%20Selective%20State%20Spaces%20%28Mamba%20Case%20Study%29/7.6%20State%20Space%20Models%20&%20Mamba.md)

## Website

Build the local study site to filter the problem bank by search terms, level and available help. Check off solved tasks as you go. Progress is stored in this browser. The site includes a 12-week plan, a syllabus map and a collection of cheat sheets.

```sh
python -m pip install -r requirements-docs.txt
python tools/build_site.py
python -m mkdocs serve
```

Open <http://127.0.0.1:8000/>. Run `python tools/build_site.py` again after editing the content. For a production check, use `python -m mkdocs build --strict`. Deployment is configured in [the Pages workflow](.github/workflows/deploy.yml).

### Contributing

Read the [source notes](Practice/sources.md) before adding tasks. Edit [the CSV](Practice/problems.csv), then run `python tools/problem_bank.py` to update the tables and `python tools/problem_bank.py --check` to check them. For lessons and solutions, see [the writing guide](STYLE_GUIDE.md) and run `python tools/validate_docs.py Guide Solutions Practice`. The 2024 and 2025 contest files are under `IOAI-2024-main/` and `IOAI-2025-main/`.
