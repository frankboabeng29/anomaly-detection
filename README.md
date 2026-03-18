# Network Anomaly Detection Demo

A machine learning demonstration that trains a Random Forest classifier
on network intrusion detection data and compares it against rule-based
detection — showing why ML outperforms fixed rules on complex network
security data.

Uses the **NSL-KDD dataset**, the standard benchmark for network
intrusion detection research. Works out of the box with built-in
synthetic data, or with the real NSL-KDD dataset (one command to download).

Built as part of preparation for a PhD in network engineering, focused on
**AI-driven network security for healthcare infrastructure in
resource-constrained environments** (Axim Government Hospital, Ghana).

---

## What it demonstrates

This project is the research centrepiece of the portfolio. It shows:

1. **The problem with rule-based detection** — Projects 3 and 5 in this
   portfolio use fixed thresholds to detect threats. This project shows
   why that approach has limits on real network data.

2. **How ML-based detection works** — a Random Forest classifier trained
   on 27 network traffic features learns the difference between normal
   and attack connections without hand-crafted rules.

3. **The open research questions** — the output explicitly identifies
   the four unsolved problems that motivate the PhD research:
   - Scarce labelled attack data on hospital networks
   - Deployment on low-power clinical edge devices
   - Concept drift as clinical workflows evolve
   - Patient data privacy during model training

---

## Sample output

```
=================================================================
  Network Anomaly Detection — ML vs Rule-Based Comparison
  Axim Hospital Network Security Research Demo
=================================================================

  Metric                         Rule-based    ML (Random Forest)
  ------------------------------------------------------------
  Accuracy                          87.3%              96.4%
  F1 Score (attack detection)       0.821              0.958

  True positives (attacks caught)       31                 37
  False positives (false alarms)        12                  3
  False negatives (missed attacks)       7                  1
  True negatives (normal, correct)      63                 72

  Winner: Random Forest
  ML improved F1 score by 0.137 over rule-based detection.

  Top 10 most important features for attack detection:
  ---------------------------------------------
   1. dst_host_rerror_rate         0.1300  #########################
   2. serror_rate                  0.1000  ####################
   3. same_srv_rate                0.0914  ##################
   4. rerror_rate                  0.0900  #################
   ...

  Attack type breakdown:
  Attack type          Total    Caught    Rate
  DoS                     21        21   100.0%
  Probe                   11        10    90.9%
  R2L                      4         3    75.0%
  U2R                      2         1    50.0%
```

*(Results vary slightly with real NSL-KDD data vs synthetic sample)*

---

## Installation

```bash
git clone https://github.com/your-username/anomaly-detection.git
cd anomaly-detection
pip install -r requirements.txt
```

Python 3.8+ required.

---

## Usage

**Run on built-in synthetic data (no download needed):**
```bash
python detector.py
```

**Download and use the real NSL-KDD dataset:**
```bash
python detector.py --download
```

**Use your own NSL-KDD formatted CSV:**
```bash
python detector.py --data /path/to/KDDTrain+.txt
```

**Adjust model parameters:**
```bash
python detector.py --trees 200 --test-size 0.3
```

### All options

| Flag | Default | Description |
|------|---------|-------------|
| `--download` | off | Download real NSL-KDD dataset |
| `--data FILE` | none | Path to NSL-KDD CSV file |
| `--trees N` | `100` | Number of Random Forest trees |
| `--test-size` | `0.25` | Test split fraction |

---

## About the NSL-KDD dataset

NSL-KDD is the standard benchmark dataset for network intrusion
detection research, originally derived from the KDD Cup 1999 dataset.
It contains 41 features per network connection and labels each as
either normal or one of four attack categories:

| Category | Description | Examples |
|----------|-------------|---------|
| DoS | Denial of Service | SYN flood, ping of death |
| Probe | Network scanning | Port scans, OS fingerprinting |
| R2L | Remote to Local | Password guessing, phishing |
| U2R | User to Root | Privilege escalation, buffer overflow |

The dataset is publicly available and widely used in academic research.

---

## Research context

This project directly addresses the core limitation of rule-based
detection tools (Projects 3 and 5 in this portfolio):

> Fixed rules require a human expert to define what "suspicious" looks
> like in advance. On a hospital network in resource-constrained Ghana,
> attack patterns evolve faster than rules can be updated, and the
> expert time needed is simply not available.

ML-based detection addresses this by learning the normal traffic
baseline of a specific network and flagging deviations — generalising
to attack patterns never seen during training.

### Open research questions (the PhD agenda)

The four questions printed at the end of every run are the genuine
research gaps this PhD will address:

1. **Scarce labelled data** — Most clinical networks have no historical
   records of confirmed attacks. How do you train a model without them?
   (Approaches: transfer learning, semi-supervised learning, synthetic
   data generation)

2. **Edge deployment** — A 100-tree Random Forest may be 50MB+,
   too large for clinical edge hardware. How do you compress it?
   (Approaches: model distillation, pruning, lightweight alternatives)

3. **Concept drift** — Clinical workflows change seasonally and during
   outbreaks. How do you keep the model's "normal" current without
   retraining from scratch?
   (Approaches: online learning, drift detection, periodic fine-tuning)

4. **Privacy** — Network traffic logs in a hospital contain
   patient-identifiable information. How do you train a model without
   exposing it?
   (Approaches: federated learning, differential privacy)

---

## Portfolio

- Project 1: [Network Device Monitor](../network-device-monitor)
- Project 2: [Port Scanner](../port-scanner)
- Project 3: [Log File Analyser](../log-analyser)
- Project 4: [Password Strength Checker](../password-checker)
- Project 5: [Network Traffic Analyser](../traffic-analyser)
- Project 6: Anomaly Detection Demo ← you are here
- Project 7: [Healthcare Security Literature Review](../healthcare-security-review) *(coming soon)*

---

## Author

**Rhema** — IT Manager, Axim Government Hospital | PhD applicant
Ghana's Western Region | 
[github.com/frankboabeng](https://github.com/frankboabeng)
