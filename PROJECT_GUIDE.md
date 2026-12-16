# Unsupervised Network Intrusion Detection → Live Deployment → Autonomous Response

### Project guide (v0.1)

> [!IMPORTANT]
> **This document is a guideline, not a fixed plan.**
> Everything below (feature choices, architectures, losses, tiers, folder layout) is a *starting hypothesis*. EDA, baseline results and lab experiments **will** change the route, and they should. Treat every section as "here is a reasonable default and why". When the data disagrees, the data wins: log the decision in `docs/decisions/` and move on.

---

## Table of Contents

1. [Introduction & Goal](#1-introduction--goal)
2. [Datasets](#2-datasets)
3. [Research Paper List](#3-research-paper-list)
4. [EDA To-Do List](#4-eda-to-do-list)
5. [Modelling: Preprocessing, Representation, Architecture, Training, Losses, Post-processing](#5-modelling)
6. [Overall Pipeline (Stages) & the Tier System](#6-overall-pipeline--the-tier-system)
7. [Toy Attack-Dense Network](#7-toy-attack-dense-network)
8. [Response Harness](#8-response-harness)
9. [Evaluation Protocol & Pitfalls](#9-evaluation-protocol--pitfalls) *(bonus section)*
10. [Project / GitHub Repository Structure](#10-project--github-repository-structure)
11. [Appendices: tool stack, risk register, glossary](#11-appendices)

---

## 1. Introduction & Goal

### 1.1 Background

My first project was unsupervised learning on **NSL-KDD**: hierarchical clustering, UMAP-based clustering, and simple models. NSL-KDD comes from 1998 DARPA traffic. Its protocols, attack types and traffic mix look nothing like a modern network. This project is the successor. It uses modern data, modern deep learning, and goes beyond offline benchmarks to a system that **runs live and responds**.

### 1.2 Problem statement

Signature-based IDS (Snort/Suricata rules) catch known attacks reliably but miss new ones. Supervised ML-based IDS score ~99% on benchmarks, yet often fail on a different network: they learn dataset artefacts (TTLs, ports, labelling quirks) rather than attack behaviour (Sommer & Paxson 2010; Arp et al. 2022; Layeghy et al.). The open problem is **representations of network behaviour that generalise across networks, flag new attacks, and are explainable enough to act on.**

### 1.3 Goals

| # | Goal | Success looks like |
|---|------|--------------------|
| G1 | **Unsupervised / self-supervised discovery**: learn a representation of flows/hosts where attack behaviour separates from benign behaviour *without labels* | Clusters align with attack families (high NMI/purity, measured *post hoc*); a good kNN/linear probe on frozen embeddings |
| G2 | **Characterise attacks**: turn clusters into human-readable "behavioural signatures" | Each major cluster has an explanation (top features, a distilled rule, an ATT&CK tactic mapping) |
| G3 | **Detect well and generalise** | Good PR-AUC / low FPR on held-out data, **across datasets** (train on one NF dataset, test on another) and on **unseen attack families** |
| G4 | **Run live** on a toy network full of attacks | Real-time scoring with measured detection latency and throughput, on traffic the model never saw |
| G5 | **Respond** through a safe, auditable response harness | Attacks get contained (lower attack success rate) with bounded collateral damage to benign services |
| G6 | **Reproducible, well-documented project** | One command rebuilds the data → model → lab → results |

### 1.4 Non-goals (for now)

- Beating SOTA F1 on CIC-IDS2018. That benchmark is saturated and the number says little.
- Deep payload inspection. Most real traffic is encrypted, so the focus is **metadata/behaviour**.
- Production-grade security. The lab is a research environment.

### 1.5 Core thesis (my working hypothesis)

> A self-supervised encoder trained on **standardised NetFlow features** (NF-v2/v3) plus **packet-sequence features** (CIC-2018 PCAPs), scored with an ensemble of novelty detectors and organised into a **tiered detection system**, will (a) generalise across networks better than supervised baselines, (b) produce clusters that match real attack behaviour, and (c) give confidence-graded alerts that a **response harness that acts in proportion to evidence** can safely act on.

Every component of this thesis can be falsified, and that's intentional.

---

## 2. Datasets

### 2.1 Primary: NF-v2 / NF-v3 NetFlow datasets (UQ: Sarhan, Layeghy, Portmann et al.)

**What they are.** The UQ group took four well-known NIDS datasets (UNSW-NB15, ToN-IoT, BoT-IoT, CSE-CIC-IDS2018), went back to the **raw PCAPs**, and re-extracted every flow with **nProbe** (ntop) into **one common NetFlow feature set**. Labels were carried over from the originals.

| Version | Features | Notes |
|---|---|---|
| NF-v1 | 8 (basic NetFlow) | Too thin; ignore except for comparison |
| **NF-v2** | **43** | The most widely used version. Byte/packet counts per direction, TCP flags (client/server), TTL min/max, packet length min/max, packet-size histogram buckets, throughput, retransmissions, ICMP type, DNS fields, FTP return code, L7 protocol (nDPI) |
| **NF-v3** | **53** | v2 + **flow start/end timestamps** + **packet inter-arrival time stats (min/max/mean/std) per direction**. Timestamps allow *temporal* modelling (per-host windows, sequences, temporal graphs) |

**Datasets in the family** (each in v2 and v3):

| Dataset | Origin | Character | Approx. size* |
|---|---|---|---|
| NF-UNSW-NB15-v2/v3 | UNSW-NB15 (2015) | Mixed enterprise, 9 attack families, **mostly benign** | ~2.4M flows, ~4% attack |
| NF-ToN-IoT-v2/v3 | ToN_IoT (2019–20) | IoT/IIoT testbed, many attack types | ~17M flows, majority attack |
| NF-BoT-IoT-v2/v3 | BoT-IoT (2018) | IoT botnet, DoS/DDoS heavy, **almost all attack** | ~38M flows, >99% attack |
| NF-CSE-CIC-IDS2018-v2/v3 | CSE-CIC-IDS2018 | Enterprise on AWS, 10 days, 7 attack scenarios | ~19M flows, ~12% attack |
| **NF-UQ-NIDS-v2** | The 4 above, merged | Has a **`Dataset` column** for the source, which is useful for domain experiments | ~76M flows |

\* *Approximate figures from memory/papers. **Verify in EDA.** Note how lopsided the class ratios are: BoT-IoT is nearly all attack. That matters a lot for "train on benign only" designs.*

**Why I chose this family:**
1. **One feature space across 4 networks** → I can measure **cross-dataset generalisation**, the real test for an IDS.
2. **The features can be reproduced live.** They are standard NetFlow/IPFIX template fields, so my toy network can produce the same features (with nProbe or my own extractor that mirrors it).
3. **IPs and ports are kept** (as keys, not model features), so I can build **graphs** and **per-host timelines**. Anomal-E and E-GraphSAGE did exactly this on NF datasets.
4. v3 timestamps allow **sequence/temporal** models.

**Known limitations to keep in mind:**
- Labels come from the originals, so **upstream label errors carry over** (see the CIC-2018 notes below).
- No per-packet sequences. For packet-level representations, go to the raw CIC-2018 PCAPs.
- nProbe is commercial (ntop). Check for an educational/community licence, or build a **compatible extractor** (see §5.2.4).
- Some features (`L4_DST_PORT`, `MIN_TTL`, `MAX_TTL`) can act as **shortcuts**. Audit them in EDA.

**Where to get them:**

| Source | Link | Notes |
|---|---|---|
| **Official UQ landing page** | https://staff.itee.uq.edu.au/marius/NIDS_datasets/ | Canonical. Links to the v1/v2/v3 downloads and papers |
| UQ eSpace / UQ Research Data Manager | https://espace.library.uq.edu.au/ (search "NF-CSE-CIC-IDS2018-v3", "NetFlow v3") | v3 releases are archived with DOIs (e.g. NF-CSE-CIC-IDS2018-v3 → `10.48610/ece9b83`; verify) |
| Kaggle mirrors | https://www.kaggle.com/search?q=NF-UQ-NIDS-v2 · https://www.kaggle.com/search?q=NF-CSE-CIC-IDS2018 | Several community mirrors, incl. cleaned **Parquet** versions and 10% stratified samples. **Check that the cleaning didn't drop columns or rows you need**, and record which mirror you used |
| Feature-set paper | Sarhan, Layeghy, Portmann, *"Towards a Standard Feature Set for Network Intrusion Detection System Datasets"*, Mobile Networks and Applications, 2022 | Defines v2. **Cite it.** |
| v3 / temporal paper | Search: *"NetFlow datasets v3 temporal features UQ"* on Google Scholar / arXiv | Describes the 10 added temporal features |

### 2.2 Secondary: CSE-CIC-IDS2018 (raw PCAPs + CICFlowMeter CSVs)

**What it is.** Canadian Institute for Cybersecurity + Communications Security Establishment. A testbed on AWS: a victim organisation of ~400+ machines across departments and an attacker infrastructure, recorded over **10 working days (Feb–Mar 2018)**. Attack scenarios:

| Family | Tools / variants |
|---|---|
| Brute force | FTP-Patator, SSH-Patator |
| DoS | Hulk, GoldenEye, Slowloris, SlowHTTPTest |
| DDoS | LOIC-HTTP, LOIC-UDP, HOIC |
| Web attacks | Brute force (web login), XSS, SQL injection (DVWA-style targets) |
| Infiltration | Malicious document/dropper → internal scanning from inside |
| Botnet | Ares (C2 traffic, screenshots, keylogging) |

**What it gives me that NF-v2/v3 doesn't:**
- **Raw PCAPs** → packet-sequence representations (first-N packet sizes/directions/IATs/flags), byte-level experiments, and above all **a test of my live feature extractor**.
- **Per-machine Windows event logs** are also included, a possible host-telemetry extension later.

> [!TIP]
> **The best trick available here:** NF-CSE-CIC-IDS2018 was extracted *from the same PCAPs*. So I can run **my own live extractor** over the CIC-2018 PCAPs, join the output to NF-CSE-CIC-IDS2018-v3 by (5-tuple, time), and
> 1. **check feature parity** (do my features match nProbe's distributions?), and
> 2. **carry labels over** onto my own extractor's output.
>
> This closes the "train/serve skew" gap before I ever touch the toy network.

**Known problems (read before using):**
- Engelen et al. (IEEE SPW 2021 for CIC-IDS2017; **IEEE CNS 2022 for CIC-2018**) documented **serious labelling errors** and **CICFlowMeter bugs** (e.g. TCP termination handling creating artefact flows, mislabelled "attack" flows that are really failed or benign connections). The **Infiltration** class is particularly unreliable.
- The original CSVs contain `Infinity`/`NaN` values (e.g. `Flow Bytes/s`), repeated header rows in some day files, and **heavy duplication**.
- Attacker machines sit on distinct subnets, so **TTL and IP-based features can leak the label**.

**Where to get it:**

| Source | Link / command | Notes |
|---|---|---|
| Official CIC page | https://www.unb.ca/cic/datasets/ids-2018.html | Description, attack schedule (**use it to label your own extractor's output by time window**) |
| AWS Open Data registry | https://registry.opendata.aws/cse-cic-ids2018/ | Free, no AWS account needed |
| AWS CLI download | `aws s3 sync --no-sign-request --region ca-central-1 "s3://cse-cic-ids2018/" ./data/raw/cic2018/` | **Hundreds of GB with PCAPs.** List first (`aws s3 ls --no-sign-request s3://cse-cic-ids2018/`) and download selectively: start with the processed CSVs and 1–2 days of PCAPs |
| Kaggle CSV mirror | https://www.kaggle.com/datasets/solarmainframe/ids-intrusion-csv | CICFlowMeter CSVs only. Convenient, but it inherits the original errors |
| **Corrected version (Engelen et al., CNS 2022)** | https://intrusion-detection.distrinet-research.be/CNS2022/ · code: https://github.com/GintsEngelen/CNS2022_Code | Fixed CICFlowMeter + relabelling logic. **Prefer this whenever you use CICFlowMeter-style features** |
| Kaggle cleaned variants | https://www.kaggle.com/search?q=CSE-CIC-IDS2018+parquet | Several cleaned Parquet versions; check provenance |

### 2.3 Optional / later datasets (for robustness checks)

| Dataset | Why | Link |
|---|---|---|
| Original UNSW-NB15 / ToN_IoT / BoT-IoT | Raw PCAPs behind the NF datasets (same parity trick) | https://research.unsw.edu.au/projects/unsw-nb15-dataset · https://research.unsw.edu.au/projects/toniot-datasets · https://research.unsw.edu.au/projects/bot-iot-dataset |
| CIC-IDS2017 (corrected) | Classic. Use the Engelen/Lanvin corrected versions | https://www.unb.ca/cic/datasets/ids-2017.html |
| UWF-ZeekData22 / 24 | Zeek logs labelled with **MITRE ATT&CK tactics**, ideal for checking whether clusters map to tactics | Search "UWF ZeekData22" (University of West Florida) |
| CTU-13 / IoT-23 (Stratosphere) | Real botnet captures; long-term behaviour (beaconing) | https://www.stratosphereips.org/datasets-overview |
| MAWILab | Real backbone traffic, weak labels; a test against real-world noise | http://www.fukuda-lab.org/mawilab/ |
| CICIoT2023, CIC-IoMT2024 | Large modern IoT sets | https://www.unb.ca/cic/datasets/ |
| LANL Unified Host & Network | Real enterprise + red team; for lateral movement / temporal-graph work | https://csr.lanl.gov/data/ |

### 2.4 My own lab dataset (by-product, a real contribution)

The toy network (§7) produces **perfectly labelled data**, because I control when and from where every attack runs. Release it at the end: PCAPs (or flows), labels, scenario configs. Also a great **domain-shift test set**.

---

## 3. Research Paper List

> Grouped by role in the project. ★ = must read before writing model code. For each, I've noted **what it means for this project** — that's the useful part. (Titles/venues are listed to make them easy to find on Google Scholar; double-check exact citation details before formal use.)

### 3.1 Foundations & evaluation methodology (read first)

| Paper | Venue | Takeaway for this project |
|---|---|---|
| ★ Sommer & Paxson, *Outside the Closed World: On Using Machine Learning for Network Intrusion Detection* | IEEE S&P 2010 | Anomaly detection ≠ attack detection; benign traffic is extremely diverse; errors are costly; you must explain *why* something is anomalous. → Explainable clusters + measuring FPR at operational thresholds |
| ★ Arp et al., *Dos and Don'ts of Machine Learning in Computer Security* | USENIX Security 2022 | 10 pitfalls: sampling bias, label inaccuracy, data snooping, spurious correlations, biased parameter selection, inappropriate baselines/metrics, base-rate fallacy, lab-only evaluation… → **Use as a checklist** in §9 |
| ★ Apruzzese et al., *SoK: Pragmatic Assessment of Machine Learning for Network Intrusion Detection* | IEEE EuroS&P 2023 | Evaluate with operational realism (cost, labels, deployment). → Report time/compute and label cost, not only F1 |
| ★ Engelen, Rimmer, Joosen, *Troubleshooting an Intrusion Detection Dataset: the CICIDS2017 Case Study* | IEEE SPW (WTMC) 2021 | CICFlowMeter bugs + labelling errors. → Don't trust raw CIC CSVs |
| Engelen, Sharma, Joosen, *Error Prevalence in NIDS Datasets: A Case Study on CIC-IDS-2017 and CSE-CIC-IDS-2018* | IEEE CNS 2022 | Same for **CIC-2018**, plus corrected data. → Use their fixed version |
| D'hooge et al., *Establishing the Contaminating Effect of Metadata Feature Inclusion in ML NIDS* | DIMVA 2022 (approx.) | IPs/ports/timestamps inflate results. → Feature-leakage audit in EDA |
| Pendlebury et al., *TESSERACT: Eliminating Experimental Bias in Malware Classification across Space and Time* | USENIX Security 2019 | Temporal and spatial bias in splits. → Time-aware splits |
| Han et al., *ADBench: Anomaly Detection Benchmark* | NeurIPS 2022 | No unsupervised detector dominates; Isolation Forest is a strong baseline; a little supervision helps a lot. → **Always include IF / kNN / ECOD baselines** |

### 3.2 Datasets & feature standardisation

| Paper | Takeaway |
|---|---|
| ★ Sarhan, Layeghy, Portmann, *Towards a Standard Feature Set for NIDS Datasets* (MONET 2022) | Defines NF-v2; shows NetFlow features generalise better than dataset-specific ones |
| Sarhan et al., *NetFlow Datasets for Machine Learning-based NIDS* (2020/21, NF-v1) | History of v1 → v2 |
| UQ NF-v3 temporal feature release (2024–25) | IAT stats + timestamps; enables temporal models |
| Layeghy, Portmann et al., papers on **cross-dataset generalisability / explainable cross-domain evaluation** of ML-NIDS (2022–23) | Models trained on one NF dataset collapse on another. **This is the gap to attack** |
| Sarhan et al., *From Zero-Shot Machine Learning to Zero-Day Attack Detection* (Int. J. Inf. Security 2023) | Leave-one-attack-out protocol on NF datasets. → Adopt it for "unseen attack" evaluation |
| Sharafaldin, Lashkari, Ghorbani, *Toward Generating a New Intrusion Detection Dataset and Intrusion Traffic Characterization* (ICISSP 2018) | The CIC-IDS2017/2018 methodology paper |
| Moustafa & Slay, *UNSW-NB15* (MilCIS 2015); Koroniotis et al., *BoT-IoT* (FGCS 2019); Moustafa et al., *ToN_IoT* (2020–21) | Source datasets of the NF family |

### 3.3 Unsupervised / online network anomaly detection

| Paper | Venue | Takeaway |
|---|---|---|
| ★ Mirsky et al., *Kitsune: An Ensemble of Autoencoders for Online Network Intrusion Detection* | NDSS 2018 | Incremental per-packet stats (damped windows at several time scales) → feature-clustered small AEs → RMSE ensemble. Cheap and online. → **The Tier-0 design template and main live baseline** |
| Fu et al., *Realtime Robust Malicious Traffic Detection via Frequency Domain Analysis* (**Whisper**) | CCS 2021 | Frequency-domain packet-sequence features + clustering; robust against evasion. → An alternative Tier-0/1 signal for periodic/flood behaviour |
| Bhatia et al., *MIDAS: Microcluster-Based Detection of Anomalies in Edge Streams* | AAAI 2020 | Count-min-sketch anomaly scores on streaming graph edges, constant memory. → **A cheap Tier-0 graph sentinel** (sudden bursts between host pairs) |
| Guha et al., *Robust Random Cut Forest* | ICML 2016 | Streaming IF variant. → Online baseline |
| Manzoor et al., *xStream* | KDD 2018 | Streaming detector for evolving feature spaces |
| Ruff et al., *Deep One-Class Classification* (**Deep SVDD**) | ICML 2018 | Hypersphere-compactness loss. → One-class head option |
| Ruff et al., *Deep Semi-Supervised Anomaly Detection* (**Deep SAD**) | ICLR 2020 | Uses a few labelled anomalies. → Upgrade once the lab gives you a few labels |
| Zong et al., *DAGMM* | ICLR 2018 | AE + GMM energy jointly. → Density scoring in latent space |
| Bergman & Hoshen, *GOAD* | ICLR 2020 | Classify random affine transforms as SSL for tabular anomaly detection |
| Qiu et al., *Neural Transformation Learning for Deep Anomaly Detection Beyond Images* (**NeuTraL AD**) | ICML 2021 | Learnable transforms + contrastive loss. Strong on tabular/time series |
| Shenkar & Wolf, *Anomaly Detection for Tabular Data with Internal Contrastive Learning* | ICLR 2022 | Masked-subset ↔ rest contrastive. Very relevant to flow tables |
| Yin et al., *MCM: Masked Cell Modeling for Anomaly Detection in Tabular Data* | ICLR 2024 | Learnable masks + reconstruction for tabular anomaly detection. → Strong SSL candidate for Tier-1 |
| Hendrycks et al., *Deep Anomaly Detection with Outlier Exposure* | ICLR 2019 | Train against synthetic/auxiliary outliers. → Synthetic "pseudo-attacks" |
| Du et al., *DeepLog* | CCS 2017 | LSTM next-event prediction over logs. → Next-flow prediction per host as a Tier-2 objective |

### 3.4 Traffic representation & "foundation" models

| Paper | Venue | Takeaway |
|---|---|---|
| Holland et al., *New Directions in Automated Traffic Analysis* (**nPrint / nPrintML**) | CCS 2021 | A standard bit-level packet representation + AutoML. → Packet-header representation option; careful about leaking fields (IP IDs, TTL) |
| Lin et al., *ET-BERT* | WWW 2022 | BERT pretrained on encrypted traffic bytes (burst-level tokens) |
| Zhao et al., *YaTC* | AAAI 2023 | MAE on traffic "images" (header+payload matrix) |
| Zhou et al., *TrafficFormer* | IEEE S&P 2025 | Pretraining with fine-grained traffic semantics, field-level augmentations |
| Wang et al., *NetMamba* | 2024 | Mamba (SSM) for traffic. Linear time, attractive for live inference |
| Guthula et al., *netFound* | 2023–24 | Foundation model for network security using multi-level (packet/burst/flow) tokens |
| **Critiques of pretrained traffic models** (several 2023–25 works) | — | Many reported gains come from **shortcut fields** and bad splits. → Strip identifying fields, split by flow/session/time, compare against simple baselines |

### 3.5 Graph-based NIDS

| Paper | Venue | Takeaway |
|---|---|---|
| ★ Lo et al., *E-GraphSAGE: A GNN-based Intrusion Detection System for IoT* | NOMS 2022 | Flows = **edges** with features; hosts = nodes; edge classification. Uses NF datasets |
| ★ Caville et al., *Anomal-E: A Self-Supervised Network Intrusion Detection System based on GNNs* | Knowledge-Based Systems 2022 | E-GraphSAGE + **Deep Graph Infomax** (self-supervised) → edge embeddings → IF/PCA/CBLOF detectors. **Fully unsupervised on NF-v2.** → Direct blueprint for the graph branch |
| Rossi et al., *Temporal Graph Networks (TGN)* | ICML-W 2020 | Memory-based continuous-time graph learning → Tier-2 temporal context |
| King & Huang, *Euler: Detecting Network Lateral Movement via Scalable Temporal Link Prediction* | NDSS 2023 | Anomalous edge = low predicted link probability. → Link-prediction anomaly objective |
| Veličković et al., *Deep Graph Infomax* | ICLR 2019 | The SSL objective used in Anomal-E |

### 3.6 Self-supervised learning on tabular data (for the flow encoder)

| Paper | Takeaway |
|---|---|
| Yoon et al., *VIME* (NeurIPS 2020) | Mask + corrupt → predict mask & reconstruct |
| Bahri et al., *SCARF* (ICLR 2022) | Contrastive learning with **feature corruption drawn from marginal distributions**. Safe augmentation for tabular data |
| Somepalli et al., *SAINT* (2021) | Row + column attention, contrastive pretraining |
| Gorishniy et al., *Revisiting Deep Learning Models for Tabular Data* (**FT-Transformer**, NeurIPS 2021) | Per-feature tokenisation; strong baseline architecture |
| Gorishniy et al., *On Embeddings for Numerical Features in Tabular DL* (NeurIPS 2022) | Periodic/piecewise-linear numeric embeddings, a big help for heavy-tailed network counts |
| Grinsztajn et al., *Why do tree-based models still outperform deep learning on tabular data?* (NeurIPS 2022) | Expect XGBoost to be a hard supervised ceiling. → Always report it |

### 3.7 Clustering, discovery & explanation

| Paper | Takeaway |
|---|---|
| McInnes et al., *UMAP* (2018) · Sainburg et al., *Parametric UMAP* (Neural Computation 2021) | **Parametric UMAP can project new points live**, which a live "attack map" dashboard needs |
| Campello et al., *HDBSCAN* (2013) / McInnes et al. (2017) | Density clusters + noise label; no k needed |
| Xie et al., *DEC* (ICML 2016); Van Gansbeke et al., *SCAN* (ECCV 2020) | Deep clustering objectives on top of SSL embeddings |
| Lundberg & Lee, *SHAP* (NeurIPS 2017) | Per-feature attribution |
| Han et al., *DeepAID: Interpreting and Improving Deep Learning-based Anomaly Detection in Security Applications* | CCS 2021: explanations made for security anomaly detectors (incl. Kitsune); used for FP reduction and model fixing |
| Warnecke et al., *Evaluating Explanation Methods for Deep Learning in Security* | EuroS&P 2020: which XAI methods are reliable in security settings |
| Yang et al., *CADE: Detecting and Explaining Concept Drift Samples for Security Applications* | USENIX Security 2021: contrastive AE + distance-based drift detection. → Live "this is new" detector |
| Jordaney et al., *Transcend* (USENIX Security 2017) | Conformal evaluation for drift / rejecting predictions. → Conformal p-values in post-processing |

### 3.8 Adversarial robustness

| Paper | Takeaway |
|---|---|
| Apruzzese et al., *Modeling Realistic Adversarial Attacks against Network Intrusion Detection Systems* (DTRAP 2022) | Only **problem-space-feasible** perturbations count (you can't make a flow have negative bytes). → Red-team the model with realistic evasion (padding, timing jitter) |
| Whisper (above) | Robustness through frequency features |

### 3.9 Autonomous cyber defence / response

| Paper / project | Takeaway |
|---|---|
| Standen et al., *CybORG: A Gym for the Development of Autonomous Cyber Agents* (2021) + **CAGE Challenges** | Standard RL environment for blue-team agents; action spaces like Monitor / Analyse / Remove / Restore / Decoy |
| Microsoft **CyberBattleSim** | Network graph RL simulation (mostly attacker-side, adaptable) |
| **NASim**, **Yawning Titan** (UK Dstl) | Lightweight network-defence simulators |
| Nguyen & Reddi, *Deep Reinforcement Learning for Cyber Security* (IEEE TNNLS) | Survey of DRL for detection and response |
| Vyas et al., *Automated Cyber Defence: A Review* (2023) | Overview of the state of autonomous defence |
| Alshiekh et al., *Safe Reinforcement Learning via Shielding* (AAAI 2018) | A **shield** blocks unsafe actions at runtime. → The response harness's safety layer |
| MITRE **ATT&CK** · MITRE **D3FEND** · OASIS **OpenC2** | Attacker technique taxonomy · defensive technique taxonomy · **standard language for defensive commands** (use it for the action schema) |

### 3.10 Similar systems to study (code > papers here)

| System | Study it for |
|---|---|
| **Stratosphere Linux IPS (Slips)**: https://github.com/stratosphereips/StratosphereLinuxIPS | Closest open-source analogue: Python, behavioural ML, Zeek-based, modular detectors + blocking |
| **Kitsune** (reference impl.): https://github.com/ymirsky/Kitsune-py | Tier-0 design |
| **Zeek** / **Suricata** / **Snort** | Sensors, logs, signature baseline |
| **Security Onion** | How a full NSM stack fits together |
| **Wazuh** (Active Response), **Fail2ban**, **CrowdSec** | Simple, proven response patterns (timed bans, decision lists) |
| **RITA** (Active Countermeasures) | Beacon detection maths (periodicity scoring) |
| **NFStream**: https://github.com/nfstream/nfstream | Python flow extraction (live + PCAP), nDPI-based L7 detection, plugin system |
| Darktrace (Antigena), Vectra, ExtraHop | Commercial "autonomous response" UX & concepts |

---

## 4. EDA To-Do List

> Goal of EDA here isn't pretty plots. It's to **find shortcuts, label noise, domain shift and structure** *before* modelling, and to write down decisions. Each item ends in a concrete output (plot, table, or decision). Tick items off and link the notebook.

### 4.0 Setup
- [ ] Convert all raw CSVs → **Parquet** (typed, partitioned by `dataset` / `day`). Use **Polars** or **DuckDB** (76M rows won't fit in pandas comfortably).
- [ ] Build a **10% stratified sample** (by dataset × label × attack) for fast iteration, plus a **full-data path** for final stats.
- [ ] Write a `data_card.md` per dataset: source, version, mirror, SHA256 of files, row counts.

### 4.1 Integrity & hygiene
- [ ] Schema check: column names/dtypes match across all NF datasets and versions (v2 vs v3).
- [ ] Nulls, `inf`, negative values (durations, bytes), impossible combos (e.g. `OUT_PKTS = 0` but `OUT_BYTES > 0`).
- [ ] **Exact duplicates** (all features + label) and **conflicting duplicates** (same features, different labels: a direct label-noise measure).
- [ ] Constant / near-constant columns (per dataset *and* globally).
- [ ] Repeated header rows and corrupted lines in CIC-2018 CSVs.
- [ ] v3: are timestamps monotonic and plausible? Clock skew between sources?
- **Output:** cleaning rules list + `% rows removed` per rule per dataset.

### 4.2 Label analysis
- [ ] Class distribution per dataset: binary, multiclass, attack family. Plot on a log scale.
- [ ] Attack counts **after deduplication**. DDoS/DoS often shrink massively.
- [ ] Map attack names across datasets to a **common taxonomy** (e.g. `DoS`, `DDoS`, `Recon/Scan`, `BruteForce`, `Web`, `Botnet/C2`, `Infiltration/Exploit`, `Other`) **and** to ATT&CK tactics where possible.
- [ ] Inspect suspicious classes: CIC-2018 *Infiltration*, tiny classes (<1k rows). Decide keep / merge / drop.
- **Output:** taxonomy mapping table (`configs/taxonomy.yaml`).

### 4.3 Univariate distributions
- [ ] Histograms on **log1p scale** for counts/bytes/durations. Expect heavy tails and zero inflation.
- [ ] % zeros per feature (DNS/FTP/ICMP fields are mostly zero → candidates for an "is_applicable" indicator).
- [ ] Categorical cardinality: `PROTOCOL`, `L7_PROTO`, `L4_DST_PORT`, `ICMP_TYPE`, TCP flags.
- [ ] Per-class boxplots / violin plots of key features (benign vs each family).
- **Output:** transformation choice per feature (log, quantile, binarise, embed).

### 4.4 Feature relationships & redundancy
- [ ] **Spearman** correlation matrix → **hierarchical clustering of features** (I've done this before, reuse it) → pick one representative per redundant group, or keep all and let the model decide (record which).
- [ ] Mutual information of each feature with the binary label and with the family label.
- [ ] Linear vs non-linear structure: PCA explained variance, **intrinsic dimensionality** estimate (e.g. TwoNN / MLE).
- **Output:** redundancy groups; candidate reduced feature set.

### 4.5 ⚠️ Shortcut / leakage audit (the most important EDA section)
- [ ] **Single-feature probes:** train a depth-2 decision tree on *each feature alone* → AUC per feature. Anything >0.95 alone is a **red flag** (e.g. `MIN_TTL`, `L4_DST_PORT`, `FLOW_DURATION`).
- [ ] TTL analysis: do attack flows have distinct TTLs because of testbed topology (attacker subnet hop count)? If so, decide to drop it, bucket it, or test both.
- [ ] Port analysis: `L4_SRC_PORT` (ephemeral → noise/leak), `L4_DST_PORT` (semantically meaningful but can leak testbed specifics).
- [ ] Identifier leakage: IPs, timestamps, flow IDs must **never** be model inputs (only keys).
- [ ] Ablation table: model AUC with/without each suspicious group.
- **Output:** a **"banned features"** list and a "suspicious, ablate" list (`configs/features.yaml`).

### 4.6 Cross-dataset domain shift (core to the project thesis)
- [ ] Per-feature distribution comparison across the 4 NF datasets **for benign only** and **for each shared attack family** (KS statistic, Wasserstein distance) → heatmap.
- [ ] **Classifier two-sample test:** train a classifier to predict `Dataset` from *benign* flows. Near-100% accuracy = benign traffic differs strongly between networks (expected; quantify it).
- [ ] UMAP of a sample coloured by **dataset** vs coloured by **label**. Does structure follow the network or the behaviour?
- [ ] Baseline cross-dataset matrix: train simple model (IF / XGBoost) on dataset A → test on B, for all A,B (4×4 grid).
- **Output:** the 4×4 "generalisation gap" table. **My final models must improve this table.**

### 4.7 Attack-family characterisation
- [ ] Per-family feature "fingerprints": median z-scores of features vs benign → heatmap (families × features).
- [ ] Which families are **near-indistinguishable from benign** at flow level (slow DoS, web attacks, infiltration)? Those need Tier-2 context (host/time).
- [ ] Packet-size histogram features (`NUM_PKTS_UP_TO_128_BYTES`, …) per family.
- **Output:** a "what can be detected at which tier" table (flow-level vs host-level vs graph-level).

### 4.8 Temporal EDA (v3 and CIC-2018)
- [ ] Flows per minute per class, timeline plots per day (CIC schedule check).
- [ ] Per-host activity timelines: fan-out (distinct dst IPs / ports per window) → scans pop out.
- [ ] Periodicity / beaconing: inter-flow time histograms per (src, dst) pair; FFT/autocorrelation → botnet C2.
- [ ] Burstiness metrics; diurnal patterns (likely absent in testbeds, a realism gap worth noting).
- [ ] Flow duration vs inter-arrival stats (v3 IAT features) per family.
- **Output:** window sizes for Tier-2 (e.g. 10 s / 60 s / 300 s), chosen from data.

### 4.9 Graph EDA (hosts as nodes, flows as edges)
- [ ] Degree distributions (in/out), per window and overall.
- [ ] Bipartite structure: clients vs servers; attacker → victim fan-out patterns.
- [ ] Community detection (Louvain/Leiden): do communities match subnets/departments?
- [ ] Edge-level stats per family (DDoS = many → one; scan = one → many; brute force = one → one, many repeated).
- **Output:** decision on graph construction (window length, node definition: IP vs IP:port, directed/undirected).

### 4.10 Unsupervised structure (the NSL-KDD playbook, upgraded)
- [ ] UMAP (several `n_neighbors`/`min_dist`) → HDBSCAN. Cluster × label contingency tables; **NMI, ARI, purity**.
- [ ] Hierarchical clustering on a sample (Ward / average). Dendrogram cut vs family labels.
- [ ] Look at **mixed clusters** (benign + attack): label noise, or genuinely identical at flow level? Inspect rows manually.
- [ ] Look at **singleton/noise points**: are they rare attacks or junk?
- [ ] Repeat on raw features **vs** on simple learned embeddings (PCA/AE) as a preview of §5.
- **Output:** baseline clustering metrics to beat later.

### 4.11 Packet-level EDA (CIC-2018 PCAPs, 1–2 days to start)
- [ ] Protocol mix, TLS share, packet size distributions, first-N-packets patterns per family.
- [ ] Flow length distribution in packets → choose N for packet-sequence models (e.g. N = 16/32).
- [ ] **Parity check:** run my extractor (NFStream / custom) on the PCAPs → join to NF-CSE-CIC-IDS2018-v3 → compare feature distributions (scatter mine vs theirs per feature).
- **Output:** extractor parity report (per-feature correlation/error), with known differences documented.

### 4.12 EDA deliverables
- [ ] `reports/eda_summary.md`: findings → decisions (with links to notebooks).
- [ ] `configs/features.yaml`: final feature lists (use / ban / ablate / transform).
- [ ] `configs/taxonomy.yaml`: unified attack taxonomy.
- [ ] Generalisation-gap baseline table and clustering baseline table.

---

## 5. Modelling

> Again, **menus, not a spec**. Choose based on EDA. The rule: **every fancy model must beat a simple baseline under the same protocol (§9)**, or it doesn't ship.

### 5.1 Data preprocessing ideas

**Cleaning**
- Drop exact duplicates *within* splits; check for **cross-split duplicates** (a common silent leak). Consider dedup before splitting.
- Replace `inf` → NaN → impute (median from train, plus a missing-indicator column).
- Clip physically impossible values; log every clip.

**Numeric transforms** (heavy tails are the main challenge)
- `log1p` for counts/bytes/durations → then **RobustScaler** or **QuantileTransformer** (normal output).
- Alternative for deep models: **piecewise-linear encoding** / **periodic embeddings** (Gorishniy et al. 2022), which handle multi-modal, heavy-tailed features better than plain scaling.
- Fit all scalers on **train only**. Compare *global* vs *per-dataset* normalisation. Per-dataset normalisation is itself a crude domain adaptation (and is available live: compute stats on the lab's warm-up traffic).

**Categoricals**
- `PROTOCOL`, `L7_PROTO`, `ICMP_TYPE`(+code), `DNS_QUERY_TYPE`, `FTP_COMMAND_RET_CODE` → **learned embeddings** (rare categories → `<RARE>` bucket).
- `L4_DST_PORT` → top-K ports as embedding + bucket for the rest (well-known 0–1023 / registered 1024–49151 / dynamic 49152+). Run an ablation with the port removed entirely.
- `L4_SRC_PORT` → usually **drop** (ephemeral). Maybe keep only "is_well_known".
- **TCP flags** bitmasks (`TCP_FLAGS`, `CLIENT_TCP_FLAGS`, `SERVER_TCP_FLAGS`) → unpack into 8 binary bits each (FIN, SYN, RST, PSH, ACK, URG, ECE, CWR).

**Derived features** (verify they help; some may be redundant)
- Ratios: bytes/packet per direction, in/out byte ratio, pkts asymmetry, retransmission rates.
- "Applicability" indicators: `is_dns`, `is_icmp`, `is_ftp` (instead of meaningless zeros).
- Host-context aggregates (Tier-2, computed over windows): fan-out counts, distinct ports, failed-connection ratio (RST/no-ACK), flow rate.

**Identifiers** (`IPV4_SRC_ADDR`, `IPV4_DST_ADDR`, timestamps): **never model inputs**. Use them only as **keys** for grouping, graph construction, and response targeting.

**Imbalance & sampling**
- For one-class training: benign only (beware: UNSW has lots, BoT-IoT has almost none).
- For contaminated unsupervised training: control the **contamination ratio** explicitly (1%, 5%, 10%) and report robustness.
- Down-sample huge DDoS classes for EDA and representation learning (they dominate the loss otherwise). Keep natural ratios for **evaluation**.

### 5.2 Input representations

| ID | Representation | Source | Captures | Tier | Notes |
|---|---|---|---|---|---|
| R1 | **Flow-tabular** (NF-v2/v3 features) | NF datasets / live NetFlow | Per-flow volume, flags, sizes, timing | T1 | Main representation; cross-dataset ready |
| R2 | **Packet sequence**: first N packets × (size, direction, IAT, TCP flags, [TTL?]) | CIC-2018 PCAPs / live capture | Handshake & early behaviour; works on encrypted traffic | T1 | Enables **early detection** (score after k packets) |
| R3 | **Packet header bits** (nPrint-style) | PCAPs | Fine protocol detail | T1 (exp.) | High leak risk; mask IP IDs, TTL, checksums, addresses |
| R4 | **Byte tokens** (ET-BERT style) | PCAPs | Payload semantics | — | Low priority: encryption + leakage + cost |
| R5 | **Host window sequence**: sequence of flow embeddings for one host over a window | Derived from R1/R2 | Scans, brute force, beaconing, multi-step | T2 | Needs v3 timestamps or live time |
| R6 | **Host–flow graph** (hosts = nodes, flows = edge features) in time windows | Derived | Topology: DDoS fan-in, scan fan-out, lateral movement | T2 | Anomal-E / E-GraphSAGE style |
| R7 | **Continuous-time event graph** | Derived | Temporal link structure | T2/T3 | TGN / Euler style, a stretch goal |
| R8 | **Kitsune-style incremental stats** (damped windows at λ = several time scales, per src/channel/socket) | Live packets | Instant rate/size/jitter anomalies | T0 | Cheap and fully online |

**Mapping NF features ↔ live extraction (train/serve parity).** Options, in order of preference:
1. **nProbe live** with the same template fields as NF-v3 (exact parity; needs a licence).
2. **Custom NFStream plugin** that computes NF-v3-equivalent fields, **validated against CIC-2018 PCAPs ↔ NF-CSE-CIC-IDS2018-v3** (§4.11).
3. Retrain on **my own extractor's features** computed from PCAPs (CIC-2018, UNSW-NB15, ToN-IoT, BoT-IoT raw PCAPs) → full control, at a heavier compute cost.

### 5.3 Model architecture ideas

#### 5.3.1 Baselines (mandatory, built first)
- **Unsupervised:** Isolation Forest, ECOD/COPOD, kNN distance, LOF (sample), PCA reconstruction, plain AE. (PyOD makes this quick.)
- **Online:** Kitsune (KitNET), RRCF / Half-Space Trees (River library).
- **Supervised ceiling:** XGBoost/LightGBM (in-dataset and cross-dataset). It shows how far below "best possible" the unsupervised model is.
- **Clustering baseline:** UMAP + HDBSCAN on scaled raw features.

#### 5.3.2 Tier-1 flow encoder candidates
| Candidate | Description | Why |
|---|---|---|
| **A. FT-Transformer encoder** (per-feature tokens + [CLS]) | Each feature → token (numeric embedding / categorical embedding); Transformer layers; [CLS] = flow embedding | Strong tabular DL; attention maps give some interpretability; natural fit for **masked feature modelling** |
| **B. MLP-AE / VAE with numeric embeddings** | Simpler, fast | Live-friendly fallback; good Kitsune-style ensemble member |
| **C. Packet-sequence encoder** (1D-CNN / small Transformer / Mamba over the first N packets) | Input R2 | Early detection; behaviour within a flow |
| **D. Fusion encoder** | Concatenate/cross-attend A (flow stats) + C (packet seq) | Best of both when PCAPs are available |

#### 5.3.3 Tier-2 context models
| Candidate | Description |
|---|---|
| **Host-sequence Transformer / TCN / GRU** | Input: time-ordered T1 embeddings of one host's flows in a window → host-window embedding + "next-flow" prediction (DeepLog idea) |
| **E-GraphSAGE + DGI (Anomal-E)** | Windowed host graph; edge embeddings from SSL; anomaly detectors on edge embeddings |
| **TGN / link-prediction (Euler-style)** | Score each new connection by how unlikely it is given history → lateral movement, new-peer anomalies |
| **MIDAS** | Non-neural streaming edge anomaly score; Tier-0/2 bridge |

#### 5.3.4 Anomaly scoring heads (on top of embeddings)
- Reconstruction error (masked or full), possibly **per-feature errors** (good for explanation).
- **kNN distance** in embedding space to a benign memory bank (FAISS). Simple, strong, explainable ("nearest benign neighbours look like…").
- Deep SVDD distance to centre.
- Density: GMM / **normalising flow** on embeddings → negative log-likelihood.
- Isolation Forest on embeddings.
- **Ensemble** by rank-averaging or a learned meta-scorer, the latter only once labelled lab data exists.

#### 5.3.5 Discovery / clustering module (Tier-3)
- Parametric UMAP → HDBSCAN on embeddings (offline: on the whole corpus; live: incremental assignment + periodic re-clustering).
- Optional deep clustering fine-tune (DEC / SCAN) once embeddings are stable.
- **Cluster explanation:** contrast cluster vs benign (feature median z-scores, SHAP on a cluster-vs-rest surrogate), **distil each cluster into a shallow decision tree → a human-readable rule** (pseudo-signature) → optionally export as a Suricata/Sigma-like rule for comparison.
- **Novelty:** new dense cluster far from all known clusters (CADE-style distance) → "emerging behaviour" alert.

#### 5.3.6 A reference architecture (a starting point to argue against)

```mermaid
flowchart LR
    subgraph T0["Tier 0 - Sentinel (per packet, microseconds)"]
        K["Kitsune-style AE ensemble"]
        M["MIDAS edge-burst score"]
    end
    subgraph T1["Tier 1 - Flow encoder (per flow / early flow)"]
        FT["FT-Transformer on NF features"]
        PS["Packet-sequence encoder (first N pkts)"]
        FU["Fusion -> flow embedding z_f"]
        SC1["Scoring heads: recon, kNN, density"]
    end
    subgraph T2["Tier 2 - Context (per host / window)"]
        HS["Host-sequence model over z_f"]
        GN["Graph SSL (Anomal-E style) / TGN"]
        SC2["Entity anomaly score"]
    end
    subgraph T3["Tier 3 - Discovery (minutes)"]
        CL["Parametric UMAP + HDBSCAN"]
        EX["Cluster explanation + rule distillation"]
        NV["Novelty / drift detector"]
    end
    T0 --> AL["Alert fusion + calibration"]
    FT --> FU
    PS --> FU
    FU --> SC1 --> AL
    FU --> HS --> SC2 --> AL
    FU --> GN --> SC2
    FU --> CL --> EX --> AL
    CL --> NV --> AL
    AL --> RH["Response harness"]
```

### 5.4 Training paradigms

| Paradigm | Data | Use for |
|---|---|---|
| **P1. One-class / novelty** | Benign only | Classic anomaly detection; clean thresholding at target FPR on benign validation |
| **P2. Contaminated unsupervised** | Unlabelled mix | The more realistic setting; report robustness vs contamination % |
| **P3. Self-supervised pretraining → frozen probes** | All unlabelled data (incl. attacks!) | **Main representation learner.** Evaluate embeddings with kNN/linear probes and clustering NMI, without fine-tuning |
| **P4. Semi-supervised** (Deep SAD, few labels) | + a handful of labelled attacks | Realistic once an analyst labels a few alerts; quantify "value of 10 / 100 labels" |
| **P5. Supervised ceiling** | Fully labelled | Reference only |
| **P6. Domain-adversarial / domain-generalisation** | Multiple NF datasets + `Dataset` column | Learn **network-invariant** features (DANN gradient reversal, CORAL, MMD); key for cross-dataset |
| **P7. Leave-one-attack-out (LOAO)** | Hold one family out entirely | Zero-day simulation (Sarhan et al. 2023 protocol) |
| **P8. Online / continual adaptation** | Live lab stream | Update benign memory bank / normalisation stats; detect & handle drift without catastrophic forgetting |
| **P9. Curriculum: NF → lab** | Pretrain on NF, adapt on lab warm-up benign traffic | Sim-to-real transfer for deployment |

### 5.5 Losses to try

**Reconstruction family**
- MSE / **Huber** (robust to heavy tails) on transformed numerics; **cross-entropy** for categorical/binary columns (mixed-type reconstruction).
- **Heteroscedastic Gaussian NLL** (predict mean + variance per feature) gives a calibrated per-feature "surprise".
- **Masked feature/cell modelling** (VIME, MCM): reconstruct only masked features; optionally predict the mask itself.

**Contrastive / self-distillation family**
- **InfoNCE / NT-Xent** with SCARF corruption (replace a random subset of features with samples from their marginals).
- **Internal contrastive** (Shenkar & Wolf): masked subset ↔ complement of the same row.
- **VICReg / Barlow Twins** (no negatives). Useful because "negatives" in network data are often the same behaviour (many identical DDoS flows), which hurts InfoNCE.
- **BYOL/DINO-style** distillation (strong, but watch for collapse).
- **Supervised contrastive (SupCon)**: *only* for the P4/P5 comparisons.

**One-class / density family**
- **Deep SVDD** (compactness around a centre; beware of collapse, so no bias terms and a fixed centre).
- **Deep SAD** (pull benign in, push labelled anomalies out).
- **DAGMM energy**, **normalising-flow NLL** on embeddings.
- **Outlier exposure**: margin/ranking loss against *synthetic pseudo-anomalies* (feature-swapped flows, scaled-volume flows, sequence shuffles).

**Temporal / graph family**
- **Next-flow prediction** (CE over discretised flow types, or regression on the next embedding) per host, DeepLog-style.
- **CPC (contrastive predictive coding)** over host sequences.
- **DGI** (graph infomax) for graph SSL; **link-prediction BCE** for TGN/Euler-style models.

**Clustering family**
- **DEC KL divergence** to a sharpened target distribution; **SCAN** neighbour-consistency + entropy regulariser; **SwAV-style prototype** assignment.

**Domain generalisation**
- **DANN** (gradient-reversal domain classifier on `Dataset`), **CORAL**, **MMD** between per-dataset benign embedding distributions.

**Supervised heads (comparisons/ceilings only)**
- Weighted CE, **focal loss**, class-balanced loss.

> [!NOTE]
> **Augmentations in network data are dangerous.** Unlike images, "small changes" can change the meaning (flipping a SYN flag *is* a different behaviour). Prefer **masking** and **marginal-resampling corruption** over additive noise. For packet sequences, use cropping/sub-sequences and mild IAT jitter. **Never** flip directions or flags. Test each augmentation's effect on the probe metrics.

### 5.6 Post-processing ideas

**Score calibration & thresholds**
- Convert raw scores → **empirical p-values** against a held-out benign calibration set (**conformal anomaly detection**). This gives an approximate guarantee on FPR, and a threshold means the same thing across models/datasets.
- Choose thresholds at a **target FPR** (e.g. 0.1%, 1%), not by maximising F1 on test data (that's data snooping).
- Re-calibrate per deployment (lab warm-up period).

**Temporal smoothing & aggregation**
- EWMA of scores per entity (host, host-pair), with hysteresis (alert on > high, clear on < low).
- **Alert aggregation:** group by (src, cluster_id, window) → one incident with a count, not 10,000 alerts. Alert fatigue is the real-world failure mode.
- Kill-chain correlation: recon → brute force → C2 for the same host raises incident severity.

**Fusion across tiers**
- Combine T0/T1/T2/T3 evidence (Fisher/Stouffer combination of p-values, or a simple Bayesian/Noisy-OR model) → **confidence** + **evidence list**.

**Explanation & labelling**
- Per alert: top contributing features (per-feature reconstruction error, SHAP), nearest benign neighbours, cluster ID + cluster description, mapped ATT&CK tactic.
- Per cluster: distilled rule, prototypical flows, size over time.

**Drift monitoring**
- Track score distributions over time (PSI, KS vs calibration set); CADE-style drift distances; alert when the model is "out of its depth".

**Feedback loop**
- Analyst/harness feedback (true/false positive) → stored labels → Deep SAD fine-tuning or threshold adjustment.

---

## 6. Overall Pipeline & the Tier System

### 6.1 Stages

> Stages overlap, and later stages feed back into earlier ones (e.g. lab results → new EDA). Exit criteria are guardrails; adjust them.

| Stage | Name | Key activities | Exit criteria (suggested) |
|---|---|---|---|
| **S0** | Setup & reading | Repo scaffold, env (uv/conda), read the ★ papers, decision-log template | Repo + CI green; reading notes in `docs/literature/` |
| **S1** | Data acquisition & integrity | Download NF-v2/v3 + CIC-2018 (CSVs + 1–2 days PCAP), Parquet conversion, checksums, data cards | All data reproducibly fetched by `make data` |
| **S2** | EDA | Everything in §4 | `eda_summary.md`, `features.yaml`, `taxonomy.yaml`, baseline tables |
| **S3** | Feature pipeline & parity | Preprocessing transforms as code; live extractor; **parity check against NF-CIC-2018-v3** | Same transform code used offline and live; parity report |
| **S4** | Baselines | IF/ECOD/kNN/AE, Kitsune, XGBoost ceiling, cross-dataset 4×4 grid, LOAO | Baseline leaderboard under the §9 protocol |
| **S5** | Representation learning (T1) | SSL flow encoder(s), probes, clustering metrics, ablations | Beats baselines on ≥1 axis that matters (cross-dataset, LOAO, FPR@TPR) |
| **S6** | Context models (T2) | Host-sequence and/or graph SSL | Measurable gain on families undetectable at flow level |
| **S7** | Discovery & explanation (T3) | Clustering, rule distillation, ATT&CK mapping, novelty detection | Cluster report; explanation quality checked manually |
| **S8** | Calibration & fusion | Conformal thresholds, tier fusion, alert aggregation | Stable FPR on held-out benign; incident-level metrics |
| **S9** | Toy network | Build lab (§7), benign traffic generation, scenario runner, ground-truth logging | Repeatable scenario runs with labels |
| **S10** | Live inference | Streaming pipeline, serving, dashboard | Real-time scoring with measured latency/throughput |
| **S11** | Response harness | Rule-based policy, actuators, safety shield (§8) | Closed-loop runs with metrics |
| **S12** | Closed-loop experiments (+ RL stretch) | Scenario matrix: detection × response × novel attacks; RL in sim → lab | Results tables + demo video |
| **S13** | Write-up & release | Paper-style report, lab dataset release, README, demo | Public repo + report |

```mermaid
flowchart LR
    S0["S0 Setup"] --> S1["S1 Data"] --> S2["S2 EDA"] --> S3["S3 Features + parity"]
    S3 --> S4["S4 Baselines"] --> S5["S5 T1 SSL encoder"] --> S6["S6 T2 context"]
    S5 --> S7["S7 T3 discovery"]
    S6 --> S8["S8 Calibration + fusion"]
    S7 --> S8
    S3 --> S9["S9 Toy network"]
    S8 --> S10["S10 Live inference"]
    S9 --> S10 --> S11["S11 Response harness"] --> S12["S12 Closed-loop + RL"] --> S13["S13 Write-up"]
    S12 -. "new findings" .-> S2
    S10 -. "drift / parity issues" .-> S3
```

### 6.2 The tier system

**Design principle: cheap and fast first, expensive and smart later. Response strength in proportion to evidence.** Each tier sees more context, costs more compute, and reacts more slowly, but its verdict carries more weight.

| Tier | Unit of analysis | Latency budget | Models (candidates) | Detects well | Allowed to trigger (alone) |
|---|---|---|---|---|---|
| **T0 Sentinel** | Packet / packet stream / edge stream | µs–ms | Kitsune AE ensemble, MIDAS, Half-Space Trees, simple rate thresholds | Floods, sudden bursts, volumetric anomalies | **Low-impact only:** log, raise monitoring, extra PCAP capture, *soft* rate-limit |
| **T1 Flow** | Single flow (or the first k packets for early verdicts) | ms–s | SSL flow encoder + scoring heads | Per-flow anomalies: odd flags, sizes, protocol misuse, many DoS/scan flows | Medium: rate-limit, short-TTL block (with corroboration) |
| **T2 Context** | Host / host-pair / subgraph over windows (10 s – 5 min) | s–min | Host-sequence model, graph SSL, TGN/link prediction | Scans, brute force, beaconing, slow DoS, lateral movement | High: quarantine/isolate (with T1 or T3 agreement) |
| **T3 Discovery** | Population of flows/hosts (minutes–hours) | min | Parametric UMAP + HDBSCAN, novelty/drift, rule distillation, kill-chain correlation | New campaigns, emerging clusters, multi-stage attacks, drift | Incident creation, analyst escalation, **new temporary rules** for T0/T1 |

**How tiers interact**
- **Escalation:** T0 flags → T1/T2 prioritise that entity (focused deep analysis = compute efficiency).
- **Feedback down:** T3 discovers a new cluster → distils a rule → pushes it to T0/T1 as a fast matcher (the system "learns a signature" from unsupervised discovery). **This is the most novel part of the project.**
- **Confidence fusion:** the alert's confidence combines tier p-values; the response harness requires **a minimum number of independent tiers agreeing** for high-impact actions.

```mermaid
flowchart TD
    P["Packets (mirror port)"] --> T0["T0 Sentinel"]
    P --> FX["Flow extractor (NF-v3 features + first-N packets)"]
    FX --> T1["T1 Flow encoder + scorers"]
    T1 --> T2["T2 Host / graph context"]
    T1 --> T3["T3 Discovery + novelty"]
    T0 --> F["Fusion + calibration"]
    T1 --> F
    T2 --> F
    T3 --> F
    T0 -- "focus on entity" --> T2
    T3 -- "distilled rules" --> T0
    T3 -- "distilled rules" --> T1
    F --> H["Response harness"]
```

### 6.3 The alert contract (interface between detection and response)

Define it early, version it, never break it silently. Based loosely on OCSF/ECS fields:

```yaml
alert:
  id: uuid
  ts: 2026-12-17T10:42:01.123Z
  schema_version: 1
  entity: {type: host|pair|flow, src_ip: ..., dst_ip: ..., dst_port: ..., proto: ...}
  tiers:
    t0: {score: 0.91, p_value: 0.004}
    t1: {score: 0.97, p_value: 0.0007, model: flow_enc_v3}
    t2: {score: 0.88, p_value: 0.01, window_s: 60}
    t3: {cluster_id: 17, cluster_label: "ssh-bruteforce-like", novelty: false}
  confidence: 0.96            # fused
  severity: high              # from confidence x asset criticality
  attck: ["TA0006 Credential Access", "T1110 Brute Force"]   # if mapped
  evidence:
    top_features: [{name: CLIENT_TCP_FLAGS.RST, contrib: 0.31}, ...]
    nearest_benign_distance: 4.2
    flows_in_window: 312
  recommended_actions: [rate_limit, block_ttl_10m]
```

---

## 7. Toy Attack-Dense Network

### 7.1 Design goals
1. **Realistic enough:** several segments, real services, **plenty of benign traffic** (without it, detection is trivial and the demo means nothing).
2. **Repeatable:** scenarios defined as code (YAML), run by an orchestrator, with **automatic ground-truth labelling**.
3. **Isolated:** no route to the internet or the home network from attack segments.
4. **Observable:** mirror port → sensor → detector → dashboard.
5. **Actionable:** the harness can actually change the network (firewall, SDN flows, isolation).

### 7.2 Platform options

| Option | Pros | Cons | Verdict |
|---|---|---|---|
| **docker-compose** with multiple networks + a router/firewall container | Simplest; fast | L2 mirroring is awkward; limited topology realism | Good **v0** |
| **Containerlab** | Topology-as-code, realistic links, works with Docker images | Linux only (use WSL2 / Linux VM on Windows) | **Recommended v1** |
| **Kathará** | Container-based network emulation, good for teaching topologies | Smaller ecosystem | Alternative |
| **Mininet + Open vSwitch + Ryu/ONOS** | **SDN control = elegant response actions** (flow rules for block/redirect/quarantine), built-in mirroring | Hosts are lightweight namespaces (fewer real services unless combined with containers) | **Great for the harness**; can combine with Containerlab (OVS bridge) |
| GNS3 / EVE-NG with VMs | Most realistic (real OSes, Windows/AD) | Heavy on RAM/CPU | Later, if you want Windows/AD scenarios |

> [!NOTE]
> On Windows: run the lab inside **WSL2 (Ubuntu)** or a Linux VM. OVS, Mininet, tc and nftables all need a Linux kernel. Budget roughly 16 GB RAM for a modest lab (~15–25 containers).

### 7.3 Reference topology (v1)

```mermaid
flowchart LR
    subgraph ATT["Attacker zone (isolated)"]
        KALI["Kali / attack tools"]
        C2["C2 server (Caldera / botnet sim)"]
    end
    subgraph EXT["Simulated Internet"]
        EXTUSERS["External benign clients"]
    end
    subgraph DMZ["DMZ"]
        WEB["Web app (DVWA / Juice Shop)"]
        DNS["DNS (bind/unbound)"]
        MAIL["Mail (postfix, optional)"]
    end
    subgraph LAN["Corporate LAN"]
        WS["Workstations x N (GHOSTS / user bots)"]
        FILE["File server (Samba/FTP)"]
        DB["Database"]
        SSH["SSH jump host"]
    end
    subgraph IOT["IoT zone"]
        MQTT["MQTT broker"]
        DEV["Simulated IoT devices"]
    end
    subgraph SEC["Security zone"]
        SENS["Sensor: flow extractor + Zeek/Suricata"]
        DET["Detector tiers T0-T3"]
        HARN["Response harness"]
        HONEY["Honeypot (Cowrie / T-Pot style)"]
        DASH["Grafana / dashboard"]
    end
    CORE(("Core switch OVS + router/firewall"))
    ATT --- CORE
    EXT --- CORE
    DMZ --- CORE
    LAN --- CORE
    IOT --- CORE
    CORE -. "mirror / SPAN" .-> SENS
    SENS --> DET --> HARN
    HARN -- "nftables / tc / OVS flow-mods" --> CORE
    DET --> DASH
    HARN --> DASH
    CORE --- HONEY
```

### 7.4 Benign traffic generation (the most underrated part)
- **GHOSTS** (CMU SEI): simulates realistic users (browsing, email, file ops, SSH) on endpoints.
- **Scripted user bots** (Python): HTTP browsing on internal sites, DNS lookups, SMB/FTP transfers, SSH sessions with realistic think times, database queries.
- **IoT device simulators:** periodic MQTT telemetry, firmware "update checks".
- **Replay:** `tcpreplay` of benign segments from public PCAPs (rewrite IPs with `tcprewrite` to fit the topology). Use with care: replayed flows don't react to the network.
- **Diversity knobs:** number of users, activity schedules (simulate "workday" vs "night"), service mix. Increase diversity over time to stress-test FPR.

### 7.5 Attack scenarios (as code)

**In-distribution (families seen in training data):**
| Scenario | Tools | Expected tier to catch |
|---|---|---|
| Port/host scanning (fast, slow, stealth SYN) | nmap, masscan | T0 (fast), T2 (slow) |
| SSH/FTP brute force | hydra, patator | T1 + T2 |
| HTTP DoS (Slowloris, SlowHTTPTest, Hulk, GoldenEye) | respective tools | T0/T1 (flood), T2 (slow) |
| DDoS-like floods (SYN/UDP/HTTP) from several attacker containers | hping3, LOIC-style scripts | T0 |
| Web attacks (SQLi, XSS, web brute force) | sqlmap, custom scripts against DVWA | T1 (hard), T2 |
| Botnet C2 beaconing | Caldera agents / custom beacon with jitter | T2 (periodicity), T3 |
| Infiltration → internal recon | dropper sim → internal nmap from a compromised workstation | T2 + T3 (kill-chain) |

**Out-of-distribution ("zero-day" tests, NOT in training families):**
| Scenario | Tools | Why |
|---|---|---|
| DNS tunnelling / exfiltration | iodine, dnscat2 | New protocol misuse |
| Lateral movement (SSH pivoting, SMB) | Caldera abilities, Infection Monkey | Graph-level anomaly |
| Slow data exfiltration over HTTPS | custom | Low-and-slow, encrypted |
| Cryptominer-like traffic (stratum) | simulator | New service pattern |
| MQTT abuse (topic flooding, unauthorised publish) | custom | IoT-specific |
| **Adversarial evasion** of my own model | padding, timing jitter, rate shaping | Robustness (Apruzzese et al.) |

**Scenario file sketch (`lab/scenarios/ssh_bruteforce.yaml`):**
```yaml
name: ssh_bruteforce_slow
family: BruteForce
attck: [T1110.001]
attacker: kali-1
target: ssh-jump
start_after_s: 300          # let benign warm up
duration_s: 600
params: {tool: hydra, rate_per_min: 6, wordlist: small.txt}
labels: {src: kali-1, dst: ssh-jump, dst_port: 22}   # used for ground-truth join
```

### 7.6 Ground-truth labelling
- The orchestrator logs `(scenario, attacker IP, target, start, end)` to a label store.
- Flows are labelled by joining on IPs/ports/time windows (plus "attack-adjacent" labels for responses from victims).
- Benign = everything not matched (keep an "uncertain" label for edge cases).
- Each run is saved as a versioned **lab dataset** (PCAP + flows + labels + scenario configs + harness actions).

### 7.7 Live data path
```
OVS mirror port → sensor container
  ├─ T0: packet stats (Kitsune-like) in-process
  ├─ flow extractor (NFStream plugin / nProbe) → NF-v3 features + first-N packets
  └─ Zeek/Suricata (optional, for comparison & context)
→ message bus (Redis Streams / NATS / Kafka if needed)
→ detector service(s) (T1/T2/T3; PyTorch → ONNX Runtime for speed)
→ alert bus → response harness → actuators
→ metrics (Prometheus) → Grafana; live UMAP map (parametric UMAP) in Streamlit/Dash
```

---

## 8. Response Harness

### 8.1 Principles
1. **Separate from detection.** Detectors suggest; the harness decides. Each can be tested on its own.
2. **Respond in proportion to evidence:** response strength scales with fused confidence, number of agreeing tiers, and asset criticality.
3. **Reversible by default:** every action has a **TTL** and a **rollback**.
4. **Safety shield:** a hard rule layer that can veto any action (Alshiekh et al. 2018 idea), whether the decision came from rules or RL.
5. **Auditable:** every decision is logged with evidence, policy version, and outcome.
6. **Human-on-the-loop modes:** `observe` → `suggest` → `auto-low` → `auto-full`.

### 8.2 Architecture

```mermaid
flowchart LR
    AB["Alert bus"] --> COR["Correlator: dedup, group, kill-chain"]
    COR --> POL["Policy engine: rules first, RL later"]
    CTX["Asset inventory + criticality + allowlist"] --> POL
    POL --> SH["Safety shield: vetoes, blast-radius, rate limits"]
    SH --> EXE["Action executor (OpenC2-style commands)"]
    EXE --> ACT1["nftables / iptables"]
    EXE --> ACT2["tc rate limiting"]
    EXE --> ACT3["OVS / SDN flow rules"]
    EXE --> ACT4["DNS sinkhole"]
    EXE --> ACT5["Honeypot redirect (DNAT)"]
    EXE --> ACT6["Container isolate / pause"]
    EXE --> VER["Verifier: did it work? benign SLOs ok?"]
    VER --> LOG["Audit log + metrics"]
    VER -- "rollback / escalate" --> POL
    LOG --> FB["Feedback: labels for retraining"]
```

### 8.3 Response ladder

| Level | Action | Example implementation | Evidence required (default) | TTL |
|---|---|---|---|---|
| **L0** | Log / annotate | Write incident | Any alert | — |
| **L1** | Heightened monitoring | Full PCAP for the entity, lower T1/T2 thresholds for it | T0 or T1 alone | 30 min |
| **L2** | Rate-limit | `tc` policing on the src, or an OVS meter | T1 p < 0.001, or T0 + T1 | 10 min |
| **L3** | Redirect to honeypot / tarpit | DNAT to Cowrie for SSH, tarpit for scanners | T1 + T2 agree | 30 min |
| **L4** | Block flow/host-pair | nftables drop for (src, dst, port) | ≥2 tiers + confidence > 0.95 | 15–60 min |
| **L5** | Quarantine host | OVS flow rules: only allow mgmt/remediation traffic | ≥2 tiers + T3 incident, **not on the allowlist**, human approval in `auto-low` | until cleared |
| **L6** | Remediate (lab only) | Restart/restore container from a clean image | Analyst / scenario-level | — |

Map each action to **MITRE D3FEND** techniques (e.g. *Network Traffic Filtering*, *Network Isolation*, *Decoy Environment*) for a principled vocabulary.

### 8.4 Safety shield rules (examples)
- **Never** act on allowlisted critical assets (DNS, gateway, harness itself, sensor) above L2.
- **Anti-spoofing guard:** only block a source if it completed a TCP handshake (spoofed-source UDP floods can't trick the system into blocking legitimate hosts). Otherwise, rate-limit or filter upstream instead.
- **Blast-radius budget:** max N hosts quarantined, max M blocks per minute; exceed → freeze automation, page a human.
- **Oscillation guard:** no block → unblock → block loops (exponential back-off of TTLs).
- **Dry-run mode** and **global kill switch**.
- **SLO guard:** if synthetic benign probes (HTTP health checks, DNS queries from workstations) start failing after an action → auto-rollback.

### 8.5 Policy engine evolution
1. **v1: rule-based policies as code** (Python or OPA/Rego). Simple, explainable, fully testable. *This is the baseline every smarter policy must beat.*
2. **v2: cost-sensitive decision theory.** Choose the action minimising expected cost = P(attack) × damage(no action) + P(benign) × collateral(action). Needs calibrated probabilities (§5.6).
3. **v3: RL (stretch goal).**
   - Train in a simulator first (CybORG/CAGE, Yawning Titan, or a custom Gym environment wrapping lab abstractions: hosts, alerts, compromise states).
   - State: fused alerts per entity, asset criticality, current active actions, service health.
   - Actions: the ladder per entity (+ "do nothing").
   - Reward: availability of benign services − compromise cost − collateral cost − action cost.
   - **Shielded** at runtime by §8.4, evaluated in the real lab (sim-to-real gap = a result to report).
4. **Optional: LLM incident summariser.** Turns alerts + evidence into a readable incident report (no autonomous actions from the LLM).

### 8.6 Harness metrics
| Metric | Meaning |
|---|---|
| **MTTD** | Mean time from attack start → first alert |
| **MTTR / time-to-contain** | Attack start → effective mitigation |
| **Attack success rate** | Did the attacker reach its objective (e.g. cracked password, exfil completed) with vs without the harness? |
| **Collateral damage** | Benign flows/sessions blocked; benign SLO violations (probe failures) |
| **Action precision** | % of actions that were on actual attack entities |
| **Actions per incident** | Efficiency; churn |
| **Rollback rate** | How often actions had to be undone |
| **Self-DoS resistance** | Outcome of attacks *designed to trigger* the harness against legitimate hosts |

---

## 9. Evaluation Protocol & Pitfalls

### 9.1 Splits
- **In-dataset:** time-aware splits where timestamps allow (v3, CIC days), otherwise stratified random **after deduplication**.
- **Cross-dataset:** 4×4 train→test grid on NF datasets (benign-only training for one-class models).
- **Leave-one-attack-out (LOAO):** remove one family from training entirely; test on it.
- **Lab:** train on public data → test on lab traffic (zero lab data), then with lab warm-up adaptation.

### 9.2 Metrics
- Detection: **PR-AUC (AUPRC)**, ROC-AUC (secondary), **TPR @ FPR = 0.1% / 1%**, per-family recall at a fixed threshold.
- Representation: kNN/linear probe accuracy (frozen), clustering **NMI / ARI / purity**, silhouette (with caution).
- Operational: alerts per hour on benign traffic, incident-level precision, latency (p50/p99), throughput (flows/s), memory.
- Response: §8.6.
- Report **mean ± std over seeds** and confidence intervals. Use statistical tests for claimed improvements.

### 9.3 Arp et al. pitfall checklist (apply to every experiment)
- [ ] Sampling bias: does the training data represent the deployment? (No → say so; lab tests address it.)
- [ ] Label inaccuracy: corrected CIC versions; label-noise analysis done.
- [ ] Data snooping: no test-set threshold tuning; scalers fit on train only; no future info in features.
- [ ] Spurious correlations: shortcut audit (§4.5) done; ablations reported.
- [ ] Biased parameter selection: hyperparameters chosen on validation only.
- [ ] Inappropriate baselines: simple baselines included (IF, kNN, XGBoost, Kitsune).
- [ ] Inappropriate metrics: PR-AUC / FPR-based metrics, not accuracy.
- [ ] Base-rate fallacy: report expected false alarms/day at realistic attack rates.
- [ ] Lab-only evaluation: acknowledged; lab ≠ production.
- [ ] Inappropriate threat model: adversarial evasion tests included.

---

## 10. Project / GitHub Repository Structure

> One structure serves both the local project and the GitHub repo. Large data, models and PCAPs are **gitignored** and tracked with **DVC** (or just scripted downloads + checksums).

```text
nids-project/
├── README.md                     # Overview, quickstart, demo GIF, results summary
├── PROJECT_GUIDE.md              # This document (living guideline)
├── LICENSE
├── CITATION.cff                  # How to cite the repo (+ dataset citations)
├── pyproject.toml                # Deps (uv / poetry); ruff, mypy, pytest config
├── Makefile                      # make data | eda | train | lab-up | live | test
├── .gitignore                    # data/, models/, *.pcap, mlruns/, .env
├── .pre-commit-config.yaml       # ruff, black, nbstripout, end-of-file fixes
├── .github/
│   ├── workflows/
│   │   ├── ci.yml                # lint + unit tests + small-sample smoke train
│   │   └── docs.yml              # (optional) build docs site
│   ├── ISSUE_TEMPLATE/
│   └── PULL_REQUEST_TEMPLATE.md
│
├── configs/                      # Hydra/OmegaConf configs (everything configurable)
│   ├── data/                     # nf_v2.yaml, nf_v3.yaml, cic2018.yaml, lab.yaml
│   ├── features.yaml             # use / ban / ablate / transform lists (from EDA)
│   ├── taxonomy.yaml             # unified attack taxonomy + ATT&CK mapping
│   ├── model/                    # ft_transformer.yaml, ae.yaml, pkt_seq.yaml, graph_dgi.yaml, ...
│   ├── train/                    # one_class.yaml, ssl.yaml, dann.yaml, loao.yaml
│   ├── eval/                     # cross_dataset.yaml, loao.yaml, lab.yaml
│   └── harness/                  # policies.yaml, allowlist.yaml, shield.yaml
│
├── data/                         # ⛔ gitignored (DVC-tracked)
│   ├── raw/                      # untouched downloads (nf_v2/, nf_v3/, cic2018/{csv,pcap}/)
│   ├── interim/                  # parquet conversions, cleaned
│   ├── processed/                # model-ready tensors / feature stores
│   ├── samples/                  # small stratified samples (maybe committed if tiny)
│   └── lab/                      # recorded lab runs (pcap + flows + labels)
│
├── notebooks/                    # numbered, exploratory only; logic moves to src/
│   ├── 00_data_overview.ipynb
│   ├── 01_integrity_labels.ipynb
│   ├── 02_univariate.ipynb
│   ├── 03_redundancy_hclust.ipynb
│   ├── 04_shortcut_audit.ipynb
│   ├── 05_domain_shift.ipynb
│   ├── 06_family_fingerprints.ipynb
│   ├── 07_temporal.ipynb
│   ├── 08_graph.ipynb
│   ├── 09_umap_hdbscan.ipynb
│   └── 10_pcap_parity.ipynb
│
├── src/nids/                     # the installable package
│   ├── __init__.py
│   ├── data/
│   │   ├── download.py           # dataset fetchers (UQ, AWS S3, Kaggle) + checksums
│   │   ├── convert.py            # csv → parquet, schema enforcement
│   │   ├── clean.py              # dedup, inf/NaN, clipping (rules from EDA)
│   │   ├── splits.py             # time-aware, cross-dataset, LOAO splitters
│   │   └── taxonomy.py
│   ├── features/
│   │   ├── transforms.py         # log1p, quantile, embeddings prep (fit/transform, serialisable)
│   │   ├── flags.py              # TCP flag unpacking
│   │   ├── ports.py              # port bucketing
│   │   ├── host_windows.py       # T2 aggregates
│   │   ├── graph_builder.py      # windowed host-flow graphs
│   │   └── extractor/            # LIVE + PCAP extraction (shared code = parity)
│   │       ├── nfstream_plugin.py
│   │       ├── kitsune_stats.py  # T0 incremental statistics
│   │       └── parity_check.py
│   ├── models/
│   │   ├── baselines/            # iforest.py, ecod.py, knn.py, kitnet.py, xgb.py
│   │   ├── encoders/             # ft_transformer.py, mlp_ae.py, pkt_seq.py, fusion.py
│   │   ├── context/              # host_seq.py, egraphsage.py, dgi.py, tgn.py
│   │   ├── heads/                # recon.py, knn_bank.py, svdd.py, flow_density.py
│   │   ├── discovery/            # param_umap.py, hdbscan_live.py, rule_distill.py, novelty.py
│   │   └── losses/               # recon.py, contrastive.py, vicreg.py, svdd.py, dec.py, dann.py
│   ├── training/
│   │   ├── train.py              # Hydra entrypoint
│   │   ├── ssl_module.py         # Lightning modules
│   │   └── callbacks.py
│   ├── evaluation/
│   │   ├── metrics.py            # PR-AUC, TPR@FPR, NMI/ARI, operational metrics
│   │   ├── protocols.py          # cross-dataset grid, LOAO, lab eval
│   │   └── reports.py            # tables & figures generation
│   ├── postprocess/
│   │   ├── conformal.py          # p-values, thresholds
│   │   ├── fusion.py             # tier fusion
│   │   ├── aggregation.py        # alert → incident
│   │   └── explain.py            # SHAP / per-feature error / nearest neighbours
│   ├── serving/
│   │   ├── stream.py             # bus consumers/producers (Redis Streams / NATS)
│   │   ├── tier0.py | tier1.py | tier2.py | tier3.py
│   │   ├── alert_schema.py       # pydantic models for the alert contract (§6.3)
│   │   └── export_onnx.py
│   └── utils/                    # logging, seeding, io, timing
│
├── harness/                      # response harness (own package, could be split out later)
│   ├── correlator.py
│   ├── policy/
│   │   ├── rules.py              # v1 rule policies
│   │   ├── cost_sensitive.py     # v2
│   │   └── rl/                   # v3: env.py, train_ppo.py, shielded_policy.py
│   ├── shield.py                 # safety vetoes, blast-radius, anti-spoofing
│   ├── executor.py               # OpenC2-style command → actuator
│   ├── actuators/                # nftables.py, tc.py, ovs.py, dns_sinkhole.py, honeypot.py, docker_isolate.py
│   ├── verifier.py               # SLO probes, rollback logic
│   └── audit.py
│
├── lab/                          # toy network
│   ├── topology/                 # containerlab .clab.yml / docker-compose.yml / mininet scripts
│   ├── images/                   # Dockerfiles: sensor, detector, harness, targets, bots
│   ├── benign/                   # user-bot scripts, GHOSTS configs, iot simulators
│   ├── scenarios/                # attack scenario YAMLs (in-dist + OOD)
│   ├── orchestrator/             # scenario runner + ground-truth label logger
│   └── monitoring/               # prometheus.yml, grafana dashboards (JSON)
│
├── dashboards/                   # Streamlit/Dash live view (scores, UMAP map, actions)
├── models/                       # ⛔ gitignored: checkpoints, ONNX exports (or DVC/MLflow)
├── reports/
│   ├── eda_summary.md
│   ├── figures/
│   ├── results/                  # leaderboard tables (csv/md)
│   └── final_report.md           # paper-style write-up
├── docs/
│   ├── decisions/                # ADRs: 0001-use-nf-v3.md, 0002-drop-ttl.md, ...
│   ├── literature/               # reading notes per paper
│   ├── data_cards/               # one per dataset (source, version, checksum, caveats)
│   ├── model_cards/
│   └── lab.md                    # how to run the lab safely
├── scripts/                      # one-off CLI helpers (download_cic_pcaps.sh, make_samples.py)
└── tests/
    ├── test_transforms.py        # incl. train/serve parity tests
    ├── test_splits.py            # no leakage across splits
    ├── test_alert_schema.py
    ├── test_shield.py            # safety rules MUST be unit-tested
    └── test_smoke_train.py
```

**Conventions**
- Notebooks explore; **`src/` holds the truth**. If a notebook result informs a decision, move the code to `src/` and log an ADR in `docs/decisions/`.
- Experiment tracking: **MLflow** (local) or **Weights & Biases**. Each run logs config, git hash, data version.
- Branching: `main` (stable), feature branches per stage (`s4-baselines`, `s5-ssl-encoder`); tag milestones (`v0.1-eda`, `v0.2-baselines`, ...).
- Commit `configs/` changes with the results they produced.

---

## 11. Appendices

### 11.1 Suggested tool stack
| Area | Tools |
|---|---|
| Data | Polars, DuckDB, PyArrow/Parquet, DVC |
| EDA | Matplotlib/Seaborn/Plotly, umap-learn, hdbscan, scikit-learn, SciPy |
| Baselines | PyOD, River (online), XGBoost/LightGBM, Kitsune-py |
| DL | PyTorch, Lightning, Hydra, PyTorch Geometric (graphs), FAISS (kNN bank), ONNX Runtime (serving) |
| Explainability | SHAP, Captum |
| Flow extraction | NFStream, nProbe (if licensed), Zeek, CICFlowMeter (fixed version, comparison only) |
| Lab | Containerlab / docker-compose, Open vSwitch, Mininet, Ryu, tcpreplay, GHOSTS, Caldera, Kali tools, Cowrie |
| Streaming & ops | Redis Streams or NATS (Kafka only if needed), FastAPI, Prometheus, Grafana, Streamlit |
| Response | nftables, tc, ovs-ofctl / Ryu REST, conntrack, Docker SDK |
| RL (stretch) | Gymnasium, Stable-Baselines3 / CleanRL, CybORG |

### 11.2 Risk register
| Risk | Impact | Mitigation |
|---|---|---|
| Train/serve feature mismatch | Model useless live | Shared extractor code; CIC PCAP parity check (§4.11) |
| Shortcut learning (TTL/ports) | Inflated offline results, lab failure | Shortcut audit + ablations; cross-dataset eval |
| Label errors (CIC-2018) | Wrong conclusions | Corrected versions; label-noise analysis |
| Benign traffic too simple in lab | Trivial detection, meaningless demo | GHOSTS + bots + replay; diversity knobs |
| Compute/storage (76M rows, 100s GB PCAPs) | Slow iteration | Samples, Parquet, selective PCAP download, Polars/DuckDB |
| Scope creep (RL, graphs, foundation models) | Never finishing | Stage exit criteria; RL and TGN are explicit stretch goals |
| Harness causes self-DoS | Unsafe system | Shield rules, anti-spoofing guard, SLO rollback, unit tests |
| Lab escapes isolation | Real-world harm | No internet routes for attack segments; separate Docker networks; document in `docs/lab.md` |

### 11.3 Glossary
- **NetFlow / IPFIX**: standard flow-record formats (aggregated per 5-tuple + timeouts).
- **5-tuple**: (src IP, dst IP, src port, dst port, protocol).
- **SSL**: self-supervised learning (not TLS, in this document).
- **LOAO**: leave-one-attack-out evaluation.
- **Conformal p-value**: rank of a test score among calibration scores; gives distribution-free FPR control.
- **ADR**: Architecture Decision Record, a short markdown note recording a decision and why.
- **Shield**: runtime safety layer that vetoes unsafe actions.
- **SLO**: service-level objective (e.g. "web server answers 99% of probes").

---

> [!IMPORTANT]
> **Reminder: this is a guardrail, not a route.** Expect EDA to kill some ideas (e.g. "packet sequences don't help on these attacks" or "TTL must go"), baselines to embarrass some fancy models, and the lab to expose problems no dataset shows. That's the point of the project. Update this guide as decisions are made (bump the version at the top and link the ADRs).
