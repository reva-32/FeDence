# FeDence
### Federated Defense for Collaborative Financial Fraud Intelligence

FeDence is an in-development research prototype exploring federated fraud-model training across bank-specific transaction partitions. The current implementation is a **four-bank simulation built from one combined synthetic dataset**, not a live banking integration or production fraud platform.

## Why explore this?

Fraud can span multiple accounts, payment channels and financial institutions. A bank may see only the transactions that pass through its own systems, while suspicious activity can involve money-mule accounts, rapid transfers, dormant accounts becoming active, and layered movement of funds.

India already has operational coordination mechanisms. The Ministry of Home Affairs describes the Citizen Financial Cyber Frauds Reporting and Management System (CFCFRMS) as an integrated platform connecting law-enforcement agencies, banks and financial intermediaries to help prevent the movement of fraud proceeds. RBI Innovation Hub's MuleHunter.ai work focuses on identifying likely mule accounts from behavioural and transactional patterns within participating banks. These are important existing initiatives; FeDence is **not a replacement for either**.

The research question behind FeDence is narrower: can simulated bank clients contribute to a shared fraud model through a federated-learning workflow instead of training only isolated bank-specific models? The current code tests the client-training workflow using partitions created from one combined synthetic CSV; it does not demonstrate separate real-world bank data custody.

## Intended workflow

1. **Create client partitions:** load the combined synthetic transaction CSV and split it into four named clients (Bank_A to Bank_D), each with its own transaction/customer partition. These clients are simulated, not independent banks.
2. **Prepare features:** remove identifiers and synthetic scenario metadata from model inputs; encode transaction features into a consistent feature schema.
3. **Split by customer:** create train/test partitions at customer level so a customer's transactions do not appear in both partitions for a bank.
4. **Train collaboratively:** configure NVIDIA FLARE's horizontal XGBoost recipe with four clients and 30 communication rounds in its simulation environment.
5. **Establish baselines:** train local XGBoost models for individual banks and keep held-out customer sets for evaluation.
6. **Evaluate:** compare predictions using PR-AUC, ROC-AUC, precision, recall and F1. The comparison is still experimental and must not be treated as a validated result until the feature-schema issue below is resolved.

This is a research workflow, not a deployed service. The current script reads the combined synthetic dataset in one process before preparing client-specific files for NVIDIA FLARE's simulation environment. It does not establish a real-world decentralized data boundary, live bank participation, or production-grade privacy controls.

## What is present in the repository

- **data/scripts/run_fedence_federation.py** — prepares four client datasets, performs customer-level splits, and configures the NVIDIA FLARE horizontal XGBoost simulation.
- **data/scripts/train_bank_baselines.py** — trains per-bank local XGBoost baselines and writes evaluation outputs.
- **data/scripts/compare_federated_models.py** — compares local and federated model predictions on held-out bank data.
- **data/scripts/audit_synthetic_federation.py** — audits bank distribution, fraud-label rates, scenarios and potential feature/label associations.
- **data/scripts/prepare_elliptic.py** and **data/scripts/train_elliptic_aggregate.py** — prepare Elliptic++ data and run local-feature versus local-plus-aggregate-feature experiments.
- **data/scripts/feature_inventory.py**, **audit_baf_features.py**, **audit_clean.py** and **experiments/dataset_verification.py** — dataset inspection and preparation utilities.
- **data/synthetic/fedence_synth_audit.txt** — audit summary for the synthetic dataset used by the four-bank experiment.

## Data and experiment status

The tracked audit describes FeDence-Synth as **entirely synthetic**: 300,000 cleaned transactions, 10,000 customers, 30 transactions per customer, 47 columns and four simulated banks. It records a 35.35% positive is_fraud label rate and explicitly states that the records are not real customer, bank or I4C records. The CSV itself is excluded from Git, as are raw/processed datasets and generated experiment outputs; those inputs must be available locally to run the scripts.

The repository also contains scripts for experiments using Bank Account Fraud (BAF), the NVIDIA credit-card dataset and Elliptic++. Their raw/processed data files are not included in this repository.

### Known limitations to resolve

- **Federated/local feature schema:** the current local and federated paths construct features differently (including different missing-category handling). The comparison script must use a reconciled, identical feature definition before local-versus-federated metrics can support a conclusion.
- **Reproducible evidence:** generated model files, comparison CSVs and full experiment logs are not committed. No final performance claim is made here.
- **Simulation boundary:** four bank clients are simulated; there are no integrations with real banks, payment networks, RBI or I4C.
- **Privacy and security:** federated learning does not automatically guarantee privacy. The tracked workflow does not demonstrate production secure aggregation, differential privacy, or protection against model poisoning/inference attacks.
- **Operational readiness:** this repository is an experiment codebase, not a deployable banking product. Data governance, institution-level authorization, security review, monitoring, explainability and regulatory assessment would be required before any real-world pilot.

## Real-world scenarios the research is intended to study

Examples include a dormant account receiving a sudden large deposit followed by rapid withdrawals; repeated high-velocity transfers; new-beneficiary transfers inconsistent with an account's history; and suspicious activity distributed across multiple accounts or institutions. The synthetic audit lists these as generated scenarios for experimentation, not as observed cases from real banks.

A potential future deployment would require each participating institution to run an approved client against its own governed data, with a separately secured coordination and model-update process. That architecture is a direction for further research—not a feature currently delivered by this repository.

## Research and policy context

These sources establish the Indian fraud-response context and related bank-level work. They do **not** imply that FeDence is connected to these systems or that those systems use this repository's approach.

- [Ministry of Home Affairs — Annual Report 2024–25: CFCFRMS](https://www.mha.gov.in/sites/default/files/AREnglish_24032026.pdf) — describes the CFCFRMS platform and its coordination across financial intermediaries and law-enforcement agencies.
- [RBI — Annual Report 2025–26](https://www.rbi.org.in/Scripts/AnnualReportPublications.aspx?Id=1466) — discusses RBIH's MuleHunter.ai and its bank deployments.
- [Press Information Bureau — I4C and RBIH MoU (12 May 2026)](https://www.pib.gov.in/PressReleasePage.aspx?PRID=2260277&lang=1&reg=6) — describes collaboration involving I4C suspect-registry intelligence and RBIH's AI-based fraud-risk systems.
- [RBI — Annual Report 2024–25](https://www.rbi.org.in/scripts/AnnualReportPublications.aspx?Id=1436) — provides earlier context on MuleHunter.ai and its development with partner banks.

## Current status

**In development.** The repository contains data-audit utilities, baseline-training scripts and a four-client federated XGBoost simulation. The next research priority is to reconcile the feature pipeline, rerun a reproducible local-versus-federated evaluation, and document results before making any model-performance or privacy claims.
