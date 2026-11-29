# ADR-0003: Experiment tracking and config

- Status: proposed
- Date: YYYY-MM-DD

## Context
Training runs on Colab/Kaggle; sessions disconnect. Need reproducible runs and comparable metrics.

## Options considered
1. Weights & Biases (free personal tier, easy from Colab).
2. MLflow (self-hosted, model registry).

## Decision
<choose one>. Every run logs: git SHA, config file, dataset MANIFEST hash, seed, metrics.

## Consequences
No run counts in the report unless it is reproducible from those four things.
