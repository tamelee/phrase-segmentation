# Musical Phrase Segmentation - Dataset Analysis

## Overview

This branch focuses on the initial dataset processing and experimental validation stages of the Musical Phrase Segmentation dissertation.

Its main objective is to process the **Essen Folksong Collection** dataset, available in the **Humdrum `kern` format**, and evaluate its suitability for the phrase segmentation task.

## Current Work

The work developed in this branch includes:

- **Essen Dataset Parser:** Implementation of a parser to extract and process symbolic musical information from the Essen Folksong Collection (`.krn` files).
- **Dataset Processing:** Extraction and preparation of the musical features and annotations required for phrase segmentation experiments.
- **Random Forest:** Validation of the processed dataset using a Random Forest classifier.
- **LBDM:** Implementation and evaluation of the Local Boundary Detection Model (LBDM) as a baseline approach for identifying musical phrase boundaries.

These experiments aim to validate the dataset processing pipeline and establish initial baseline results.

## Next Steps

The next stage will focus on extending the data processing pipeline to support the **EA-Digifolk dataset**.

This will involve adapting the parser to the dataset's structure and annotation format, preparing the corresponding musical features, and validating the dataset using the previously established approaches.

The results will contribute to assessing the differences between the two datasets and preparing the foundation for subsequent deep learning experiments.

