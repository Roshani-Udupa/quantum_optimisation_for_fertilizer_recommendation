# Fertilizer recommendation with Random Forest and QAOA Adaptive VQC

## Problem statement

Predict one of seven fertilizer categories from soil nutrients, pH, weather, crop type, and field history. The benchmark uses a shared stratified split of 8,000 training rows and 2,000 held-out test rows.

## Dataset

[Fertilizer Recommendation Dataset](https://www.kaggle.com/datasets/miadul/fertilizer-recommendation-dataset)
The Fertilizer Recommendation System Dataset focuses on optimizing fertilizer usage by analyzing soil nutrient levels and crop requirements. Excess or improper fertilizer use increases cost and harms soil health; this dataset aims to promote sustainable and efficient fertilizer management.

It includes key soil nutrients (Nitrogen, Phosphorus, Potassium), soil type, and crop information to predict the most suitable fertilizer type. The dataset is well-suited for classification models and rule-based agricultural advisory systems.

## Classical model

RF-Full is an Optuna-tuned Random Forest that uses all preprocessed predictors. RF-Matched uses the same training rows with five LDA components. A six-component RF control reuses the tuned RF-Matched settings and matches the inputs of the selected quantum classifier.

## Proposed quantum solution

The pipeline projects the preprocessed inputs with linear discriminant analysis (LDA) and scales the components to rotation angles. The Quantum Approximate Optimization Algorithm (QAOA) ranks candidate variational quantum classifier (VQC) circuits using estimated validation error and circuit cost. Cross-validation confirms the candidates, and Optuna TPE tunes the selected circuit's training settings. The selected six-qubit classifier uses RY rotations, linear CNOTs, and Z and ZZ expectation values. A classical softmax head converts those expectations into fertilizer probabilities.

Approach:
1. Initially, an agricultural dataset containing soil nutrients (N, P, K), pH, temperature, humidity, rainfall and crop type will undergo preprocessing, normalization and feature selection.
2. QAOA will then be used to optimize the quantum circuit configuration by selecting suitable gate combinations, entanglement patterns and circuit depth while considering computational resource constraints. 
3. Based on the selected configuration, an adaptive VQC will be constructed to classify the input agricultural data and predict suitable fertilizer categories. 
4. Additionally, Optuna's TPE-based optimization will be employed to fine-tune the classifier's training hyperparameters, improving prediction performance and computational efficiency. 
5. Finally, the proposed framework will be evaluated against classical machine learning models, standard VQC and classically optimized VQC using accuracy, precision, recall, F1-score, circuit depth, gate count and execution time to assess its effectiveness.

Core novelty: QAOA-assisted quantum circuit configuration optimization combined with adaptive VQC architecture selection and classical hyperparameter tuning to develop a resource-efficient quantum machine learning framework.

## Run the pipelines

Run these commands from the repository root in PowerShell. Install dependencies in the existing virtual environment if needed.

```powershell
pip install -r requirements.txt
```

Run the classical pipeline first. It writes the shared split and preprocessing settings required by the quantum benchmark.

```powershell
python -m classical.run --trials 12
```

Run the quantum benchmark on the statevector simulator. This includes the standard VQC and the classically optimized VQC baselines. To reproduce the experimental QAOA training refinement in the table, run the second command after the benchmark finishes.

```powershell
python -m quantum.run --benchmark
python -m quantum.refine
```

## Evaluation metrics

Scores are means across five seeds on the same 2,000 held-out rows. Macro recall also gives balanced accuracy. ROC-AUC is macro one-vs-rest.

| Model | Accuracy | Macro precision | Macro recall / balanced accuracy | Macro F1 | Weighted F1 | ROC-AUC | Log loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RF-Full | 0.8687 | 0.8097 | 0.8158 | 0.7752 | 0.9025 | 0.9789 | 0.3328 |
| RF-Matched (5 components) | 0.8116 | 0.7211 | 0.7412 | 0.7068 | 0.8404 | 0.9659 | 0.5207 |
| RF-Matched (6 components) | 0.8106 | 0.7146 | 0.7337 | 0.7022 | 0.8378 | 0.9657 | 0.5234 |
| Standard VQC | 0.7807 | 0.6828 | 0.6748 | 0.6529 | 0.7996 | 0.9436 | 0.7646 |
| Classically optimized VQC | 0.8033 | 0.6784 | 0.7018 | 0.6801 | 0.8183 | 0.9483 | 0.7026 |
| QAOA Adaptive VQC | 0.8002 | 0.6800 | 0.7047 | 0.6793 | 0.8178 | 0.9488 | 0.7063 |
| QAOA Adaptive VQC (experimental refinement) | 0.7923 | 0.6720 | 0.7041 | 0.6731 | 0.8124 | 0.9467 | 0.7396 |
