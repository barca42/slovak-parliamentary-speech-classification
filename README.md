# Government and opposition classification in Slovak parliamentary speeches

The notebooks examine whether government and opposition speeches can be distinguished using their language and whether the same models work on speeches from a later parliamentary term.

The Government or Opposition label is based on the speaker's party and the date of the speech. The models receive the speech text. They do not receive the party, speaker or date as separate input features.

## Notebooks

| Notebook | Purpose |
| --- | --- |
| 01_Dataset_clean_split.ipynb | Prepare the speech text, assign the roles and select and divide the historical and chronological test samples. |
| 02_EDA.ipynb | Describe the selected speeches, their lengths, role distribution, parties, speakers and transformer token lengths. |
| 03_Feature_Analysis.ipynb | Examine words, phrases and other linguistic characteristics in training speeches. |
| 3c_Lemmatization_test_validation.ipynb | Create and save Stanza annotations for the remaining speeches used in modelling. |
| 04_TFIDF_SVM.ipynb | Classify speeches using TF-IDF and an SVM with surface forms (original word forms), and calculate baselines. |
| 04_TFIDF_SVM_Lemmatized.ipynb | Classify the same speeches using lemmas instead of surface forms. |
| 05_Transformer_training.ipynb | Fine-tune the pretrained SlovakBERT and XLM-R models and evaluate their predictions. |

## How the models are evaluated

The historical sample contains eligible speeches from parliamentary terms 1–7. It is divided into a training set, a validation set and an internal test set.

First, the models are trained on the training set. The validation set is used to select the model settings or the best transformer epoch. The selected model is evaluated on the internal test set.

For the chronological test, a new model is trained on all historical speeches. It is evaluated on speeches from term 8. This allows us to examine whether the model still works in a later period. Term 8 is not used to select or train the models.

The restricted chronological test sample includes only parties represented in the historical sample. The full chronological test sample also includes other parties.

## Python helper files

These files contain functions used by several notebooks, so the same calculations and checks are not repeated in different places.

- shared.py: common role names, data checks and evaluation scores.
- chronological_utils.py: checks that the saved term 8 samples contain the correct speeches.
- annotation_utils.py: analyses Slovak text with Stanza and saves the results.
- modelling_utils.py: prepares the model inputs, trains the SVMs and baselines, and saves evaluation results.
- transformer_utils.py: prepares transformer inputs, fine-tunes the models, saves training progress and evaluates predictions.

The two requirements files describe the Python packages used in the project.

## Dataset
Download the full dataset for the repo here: https://zenodo.org/records/10884138 

## Installation

The project is implemented in Python using Jupyter notebooks.
Python 3.11 is recommended.

### Python environment

Create a separate Python environment to keep the libraries required
for this project independent of other projects.

```bash
python -m venv .venv
```

Activate the environment on Windows (PowerShell):

```powershell
.\.venv\Scripts\Activate.ps1
```

On Linux or macOS:

```bash
source .venv/bin/activate
```

### Required libraries

Install the libraries used for dataset preparation, exploratory
data analysis, linguistic analysis and SVM classification:

```bash
python -m pip install -r requirements.txt
```

The transformer token-length analysis and the SlovakBERT and XLM-R
experiments require additional libraries:

```bash
python -m pip install -r requirements-transformers.txt
```

### Language resources and GPU support

Stanza downloads the Slovak language resources required for
tokenisation, part-of-speech tagging and lemmatisation when
they are first needed.

The pretrained SlovakBERT and XLM-R models are downloaded from
Hugging Face. An internet connection is required for these
initial downloads.

Transformer training requires an NVIDIA GPU with CUDA support
and a compatible PyTorch installation. See the
[PyTorch installation instructions](https://pytorch.org/get-started/locally/)
for the appropriate installation for your system.

### Jupyter notebooks

Start JupyterLab from the main repository folder:

```bash
jupyter lab
```

The notebooks should use the Python environment created above.

Exact transformer results may vary depending on the software
versions and hardware used, even when the same random seed
and training settings are applied.
