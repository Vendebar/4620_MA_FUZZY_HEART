# 4620_MA_FUZZY_HEART

Mandatory Assignment for ACIT4620 with fuzzy algoritms for heart disease diagnosis

## About

We built a Mamdani fuzzy system that estimates a patient's risk of coronary heart disease from an exercise test. The rules come from medical knowledge (the Duke Treadmill Score, clinical guidelines and a medical doctor's advice), not from the data. The UCI Heart Disease (Cleveland) data is only used to check how well the system works. The output is a risk from 0 to 100 in three classes: low, moderate ("more tests needed") and high.

## Authors

- Alex Fathman || Vendebar
- Hanna Palishchuk || aerlis39
- Seher Mehlen || SeherYldz
- Samantha Beck || s-beck

## Repository contents

| file                       | what it is                                                 |
| -------------------------- | ---------------------------------------------------------- |
| `final_system.ipynb`     | **The final system and its results (start here)**    |
| `rule_proposal.ipynb`    | Our earlier, data-driven study and what we learned from it |
| `data_preparation.ipynb` | Loading and cleaning the data, train/test split            |
| `data/heart_clean.csv`   | The cleaned data (297 patients)                            |
| `main.ipynb`             | The course lab example and early experiments               |
| `Rule_coverage.py`       | Tool that checks which input combinations the rules cover  |
| `PROGRESS_REPORT.txt`    | Short report: approach, results, lessons and limitations   |
| `references.txt`         | All references                                             |

## Installation / How to Run

### 1. Clone the repository

```bash
git clone https://github.com/Vendebar/4620_MA_FUZZY_HEART
cd 4620_MA_FUZZY_HEART
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the notebooks

`data/heart_clean.csv` is already included, so you can open and run `final_system.ipynb` directly.
To rebuild the data from the UCI source, run `data_preparation.ipynb` first.
