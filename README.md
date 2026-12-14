# The Basics of Regression in Python

The following notebook is part of a training delivered through the **PyLadies Prishtina** community, covering the fundamentals of regression tasks through Simple Linear Regression, Multiple Linear Regression, Ridge, Lasso as well as Elastic Net. The dataset is simple and therefore the models are simple but the core idea is to show the full pipeline with the proper coding steps and stages, including but not limited to: the exploration in notebooks, the proper folder structure, keeping track of experiements, testing and deployment through an API.

**Expected level of participants:** Beginners with some core high-school level mathematics and basic Python skills.

<p align="center">
  <img src="extra_images/PyLadies_Prishtina_Logo.jpeg" width="200">
</p>


---

## Dataset

For the purposes of this work, we use the following toy dataset:

| Variable | Description |
|---|---|
| `exam_score` | Score on a professional test (0–100) |
| `years_exp` | Years of work experience |
| `salary` | Annual salary in € *(target variable)* |

Our goal is to **predict the salary** based on the two input variables. We experiment with different combinations of features and models to find the best approach. The dataset is generated on purpose to be fitting for linear models but, of course, always remember the world in not (necessarily) linear.

## Performance Metrics

| Metric | What it measures |
|---|---|
| $R^2$ | Proportion of variance in salary explained by the model (0 = useless, 1 = perfect) |
| RMSE | Typical prediction error in euros; larger errors are penalized more — lower is better |

---

## What This Project Covers

This project demonstrates a **full Data Science / Machine Learning pipeline** — not only preprocessing and model creation, but the complete path from raw data to a live application:
1. **Exploratory Data Analysis** — distributions, correlations, missing value handling
2. **Preprocessing** — cleaning, feature selection, train/test split, scaling
3. **Modelling** — Simple Linear Regression (×2), Multiple Linear Regression, Ridge, Lasso, Elastic Net
4. **Hyperparamter Tuning** - Using both Optuna and the older GridSearch to show the differences among the two
5. **Evaluation** — models are compared using $R^2$ and RMSE (Root Mean Squared Error)
6. **Interpretation** - model predictions are interpreted using the SHAP method.
7. **Saving the model** — serialising the final trained model as a `.pkl` file
8. **Code organization** - organizing the code in proper classes and folders.
9. **Testing** - runing some tests to make sure the main ML files are working as expected. (Note: the whole project would require more tests but this is just a small sample)
10. **Deployment** — serving the model via an FASTAPI
11. **Web application** — a simple website where users can input values and get a salary prediction
12. **Simple Database** — importing the salary dataset into PostgreSQL as employee records and storing predictions with SQLAlchemy and Alembic.

---

### Base Installations:

1. Install **Visual Studio Code**.
2. Install the **VS Code Python extension**.
3. Install **Git** so you can clone the project on your PC.
4. Install **Python 3.12** and make sure it is added to PATH. Check it with `python --version`.
5. Install **uv** for project environment and dependency management. On Windows, you can install it with `winget install --id=astral-sh.uv -e`.
6. **Marimo** is used for interactive Python notebooks in Part I of the project, where we explore the dataset, create visualizations, and experiment with regression models. It is already included in the project's dependencies and will be installed automatically when you run `uv sync`.
7. Install **PostgreSQL** if you want to run the database/ORM parts of the project. You can also install **pgAdmin** or the **PostgreSQL VS Code extension** to inspect the database visually.
8. Open the project in VS Code, then use the terminal to run `uv sync`. This creates the virtual environment and installs the project dependencies from `pyproject.toml` and `uv.lock`.

---

### How to Study/ Go by this project:

---

## Folder structure

<img width="1354" height="819" alt="Screenshot 2026-12-13 at 22 01 00" src="https://github.com/user-attachments/assets/d17116b6-73ed-45c7-bb84-4d3f98696e58" />


*The detailed architecture can be found* [here](https://miro.com/app/board/uXjVEUuHN1k=/?share_link_id=282645623140):


#### Part I. 

Understand the core concepts of data analysis using the **Marimo Notebook**; the first explorations are done here. Specifically, go to the `notebooks` folder, where you will find `experimentation_notebook.py`. In your command line, go to that folder and run `marimo edit experimentation_notebook.py`, then follow the path on your local PC. The data are in the `data` folder. For this first phase, you can keep the data and the Marimo notebook in the same folder and focus on understanding the ML part. Be careful with the path when reading the data; you can simplify it to `pd.read_excel('the name of the Excel dataset')` if you keep the data in the same folder for this initial phase. <br>

#### Part II. 

**The full ML Python-folder structure**: best-performing models are transformed into propper project-structure in the **src** folder, reached through running **main.py**.

*Note: The current implementation includes only a subset of the necessary tests. Further testing is required to ensure the reliability and correctness of the entire application.*

Run the pipeline from the project root:

```bash
uv run python main.py --data "data/salary_data.xlsx"
```

##### Arguments

| Flag | Required | Default | Description |
|---|---|---|---|
| `--data` | ✅ | — | Path to a CSV or Excel dataset |
| `--model` | ❌ | `linear` | Model to train: `linear` or `lasso` |
| `--alpha` | ❌ | `1.0` | Lasso alpha value (only used with `--model lasso`) |
| `--scaling` | ❌ | `standard` | Feature scaling: `standard`, `minmax`, or `none` |
| `--test-size` | ❌ | `0.2` | Proportion of data used for testing |
| `--random-state` | ❌ | `42` | Random seed for reproducible train/test splits |
| `--model-output` | ❌ | `models/<model>_regression.pkl` | Custom path to save the trained model |
| `--exam-score` | ❌ | off | If you want to predict a specific person's salary, you can add their exam score |
| `--years-exp` | ❌ | off | If you want to predict a specific person's salary, you can add their years of experience |
| `--explain` | ❌ | off | Print SHAP feature importance for the above person |

*Note: If you want to predict the salary for someone, you must add <b> both </b> the years of experience and exam score. 
       If you want to explain someone's predicted salary you must have had the above two first.

##### Examples

Train a linear regression model with default settings:
```bash
uv run python main.py --data "data/salary_data.xlsx"
```

Train a lasso model with a custom alpha and minmax scaling:
```bash
uv run python main.py --data "data/salary_data.xlsx" --model lasso --alpha 0.5 --scaling minmax
```

Train, predict and print SHAP explanations for a person whose years of experience are 3 and exam socre is 80:
```bash
uv run python main.py --data "data/salary_data.xlsx" --years-exp 3.0 --exam-score 80 --explain
```

Save the model to a custom path:
```bash
uv run python main.py --data "data/salary_data.xlsx" --model-output models/my_model.pkl
```

#### Part III. Full-stack web application and data export

**The full-stack application** connects the webpage, FastAPI, the database, and the trained salary model. FastAPI serves the prediction page from `backend/app/templates`; the app separates routers, templates and static files, schemas, services, repositories, and database code. When you submit an exam score and years of experience, the page sends those values as JSON to `POST /predictions`.

**Inference** is using an already trained model to make a prediction from new inputs. The API hands your submitted values to `salary_prediction.py`, which uses `src/inference.py` to load the saved model and prepare the inputs in the same feature order and scale used during training. The service then calls `Predictor` to estimate the salary. The API stores the inputs and prediction in the database and returns the result for the webpage to display.

You can also request a **SHAP explanation** through `POST /predictions/{prediction_id}/explain` to see how each input contributed to the saved prediction.

Records submitted through the Records page are saved in `employee_records` as observed data; the separate `predictions` table stores model estimates.

##### Exporting records to CSV or Excel

From `backend/`, run the exporter after the database contains records:

```bash
uv run --project .. python -m scripts.export_training_data
```

It exports `exam_score`, `years_exp`, and `salary` from `employee_records` to `backend/exports/training_data.csv`, without employee IDs or personal details. To create an Excel file, use `--output exports/training_data.xlsx`. For demo records, `backend/scripts/dummy_data.py` loads fictional data from `data/salary_data.xlsx`. Generated exports are ignored by Git; never commit exports containing real HR data.

---


## Contributors

**Silva Bashllari** — Author and main contributor, driving the machine learning side of the project. MSc in Data Science and Engineering from Politecnico di Torino, research associate and tech community builder. Founder of PyLadies Prishtina.

**Behare Konjuvca** — Main contributor on the software structure side, shaping the codebase organization and pipeline architecture. Full stack engineer and tutor with a BSc in Computer Science from UBT.

**Deshira Randobrava** — Contributor. Full stack engineer at Matrics.

**Sara Kola** — Contributor. Second-year student in Informatics Engineering at Politecnico di Torino.

---

## Community

This training was organised under **PyLadies Prishtina** — a community dedicated to supporting [not-only] women and other under-represented groups in Python and data science.

## License

This work is licensed under a [Creative Commons Attribution 4.0 International License](https://creativecommons.org/licenses/by/4.0/).
