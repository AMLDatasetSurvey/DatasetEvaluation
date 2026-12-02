## Initial setup
```
git clone https://github.com/AMLDatasetSurvey/DatasetEvaluation.git
cd DatasetEvaluation
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Adding datasets for analysis

- AMLSim:
  - Get the AMLSim dataset used in the study by following [this link](https://www.dropbox.com/scl/fo/7g35w7wk7gglve627we3k/AHjP6pnCmV8M62L7RxTFtkU?rlkey=6ksx339ac9117onfx3l0g3fji&e=1&dl=0) and downloading the "1Mvertices-100Medges.7z" file.
  - Extract the accounts.csv and transactions.csv files and rename them to raw_accounts.csv and raw_transactions.csv respectively.
  - Move the files to data/amlsim/raw_data/
- AMLworld
  - Get the AMLWorld dataset used in the study by following [this link](https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml?select=HI-Large_Trans.csv) and downloading the "HI-Large_Trans.csv" file.
  - Rename the file to raw_transactions.csv
  - Move the file to data/amlworld/raw_data/
- Berka
  - Get the Berka dataset by following [this link](https://web.archive.org/web/20070214120527/http://lisp.vse.cz/pkdd99/DATA/data_berka.zip).
  - Extract the account.asc and trans.asc files and rename them raw_accounts.csv and raw_transactions.csv respectively.
  - Move the files to data/berka/raw_data/
- Rebobank:
  - Get the Rabobank dataset by following [this link](https://github.com/akratiiet/RaboBank_Dataset).
  - Rename the file to raw_transactions.csv
  - Move the file to data/rabo/raw_data/
- SAML-D
  - Get the SAML-D dataset by following [this link](https://www.kaggle.com/datasets/berkanoztas/synthetic-transaction-monitoring-dataset-aml) and downloading the SAML-D.csv file.
  - Rename the file to raw_transactions.csv
  - Move the file to data/samld/raw_data/
- SynthAML
  - Get the SynthAML transactions dataset by following [this link](https://springernature.figshare.com/ndownloader/files/39841711).
  - Rename the file to raw_transactions.csv
  - Move the file to data/synth/raw_data/     

## Run
On the root directory of the project run:
```
export PYTHONPATH="$PYTHONPATH:$PWD"
python src/main.py
```

## Data preprocessing

### Berka

The Berka raw transaction file records each bank operation (deposits, withdrawals, card payments, and account-to-account transfers) as a single row. We retain only account-to-account transfers by filtering for rows whose `operation` field is either `PREVOD NA UCET` (transfer sent) or `PREVOD Z UCTU` (transfer received), which we translate to `transaction_sent` and `transaction_received` respectively.

For each retained row, the `origin_id` and `target_id` are assigned based on the direction of the operation:

- For a `transaction_sent` row, the owning account (`account_id`) is the origin and the counterparty (`account`) is the target.
- For a `transaction_received` row, the assignment is reversed.

The account table is constructed as the union of accounts present in the dedicated accounts file and all counterparty accounts appearing in the transaction file, excluding rows where the counterparty field is null or zero.

All account identifiers are prefixed with the letter `a` and transaction identifiers with `t` to avoid identifier collisions between these two entity types. One row (index 304834) is dropped from the raw transaction file due to a missing counterparty identifier.

As the Berka data set contains no money laundering labels, the `is_ml` field is not included.

### AMLSim

The AMLSim raw files contain separate account and transaction tables with explicit column names. Preprocessing consists solely of selecting the relevant columns:

- Accounts: `ACCOUNT_ID`, `IS_FRAUD`
- Transactions: `SENDER_ACCOUNT_ID`, `RECEIVER_ACCOUNT_ID`, `TX_AMOUNT`, `TIMESTAMP`, `IS_FRAUD`

These are then renamed to the unified schema.

### AMLworld

The AMLworld data set contains a single transaction table. Accounts are not provided separately and are instead derived from the transaction data: each unique value appearing as sender or receiver across all transactions is treated as an account.

Accounts are labeled `is_ml = True` if they appear as a sender or receiver in at least one money laundering transaction, and `is_ml = False` otherwise. The binary `Is Laundering` field (0/1) is mapped to boolean values.

The data set contains transactions in 15 currencies. All transaction amounts are converted to euros by dividing by the exchange rate of the respective currency, using fixed historical rates corresponding to the period of the earliest transactions in the data set (August 2022).

### SAML-D

The SAML-D raw file follows the same structure as AMLworld. Accounts are derived from the transaction data using the same procedure: each unique sender or receiver is added to the accounts table, with `is_ml` set according to whether the account appears in any money laundering transaction.

The binary `Is_laundering` field is mapped to boolean values. The data set contains transactions in 13 currencies, which are converted to euros using fixed historical rates corresponding to the period of the earliest transactions in the data set (October 2022).

### Rabobank

The Rabobank raw file provides one row per unique sender–receiver pair, with a precomputed total amount and transaction count aggregated over the full observation window.

The raw file contains duplicate sender–receiver pairs that arise from the aggregation methodology used by the data set authors. These are collapsed by grouping on (`start_id`, `end_id`) and:

- Summing `total` and `count`
- Taking the earliest `year_from`
- Taking the latest `year_to`

Accounts are derived as the union of all unique sender and receiver identifiers. The data set contains no money laundering labels and no currency information; no currency conversion is applied.
