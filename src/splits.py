import pandas as pd


def create_splits(data_dir):
    df = pd.read_csv(
        f"{data_dir}/ptbxl_database.csv",
        index_col="ecg_id"
    )

    train_df = df[df["strat_fold"] <= 8].copy()
    val_df = df[df["strat_fold"] == 9].copy()
    test_df = df[df["strat_fold"] == 10].copy()

    return train_df, val_df, test_df