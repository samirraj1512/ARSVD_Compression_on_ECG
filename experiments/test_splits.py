from src.splits import create_splits


DATA_DIR = r"C:\Users\Samir\Desktop\BTP\Data\PTB-XL"

train_df, val_df, test_df = create_splits(DATA_DIR)

print("Train:", len(train_df))
print("Validation:", len(val_df))
print("Test:", len(test_df))

print("\nTotal:", len(train_df) + len(val_df) + len(test_df))