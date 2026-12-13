# predict.py
from modules.data_loader import load_data
from modules.preprocessing import preprocess
from modules.modeling import train_all_models_and_save

train_df = preprocess(load_data("titanic", "train"))
test_df_raw = load_data("titanic", "test")
test_passenger_ids = test_df_raw["PassengerId"]
test_df = preprocess(test_df_raw)

train_all_models_and_save(train_df, test_df, test_passenger_ids)