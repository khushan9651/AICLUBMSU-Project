import pandas as pd

from pathlib import Path # To manipulate file paths easier as objects rather than just strings

import sys
print(f' Path: {Path.cwd()}')
sys.path.append(str(Path.cwd()))
from src.preprocessing import preprocess_text
from src.feature_extraction import extract_features
new_path= Path("fake-reviews.csv")
print(new_path)


df=pd.read_csv(new_path)

df["cleaned_text"]=df["text_"].apply(preprocess_text)
include_pos = True
df= extract_features(df, include_pos=include_pos)
newthis= Path.cwd()/"processed-dataset.csv"
df.to_csv(newthis, index=False)
print(f"Dataset loaded with {len(df)} reviews")

