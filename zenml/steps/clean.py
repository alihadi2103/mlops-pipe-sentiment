import numpy as np
import pandas as pd
import os
import logging
from zenml import step

# Logging configuration


@step
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Preprocess the data by handling missing values, duplicates, and empty strings."""
    try:
        # Removing missing values
        df.dropna(inplace=True)
        # Removing duplicates
        df.drop_duplicates(inplace=True)
        # Removing rows with empty strings
        df = df[df['clean_comment'].str.strip() != '']
        
       
        return df
    except KeyError as e:
        raise
        
    except Exception as e:
        raise
