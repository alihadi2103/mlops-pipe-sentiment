import numpy as np
import pandas as pd
import os

import yaml
import logging
from zenml import step



@step
def load_data(data_url: str) -> pd.DataFrame:
    
    try:
        df = pd.read_csv(data_url)
        logger.debug('Data loaded from %s', data_url)
        return df
    except pd.errors.ParserError as e:
       
        raise
    except Exception as e:
        
        raise

