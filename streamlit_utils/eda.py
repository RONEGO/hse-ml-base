from io import BytesIO
from zipfile import ZipFile

import pandas as pd

from .constants import EDA_SNAPSHOT


def read_eda_file(filename):
    with ZipFile(EDA_SNAPSHOT) as archive:
        return archive.read(filename)

def read_table(filename, index_col=0):
    return pd.read_csv(BytesIO(read_eda_file(filename)), index_col=index_col)
