import os
import shutil
from config import Config

def clear_vector_db():
    if os.path.exists(Config.CHROMA_DB_PATH):
        shutil.rmtree(Config.CHROMA_DB_PATH)